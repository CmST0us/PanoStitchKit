// OQ101 每帧几何驱动：rolling 网格。
//
// 这一层只有顺序与跨帧状态，算法都在别处、也都各自逐位对照过
// （`sdk.migration_pano_mesh`、`sdk.migration_eis`）。所以这里钉的是**顺序与
// 状态**这四件不报错就发现不了的事：
//
//   1. 逐帧旋转写进基准相机的**副本**，基准相机推进多帧之后仍然不带旋转表；
//   2. 温度滤波在网格之前，而且第二帧起真的生效（只跑一帧等于没测那一段）；
//   3. level-2 缓存命中后忽略逐帧输入，`reset()` 能让它重算；
//   4. 失败的一帧不推进任何跨帧状态——**用两台并行的驱动比**，否则"没推进"
//      与"推进了但下一帧刚好一样"分不开。

#include <cmath>
#include <bit>
#include <cstdint>
#include <future>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "pano/recipes/studio1211/oq101_geometry.hpp"

namespace {

namespace recipe = pano::recipes::studio1211;
using pano::Quaternion;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr std::size_t kGridWidth = 33U;
constexpr std::size_t kGridHeight = 17U;

recipe::LensCalibration makeLens(double seed) {
    recipe::LensCalibration lens;
    lens.fx = 1200.0 + seed;
    lens.fy = 1201.5 + seed;
    lens.cx = 960.25 + seed;
    lens.cy = 960.75 - seed;
    lens.xi = 0.35 + seed * 0.01;
    for (unsigned index = 0; index < 7U; ++index) {
        lens.radial[index] = 0.001 * (index + 1U) + seed * 0.0001;
    }
    lens.radialCount = 7;
    lens.tangential[0] = 0.0002 + seed * 1e-5;
    lens.tangential[1] = -0.0003 - seed * 1e-5;
    lens.tangentialCount = 2;
    lens.yaw = 0.02 + seed * 0.001;
    lens.pitch = -0.015 + seed * 0.001;
    lens.roll = 0.005 - seed * 0.001;
    lens.calibrationTemperature = static_cast<std::int16_t>(40 + seed);
    lens.temperatureCompensationK = 0.0021 + seed * 1e-5;
    return lens;
}

// 2400 张逐切片姿态：绕一个轴慢慢转。**逐切片不同**——常数姿态会让"旋转表接错了"
// 不可观测。
std::vector<Quaternion> makeAttitudes(std::size_t count, double turn) {
    std::vector<Quaternion> samples(count);
    for (std::size_t index = 0; index < count; ++index) {
        const double t = static_cast<double>(index) /
                         static_cast<double>(count == 0U ? 1U : count);
        const double angle = turn * (0.05 + 0.10 * t);
        const double half = angle * 0.5;
        samples[index].w = std::cos(half);
        samples[index].x = std::sin(half) * 0.30;
        samples[index].y = std::sin(half) * 0.20;
        samples[index].z = std::sin(half) * 0.93;
        // 归一化：非单位四元数会让旋转带上缩放，而缩放在网格上看起来像畸变。
        const double norm =
            std::sqrt(samples[index].w * samples[index].w +
                      samples[index].x * samples[index].x +
                      samples[index].y * samples[index].y +
                      samples[index].z * samples[index].z);
        samples[index].w /= norm;
        samples[index].x /= norm;
        samples[index].y /= norm;
        samples[index].z /= norm;
    }
    return samples;
}

bool sameMesh(const recipe::EisDualCameraCpuMesh& a,
              const recipe::EisDualCameraCpuMesh& b) {
    if (a.width != b.width || a.height != b.height ||
        a.master.size() != b.master.size() ||
        a.slave.size() != b.slave.size()) {
        return false;
    }
    const auto sameCoords = [](const std::vector<recipe::PanoMeshTexCoord>& x,
                               const std::vector<recipe::PanoMeshTexCoord>& y) {
        for (std::size_t index = 0; index < x.size(); ++index) {
            if (x[index].u != y[index].u || x[index].v != y[index].v) {
                return false;
            }
        }
        return true;
    };
    return sameCoords(a.master, b.master) && sameCoords(a.slave, b.slave);
}

bool meshVaries(const recipe::EisDualCameraCpuMesh& mesh) {
    for (const recipe::PanoMeshTexCoord& coord : mesh.master) {
        if (coord.u != mesh.master[0].u || coord.v != mesh.master[0].v) {
            return true;
        }
    }
    return false;
}

recipe::Oq101GeometrySetup makeSetup() {
    recipe::DualLensCalibration pair;
    pair.master = makeLens(0.0);
    pair.slave = makeLens(1.0);
    auto cameras = recipe::makeEisDualCameraParameters(pair);
    recipe::Oq101GeometrySetup setup;
    if (cameras) {
        setup.master = std::move(cameras).value().master;
        setup.slave = std::move(cameras).value().slave;
    }
    // **两路的后置外参必须不同。** 默认全是单位四元数时 master 与 slave 的旋转表
    // 一模一样，于是"两路接反了"在任何比较下都不可观测——第一版就是那样，那个
    // 变异一个都没被抓住。产品里这两组来自标定（`makeOq101PanoRollingOptions`）。
    setup.rollingRotations.masterPostRotation0 =
        pano::Quaternion::fromAxisAngle({0.0, 0.0, 1.0}, pano::Radians{0.11});
    setup.rollingRotations.masterPostRotation1 =
        pano::Quaternion::fromAxisAngle({0.0, 1.0, 0.0}, pano::Radians{-0.07});
    setup.rollingRotations.slavePostRotation0 =
        pano::Quaternion::fromAxisAngle({1.0, 0.0, 0.0}, pano::Radians{0.19});
    setup.rollingRotations.slavePostRotation1 =
        pano::Quaternion::fromAxisAngle({0.0, 1.0, 0.0}, pano::Radians{0.05});
    setup.meshOptions.gridWidth = kGridWidth;
    setup.meshOptions.gridHeight = kGridHeight;
    setup.meshOptions.sensorWidth = 3840U;
    setup.meshOptions.sensorHeight = 3840U;
    setup.temperatureCompensationEnabled = true;
    // 全局那一半：六个校准字段 + 片段级的方向矩阵 D。
    auto fineTuning = recipe::makeOq101EisFineTuning(pair);
    if (fineTuning) setup.fineTuning = std::move(fineTuning).value();
    // D 来自 frame0 的姿态组。**只算一次**，整段固定。
    const std::vector<Quaternion> anchor = makeAttitudes(64U, 0.7);
    auto direction = recipe::buildEisDefaultDirection(anchor);
    if (direction) setup.direction = std::move(direction).value();
    return setup;
}

recipe::Oq101FrameAttitudes makeFrame(std::int32_t index, double turn,
                                      std::size_t count) {
    recipe::Oq101FrameAttitudes frame;
    frame.frameIndex = index;
    frame.sliceAttitudes = makeAttitudes(count, turn);
    // 全局那一路的采样姿态。**与切片采样不是同一条时序**，所以这里也不是从
    // sliceAttitudes 里挑一个。
    frame.globalAttitude = makeAttitudes(8U, turn * 1.3).back();
    frame.masterTemperature = {true, 47.0F + 0.5F * static_cast<float>(index)};
    frame.slaveTemperature = {true, 45.0F - 0.4F * static_cast<float>(index)};
    frame.directionLockLastFrameIndex = 0;
    return frame;
}

}  // namespace

int main() {
    std::printf("OQ101 每帧几何驱动\n");

    const recipe::Oq101GeometrySetup base = makeSetup();
    // Warm the ray cache, then change each part of its key independently.
    // A fresh thread supplies a cold-cache reference for the same inputs.
    {
        auto options = base.meshOptions;
        auto master = base.master, slave = base.slave;
        const auto sameBits = [](const auto& a, const auto& b) {
            if (a.size() != b.size()) return false;
            for (std::size_t i = 0; i < a.size(); ++i)
                if (std::bit_cast<std::uint32_t>(a[i].u) != std::bit_cast<std::uint32_t>(b[i].u) ||
                    std::bit_cast<std::uint32_t>(a[i].v) != std::bit_cast<std::uint32_t>(b[i].v)) return false;
            return true;
        };
        for (unsigned change = 0; change < 5; ++change) {
            if (change == 1) master.extrinsic.rowMajor[1] += 0.01;
            if (change == 2) slave.extrinsic.rowMajor[3] -= 0.02;
            if (change == 3) options.panoLensType = 1;
            if (change == 4) options.gridWidth += 2;
            auto warm = recipe::buildEisDualCameraCpuMesh(options, master, slave);
            auto cold = std::async(std::launch::async, [=] {
                return recipe::buildEisDualCameraCpuMesh(options, master, slave);
            }).get();
            check(warm.hasValue() && cold.hasValue(), "ray cache mutation builds");
            if (warm && cold)
                check(sameBits(warm.value().master, cold.value().master) &&
                      sameBits(warm.value().slave, cold.value().slave),
                      "ray cache invalidates both calibration and grid/lens keys bit exactly");
        }
    }
    check(!base.master.intrinsic.radial.empty(), "标定转换出了相机参数");
    check(base.master.rotations.empty() && base.slave.rotations.empty(),
          "基准相机本来不带旋转表");
    const std::size_t sliceCount = base.rollingIndices.sliceCount;
    check(sliceCount == 2400U, "默认切片数是 2400");

    // ---- 构造的拒绝与接受 ----
    {
        check(recipe::Oq101GeometryDriver::create(base).hasValue(),
              "合法的设置被接受");

        recipe::Oq101GeometrySetup withRotations = base;
        withRotations.master.rotations.resize(sliceCount);
        check(!recipe::Oq101GeometryDriver::create(withRotations),
              "基准相机带旋转表被拒绝");

        recipe::Oq101GeometrySetup zeroGrid = base;
        zeroGrid.meshOptions.gridWidth = 0U;
        check(!recipe::Oq101GeometryDriver::create(zeroGrid), "零网格被拒绝");

        recipe::Oq101GeometrySetup tinySensor = base;
        tinySensor.meshOptions.sensorWidth = 1U;
        check(!recipe::Oq101GeometryDriver::create(tinySensor),
              "传感器宽度 1 被拒绝（要除以 width-1）");

        recipe::Oq101GeometrySetup noSlices = base;
        noSlices.rollingIndices.sliceCount = 0U;
        check(!recipe::Oq101GeometryDriver::create(noSlices), "零切片被拒绝");
    }

    // ---- 逐帧推进 ----
    auto created = recipe::Oq101GeometryDriver::create(base);
    if (!created) {
        check(false, "建驱动失败：" + created.error().message());
        return 1;
    }
    recipe::Oq101GeometryDriver driver = std::move(created).value();

    const recipe::Oq101FrameAttitudes frame0 = makeFrame(0, 1.0, sliceCount);
    const recipe::Oq101FrameAttitudes frame1 = makeFrame(1, 2.0, sliceCount);

    // 切片数不符要拒绝，而且不能推进帧计数。
    {
        recipe::Oq101FrameAttitudes wrong = frame0;
        wrong.sliceAttitudes.pop_back();
        check(!driver.advance(wrong), "切片姿态数不符被拒绝");
        check(driver.frameCount() == 0U, "被拒的一帧不计数");
    }

    auto geometry0 = driver.advance(frame0);
    check(geometry0.hasValue(),
          "第一帧" + (geometry0 ? std::string()
                                : "：" + geometry0.error().message()));
    if (!geometry0) return 1;
    check(driver.frameCount() == 1U, "推进了一帧");

    // 网格形状与两路的行区间。slave 写 [0, trunc(0.65H))，master 写
    // [trunc(0.35H), H)——接反不会报错，画面上下两半会换位。
    {
        const recipe::EisDualCameraCpuMesh& mesh = geometry0.value().mesh;
        check(mesh.width == kGridWidth && mesh.height == kGridHeight,
              "网格尺寸");
        check(mesh.master.size() == kGridWidth * kGridHeight &&
                  mesh.slave.size() == kGridWidth * kGridHeight,
              "两路各有 W×H 个点");
        const auto expectedSlaveEnd = static_cast<std::size_t>(
            std::trunc(0.65 * static_cast<double>(kGridHeight)));
        const auto expectedMasterBegin = static_cast<std::size_t>(
            std::trunc(0.35 * static_cast<double>(kGridHeight)));
        check(mesh.slaveRowBegin == 0U && mesh.slaveRowEnd == expectedSlaveEnd,
              "slave 的行区间是 [0, trunc(0.65H))");
        check(mesh.masterRowBegin == expectedMasterBegin &&
                  mesh.masterRowEnd == kGridHeight,
              "master 的行区间是 [trunc(0.35H), H)");
        // **非空性**：一张常数网格也"形状正确"。
        check(meshVaries(mesh), "网格不是一片常数");
    }

    // **基准相机没被写回。** 写回去会让下一帧带着上一帧的旋转表进来。
    check(driver.setup().master.rotations.empty() &&
              driver.setup().slave.rotations.empty(),
          "推进之后基准相机仍然不带旋转表");

    // 姿态不同 → 网格不同。这一条同时说明旋转表真的进了网格计算。
    auto geometry1 = driver.advance(frame1);
    check(geometry1.hasValue(), "第二帧");
    if (!geometry1) return 1;
    check(!sameMesh(geometry0.value().mesh, geometry1.value().mesh),
          "姿态不同的两帧网格不同");

    // 同一份姿态 → 同一张网格。缺了这条，上面那条可能只说明结果在乱跳。
    {
        auto again = recipe::Oq101GeometryDriver::create(base);
        check(again.hasValue(), "再建一台驱动");
        if (again) {
            auto repeat = again.value().advance(frame0);
            check(repeat.hasValue(), "另一台驱动跑同一帧");
            if (repeat) {
                check(sameMesh(geometry0.value().mesh, repeat.value().mesh),
                      "同一份输入给出同一张网格");
            }
        }
    }

    // ---- 全局视图矩阵 ----
    //
    // **D 是片段级的，E 每帧重算。** 每帧重算 D 不会报错，画面会跟着相机慢慢
    // 转过去——增稳失效，不是出错。
    {
        const auto sameRotation = [](const recipe::EisRotation3d& a,
                                     const recipe::EisRotation3d& b) {
            return a.values == b.values;
        };
        check(sameRotation(geometry0.value().direction, base.direction) &&
                  sameRotation(geometry1.value().direction, base.direction),
              "两帧带出来的 D 都等于片段级那一份");
        // 非空性：D 不能是单位矩阵，否则"D 没变"这条断言等于什么都没说。
        const recipe::EisRotation3d identity;
        check(!sameRotation(base.direction, identity),
              "片段级的 D 不是单位矩阵");

        // E 跟着本帧的全局姿态走。
        check(!sameRotation(geometry0.value().eisAndHorizontal,
                            geometry1.value().eisAndHorizontal),
              "两帧的 E 不同");
        check(geometry0.value().studioView.rowMajor !=
                  geometry1.value().studioView.rowMajor,
              "两帧的 Studio 视图矩阵不同");

        // 同一份全局姿态给出同一个 E——否则上面那条可能只说明结果在乱跳。
        auto sameAgain = recipe::Oq101GeometryDriver::create(base);
        check(sameAgain.hasValue(), "再建一台驱动比 E");
        if (sameAgain) {
            auto repeat = sameAgain.value().advance(frame0);
            check(repeat.hasValue(), "另一台跑同一帧");
            if (repeat) {
                check(sameRotation(repeat.value().eisAndHorizontal,
                                   geometry0.value().eisAndHorizontal),
                      "同一份全局姿态给出同一个 E");
                check(repeat.value().studioView.rowMajor ==
                          geometry0.value().studioView.rowMajor,
                      "同一份输入给出同一个 Studio 视图矩阵");
            }
        }

        // **全局姿态真的进了 Studio 视图矩阵**：只换它、别的都不换，矩阵必须变。
        // 少了这一条，"压根没用 frame.globalAttitude" 不可观测。
        auto swapped = recipe::Oq101GeometryDriver::create(base);
        check(swapped.hasValue(), "再建一台驱动换全局姿态");
        if (swapped) {
            recipe::Oq101FrameAttitudes tilted = frame0;
            tilted.globalAttitude = pano::Quaternion::fromAxisAngle(
                {0.0, 1.0, 0.0}, pano::Radians{0.8});
            auto result = swapped.value().advance(tilted);
            check(result.hasValue(), "换了全局姿态还能出帧");
            if (result) {
                check(result.value().studioView.rowMajor !=
                          geometry0.value().studioView.rowMajor,
                      "换全局姿态会改变 Studio 视图矩阵");
                // 网格**不该**跟着变：切片姿态没动。两路混用一个采样结果是
                // 一类真实的错，这一条把它挡住。
                check(sameMesh(result.value().mesh, geometry0.value().mesh),
                      "只换全局姿态不影响 rolling 网格");
            }
        }

        // 片段级的 D 换掉之后 Studio 视图矩阵要跟着变——否则"D 参与了合成"
        // 这件事没有被验过。
        recipe::Oq101GeometrySetup turned = base;
        turned.direction = recipe::quaternionToEisRotation3d(
            pano::Quaternion::fromAxisAngle({1.0, 0.0, 0.0},
                                            pano::Radians{0.6}));
        auto turnedDriver = recipe::Oq101GeometryDriver::create(turned);
        check(turnedDriver.hasValue(), "建一台换了 D 的驱动");
        if (turnedDriver) {
            auto result = turnedDriver.value().advance(frame0);
            check(result.hasValue(), "换了 D 还能出帧");
            if (result) {
                check(result.value().studioView.rowMajor !=
                          geometry0.value().studioView.rowMajor,
                      "换 D 会改变 Studio 视图矩阵");
                check(sameRotation(result.value().eisAndHorizontal,
                                   geometry0.value().eisAndHorizontal),
                      "换 D 不影响 E");
            }
        }

        // 非有限的 D 在构造时就被拒。
        recipe::Oq101GeometrySetup broken = base;
        broken.direction.values[4] =
            std::numeric_limits<double>::quiet_NaN();
        check(!recipe::Oq101GeometryDriver::create(broken),
              "含 NaN 的片段级 D 被拒绝");

        // **有限但过大的 D 要在合成时被拒。** `D*E` 那一步先收窄到 float，
        // 1e300 收窄成 inf——构造时的有限性检查放它过去了，只有合成之后那一道
        // 有限性检查拦得住。少了这一格，那道检查看起来可删。
        recipe::Oq101GeometrySetup huge = base;
        for (double& value : huge.direction.values) value = 1.0e300;
        auto hugeDriver = recipe::Oq101GeometryDriver::create(huge);
        check(hugeDriver.hasValue(), "过大的 D 在构造时是合法的（它是有限值）");
        if (hugeDriver) {
            auto result = hugeDriver.value().advance(frame0);
            check(!result, "过大的 D 让 Studio 视图矩阵非有限，这一帧被拒绝");
            check(hugeDriver.value().frameCount() == 0U,
                  "被拒的那一帧不计数");
        }
    }

    // ---- 帧号必须从 0 严格递增 ----
    {
        auto ordered = recipe::Oq101GeometryDriver::create(base);
        check(ordered.hasValue(), "建一台验帧号的驱动");
        if (ordered) {
            recipe::Oq101GeometryDriver driverOrder = std::move(ordered).value();
            check(!driverOrder.advance(makeFrame(1, 1.0, sliceCount)),
                  "第一帧的帧号不是 0 被拒绝");
            check(driverOrder.advance(frame0).hasValue(), "帧号 0 被接受");
            check(!driverOrder.advance(frame0), "重放同一帧被拒绝");
            check(!driverOrder.advance(makeFrame(2, 1.0, sliceCount)),
                  "跳过一帧被拒绝");
            check(driverOrder.advance(frame1).hasValue(), "帧号 1 被接受");
            check(driverOrder.frameCount() == 2U, "只有被接受的两帧计了数");
            recipe::Oq101FrameAttitudes negative = frame0;
            negative.frameIndex = -1;
            check(!driverOrder.advance(negative), "负帧号被拒绝");
        }
    }

    // ---- 接线：自己按顺序拼一遍，要求逐位相同 ----
    //
    // **这是断言，不是引用。** 下面这段是另一条独立写下的事实：旋转表分给哪一路、
    // 有效温度写进哪个字段、level 与 index 选项传成什么。驱动里接反了（比如把
    // master 的表给了 slave、或者压根没把有效温度写进去），两边就分叉。
    // 没有这一段，那几种接线错误在"同一份输入给出同一张网格"下**都还是过的**：
    // 两边都错，结果当然一样。
    {
        auto rotations = recipe::buildEisPanoRollingRotations(
            frame0.sliceAttitudes, base.rollingRotations);
        check(rotations.hasValue(), "手工构造旋转表");
        if (rotations) {
            recipe::EisCpuCameraParameters master = base.master;
            recipe::EisCpuCameraParameters slave = base.slave;
            master.rotations = rotations.value().master;
            slave.rotations = rotations.value().slave;
            recipe::EisCpuTemperatureState temperature;
            recipe::resetEisCpuTemperatureState(temperature,
                                                base.master.intrinsic,
                                                base.slave.intrinsic);
            recipe::EisCpuTemperatureFrame temperatureFrame;
            temperatureFrame.frameIndex = frame0.frameIndex;
            temperatureFrame.directionLockLastFrameIndex =
                frame0.directionLockLastFrameIndex;
            temperatureFrame.bothTemperatureCompensationEnabled =
                base.temperatureCompensationEnabled;
            temperatureFrame.master = frame0.masterTemperature;
            temperatureFrame.slave = frame0.slaveTemperature;
            const auto effective = recipe::updateEisCpuTemperatures(
                temperature, master.intrinsic, slave.intrinsic,
                temperatureFrame);
            master.effectiveSensorTemperature = effective.master;
            slave.effectiveSensorTemperature = effective.slave;
            recipe::EisPanoRollingCpuMeshState meshState;
            auto expected = recipe::updateEisPanoRollingCpuMesh(
                meshState, base.meshOptions, master, slave,
                base.requestedDerollingLevel, base.videoMode,
                base.rollingIndices);
            check(expected.hasValue(), "手工跑一遍网格");
            if (expected) {
                check(sameMesh(expected.value(), geometry0.value().mesh),
                      "驱动的接线与手工那一遍逐位相同");
                check(effective.master ==
                          geometry0.value().temperature.master &&
                          effective.slave ==
                              geometry0.value().temperature.slave,
                      "有效温度与手工那一遍相同");
            }
            auto expectedEis = recipe::composeEisAndHorizontalRotation(
                frame0.globalAttitude, base.fineTuning);
            check(expectedEis.hasValue(), "手工算一遍 E");
            if (expectedEis) {
                check(expectedEis.value().values ==
                          geometry0.value().eisAndHorizontal.values,
                      "E 与手工那一遍逐位相同");
                const recipe::EisRuntimeMatrix3 expectedView =
                    recipe::composeStudioViewMatrix(base.direction,
                                                    expectedEis.value());
                check(expectedView.rowMajor ==
                          geometry0.value().studioView.rowMajor,
                      "Studio 视图矩阵与手工那一遍逐位相同");
            }
        }
    }

    // 有效温度**真的进了**网格：同一份姿态、不同的温度读数要给出不同的网格。
    // 少了这一条，"没把有效温度写进 effectiveSensorTemperature" 这种接线错误
    // 不可观测——返回值里的温度照样是对的。
    {
        auto hotCreated = recipe::Oq101GeometryDriver::create(base);
        auto coldCreated = recipe::Oq101GeometryDriver::create(base);
        check(hotCreated.hasValue() && coldCreated.hasValue(), "建两台驱动");
        if (hotCreated && coldCreated) {
            recipe::Oq101FrameAttitudes hot = frame0;
            hot.masterTemperature = {true, 70.0F};
            hot.slaveTemperature = {true, 70.0F};
            recipe::Oq101FrameAttitudes cold = frame0;
            cold.masterTemperature = {true, 5.0F};
            cold.slaveTemperature = {true, 5.0F};
            auto hotMesh = hotCreated.value().advance(hot);
            auto coldMesh = coldCreated.value().advance(cold);
            check(hotMesh.hasValue() && coldMesh.hasValue(), "两台各跑一帧");
            if (hotMesh && coldMesh) {
                check(!sameMesh(hotMesh.value().mesh, coldMesh.value().mesh),
                      "温度不同的两帧网格不同（有效温度真的进了网格）");
            }
        }
    }

    // ---- 温度滤波：第二帧起才生效 ----
    {
        const float rawFirst = frame0.masterTemperature.value;
        const float rawSecond = frame1.masterTemperature.value;
        check(geometry0.value().temperature.master == rawFirst,
              "首帧直接采用输入温度");
        // 第二帧距离 DirectionLock 最近帧 1 帧（≤29），所以走滤波：
        // 结果既不等于本帧输入，也不等于上一帧。
        check(geometry1.value().temperature.master != rawSecond,
              "第二帧的有效温度不等于本帧输入（滤波生效了）");
        check(geometry1.value().temperature.master != rawFirst,
              "第二帧的有效温度也不等于上一帧");
        // 关掉补偿时两颗相机都回退到各自的标定温度。**两台都要是新鲜的，而且跑
        // 同一帧**——第一版拿一台新驱动的第一帧去比主驱动的第二帧，那两者本来就
        // 因为跨帧状态不同而不同，于是"把开关写死成 true"这个变异没被抓住。
        recipe::Oq101GeometrySetup disabled = base;
        disabled.temperatureCompensationEnabled = false;
        auto onDriver = recipe::Oq101GeometryDriver::create(base);
        auto offDriver = recipe::Oq101GeometryDriver::create(disabled);
        check(onDriver.hasValue() && offDriver.hasValue(),
              "建开与关两台新驱动");
        if (onDriver && offDriver) {
            auto on = onDriver.value().advance(frame0);
            auto off = offDriver.value().advance(frame0);
            check(on.hasValue() && off.hasValue(), "两台各跑同一帧");
            if (on && off) {
                check(on.value().temperature.master !=
                          off.value().temperature.master,
                      "开与关的有效温度不同");
                check(off.value().temperature.master ==
                          static_cast<float>(
                              base.master.intrinsic.calibrationTemperature),
                      "关掉补偿时回退到标定温度");
            }
        }

        // DirectionLock 最近帧远于 29 帧时**不滤波**：直接采用本帧输入。
        // 少了这一条，"把那个帧号写死成 0" 不可观测。
        //
        // 帧号要严格递增，所以这里**真的推进到第 35 帧**。拿一个凭空的帧号去试
        // 会被帧号检查先拒掉，那样这一条测的就不是温度滤波了。
        constexpr std::int32_t kFar = 35;  // 距离 35 > 29
        const auto driveTo = [&](recipe::Oq101GeometryDriver& driver,
                                 std::int32_t upto) {
            for (std::int32_t index = 0; index < upto; ++index) {
                if (!driver.advance(
                        makeFrame(index, 1.0 + 0.01 * index, sliceCount))) {
                    return false;
                }
            }
            return true;
        };
        auto farCreated = recipe::Oq101GeometryDriver::create(base);
        auto nearCreated = recipe::Oq101GeometryDriver::create(base);
        check(farCreated.hasValue() && nearCreated.hasValue(),
              "建两台驱动验 DirectionLock 距离");
        if (farCreated && nearCreated) {
            recipe::Oq101GeometryDriver farDriver = std::move(farCreated).value();
            recipe::Oq101GeometryDriver nearDriver =
                std::move(nearCreated).value();
            check(driveTo(farDriver, kFar) && driveTo(nearDriver, kFar),
                  "两台都推进到第 35 帧");
            recipe::Oq101FrameAttitudes far = makeFrame(kFar, 3.0, sliceCount);
            far.directionLockLastFrameIndex = 0;
            recipe::Oq101FrameAttitudes near = far;
            near.directionLockLastFrameIndex = kFar - 5;  // 距离 5 ≤ 29
            auto farResult = farDriver.advance(far);
            auto nearResult = nearDriver.advance(near);
            check(farResult.hasValue() && nearResult.hasValue(),
                  "两台都出得了第 35 帧");
            if (farResult && nearResult) {
                check(farResult.value().temperature.master ==
                          far.masterTemperature.value,
                      "距 DirectionLock 超过 29 帧时直接采用输入温度");
                check(nearResult.value().temperature.master !=
                          near.masterTemperature.value,
                      "距 DirectionLock 不超过 29 帧时滤波");
            }
        }
    }

    // ---- level-2 缓存 ----
    //
    // 命中之后它会像产品一样忽略本帧的旋转、温度与 intrinsic。这不是缺陷，
    // 是那条分支的事实；而"故意的忽略"必须被断言，否则有人把它"修成每帧重算"
    // 时没有任何东西会红。
    {
        recipe::Oq101GeometrySetup cached = base;
        cached.requestedDerollingLevel = 2;
        auto created2 = recipe::Oq101GeometryDriver::create(cached);
        check(created2.hasValue(), "建一台 level-2 驱动");
        if (created2) {
            recipe::Oq101GeometryDriver level2 = std::move(created2).value();
            auto first = level2.advance(frame0);
            auto second = level2.advance(frame1);
            check(first.hasValue() && second.hasValue(), "level-2 跑两帧");
            if (first && second) {
                // frame0 与 frame1 的温度读数不同（47.0 / 47.5），而 level-2 的
                // 静态网格**是**跟温度走的（intrinsic 的温度补偿）——所以这一条
                // 不是空的：不缓存就会出两张不同的网格。姿态则本来就不进静态
                // 网格，拿姿态当判据会让这条断言恒真。
                check(second.value().temperature.master !=
                          first.value().temperature.master,
                      "两帧的有效温度确实不同（缓存断言不是空的）");
                check(sameMesh(first.value().mesh, second.value().mesh),
                      "level-2 缓存命中后忽略逐帧输入");
                // 与三轮那条路的结果**不同**：否则"缓存命中"这条断言可能只是
                // 因为两条路碰巧一样。
                check(!sameMesh(first.value().mesh, geometry0.value().mesh),
                      "level-2 的静态网格与三轮迭代的结果不同");
            }
            // **切片数不符在 level 2 上只有驱动自己拦得住。** level-2 分支不进
            // `refineEisPanoRollingCpuMesh`，而那个函数才是别处那条
            // `rotations.size() != sliceCount` 检查的所在。少了驱动里那条检查，
            // 一份数量不对的姿态表在 level 2 上会被静默接受。
            recipe::Oq101FrameAttitudes oversized = makeFrame(2, 1.0, sliceCount);
            oversized.sliceAttitudes.push_back(
                oversized.sliceAttitudes.back());
            check(!level2.advance(oversized), "level 2 上切片数多一张被拒绝");
            // 正向对照：帧号与切片数都对时这一帧是能出的。否则上面那条可能只是
            // 因为帧号被拒——加上帧号严格递增之后这正是第一版踩到的坑。
            check(level2.advance(makeFrame(2, 1.0, sliceCount)).hasValue(),
                  "level 2 上帧号与切片数都对时能出");

            // reset 之后要重算，温度滤波也要一起清掉。
            level2.reset();
            check(level2.frameCount() == 0U, "reset 清掉帧计数");
            // reset 之后要重算。判据必须是静态网格**真的依赖**的那一样——温度，
            // 不是姿态。
            recipe::Oq101FrameAttitudes rebuilt = makeFrame(0, 1.0, sliceCount);
            rebuilt.masterTemperature = {true, 12.0F};
            rebuilt.slaveTemperature = {true, 71.0F};
            auto third = level2.advance(rebuilt);
            check(third.hasValue(),
                  "reset 之后还能跑" +
                      (third ? std::string() : "：" + third.error().message()));
            if (third && first) {
                check(!sameMesh(first.value().mesh, third.value().mesh),
                      "reset 之后缓存重建，静态网格跟着新的温度变了");
            }
            // **温度滤波也要一起清掉。** reset 等价于重建 EisBase，而构造器会把
            // 上一温度写成标定温度。
            //
            // 比较必须落在**滤波真的生效**的那一帧上：帧号 0 那一帧直接采用输入
            // 温度，无论上一温度是什么。第一版就是在帧号 0 上比的，于是
            // "reset 漏了温度"这个变异没被抓住。
            if (third) {
                recipe::Oq101FrameAttitudes secondAfter =
                    makeFrame(1, 1.0, sliceCount);
                secondAfter.masterTemperature = {true, 60.0F};
                secondAfter.slaveTemperature = {true, 20.0F};
                auto afterReset = level2.advance(secondAfter);
                auto fresh = recipe::Oq101GeometryDriver::create(cached);
                check(fresh.hasValue() && afterReset.hasValue(),
                      "reset 之后再跑一帧，并建一台全新的 level-2 驱动");
                if (fresh && afterReset) {
                    check(fresh.value().advance(rebuilt).hasValue(),
                          "全新那台跑第一帧");
                    auto reference = fresh.value().advance(secondAfter);
                    check(reference.hasValue(), "全新那台跑第二帧");
                    if (reference) {
                        check(reference.value().temperature.master ==
                                  afterReset.value().temperature.master,
                              "reset 之后的温度滤波与全新驱动一致");
                        // 非空性：这一帧的有效温度确实被滤过，不等于输入。
                        check(afterReset.value().temperature.master !=
                                  secondAfter.masterTemperature.value,
                              "这一帧确实走了滤波");
                    }
                }
            }
        }
    }

    // ---- 网格之后才发生的失败 ----
    //
    // 全局那一路在网格之后。这一段既钉住"非有限的 Studio 视图矩阵被拒"，也是
    // **温度状态候选**唯一能被观察到的地方——在加上全局那一路之前，网格之后没有
    // 任何可达的失败，于是"温度直接改真状态"这个变异怎么都跑不红。
    {
        recipe::Oq101FrameAttitudes poisoned = frame1;
        poisoned.globalAttitude.x = std::numeric_limits<double>::quiet_NaN();

        auto cleanCreated = recipe::Oq101GeometryDriver::create(base);
        auto pokedCreated = recipe::Oq101GeometryDriver::create(base);
        check(cleanCreated.hasValue() && pokedCreated.hasValue(),
              "建两台驱动验网格之后的失败");
        if (cleanCreated && pokedCreated) {
            recipe::Oq101GeometryDriver clean = std::move(cleanCreated).value();
            recipe::Oq101GeometryDriver poked = std::move(pokedCreated).value();
            check(clean.advance(frame0).hasValue(), "干净那台跑第一帧");
            check(poked.advance(frame0).hasValue(), "被扰动那台跑第一帧");
            check(!poked.advance(poisoned), "非有限的全局姿态被拒绝");
            check(poked.frameCount() == 1U, "网格之后失败也不计数");
            auto cleanSecond = clean.advance(frame1);
            auto pokedSecond = poked.advance(frame1);
            check(cleanSecond.hasValue() && pokedSecond.hasValue(),
                  "两台都跑第二帧");
            if (cleanSecond && pokedSecond) {
                check(cleanSecond.value().temperature.master ==
                          pokedSecond.value().temperature.master,
                      "网格之后的失败没有污染温度滤波状态");
                check(sameMesh(cleanSecond.value().mesh,
                               pokedSecond.value().mesh),
                      "网格之后的失败没有污染网格状态");
            }
        }
    }

    // ---- 失败的一帧不推进跨帧状态 ----
    //
    // **用两台并行的驱动比。** 单台上"没推进"与"推进了但下一帧刚好一样"分不开。
    {
        auto cleanCreated = recipe::Oq101GeometryDriver::create(base);
        auto pokedCreated = recipe::Oq101GeometryDriver::create(base);
        check(cleanCreated.hasValue() && pokedCreated.hasValue(), "建两台驱动");
        if (cleanCreated && pokedCreated) {
            recipe::Oq101GeometryDriver clean = std::move(cleanCreated).value();
            recipe::Oq101GeometryDriver poked = std::move(pokedCreated).value();
            check(clean.advance(frame0).hasValue(), "干净那台跑第一帧");
            check(poked.advance(frame0).hasValue(), "被扰动那台跑第一帧");
            recipe::Oq101FrameAttitudes broken = frame1;
            broken.sliceAttitudes.clear();
            check(!poked.advance(broken), "中间插一次失败");
            check(poked.frameCount() == 1U, "失败不计数");
            auto cleanSecond = clean.advance(frame1);
            auto pokedSecond = poked.advance(frame1);
            check(cleanSecond.hasValue() && pokedSecond.hasValue(),
                  "两台都跑第二帧");
            if (cleanSecond && pokedSecond) {
                check(sameMesh(cleanSecond.value().mesh,
                               pokedSecond.value().mesh),
                      "失败没有污染网格状态");
                check(cleanSecond.value().temperature.master ==
                          pokedSecond.value().temperature.master,
                      "失败没有污染温度滤波状态");
            }
        }
    }

    if (failures == 0) {
        std::printf("  顺序、两份跨帧状态与失败回滚都对上了\n");
    }
    return failures == 0 ? 0 : 1;
}
