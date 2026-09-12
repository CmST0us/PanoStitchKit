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
#include <cstdio>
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
    return setup;
}

recipe::Oq101FrameAttitudes makeFrame(std::int32_t index, double turn,
                                      std::size_t count) {
    recipe::Oq101FrameAttitudes frame;
    frame.frameIndex = index;
    frame.sliceAttitudes = makeAttitudes(count, turn);
    frame.masterTemperature = {true, 47.0F + 0.5F * static_cast<float>(index)};
    frame.slaveTemperature = {true, 45.0F - 0.4F * static_cast<float>(index)};
    frame.directionLockLastFrameIndex = 0;
    return frame;
}

}  // namespace

int main() {
    std::printf("OQ101 每帧几何驱动\n");

    const recipe::Oq101GeometrySetup base = makeSetup();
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
        auto farDriver = recipe::Oq101GeometryDriver::create(base);
        check(farDriver.hasValue(), "建一台驱动验 DirectionLock 距离");
        if (farDriver) {
            check(farDriver.value().advance(frame0).hasValue(), "先跑一帧");
            recipe::Oq101FrameAttitudes far = frame1;
            far.frameIndex = 100;
            far.directionLockLastFrameIndex = 0;  // 距离 100 > 29
            auto result = farDriver.value().advance(far);
            check(result.hasValue(), "远距离那一帧能出");
            if (result) {
                check(result.value().temperature.master ==
                          far.masterTemperature.value,
                      "距 DirectionLock 超过 29 帧时直接采用输入温度");
            }
            // 正向对照：近距离的同一帧会被滤波。
            auto nearDriver = recipe::Oq101GeometryDriver::create(base);
            if (nearDriver) {
                check(nearDriver.value().advance(frame0).hasValue(),
                      "对照那台也先跑一帧");
                recipe::Oq101FrameAttitudes near = far;
                near.directionLockLastFrameIndex = 95;  // 距离 5 ≤ 29
                auto filtered = nearDriver.value().advance(near);
                check(filtered.hasValue(), "近距离那一帧能出");
                if (filtered) {
                    check(filtered.value().temperature.master !=
                              near.masterTemperature.value,
                          "距 DirectionLock 不超过 29 帧时滤波");
                }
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
                check(sameMesh(first.value().mesh, second.value().mesh),
                      "level-2 缓存命中后忽略逐帧姿态");
                // 与三轮那条路的结果**不同**：否则"缓存命中"这条断言可能只是
                // 因为两条路碰巧一样。
                check(!sameMesh(first.value().mesh, geometry0.value().mesh),
                      "level-2 的静态网格与三轮迭代的结果不同");
            }
            // **切片数不符在 level 2 上只有驱动自己拦得住。** level-2 分支不进
            // `refineEisPanoRollingCpuMesh`，而那个函数才是别处那条
            // `rotations.size() != sliceCount` 检查的所在。少了驱动里那条检查，
            // 一份数量不对的姿态表在 level 2 上会被静默接受。
            recipe::Oq101FrameAttitudes oversized = frame0;
            oversized.sliceAttitudes.push_back(
                oversized.sliceAttitudes.back());
            check(!level2.advance(oversized), "level 2 上切片数多一张被拒绝");

            // reset 之后要重算，温度滤波也要一起清掉。
            level2.reset();
            check(level2.frameCount() == 0U, "reset 清掉帧计数");
            auto third = level2.advance(frame1);
            check(third.hasValue(), "reset 之后还能跑");
            if (third && first) {
                check(!sameMesh(first.value().mesh, third.value().mesh),
                      "reset 之后缓存重建，网格跟着本帧姿态变了");
            }
            // **温度滤波也要一起清掉。** reset 等价于重建 EisBase，而构造器会把
            // 上一温度写成标定温度。只验网格会让"reset 漏了温度"过关。
            if (third) {
                auto fresh = recipe::Oq101GeometryDriver::create(cached);
                check(fresh.hasValue(), "建一台全新的 level-2 驱动");
                if (fresh) {
                    auto reference = fresh.value().advance(frame1);
                    check(reference.hasValue(), "全新那台跑同一帧");
                    if (reference) {
                        check(reference.value().temperature.master ==
                                  third.value().temperature.master,
                              "reset 之后的温度与全新驱动相同");
                    }
                }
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
