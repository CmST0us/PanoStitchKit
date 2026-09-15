// 从 DJI 视频元数据到每帧几何。
//
// 这一层只有取字段与摆形状，没有算法。但它是 P5 最后那条端到端对拍的前置件——在它
// 之前，新链的每帧网格只能由用例手工造——而它要守住几件**不报错就发现不了**的事：
//
//   1. 温度的两条时间轴**按轨道序号**取，而 **0 是 slave、1 是 master**；
//   2. 每帧的 vsync 相位与曝光时长要用**那一帧的**，不能用片段级的一份；
//   3. 前一组姿态缺省时**复制当前组**，不补零也不向左延展；
//   4. 后一组只有 videoMode 3/4 才接；
//   5. 全局那一路是**另一条时序**（固定 1920 行域的中心 959），不能从 2400 张切片里
//      挑一个。
//
// 元数据是合成的：这一条问的是接线，不是解析（解析由 `sdk.migration_video_metadata`
// 管）。

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "pano/assembly/studio1211_geometry.hpp"
#include "pano/recipes/studio1211/pano_rect.hpp"

namespace {

using namespace pano;
using namespace pano::assembly;
namespace dji = pano::cameras::dji;
namespace recipe = pano::recipes::studio1211;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr std::uint32_t kImuRate = 1000;
constexpr int kFrames = 3;
// 一帧的姿态组：够长才盖得住 33 ms 前缀加 2400 张切片的采样范围。
constexpr std::size_t kAttitudesPerFrame = 240;

dji::FactoryLensCalibration makeLens(double seed) {
    dji::FactoryLensCalibration lens;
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
    lens.imageWidth = 3840;
    lens.imageHeight = 3840;
    lens.calibrationTemperature = static_cast<std::int16_t>(40 + seed);
    lens.temperatureCompensationEnabled = true;
    lens.temperatureCompensationK = 0.0021 + seed * 1e-5;
    lens.cameraImuCalibrationEnabled = true;
    lens.cameraImuExtrinsic =
        Quaternion::fromAxisAngle(Vector3{0, 1, 0}, Radians{0.02 + seed * 0.01});
    return lens;
}


bool sameAttitudes(const std::vector<Quaternion>& a,
                   const std::vector<Quaternion>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t index = 0; index < a.size(); ++index) {
        if (a[index].x != b[index].x || a[index].y != b[index].y ||
            a[index].z != b[index].z || a[index].w != b[index].w) {
            return false;
        }
    }
    return true;
}

std::vector<Quaternion> makeAttitudes(std::size_t count, double turn) {
    std::vector<Quaternion> samples(count);
    for (std::size_t index = 0; index < count; ++index) {
        const double angle =
            turn * (0.01 + 0.02 * static_cast<double>(index) /
                               static_cast<double>(count));
        samples[index] =
            Quaternion::fromAxisAngle(Vector3{0.3, 0.2, 0.93}, Radians{angle});
    }
    return samples;
}

dji::VideoMetadata makeMetadata() {
    dji::VideoMetadata metadata;
    metadata.productSchema = "oq101";
    metadata.clip.productName = "Osmo 360";
    metadata.clip.productProtoVersion = "10.1.0";
    metadata.clip.imuSamplingRate = kImuRate;
    // **LRO 是每行读出的纳秒数。** 整帧读出时间是 `lro × sensorHeight / 1000` 微秒，
    // 对 30 fps 的 3840 行应当接近 33000 µs，所以它在 8600 这个量级。
    // 第一版随手写了 9，于是整帧读出只有 34.56 µs——远短于 1 kHz IMU 的一个采样
    // 周期，2400 条切片全部落在同一对姿态之间、逐位相同，"采样位置算错了"因此
    // 不可观测。**夹具的量级本身就是一个前提。**
    metadata.clip.lroValue = 8594;
    metadata.clip.sensorWidth = 3840;
    metadata.clip.sensorHeight = 3840;
    metadata.clip.itdValue = 7;
    metadata.eisItdValue = 11;
    dji::PanoramaCalibration calibration;
    calibration.master = makeLens(0.0);
    calibration.slave = makeLens(1.0);
    metadata.calibration = calibration;

    for (int index = 0; index < kFrames; ++index) {
        dji::ImuFrame frame;
        frame.frameSequence = static_cast<std::uint64_t>(index);
        frame.frameTimestamp = 1000000ULL + 33000ULL * static_cast<unsigned>(index);
        dji::TimedAttitude current;
        current.timestamp = static_cast<std::uint32_t>(frame.frameTimestamp);
        current.imuToWorld =
            makeAttitudes(kAttitudesPerFrame, 1.0 + 0.5 * index);
        frame.multiCurrent = current;
        if (index != 0) {
            dji::TimedAttitude previous;
            previous.imuToWorld =
                makeAttitudes(kAttitudesPerFrame, 0.5 + 0.5 * index);
            frame.multiPrevious = previous;
        }
        // 逐帧不同的曝光与相位：用片段级的一份固定值会显出来。
        frame.exposureTime = {1, 1000 + index * 250};
        frame.exposureTimePresent = true;
        frame.vsyncPosition = static_cast<std::uint32_t>(index % 8);
        metadata.imuFrames.push_back(std::move(frame));

        // 两条轨道各一套曝光与温度记录。**数量必须逐轨相等**，否则整条时间轴作废。
        for (std::size_t track = 0; track < 2U; ++track) {
            dji::ExposureFrame exposure;
            exposure.metadataTrack = track;
            exposure.frameTimestamp =
                1000000ULL + 33000ULL * static_cast<unsigned>(index);
            exposure.exposureTime = {1, 1000};
            metadata.exposureFrames.push_back(exposure);
            dji::SensorTemperatureFrame temperature;
            temperature.metadataTrack = track;
            // **两条轨道给明显不同的值**：接反才看得出来。
            temperature.value = track == 0U ? 20.0F + index : 60.0F + index;
            metadata.temperatureFrames.push_back(temperature);
        }
    }
    return metadata;
}

recipe::Oq101Configuration makeConfiguration() {
    recipe::Oq101Configuration configuration;
    configuration.inputWidth = 3840;
    configuration.inputHeight = 3840;
    configuration.outputWidth = 7680;
    configuration.outputHeight = 3840;
    configuration.meshWidth = recipe::kDjiStudio101PanoRectGridWidth1145;
    configuration.meshHeight = recipe::kDjiStudio101PanoRectGridHeight1145;
    configuration.seamWidth = 3840;
    configuration.seamHeight = 384;
    configuration.cylinderWidth = 3840;
    configuration.cylinderHeight = 2160;
    configuration.flowWidth = 1920;
    configuration.flowHeight = 192;
    return configuration;
}

}  // namespace

int main() {
    std::printf("元数据 → OQ101 每帧几何\n");

    const dji::VideoMetadata metadata = makeMetadata();
    const recipe::Oq101Configuration configuration = makeConfiguration();

    auto sources = makeOq101GeometrySources(metadata, configuration);
    check(sources.hasValue(),
          "片段级事实" +
              (sources ? std::string() : "：" + sources.error().describe()));
    if (!sources) return 1;

    {
        auto working = configuration;
        working.inputScale = 2;
        working.outputWidth = 3840; working.outputHeight = 1920;
        auto reduced = makeOq101GeometrySources(metadata, working);
        check(bool(reduced), "2K working eyes accept original sensor metadata");
        if (reduced) {
            check(reduced.value().setup.meshOptions.sensorWidth == 3840 &&
                  reduced.value().setup.meshOptions.sensorHeight == 3840,
                  "input reduction preserves calibration coordinate dimensions");
            check(reduced.value().sliceInputs.sensorHeight == sources.value().sliceInputs.sensorHeight &&
                  reduced.value().globalFacts.sensorHeight == sources.value().globalFacts.sensorHeight,
                  "input reduction preserves physical sensor row timing");
        }
    }

    // ---- 片段级 ----
    {
        check(sources.value().setup.meshOptions.gridWidth ==
                  configuration.meshWidth &&
                  sources.value().setup.meshOptions.sensorWidth ==
                      configuration.inputWidth,
              "网格与传感器尺寸来自配置");
        check(sources.value().setup.master.rotations.empty() &&
                  sources.value().setup.slave.rotations.empty(),
              "基准相机不带逐帧旋转表");
        const recipe::EisRotation3d identity;
        check(sources.value().setup.direction.values != identity.values,
              "片段级的 D 不是单位矩阵");
        check(sources.value().setup.temperatureCompensationEnabled,
              "两颗镜头都开了温度补偿时它为真");
        // **逻辑与，不是或**（EisBase+0xd99）。只开一颗时整组回退到标定温度。
        {
            dji::VideoMetadata oneSided = metadata;
            oneSided.calibration->slave.temperatureCompensationEnabled = false;
            auto partial = makeOq101GeometrySources(oneSided, configuration);
            check(partial.hasValue(), "只开一颗也建得出");
            if (partial) {
                check(!partial.value().setup.temperatureCompensationEnabled,
                      "只开一颗时它为假（是逻辑与）");
            }
        }
        // **方向矩阵来自第 0 帧**，不是最后一帧。用最后一帧不会报错，画面会从
        // 一个错的朝向开始，而整段都跟着它。
        {
            const dji::TimedAttitude* first =
                metadata.imuFrames.front().preferredAttitude();
            const dji::TimedAttitude* last =
                metadata.imuFrames.back().preferredAttitude();
            check(first != nullptr && last != nullptr, "首末帧都有姿态");
            if (first != nullptr && last != nullptr) {
                auto wanted = recipe::buildEisDefaultDirection(first->imuToWorld);
                auto other = recipe::buildEisDefaultDirection(last->imuToWorld);
                check(wanted.hasValue() && other.hasValue(), "两个方向都算得出");
                if (wanted && other) {
                    check(wanted.value().values != other.value().values,
                          "首末帧给出的方向不同（这条断言不是空的）");
                    check(sources.value().setup.direction.values ==
                              wanted.value().values,
                          "用的是第 0 帧那一份");
                }
            }
        }
        check(sources.value().profile.timing.sliceCount ==
                  recipe::kPanoRollingSliceCount,
              "切片数是 2400");
        check(!sources.value().profile.includeNextAttitudes,
              "普通视频不接后一组姿态");
        check(sources.value().sliceInputs.itdValue == *metadata.eisItdValue,
              "ITD 用的是已修正的那一个");
        check(sources.value().sliceInputs.itdValue != *metadata.clip.itdValue,
              "而且它与 wire 上的原值不同（这条断言不是空的）");
        check(sources.value().masterTemperature.valid() &&
                  sources.value().slaveTemperature.valid(),
              "两条温度时间轴都有效");
    }

    // ---- 机型分派：oq101 与 oq102 读的是不同字段 ----
    //
    // 10.2.0 用相机-IMU 标定的布尔位，10.1.0 用两颗镜头的标定温度是否 >=1。
    // 夹具里把布尔位关掉、温度留在 40 以上，两条路就会给出不同的外参——用错一条
    // 不会报错，整段画面绕着另一个轴转一点。
    {
        dji::VideoMetadata divergent = metadata;
        divergent.calibration->master.cameraImuCalibrationEnabled = false;
        divergent.calibration->slave.cameraImuCalibrationEnabled = false;
        auto asOq101 = makeOq101GeometrySources(divergent, configuration);
        dji::VideoMetadata asSecond = divergent;
        asSecond.productSchema = "oq102";
        asSecond.clip.productName = "Osmo 360 II";
        auto asOq102 = makeOq101GeometrySources(asSecond, configuration);
        check(asOq101.hasValue() && asOq102.hasValue(), "两个机型都建得出");
        if (asOq101 && asOq102) {
            const auto& a = asOq101.value().setup.rollingRotations;
            const auto& b = asOq102.value().setup.rollingRotations;
            const bool samePost =
                a.masterPostRotation0.x == b.masterPostRotation0.x &&
                a.masterPostRotation0.w == b.masterPostRotation0.w &&
                a.slavePostRotation0.x == b.slavePostRotation0.x &&
                a.slavePostRotation0.w == b.slavePostRotation0.w;
            check(!samePost, "两个机型的后置外参不同（分派真的按 schema 走）");
            check(asOq101.value().setup.fineTuning.quaternion0810.x !=
                      asOq102.value().setup.fineTuning.quaternion0810.x ||
                      asOq101.value().setup.fineTuning.quaternion0810.w !=
                          asOq102.value().setup.fineTuning.quaternion0810.w,
                  "两个机型的全局校准也不同");
        }
    }

    // ---- 温度：轨道 0 是 slave、轨道 1 是 master ----
    //
    // 接反不会报错，两颗镜头的温度补偿会各自往对方的方向修。
    {
        auto frame = makeOq101FrameAttitudes(metadata, sources.value(), 1U);
        check(frame.hasValue(),
              "第 1 帧" +
                  (frame ? std::string() : "：" + frame.error().describe()));
        if (frame) {
            check(frame.value().masterTemperature.valid &&
                      frame.value().slaveTemperature.valid,
                  "两路温度都有效");
            // 夹具里轨道 1 给 60+index、轨道 0 给 20+index。
            check(frame.value().masterTemperature.value == 61.0F,
                  "master 取的是轨道 1（60+1），实际 " +
                      std::to_string(frame.value().masterTemperature.value));
            check(frame.value().slaveTemperature.value == 21.0F,
                  "slave 取的是轨道 0（20+1），实际 " +
                      std::to_string(frame.value().slaveTemperature.value));
        }
    }

    // ---- 每帧的切片姿态 ----
    {
        auto first = makeOq101FrameAttitudes(metadata, sources.value(), 0U);
        auto second = makeOq101FrameAttitudes(metadata, sources.value(), 1U);
        check(first.hasValue() && second.hasValue(), "头两帧都取得出");
        if (first && second) {
            check(first.value().sliceAttitudes.size() ==
                      recipe::kPanoRollingSliceCount,
                  "2400 张切片姿态");
            check(first.value().frameIndex == 0 &&
                      second.value().frameIndex == 1,
                  "帧号带出来了");
            // 非空性：切片之间不同，否则"采样位置算错了"不可观测。
            bool varies = false;
            for (const Quaternion& q : first.value().sliceAttitudes) {
                if (q.x != first.value().sliceAttitudes[0].x) varies = true;
            }
            check(varies, "切片姿态逐条变化");
            // 两帧的姿态不同。
            check(first.value().sliceAttitudes[1199].x !=
                      second.value().sliceAttitudes[1199].x,
                  "两帧的中心切片姿态不同");
            // **全局那一路与中心切片在产品几何下重合**，而那正是参考下标 1199
            // 的来历：`240 + (1920-1)/2 = 1199`，它对应的 `difference` 恰好是
            // 959——与全局采样器写死的"1920 行域的中心 959"是同一行。
            //
            // 第一版断言的是"两者不同"，理由是"两条时序不同"。那句话只对到一半：
            // 两条**代码路径**不同（全局那条把 1920 写死，不看切片 profile），
            // 但在 sliceExtent == 1920 的产品几何下它们算的是同一个时刻。
            check(first.value().globalAttitude.x ==
                      first.value().sliceAttitudes[1199].x &&
                      first.value().globalAttitude.w ==
                          first.value().sliceAttitudes[1199].w,
                  "全局姿态与中心切片重合（这就是 1199 这个下标的来历）");
            // 非空性：它不等于**别的**切片，否则上面那条在常数场上也成立。
            check(first.value().globalAttitude.x !=
                      first.value().sliceAttitudes[0].x,
                  "它不等于第一张切片");
            check(std::isfinite(first.value().globalAttitude.w),
                  "全局姿态是有限的");
        }
    }

    // ---- 每帧的 vsync 与曝光真的进了采样 ----
    //
    // 少了这一条，"用片段级的一份固定值"不可观测。
    {
        dji::VideoMetadata changed = metadata;
        changed.imuFrames[1].vsyncPosition = 6U;
        auto baseline = makeOq101FrameAttitudes(metadata, sources.value(), 1U);
        auto shifted = makeOq101FrameAttitudes(changed, sources.value(), 1U);
        check(baseline.hasValue() && shifted.hasValue(), "两种相位都取得出");
        if (baseline && shifted) {
            check(!sameAttitudes(baseline.value().sliceAttitudes,
                                 shifted.value().sliceAttitudes),
                  "换了 vsync 相位，切片姿态跟着变");
        }
        dji::VideoMetadata exposed = metadata;
        exposed.imuFrames[1].exposureTime = {1, 120};
        auto longer = makeOq101FrameAttitudes(exposed, sources.value(), 1U);
        check(longer.hasValue(), "换了曝光也取得出");
        if (longer && baseline) {
            check(!sameAttitudes(baseline.value().sliceAttitudes,
                                 longer.value().sliceAttitudes),
                  "换了曝光时长，切片姿态跟着变");
        }
    }

    // ---- 前一组缺省时复制当前组 ----
    //
    // 第 0 帧没有 multiPrevious，也没有上一帧。它必须能出，而且用的是当前组。
    {
        auto zero = makeOq101FrameAttitudes(metadata, sources.value(), 0U);
        check(zero.hasValue(), "第 0 帧能出（前一组复制当前组）");
        // 反向对照：给第 0 帧补一个**不同的**前一组，结果要变——说明前一组真的
        // 参与了采样，而不是被忽略。
        dji::VideoMetadata withPrevious = metadata;
        dji::TimedAttitude previous;
        previous.imuToWorld = makeAttitudes(kAttitudesPerFrame, 9.0);
        withPrevious.imuFrames[0].multiPrevious = previous;
        auto changed = makeOq101FrameAttitudes(withPrevious, sources.value(), 0U);
        check(changed.hasValue(), "带前一组也能出");
        if (zero && changed) {
            check(!sameAttitudes(zero.value().sliceAttitudes,
                                 changed.value().sliceAttitudes),
                  "补上不同的前一组之后结果变了（前一组真的参与采样）");
        }
    }

    // ---- 拒绝 ----
    {
        const auto refuse = [&](dji::VideoMetadata broken,
                                const std::string& what) {
            check(!makeOq101GeometrySources(broken, configuration), what);
        };
        dji::VideoMetadata schema = metadata;
        schema.productSchema = "oq103";
        refuse(schema, "认不出的 schema 被拒绝");
        dji::VideoMetadata noItd = metadata;
        noItd.eisItdValue.reset();
        refuse(noItd, "缺已修正的 ITD 被拒绝");
        dji::VideoMetadata smallSensor = metadata;
        smallSensor.clip.sensorHeight = 1920;
        refuse(smallSensor, "传感器不是 3840×3840 被拒绝");
        dji::VideoMetadata noRate = metadata;
        noRate.clip.imuSamplingRate.reset();
        refuse(noRate, "缺 IMU 采样率被拒绝");
        dji::VideoMetadata noLro = metadata;
        noLro.clip.lroValue.reset();
        refuse(noLro, "缺 LRO 被拒绝");
        dji::VideoMetadata noCalibration = metadata;
        noCalibration.calibration.reset();
        refuse(noCalibration, "缺标定被拒绝");
        dji::VideoMetadata noFrames = metadata;
        noFrames.imuFrames.clear();
        refuse(noFrames, "没有 IMU 帧被拒绝");
        // 正向对照：原来那份是接受的。
        check(makeOq101GeometrySources(metadata, configuration).hasValue(),
              "原来那份仍然被接受");

        check(!makeOq101FrameAttitudes(metadata, sources.value(),
                                      metadata.imuFrames.size()),
              "帧号越界被拒绝");
        dji::VideoMetadata badVsync = metadata;
        badVsync.imuFrames[1].vsyncPosition = 9U;
        check(!makeOq101FrameAttitudes(badVsync, sources.value(), 1U),
              "vsync 相位超出 0..7 被拒绝");
        dji::VideoMetadata badExposure = metadata;
        badExposure.imuFrames[1].exposureTime = {1, 0};
        check(!makeOq101FrameAttitudes(badExposure, sources.value(), 1U),
              "曝光分母为零被拒绝");
        dji::VideoMetadata noAttitude = metadata;
        noAttitude.imuFrames[1].multiCurrent.reset();
        noAttitude.imuFrames[1].attitudeAfterFusion.reset();
        check(!makeOq101FrameAttitudes(noAttitude, sources.value(), 1U),
              "这一帧没有姿态被拒绝");
    }

    // ---- 接上驱动：真的能推出一帧网格 ----
    //
    // 这一条把这一层与 `Oq101GeometryDriver` 连起来——两边各自都对而接不上，正是
    // 这个仓库反复撞到的形状。
    {
        auto created = recipe::Oq101GeometryDriver::create(sources.value().setup);
        check(created.hasValue(),
              "用这份设置建驱动" +
                  (created ? std::string() : "：" + created.error().describe()));
        if (created) {
            recipe::Oq101GeometryDriver driver = std::move(created).value();
            for (std::size_t index = 0; index < metadata.imuFrames.size();
                 ++index) {
                auto attitudes =
                    makeOq101FrameAttitudes(metadata, sources.value(), index);
                check(attitudes.hasValue(),
                      "第 " + std::to_string(index) + " 帧的输入");
                if (!attitudes) break;
                auto geometry = driver.advance(attitudes.value());
                check(geometry.hasValue(),
                      "第 " + std::to_string(index) + " 帧的几何" +
                          (geometry ? std::string()
                                    : "：" + geometry.error().describe()));
                if (!geometry) break;
                check(geometry.value().mesh.width == configuration.meshWidth &&
                          geometry.value().mesh.height ==
                              configuration.meshHeight,
                      "网格尺寸");
                // 非空性：网格不是一片常数。
                bool varies = false;
                for (const recipe::PanoMeshTexCoord& point :
                     geometry.value().mesh.master) {
                    if (point.u != geometry.value().mesh.master[0].u) {
                        varies = true;
                    }
                }
                check(varies, "第 " + std::to_string(index) + " 帧的网格不是常数");
            }
            check(driver.frameCount() == metadata.imuFrames.size(),
                  "三帧都推进了");
        }
    }

    if (failures == 0) {
        std::printf("  元数据取对了，三帧网格都推出来了\n");
    }
    return failures == 0 ? 0 : 1;
}
