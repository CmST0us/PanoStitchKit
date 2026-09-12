#include "pano/assembly/studio1211_geometry.hpp"

#include <string>
#include <utility>

#include "pano/recipes/studio1211/eis.hpp"
#include "pano/recipes/studio1211/eis_rotation.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

namespace pano::assembly {
namespace {

namespace dji = cameras::dji;
namespace recipe = recipes::studio1211;

Error missing(std::string what) {
    return makeError(domain::runtime, ErrorCode::invalidFormat, std::move(what));
}

recipe::LensCalibration toRecipeLens(const dji::FactoryLensCalibration& lens) {
    recipe::LensCalibration out;
    out.fx = lens.fx;
    out.fy = lens.fy;
    out.cx = lens.cx;
    out.cy = lens.cy;
    out.xi = lens.xi;
    out.radial = lens.radial;
    out.radialCount = lens.radialCount;
    out.tangential = lens.tangential;
    out.tangentialCount = lens.tangentialCount;
    out.yaw = lens.yaw;
    out.pitch = lens.pitch;
    out.roll = lens.roll;
    out.imageWidth = lens.imageWidth;
    out.imageHeight = lens.imageHeight;
    out.calibrationTemperature = lens.calibrationTemperature;
    out.temperatureCompensationK = lens.temperatureCompensationK;
    out.cameraImuCalibrationEnabled = lens.cameraImuCalibrationEnabled;
    out.cameraImuExtrinsic = lens.cameraImuExtrinsic;
    return out;
}

// 这条链对时序的要求是**硬的**：传感器必须是 3840×3840，因为行时间的算式里写死了
// 959/1920 这个比例。换一个尺寸算出的采样位置没有意义，所以这里拒绝而不是按比例缩放
// （与 `validateEisSamplingFacts` 同一条理由，这里提前到片段级）。
Status requireTiming(const dji::VideoMetadata& metadata) {
    const dji::ClipMetadata& clip = metadata.clip;
    if (metadata.productSchema != "oq101" && metadata.productSchema != "oq102") {
        return missing("这一层只认 oq101 与 oq102")
            .with("schema", metadata.productSchema);
    }
    if (!clip.imuSamplingRate || *clip.imuSamplingRate == 0U ||
        *clip.imuSamplingRate > 1000000U) {
        return missing("缺 IMU 采样率，或它不在 1..1000000 Hz");
    }
    if (!metadata.eisItdValue) {
        // **不是 clip.itdValue。** 部分机型在进入增稳前会按传感器高度改写 ITD 的
        // 符号和值；wire 上的原值只供审计。用错那一个会让整条时间轴反向。
        return missing("缺已修正的 ITD（eisItdValue）");
    }
    if (!clip.lroValue || *clip.lroValue == 0U) {
        return missing("缺 LRO 行读出时间");
    }
    if (!clip.sensorWidth || !clip.sensorHeight || *clip.sensorWidth != 3840U ||
        *clip.sensorHeight != 3840U) {
        return missing("这条链要求 3840×3840 的传感器");
    }
    if (!metadata.calibration) return missing("缺工厂标定");
    if (metadata.imuFrames.empty()) return missing("没有 IMU 帧");
    return success();
}

const dji::TimedAttitude* neighbour(const dji::VideoMetadata& metadata,
                                    std::size_t index, int delta) {
    const auto target = static_cast<std::int64_t>(index) + delta;
    if (target < 0 ||
        target >= static_cast<std::int64_t>(metadata.imuFrames.size())) {
        return nullptr;
    }
    return metadata.imuFrames[static_cast<std::size_t>(target)]
        .preferredAttitude();
}

}  // namespace

Result<Oq101GeometrySources> makeOq101GeometrySources(
    const dji::VideoMetadata& metadata,
    const recipe::Oq101Configuration& configuration) {
    if (Status ok = requireTiming(metadata); !ok) return std::move(ok).error();

    recipe::DualLensCalibration calibration;
    calibration.master = toRecipeLens(metadata.calibration->master);
    calibration.slave = toRecipeLens(metadata.calibration->slave);

    auto cameras = recipe::makeEisDualCameraParameters(calibration);
    if (!cameras) return std::move(cameras).error();
    auto rolling = metadata.productSchema == "oq102"
        ? recipe::makeOq102PanoRollingOptions(calibration)
        : recipe::makeOq101PanoRollingOptions(calibration);
    if (!rolling) return std::move(rolling).error();
    auto fineTuning = metadata.productSchema == "oq102"
        ? recipe::makeOq102EisFineTuning(calibration)
        : recipe::makeOq101EisFineTuning(calibration);
    if (!fineTuning) return std::move(fineTuning).error();

    // 片段级的方向矩阵 D 来自**第 0 帧**的姿态组，整段固定。
    const dji::TimedAttitude* anchor =
        metadata.imuFrames.front().preferredAttitude();
    if (anchor == nullptr || anchor->imuToWorld.empty()) {
        return missing("第 0 帧没有姿态，方向矩阵无从建立");
    }
    auto direction = recipe::buildEisDefaultDirection(anchor->imuToWorld);
    if (!direction) return std::move(direction).error();

    Oq101GeometrySources sources;
    sources.setup.meshOptions.gridWidth = configuration.meshWidth;
    sources.setup.meshOptions.gridHeight = configuration.meshHeight;
    sources.setup.meshOptions.sensorWidth = configuration.inputWidth;
    sources.setup.meshOptions.sensorHeight = configuration.inputHeight;
    sources.setup.meshOptions.cameraLensType = recipe::EisCameraLensType::fTheta8;
    sources.setup.meshOptions.panoLensType = 0;
    sources.setup.master = std::move(cameras).value().master;
    sources.setup.slave = std::move(cameras).value().slave;
    sources.setup.rollingRotations = std::move(rolling).value();
    sources.setup.fineTuning = std::move(fineTuning).value();
    sources.setup.direction = std::move(direction).value();
    // 两颗 intrinsic 的 tempCompenEnable 的**逻辑与**（EisBase+0xd99）。
    sources.setup.temperatureCompensationEnabled =
        metadata.calibration->master.temperatureCompensationEnabled &&
        metadata.calibration->slave.temperatureCompensationEnabled;
    // 普通 Osmo 360 视频的 calculationMode / videoMode 都是 0，而 0 在
    // `resolveEisPanoRollingLevel` 里落到**三轮**分支——那不是"默认关掉"。
    sources.setup.requestedDerollingLevel = 0;
    sources.setup.videoMode = 0;
    sources.profile = recipe::panoRollingSliceProfile(0, 0);

    sources.sliceInputs.imuSamplingRate = *metadata.clip.imuSamplingRate;
    sources.sliceInputs.itdValue = *metadata.eisItdValue;
    sources.sliceInputs.lroValue = *metadata.clip.lroValue;
    sources.sliceInputs.sensorHeight = *metadata.clip.sensorHeight;
    sources.sliceInputs.sensorFrameRate = metadata.clip.sensorFrameRate;
    sources.sliceInputs.specialProduct =
        metadata.clip.productProtoVersion == "53.0.0";

    sources.globalFacts.imuSamplingRate = *metadata.clip.imuSamplingRate;
    sources.globalFacts.itdValue = *metadata.eisItdValue;
    sources.globalFacts.lroValue = *metadata.clip.lroValue;
    sources.globalFacts.sensorHeight = *metadata.clip.sensorHeight;

    // **轨道 0 是 slave、轨道 1 是 master。** 旧实现就是这么接的；接反不会报错，
    // 两颗镜头的温度补偿会各自往对方的方向修。
    auto slaveTimeline = dji::TemperatureTimeline::build(
        metadata.exposureFrames, metadata.temperatureFrames, 0U);
    if (!slaveTimeline) return std::move(slaveTimeline).error();
    auto masterTimeline = dji::TemperatureTimeline::build(
        metadata.exposureFrames, metadata.temperatureFrames, 1U);
    if (!masterTimeline) return std::move(masterTimeline).error();
    sources.slaveTemperature = std::move(slaveTimeline).value();
    sources.masterTemperature = std::move(masterTimeline).value();
    return sources;
}

Result<recipe::Oq101FrameAttitudes> makeOq101FrameAttitudes(
    const dji::VideoMetadata& metadata, const Oq101GeometrySources& sources,
    std::size_t frameIndex) {
    // **这条只为内存安全。** 少了它就是一次 `std::vector` 的越界下标，而越界读
    // 通常"照样能跑"——所以把它改掉跑不红。理由与
    // `studio1211_bindings.cpp` 里那条遮罩长度检查同一类。
    if (frameIndex >= metadata.imuFrames.size()) {
        return makeError(domain::runtime, ErrorCode::outOfBounds,
                         "帧号越出 IMU 帧的范围")
            .with("frameIndex", std::to_string(frameIndex))
            .with("count", std::to_string(metadata.imuFrames.size()));
    }
    const dji::ImuFrame& frame = metadata.imuFrames[frameIndex];
    const dji::TimedAttitude* current = frame.preferredAttitude();
    if (current == nullptr || current->imuToWorld.empty()) {
        return missing("这一帧没有姿态")
            .with("frameIndex", std::to_string(frameIndex));
    }
    if (frame.exposureTime.size() < 2U || frame.exposureTime[0] < 0 ||
        frame.exposureTime[1] <= 0) {
        return missing("这一帧的曝光时长无效")
            .with("frameIndex", std::to_string(frameIndex));
    }

    // **前一组缺省时复制当前组**，不是补零、也不是把首个姿态向左延展——
    // 参考实现的 wrapper 就是这么做的。
    const dji::TimedAttitude* previousFrame = neighbour(metadata, frameIndex, -1);
    const std::vector<Quaternion>& previous =
        (frame.multiPrevious && !frame.multiPrevious->imuToWorld.empty())
            ? frame.multiPrevious->imuToWorld
            : (previousFrame != nullptr && !previousFrame->imuToWorld.empty()
                   ? previousFrame->imuToWorld
                   : current->imuToWorld);
    // 后一组只有 videoMode 3/4 需要，普通视频不接。
    const std::vector<Quaternion> empty;
    const std::vector<Quaternion>& next =
        sources.profile.includeNextAttitudes &&
                frame.multiNext && !frame.multiNext->imuToWorld.empty()
            ? frame.multiNext->imuToWorld
            : empty;

    recipe::AttitudeBuffers buffers;
    buffers.previous = previous;
    buffers.current = current->imuToWorld;
    buffers.next = next;
    auto combined = recipe::combineAttitudeBuffers(
        buffers, sources.sliceInputs.imuSamplingRate);
    if (!combined) return std::move(combined).error();

    // **每帧的 vsync 相位与曝光时长用那一帧的。** 它们逐帧变化，而采样位置就是靠
    // 它们算的；用片段级的一份固定值会让整条时间轴偏一个常量。
    recipe::SliceSamplingInputs sliceInputs = sources.sliceInputs;
    sliceInputs.vsyncPosition = frame.vsyncPosition.value_or(0U);
    sliceInputs.exposureNumerator = frame.exposureTime[0];
    sliceInputs.exposureDenominator = frame.exposureTime[1];
    // 这一条**被下游顺带拦住**：`sampleOq101EisAttitude` 的 facts 校验里就有
    // `vsyncPosition > 7U`。留着它换来的是说得清的理由（指出是哪一帧），而不是
    // 一句"EIS 姿态、曝光或 vsync 无效"。
    if (sliceInputs.vsyncPosition > 7U) {
        return missing("vsync 相位超出 0..7")
            .with("frameIndex", std::to_string(frameIndex));
    }
    auto slices = recipe::sampleSliceAttitudes(sliceInputs,
                                               sources.profile.timing,
                                               combined.value());
    if (!slices) return std::move(slices).error();

    // 全局那一路用**固定 1920 行域的中心 959**。在产品几何（sliceExtent == 1920）
    // 下它与切片表的第 1199 项算的是同一个时刻——参考下标 1199 正是
    // `240 + (1920-1)/2`。**仍然单独采一次**，因为全局那条不看切片 profile：
    // 换一种 profile（videoMode 3/4 的活动区）时它必须还是那一行，而从切片表里挑
    // 一项就会跟着 profile 漂走。
    recipe::EisSamplingFacts globalFacts = sources.globalFacts;
    globalFacts.vsyncPosition = sliceInputs.vsyncPosition;
    globalFacts.exposureNumerator = static_cast<std::int32_t>(frame.exposureTime[0]);
    globalFacts.exposureDenominator =
        static_cast<std::int32_t>(frame.exposureTime[1]);
    auto global = recipe::sampleOq101EisAttitude(globalFacts,
                                                 current->imuToWorld, previous);
    if (!global) return std::move(global).error();

    recipe::Oq101FrameAttitudes attitudes;
    attitudes.frameIndex = static_cast<std::int32_t>(frameIndex);
    attitudes.sliceAttitudes = std::move(slices).value();
    attitudes.globalAttitude = std::move(global).value();
    const auto index = static_cast<std::int64_t>(frameIndex);
    // 越界时时间轴给 -1，而 `updateEisCpuTemperatures` 只拒绝 < -100——所以
    // "没有温度"要靠 valid 标志表达，不能靠那个 -1。
    attitudes.masterTemperature = {sources.masterTemperature.valid(),
                                   sources.masterTemperature.atIndex(index)};
    attitudes.slaveTemperature = {sources.slaveTemperature.valid(),
                                  sources.slaveTemperature.atIndex(index)};
    // 这条 SDK 路径是普通全景、DirectionLock 关闭，所以最近帧号保持初始的 0。
    attitudes.directionLockLastFrameIndex = 0;
    return attitudes;
}

Result<recipe::Oq101FrameAttitudes> Oq101MetadataAttitudes::attitudesFor(
    std::uint64_t sequence) {
    // 帧号直接相等，见头文件里那段。越界由 `makeOq101FrameAttitudes` 如实拒绝
    // ——它比这里多一条：IMU 帧必须成对存在（要算上一帧的姿态）。
    return makeOq101FrameAttitudes(metadata_, sources_,
                                  static_cast<std::size_t>(sequence));
}

Status attachOq101Geometry(Machine& machine, BackendDeviceID device,
                          const cameras::dji::VideoMetadata& metadata,
                          const recipe::Oq101Configuration& configuration,
                          recipe::Oq101BindingResources& resources) {
    auto sources = makeOq101GeometrySources(metadata, configuration);
    if (!sources) return std::move(sources).error();
    // 驱动带跨帧状态（level-2 网格缓存与温度滤波），一条片段一份。
    auto driver = recipe::Oq101GeometryDriver::create(sources.value().setup);
    if (!driver) return std::move(driver).error();
    auto uploader = machine.uploaderFor(device);
    if (!uploader) return std::move(uploader).error();

    resources.geometry = std::make_shared<recipe::Oq101GeometryDriver>(
        std::move(driver).value());
    resources.attitudes = std::make_shared<Oq101MetadataAttitudes>(
        metadata, std::move(sources).value());
    resources.geometryUploader =
        std::make_shared<const DomainUploader>(std::move(uploader).value());
    return success();
}

}  // namespace pano::assembly
