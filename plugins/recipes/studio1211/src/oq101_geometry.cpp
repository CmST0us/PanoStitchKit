#include "pano/core/timeline.hpp"
#include "pano/recipes/studio1211/oq101_geometry.hpp"

#include <cmath>
#include <string>
#include <utility>

namespace pano::recipes::studio1211 {
namespace {

Error setupError(std::string what) {
    return makeError(domain::runtime, ErrorCode::invalidArgument,
                     std::move(what));
}

}  // namespace

Status Oq101GeometrySetup::validate() const {
    if (meshOptions.gridWidth == 0U || meshOptions.gridHeight == 0U) {
        return setupError("rolling 网格的网格尺寸为零");
    }
    if (meshOptions.sensorWidth < 2U || meshOptions.sensorHeight < 2U) {
        // 网格坐标要除以 sensorWidth-1 / sensorHeight-1。
        return setupError("传感器尺寸小于 2，网格归一化除不了");
    }
    if (rollingIndices.sliceCount == 0U) {
        return setupError("切片数为零");
    }
    // **基准相机不能带旋转表。** 带着说明调用方把某一帧的表当成了标定的一部分，
    // 而那会让每一帧都从上一帧的表出发——画面朝向逐帧累积偏移，不报错。
    if (!master.rotations.empty() || !slave.rotations.empty()) {
        return setupError("基准相机不能带逐帧旋转表");
    }
    // 方向矩阵 D 必须是有限的。默认的单位矩阵是合法的（它只说明还没标定），
    // 但非有限值会一路传到 GPU 的 dispatch 参数里。
    for (const double value : direction.values) {
        if (!std::isfinite(value)) {
            return setupError("片段级方向矩阵含非有限值");
        }
    }
    return success();
}

Oq101GeometryDriver::Oq101GeometryDriver(Oq101GeometrySetup setup)
    : setup_(std::move(setup)) {
    resetEisCpuTemperatureState(temperatureState_, setup_.master.intrinsic,
                                setup_.slave.intrinsic);
}

Result<Oq101GeometryDriver> Oq101GeometryDriver::create(
    Oq101GeometrySetup setup) {
    if (Status ok = setup.validate(); !ok) return std::move(ok).error();
    return Oq101GeometryDriver{std::move(setup)};
}

void Oq101GeometryDriver::reset() noexcept {
    resetEisPanoRollingCpuMeshState(meshState_);
    // 温度那一份**目前不可观察**：reset 之后帧号必须从 0 重新开始，而
    // `updateEisCpuTemperatures` 在帧号 0 上直接采用输入、不读上一温度，随后又
    // 无条件覆盖它。把这一行删掉跑不红。
    //
    // 仍然保留，因为 `reset()` 的契约是"等价于销毁并重建 EisBase"，而产品的构造器
    // 确实会把上一温度写成标定温度。留着它，这个类的两条入口（构造与 reset）就是
    // 同一件事；删掉它，两条入口只在"帧号 0 恰好不读上一温度"这个前提下才等价，
    // 而那个前提不写在这里。
    resetEisCpuTemperatureState(temperatureState_, setup_.master.intrinsic,
                                setup_.slave.intrinsic);
    frames_ = 0;
}

Result<Oq101FrameGeometry> Oq101GeometryDriver::advance(
    const Oq101FrameAttitudes& frame) {
    // 帧号必须从 0 严格递增。旧实现的 stabilizer 明确要求这一条，而放宽它会让
    // 温度滤波的"距 DirectionLock 多少帧"算在一个错的差上——那不报错，只是补偿
    // 在某几帧上跳一下。
    if (frame.frameIndex < 0 ||
        static_cast<std::size_t>(frame.frameIndex) != frames_) {
        return setupError("几何驱动的帧号必须从 0 严格递增")
            .with("expected", std::to_string(frames_))
            .with("actual", std::to_string(frame.frameIndex));
    }
    if (frame.sliceAttitudes.size() != setup_.rollingIndices.sliceCount) {
        return setupError("这一帧的切片姿态数与切片数不符")
            .with("expected", std::to_string(setup_.rollingIndices.sliceCount))
            .with("actual", std::to_string(frame.sliceAttitudes.size()));
    }

    auto rotations = buildEisPanoRollingRotations(frame.sliceAttitudes,
                                                  setup_.rollingRotations);
    if (!rotations) return std::move(rotations).error();

    // **副本。** 基准相机保持不带旋转表，见 `validate()` 里那条拒绝。
    EisCpuCameraParameters master = setup_.master;
    EisCpuCameraParameters slave = setup_.slave;
    EisDualCameraSliceRotations slices = std::move(rotations).value();
    master.rotations = std::move(slices.master);
    slave.rotations = std::move(slices.slave);

    // 温度滤波在网格之前，而且在**候选状态**上跑：网格失败时调用方手里那一份
    // 原封不动。旧实现先更新真状态，但那个差别在产品上不可观察——网格失败会让
    // 整个片段中止。
    //
    // 这一份候选**曾经**可证等价于直接改真状态：那时温度之后只剩网格一步，而它的
    // 失败路径都在温度之前就被拦住了。加上全局那一路之后就不是了——
    // `composeEisAndHorizontalRotation` 与 Studio 视图矩阵的有限性检查都在网格
    // 之后，它们失败时温度状态必须原封不动。当初保留它的理由正是这个。
    EisCpuTemperatureState temperatureCandidate = temperatureState_;
    EisCpuTemperatureFrame temperatureFrame;
    temperatureFrame.frameIndex = frame.frameIndex;
    temperatureFrame.directionLockLastFrameIndex =
        frame.directionLockLastFrameIndex;
    temperatureFrame.bothTemperatureCompensationEnabled =
        setup_.temperatureCompensationEnabled;
    temperatureFrame.master = frame.masterTemperature;
    temperatureFrame.slave = frame.slaveTemperature;
    const EisDualCameraEffectiveTemperature effective = updateEisCpuTemperatures(
        temperatureCandidate, master.intrinsic, slave.intrinsic,
        temperatureFrame);
    master.effectiveSensorTemperature = effective.master;
    slave.effectiveSensorTemperature = effective.slave;

    EisPanoRollingCpuMeshState meshCandidate = meshState_;
    TimelineScope meshScope{"geometry.mesh"};
    auto mesh = updateEisPanoRollingCpuMesh(
        meshCandidate, setup_.meshOptions, master, slave,
        setup_.requestedDerollingLevel, setup_.videoMode,
        setup_.rollingIndices);
    meshScope.finish();
    if (!mesh) return std::move(mesh).error();

    // 全局那一路。**D 不重算**：它是片段级的，每帧重算会让画面跟着相机转过去。
    auto eis = composeEisAndHorizontalRotation(frame.globalAttitude,
                                               setup_.fineTuning);
    if (!eis) return std::move(eis).error();
    const EisRuntimeMatrix3 studioView =
        composeStudioViewMatrix(setup_.direction, eis.value());
    // 收窄到 float 再相乘的那一步可能产出非有限值，而那个矩阵直接喂给 GPU 的
    // dispatch 参数——那里不会报错，画面会整幅消失。
    for (const double value : studioView.rowMajor) {
        if (!std::isfinite(value)) {
            return makeError(domain::runtime, ErrorCode::invalidFormat,
                             "Studio 视图矩阵收窄后含非有限值");
        }
    }

    // 每一步都成了才换状态。
    temperatureState_ = std::move(temperatureCandidate);
    meshState_ = std::move(meshCandidate);
    ++frames_;
    Oq101FrameGeometry out;
    out.mesh = std::move(mesh).value();
    out.temperature = effective;
    out.direction = setup_.direction;
    out.eisAndHorizontal = std::move(eis).value();
    out.studioView = studioView;
    return out;
}

}  // namespace pano::recipes::studio1211
