#include "pano/recipes/studio1211/oq101_geometry.hpp"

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
    resetEisCpuTemperatureState(temperatureState_, setup_.master.intrinsic,
                                setup_.slave.intrinsic);
    frames_ = 0;
}

Result<Oq101FrameGeometry> Oq101GeometryDriver::advance(
    const Oq101FrameAttitudes& frame) {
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
    // **这一份候选目前可证等价于直接改真状态**，而下面那份网格候选不是：
    // 温度之后只剩 `updateEisPanoRollingCpuMesh` 一步，它的失败路径要么来自
    // 网格几何（`create` 已经拒了），要么来自切片数（上面已经拒了）。把变异做成
    // `EisCpuTemperatureState&` 跑不红，正是因为**没有可达的、在温度之后才发生的
    // 失败**。保留这一份不是多余的仪式：两份跨帧状态用同一种方式提交，哪天网格
    // 那一步之后再加一步（比如全局矩阵），温度这一份就立刻是载重的了，而那时
    // 才想起来改它就已经晚了——半更新的历史比没更新更难查。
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
    auto mesh = updateEisPanoRollingCpuMesh(
        meshCandidate, setup_.meshOptions, master, slave,
        setup_.requestedDerollingLevel, setup_.videoMode,
        setup_.rollingIndices);
    if (!mesh) return std::move(mesh).error();

    // 三步都成了才换状态。
    temperatureState_ = std::move(temperatureCandidate);
    meshState_ = std::move(meshCandidate);
    ++frames_;
    return Oq101FrameGeometry{std::move(mesh).value(), effective};
}

}  // namespace pano::recipes::studio1211
