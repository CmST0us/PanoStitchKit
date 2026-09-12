#pragma once

// 从 DJI 视频元数据驱动 OQ101 的每帧几何。
//
// 配方那一层刻意不认识容器与元数据：`Oq101GeometryDriver` 收的是**已经采好的**
// 切片姿态与温度读数，`eis_runtime.hpp` 与 `slice_sampling.hpp` 的抬头立的也是同一条
// 界线（"ITD/LRO/vsync 从哪个字段来是相机插件的事"）。于是"哪一帧、怎么插值、哪个
// 字段"这件事没有归宿——那正是这一层。
//
// 它是 P5 最后那条端到端对拍的前置件：在它之前，新链的每帧网格只能由用例手工造。
//
// ## 两个有名的坑
//
//   * **温度的两条时间轴按轨道序号取，而 0 是 slave、1 是 master。** 旧实现就是
//     这么接的（`temperature_timelines_[0]` 给 slave）。接反不会报错，两颗镜头的
//     温度补偿会各自往对方的方向修。
//   * **每帧的 vsync 相位与曝光时长必须用那一帧的**，不能用片段级的一份。它们逐帧
//     变化，而采样位置就是靠它们算的；用一份固定值会让整条时间轴偏一个常量。

#include <cstddef>

#include "pano/cameras/dji/temperature_timeline.hpp"
#include "pano/cameras/dji/video_metadata.hpp"
#include "pano/recipes/studio1211/eis_runtime.hpp"
#include "pano/recipes/studio1211/oq101_configuration.hpp"
#include "pano/recipes/studio1211/oq101_geometry.hpp"
#include "pano/recipes/studio1211/slice_sampling.hpp"

namespace pano::assembly {

// 从元数据与标定建起来的片段级事实。
struct Oq101GeometrySources {
    recipes::studio1211::Oq101GeometrySetup setup;
    // 片段级的时序量。每帧的 vsync 与曝光由 `makeOq101FrameAttitudes` 覆盖。
    recipes::studio1211::SliceSamplingInputs sliceInputs;
    recipes::studio1211::EisSamplingFacts globalFacts;
    recipes::studio1211::RollingSliceProfile profile;
    // 两条温度时间轴，**按相机**：`master` 取自轨道 1、`slave` 取自轨道 0。
    cameras::dji::TemperatureTimeline masterTemperature;
    cameras::dji::TemperatureTimeline slaveTemperature;
};

// 校验时序与标定是否齐备，并把它们摆成配方要的形状。
//
// 缺任何一项都**如实拒绝**：这条链对时序的要求是硬的（传感器必须是 3840×3840，
// 行时间的算式里写死了 959/1920 这个比例），猜一个默认值只会让采样位置没有意义。
Result<Oq101GeometrySources> makeOq101GeometrySources(
    const cameras::dji::VideoMetadata& metadata,
    const recipes::studio1211::Oq101Configuration& configuration);

// 某一帧的输入。`frameIndex` 必须落在 `metadata.imuFrames` 内。
Result<recipes::studio1211::Oq101FrameAttitudes> makeOq101FrameAttitudes(
    const cameras::dji::VideoMetadata& metadata,
    const Oq101GeometrySources& sources, std::size_t frameIndex);

}  // namespace pano::assembly
