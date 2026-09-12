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
#include "pano/assembly/machine.hpp"
#include "pano/recipes/studio1211/oq101_bindings.hpp"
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

// 把整段元数据摆成绑定要的那个口。
//
// 帧号的对应：`FrameID::sequence` 从 0 开始严格递增，而 djmd 的 IMU 帧也从 0 开始
// ——所以这里是**直接相等**，不做偏移。会话不是从片段第一帧开始时（seek）这个对应
// 就不成立，那时应当换一个源，而不是在这里加个偏移：偏移会让"从哪一帧开始"这件事
// 有两个地方说，而它们分叉时只表现为整段增稳偏移几帧。
class Oq101MetadataAttitudes final
    : public recipes::studio1211::Oq101AttitudeSource {
public:
    Oq101MetadataAttitudes(cameras::dji::VideoMetadata metadata,
                           Oq101GeometrySources sources)
        : metadata_(std::move(metadata)), sources_(std::move(sources)) {}

    Result<recipes::studio1211::Oq101FrameAttitudes> attitudesFor(
        std::uint64_t sequence) override;

    const Oq101GeometrySources& sources() const noexcept { return sources_; }

private:
    cameras::dji::VideoMetadata metadata_;
    Oq101GeometrySources sources_;
};

// 从元数据建起整条每帧几何，并接到绑定资源上。
//
// 这是产品那条路上"网格从哪来"的答案：绑定每帧自己推进几何、自己上传网格，
// 因为解码驱动的会话里调用方插不进去（见 `Oq101AttitudeSource` 的抬头）。
//
// `device` 必须是**PanoRect 与 Cylinder 落在的那台设备**：网格要送进它的域。
//
// 接上之后 `Oq101FrameParameters` 里的四个行区间与全局旋转矩阵会被本帧现算的那一
// 份顶掉，`Oq101BindingResources` 的四个网格字段也不再需要（`valid()` 随之放宽）。
Status attachOq101Geometry(
    Machine& machine, BackendDeviceID device,
    const cameras::dji::VideoMetadata& metadata,
    const recipes::studio1211::Oq101Configuration& configuration,
    recipes::studio1211::Oq101BindingResources& resources);

}  // namespace pano::assembly
