#pragma once

// AI 光流的后处理与时域滤波。
//
// 后处理分两步：先做一次固定的 5×5 可分离滤波，再把左右两条边的 10 列
// 接起来平滑一次——全景图的左右边界在球面上是同一条缝，不接起来会在
// 成片正后方留下一道折线。
//
// 时域滤波按像素的运动量决定信任多少上一帧：静止区域强平滑、运动区域
// 几乎不平滑。它是**有状态**的，状态就是上一帧的两路图像与输出光流。

#include <cstddef>
#include <memory>

#include "pano/platforms/host/edge_light.hpp"
#include "pano/platforms/host/flow_field.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {

// 边界接合的几何。取值来自参考实现的 edgeProcess 构造参数。
inline constexpr std::size_t kFlowEdgeWidth = 10;
inline constexpr std::size_t kFlowEdgeKernel = 5;

// 把左右两条边的 kFlowEdgeWidth 列接起来平滑。
//
// 顺序是：拼接 → 中间 kFlowEdgeWidth 列取均值抹平 → 5×5 均值滤波
// （边界用 reflect101）→ 写回两侧。中间那次抹平不能省：它保证接缝处
// 左右两侧起点相同，否则平滑之后仍会留下一个台阶。
Result<FlowBuffer> wrapFlowEdges(FlowSpan source);

// 固定的 5×5 可分离滤波再接边界接合。
//
// 两个方向的系数**不相等**：垂直方向比水平方向低一个 ulp。这是从 MPS 的
// k5x1/k1x5 核实测出来的，不是笔误——统一它们会让结果整体偏移。
Result<FlowBuffer> finishFusedFlow(FlowSpan flow);

// 逐帧的时域滤波。状态是上一帧的两路图像与上一帧的输出光流。
//
// 第一帧直接透传：没有历史可以混合。之后每一帧按运动量算 alpha，
// 上下四分之一的区域上限更低（0.5 vs 0.8）——那里是天顶与天底，
// 拼接误差本来就大，过度平滑会把真实的形变一起抹掉。
class FusedTemporalFilter {
public:
    FusedTemporalFilter();
    ~FusedTemporalFilter();
    FusedTemporalFilter(FusedTemporalFilter&&) noexcept;
    FusedTemporalFilter& operator=(FusedTemporalFilter&&) noexcept;

    // 清空历史。换片段时必须调用——尺寸或格式变了会被拒绝。
    void reset() noexcept;
    std::size_t frameCount() const noexcept;

    Result<FlowBuffer> process(ImageSpan first, ImageSpan second,
                               FlowSpan fused,
                               HalfRounding rounding = HalfRounding::portable);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace pano::platforms::host
