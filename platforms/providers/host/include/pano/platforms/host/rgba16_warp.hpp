#pragma once

// 按光流把两路 RGBA16 图像对齐（warp），以及在结果上扫描 alpha 覆盖边界。
//
// 这是 8 位 proxy 光流之后的**高位深**路径：光流本身在 8 位代理图上算，warp 却
// 直接作用在 16 位原图上，所以不经过 8 位中间图，10/12/16 位的低位都保留。
//
// 两个入口的采样规则不同，混用会在接缝上错开：
//
//   `warpFlowAlignedPairRgba16`      传统 PISFlowAB 路径的 warp。
//   `warpAiProxyRgba16`              FlowResizeWithRGBAWarpAiFragment 的翻译。
//                                    它用逐列阈值分别限制上/下图的垂直位移，
//                                    并保留 AI shader 的像素中心、右边界**单次**
//                                    环绕与 Y 越界透明规则。
//
// `filterVerticalAlphaEdges` 是**一个**标志，但上下两路取的过滤**不同**：
// 上图清掉底部 19 行的 alpha，下图清掉顶部 20 行。这个不对称是 Studio 自拍杆
// 残影处理的原样行为，所以接口只收一个 bool——暴露成"每路各传一个过滤枚举"
// 会让调用方以为可以任意组合，而任意组合没有对应的产品语义。

#include <cstddef>
#include <cstdint>
#include <vector>

#include "pano/contracts/image16.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/host/flow_field.hpp"
#include "pano/platforms/host/seam_blend.hpp"

namespace pano::platforms::host {

struct FlowWarpOptions {
    // FlowResizeWithRGBAWarpFragment 的缓冲区参数。光流已用完整分辨率图像
    // 像素表示时是 1/1。
    float scaleFactorW = 1.0F;
    float scaleFactorH = 1.0F;
};

Result<Rgba16WarpedPair> warpFlowAlignedPairRgba16(const Rgba16Span& upper,
                                                   const Rgba16Span& lower,
                                                   const FlowSpan& upperToLower,
                                                   FlowWarpOptions options = {});

// AI 代理路径。`flowThresholds` 是逐列的垂直位移上限，长度必须等于光流宽度。
Result<Rgba16WarpedPair> warpAiProxyRgba16(
    const Rgba16Span& upper, const Rgba16Span& lower, const FlowSpan& alignment,
    const std::vector<float>& flowThresholds, FlowWarpOptions options = {},
    bool filterVerticalAlphaEdges = false);

// 在 RGBA16 warp 图上扫描 0..65535 的 alpha，供高位深融合使用。
// Studio 在无曝光补偿时传 0.5，补偿后传 0.99。
Result<WarpedMaskBoundaries> updateWarpedMaskBoundariesRgba16(
    const Rgba16Span& upper, const Rgba16Span& lower,
    float coverageThreshold = 0.5F);

}  // namespace pano::platforms::host
