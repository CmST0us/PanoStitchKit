#pragma once

// 重叠区的逐列直方图与一致性掩码。
//
// 这一步同时产出三样东西：每列两路的有效行数、每列各 24 桶的灰度直方图，
// 以及"这一像素两路是否一致"的比较图。三者共用同一次遍历，因为它们的
// 取样条件相互依赖——一致性判定要用两路的灰度，而灰度只在有效样本上算。
//
// 一致性判据不是单个阈值：先看最大通道差是否超过逐列阈值，再看两路灰度
// 的比值与相对差。三条都在 half 精度上比较，逐字保留——放宽任何一条都会
// 让更多像素被判为一致，从而把两路真实的亮度差异算小。

#include <cstdint>
#include <vector>

#include "pano/platforms/host/edge_light.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {

struct HistogramStatistics {
    // 比较图。只有两路都有效的像素被写入，其余保持全零——包括 alpha。
    ImageBuffer comparison;
    std::vector<std::int32_t> validLeft;
    std::vector<std::int32_t> validRight;
    std::vector<std::int32_t> matches;
    // 每列 48 项：前 24 桶是第一路，后 24 桶是第二路。
    std::vector<std::int32_t> histogram;
    // 每列 4 项：第一路的灰度和与计数，然后第二路的。
    std::vector<float> gray;
};

// maskedThreshold 与 validThreshold 是逐列阈值的两个端点：重叠越充分越靠近
// validThreshold，重叠不足时向 maskedThreshold 收紧。
Result<HistogramStatistics> collectHistogramStatistics(
    ImageSpan first, ImageSpan second, float maskedThreshold,
    float validThreshold, HalfRounding rounding = HalfRounding::portable);

}  // namespace pano::platforms::host
