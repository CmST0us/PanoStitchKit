#pragma once

// 重叠区的逐列颜色统计。
//
// 每一列在重叠区里累加四个平面的 YCrCb 和与计数：左全部、左内部、
// 右内部、右全部。内部平面只收重叠区两端各让开 4 行之后的样本，
// 因为边界上的像素带着遮罩过渡，会把两路的差异算大。
//
// 与边缘光度统计一样，和是在 half 精度上**逐次**累加的，所以列内的行
// 顺序是契约。
//
// 输出用本命名空间自己的结构，而不是配方里的同名类型：这是像素工作，
// 不该为了一个返回值让 provider 反过来依赖配方。字段一一对应，组合层
// 负责搬运。

#include <array>
#include <cstdint>
#include <vector>

#include "pano/platforms/host/edge_light.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {

struct ColorStatistics {
    // width * 4 个平面：左全部、左内部、右内部、右全部。
    std::vector<std::int32_t> counts;
    std::vector<float> y;
    std::vector<float> cr;
    std::vector<float> cb;
};

struct ColorColumnGeometry {
    // 每列两路的有效行数，取值在 [0, height]。
    std::vector<std::int32_t> validLeft;
    std::vector<std::int32_t> validRight;
    // 每列所属的块，取值在 [0, 64)。
    std::vector<std::int32_t> columnBlocks;
    // 每个块是否可信。由配方从灰度统计的 metadata 推出——那是分析，
    // 不是像素工作，所以不在这里做。
    std::array<bool, 64> blockTrusted{};
};

// comparisonMask 与两路同格式，只采样红通道：它标记这一像素两路是否一致。
// 掩码否决的样本仍可能被收下——当这一列所属的块可信、且重叠超过 95% 时。
Result<ColorStatistics> collectColorStatistics(
    ImageSpan first, ImageSpan second, ImageSpan comparisonMask,
    const ColorColumnGeometry& geometry,
    HalfRounding rounding = HalfRounding::portable);

}  // namespace pano::platforms::host
