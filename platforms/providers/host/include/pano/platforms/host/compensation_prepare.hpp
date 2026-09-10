#pragma once

// 补偿统计量的前置：把重叠区裁出来、缩到 DSP 网格、再模糊一次。
//
// 缩放不是普通的双线性：采样在 UNORM8 的定点域里完成（256 级权重、
// 加 2048 后右移 12 位），结果先落到 binary16 再量化回字节。教科书写法
// 的浮点双线性会与 GPU 差一到两个量化级，而这张图是增益求解的输入。
//
// 输出同时给出缩放图与模糊图：后续分析要用**同一张**未校正的缩放图喂
// 两个补偿器，重新缩放一次会引入新的舍入。

#include <array>
#include <cstdint>

#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {

struct CompensationPreparedImages {
    // 裁剪并缩放到 DSP 网格的图像。
    std::array<ImageBuffer, 2> cropped;
    // 对上面各做一次 σ=1.5 高斯的结果。
    std::array<ImageBuffer, 2> statistics;
};

// top / roiHeight 是源图像上的垂直裁剪窗口；width / height 是 DSP 网格。
// 水平方向不裁剪——重叠区在垂直方向定义，横向始终是整幅宽度。
Result<CompensationPreparedImages> prepareCompensationImages(
    ImageSpan first, ImageSpan second, std::uint32_t top,
    std::uint32_t roiHeight, std::uint32_t width, std::uint32_t height);

}  // namespace pano::platforms::host
