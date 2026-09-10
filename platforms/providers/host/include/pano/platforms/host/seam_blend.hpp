#pragma once

// 接缝过渡带混合的 CPU 基线。
//
// 这是 GPU 着色器的对照实现，不是"另一种算法"：Metal 与 GLES 路径各自有
// 同名着色器，三条路径必须给出同一张成片。因此这里的运算顺序、常量位型和
// 最终量化规则都是契约，改动等同于改成片。
//
// 混合本身逐列独立：每一列先从遮罩边界和接缝行解出一条过渡带
// [top, bottom]，带上方全取第一路、下方全取第二路、带内线性过渡。
// 过渡带的几何由配方给出——不同版本的 DJI Studio 用不同的带长。

#include <cstdint>
#include <vector>

#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {

// 每一列的遮罩有效行范围。两个数组都按列索引，长度等于图像宽度。
struct WarpedMaskBoundaries {
    // 第一路最后一个有效行；取值范围 [0, height-1]。
    std::vector<std::int32_t> firstImageLastValidRow;
    // 第二路第一个有效行；取值范围 [0, height]，等于 height 表示整列无效。
    std::vector<std::int32_t> secondImageFirstValidRow;
};

// 过渡带的几何。常量来自 studio1211 的着色器，逐字保留。
struct SeamBlendProfile {
    // 过渡带从 seam + seamOffset 处向上展开 rampRows 行。
    std::int32_t seamOffset = 55;
    float rampRows = 110.0F;
    // 过渡带两端各自留出的余量，按遮罩有效跨度的比例计算。
    float marginFraction = 0.05F;
};

// 纯混合与补偿混合的余量比例**不同**：后者比 0.05f 大 3 个 ulp。
// 这不是笔误，是两个着色器各自烘焙的常量；统一它们会改变其中一条路径
// 的成片，所以两个默认配置分开给出。
constexpr SeamBlendProfile studio1211SeamBlend() noexcept {
    return SeamBlendProfile{55, 110.0F, 0.05F};
}
constexpr SeamBlendProfile studio1211CompensatedSeamBlend() noexcept {
    return SeamBlendProfile{55, 110.0F, 0.050000011920928955F};
}

// 光度补偿参数。两路各自一份：垂直方向的混合权重、水平方向的增益
// （每列 4 个，只用前 3 个）、以及边缘增益（每列 3 个）。
struct AiCompensation {
    // 长度 = height。
    std::vector<float> verticalAlpha[2];
    // 长度 = width * 4。
    std::vector<float> horizontalFactors[2];
    // 长度 = width * 3。
    std::vector<float> edgeGains[2];
};

// 补偿的采样策略。两个取值来自参考实现，不是可调开关。
enum class CompensationDevice : std::int32_t {
    // alpha < 0.99 的样本不参与，保留另一路的颜色。
    suppressTranslucent = 1,
    // 无论 alpha 如何都参与。
    keepTranslucent = 2,
};

// 纯接缝混合：不做光度补偿，只按过渡带权重混合两路的 RGB。
// 输入必须同尺寸、同格式、带 alpha；输出 alpha 恒为 255。
Result<ImageBuffer> blendSeam(ImageSpan first, ImageSpan second,
                              const WarpedMaskBoundaries& boundaries,
                              const std::vector<std::int32_t>& seam,
                              SeamBlendProfile profile = studio1211SeamBlend());

// 先做光度补偿再混合。补偿在 YCbCr 域进行，逐通道限幅后转回 RGB——
// 顺序不能调换：先转回 RGB 再限幅会让高光处的色相偏移。
Result<ImageBuffer> blendCompensatedSeam(ImageSpan first, ImageSpan second,
                                         const WarpedMaskBoundaries& boundaries,
                                         const std::vector<std::int32_t>& seam,
                                         const AiCompensation& compensation,
                                         CompensationDevice device,
                                         SeamBlendProfile profile =
                                             studio1211CompensatedSeamBlend());

}  // namespace pano::platforms::host
