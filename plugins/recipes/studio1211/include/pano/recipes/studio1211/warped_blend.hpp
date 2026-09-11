#pragma once

// 已 warp 的两张全景图之间的融合。
//
// 与 `panorama_remap.hpp` 的 `blendRemap()` 是**两件事**，不要合并：
//
//   * `blendRemap()` 直接从鱼眼原图采样，逐列边界来自建表时的几何；
//   * 这里的输入已经是全景域的两张图，逐列边界来自**实际 alpha 覆盖**的扫描
//     (`updateWarpedMaskBoundaries`)。
//
// 之所以不能共用：光流对齐、曝光补偿、AB 眩光都会在 warp 之后改写 alpha，此后
// 真实的有效区与建表时算出来的不再一致。拿建表的边界去融合已经补偿过的图，过渡
// 带会落在错误的行上——而那不报错，只是接缝位置偏了。
//
// ## 只做线性模式
//
// multiband 与 AI-color **不在这里实现**。它们的算法已经在 `multiband.hpp`
// 里，这条路上要做的只是先按 `applyScalarGain()` 施加两路增益，再把结果交给
// 那边的入口。在这里再包一层，就是把"编排"与"算法"重新缝回一个函数，而那正是
// 旧实现里 `blendDjiWarpedPanorama` 长到二百多行的原因。
// `tests/test_migration_warped_blend.cpp` 证明了这条组合路径与旧的融合实现
// 逐字节相同。

#include <cstddef>
#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image16.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/seam_blend.hpp"

namespace pano::recipes::studio1211 {

// 融合模式。取值与 Studio 的 stitchType 对应，**不要重排**——它们会被当作枚举
// 序号写进配置。
enum class BlendMode : std::uint8_t {
    novelLinear = 0,
    novelLinearAiColor = 1,
    seamLinear = 2,
    seamLinearAiColor = 3,
    equalWeights = 4,
    multibandLowHigh = 5,
    multibandSeamLowHigh = 6,
    multibandAiColor = 7,
    // 每路 RGB 先乘各自 alpha 再等权；输出 alpha 是两路 alpha 的乘积。
    equalWeightsWithMask = 8,
    novelLinearShrink = 9,
};

struct BlendOptions {
    BlendMode mode = BlendMode::novelLinear;
    double masterGain = 1.0;
    double slaveGain = 1.0;
    // seamLinear 必需：每个输出列一个全景行坐标。
    std::vector<std::int32_t> seamRow;
    // 只有 multiband 系列读它。放在这里而不是单独一个参数，是因为它和 mode
    // 永远一起出现——分开传迟早会出现"改了 mode 忘了改 step"。
    std::int32_t multibandStep = 2;
};

// 本文件与 `blendRemap*()` 支持的融合模式。
//
// multiband 与 AI-color 依赖产品 shader 与 MNN 推理，这两条路上**没有**等价
// 实现——所以它们被明确拒绝，而不是悄悄退化成线性融合。退化会让一次配置失误
// 变成"画面看起来差不多但接缝不对"。
bool isLinearBlendMode(BlendMode mode) noexcept;

// 逐像素乘一个标量增益，**alpha 通道不乘**。
//
// 旧实现在进 multiband / AI-color 之前用它施加两路相机增益。alpha 不参与是
// 关键：alpha 在下游被当作覆盖掩码用，乘上增益会让"有效区"随曝光比例伸缩。
Result<platforms::host::ImageBuffer> applyScalarGain(
    const platforms::host::ImageSpan& image, double gain);

// 把两张已 warp 的全景图按逐列边界融合。
//
// `upper` 是先投影的那一路（旧实现的 imageL，即 slave），`lower` 是 master；
// 增益也照这个对应关系施加：`slaveGain` 乘 upper、`masterGain` 乘 lower。传反
// 不会报错，只会让两眼的曝光补偿互换。
//
// `equalWeights` 与 `equalWeightsWithMask` **不读边界**，此时允许传空边界。
// 其余三种线性模式每列都要两条边界。
Result<platforms::host::ImageBuffer> blendWarpedPanorama(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const platforms::host::WarpedMaskBoundaries& boundaries,
    const BlendOptions& blend);

// RGBA16 的同一条逻辑。与 8 位那支逐字相同，只差元素类型与量化上限；
// 另外它**总是**写满值 alpha，而 8 位那支只在输入带 alpha 时写。
Result<platforms::host::Rgba16Buffer> blendWarpedPanoramaRgba16(
    const platforms::host::Rgba16Span& upper,
    const platforms::host::Rgba16Span& lower,
    const platforms::host::WarpedMaskBoundaries& boundaries,
    const BlendOptions& blend);

}  // namespace pano::recipes::studio1211
