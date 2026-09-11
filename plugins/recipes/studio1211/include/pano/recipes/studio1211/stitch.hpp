#pragma once

// 双鱼眼拼接的**编排**。
//
// 这里没有算法。每一步——去眩光、曝光增益场、曝光补偿、alpha 覆盖扫描、
// remap 建表、warp、融合——都在各自的头文件里，都已逐位对照过。这个文件
// 只负责把它们按产品的顺序串起来。
//
// 之所以单独成文件而不是塞进 `panorama_remap.cpp`：顺序本身是契约。补偿必须
// 在扫描之前（补偿会改写 alpha，扫描的阈值也随之从 0.5 变成 0.99），扫描必须
// 在融合之前。换一个次序不报错，只是接缝挪位、过渡带变宽。把顺序和算法放在
// 同一个文件里，正是旧实现里 `applyPanoramaRemap` 长到三百行的起点。
//
// ## 补偿与阈值是**联动**的
//
// `updateWarpedMaskBoundaries` 的覆盖阈值在未补偿时是 0.5、补偿后是 0.99。
// 这不是可调参数：补偿内核会把 alpha 略小于 1 的像素抬到接近 1，用 0.5 去扫
// 补偿后的图会把过渡带整体外扩。两者必须一起改。

#include <cstdint>
#include <optional>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image16.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/host/seam_blend.hpp"
#include "pano/recipes/studio1211/ab_sun_glare.hpp"
#include "pano/recipes/studio1211/exposure_field.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"
#include "pano/recipes/studio1211/panorama_remap.hpp"
#include "pano/recipes/studio1211/view_hold.hpp"
#include "pano/recipes/studio1211/warped_blend.hpp"

namespace pano::recipes::studio1211 {

// seam 带在全景里的位置。
struct SeamCrop {
    std::size_t firstRow = 0;
    std::size_t height = 0;
};

// 为**没有** CSV/EIS 网格的便捷入口挑一条近似的中央带。
//
// 它不冒充产品的 PanoRect 提取：产品按标定网格取 seam，这里只是按重叠区中心
// 居中截一条。两者在同一张图上给出的行范围不同，所以便捷入口的结果**不能**
// 当作产品输出的对照基准——它只是"没有网格时也能跑完整条链"的那条路。
SeamCrop approximateSeamCrop(std::size_t panoramaHeight,
                             const RemapOptions& options,
                             std::size_t requestedHeight) noexcept;

// 把拼好的 seam 带贴回全景：带以上取 upper、带以内取 seam、带以下取 lower。
Result<platforms::host::ImageBuffer> composePanoramaFromSeam(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const platforms::host::ImageSpan& seam, std::size_t firstRow);

// 把全景坐标系的逐列边界搬进 seam 带的坐标系，越界夹取。
//
// 两条边界的上界**不同**：upper 的末行夹到 height-1，lower 的首行夹到 height。
// 后者多一格是因为"整列都没有下路"用 height 表示，夹到 height-1 会把它误作
// "最后一行有效"。
platforms::host::WarpedMaskBoundaries cropMaskBoundaries(
    const platforms::host::WarpedMaskBoundaries& source, std::size_t firstRow,
    std::size_t height);

// 反向：把 seam 带坐标系的边界搬回全景坐标系。
void translateMaskBoundaries(platforms::host::WarpedMaskBoundaries& boundaries,
                             std::size_t firstRow,
                             std::size_t panoramaHeight) noexcept;

struct SimpleStitchOptions {
    BlendOptions blend;
    // 对应产品 simpleStitchSeams 的宿主前导。equal / equal-mask 两种选择必须
    // 设为 false——产品在那两条路上根本不进入去眩光。
    bool runSunGlareHost = true;
    bool enableSunGlare = false;
    // 为空等价于 Objective-C 的 nil：只刷新产品的私有 low，不执行去眩光 render。
    const platforms::host::ImageSpan* sunGlareGamma = nullptr;
    std::int32_t sunGlareDeviceType = 2;
    // 为 true 且 exposureGains 为空时，内部跑完整的分析/求解链。
    bool compensate = false;
    // 调用方给的增益场优先。保留这个入口是为了让分析阶段可以复用或替换。
    const ExposureGainField* exposureGains = nullptr;
    ExposurePipelineOptions exposure;
};

struct SimpleSeamStitchResult {
    platforms::host::ImageBuffer seam;
    platforms::host::WarpedMaskBoundaries boundaries;
    // 未启用补偿时为空；内部计算时返回实际用上的那一份。
    ExposureGainField computedExposureGains;
    bool compensated = false;
    std::optional<platforms::host::ImageBuffer> sunGlareGamma;
};

struct SimpleStitchResult {
    platforms::host::ImageBuffer panorama;
    platforms::host::WarpedMaskBoundaries boundaries;
    ExposureGainField computedExposureGains;
    bool compensated = false;
    std::optional<platforms::host::ImageBuffer> sunGlareGamma;
};

// 按融合模式路由到已迁好的入口。**这是编排，算法一条都不在这里：**
//
//   * 五种线性模式 → `blendWarpedPanorama()`；
//   * multiband 两种 → 先 `applyScalarGain()` 施加两路增益，再 `blendMultiBandLowHigh()`；
//   * 三种 AI-color → 同样先施加增益，再交给 `multiband.hpp` 的 NN 入口。
//
// 增益那一步**只对 multiband 与 AI-color 做**：线性模式在融合内部乘增益，在外面
// 先乘一遍会乘两次。这条不对称来自产品，不是简化。
Result<platforms::host::ImageBuffer> blendWarpedByMode(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const platforms::host::WarpedMaskBoundaries& boundaries,
    const BlendOptions& blend);

// 对**已经 warp 好**的两张 seam 纹理执行产品的 simpleStitchSeams 顺序：
// 去眩光 → 曝光增益场 → 曝光补偿 → alpha 覆盖扫描 → 融合。
//
// 两张输入必须同尺寸、同格式且带 alpha：alpha 在这条链上是覆盖掩码，不带
// alpha 的话扫描无从下手。
Result<SimpleSeamStitchResult> stitchSimpleSeams(
    const platforms::host::ImageSpan& upper,
    const platforms::host::ImageSpan& lower,
    const SimpleStitchOptions& options);

// 从两张鱼眼原图走完整条：建表 → warp → 上面那条 seam 链。
Result<SimpleStitchResult> stitchDualFisheyeSimple(
    const platforms::host::ImageSpan& master,
    const platforms::host::ImageSpan& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const SimpleStitchOptions& options);

// 最短的便捷入口。
//
// 带 alpha 的四通道输入走上面那条 DJI 链；其余格式退回"建表 + 直接融合"。
// 这个分叉不是优化：不带 alpha 就没有覆盖掩码，去眩光与补偿都无从谈起，
// 只能用建表时的几何边界。
Result<platforms::host::ImageBuffer> stitchDualFisheye(
    const platforms::host::ImageSpan& master,
    const platforms::host::ImageSpan& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const BlendOptions& blend);

// RGBA16 通路**没有**那条 DJI 链：去眩光与曝光补偿都只有 8 位实现。所以这里
// 永远走"建表 + 直接融合"，不做格式分叉——分叉会让人以为高位深也享受补偿。
Result<platforms::host::Rgba16Buffer> stitchDualFisheyeRgba16(
    const platforms::host::Rgba16Span& master,
    const platforms::host::Rgba16Span& slave,
    const DualLensCalibration& calibration, const RemapOptions& remapOptions,
    const ViewHoldOptions& viewHold, const BlendOptions& blend);

}  // namespace pano::recipes::studio1211
