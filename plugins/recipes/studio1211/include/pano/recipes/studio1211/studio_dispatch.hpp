#pragma once

// 产品配置的解析：拼接类型、设备类型、并行开关，以及 seam 的几何尺寸。
//
// 这里全是**确定性的配置数学**，没有像素。之所以要逐位对照，是因为 seam 几何
// 的每一步舍入方式都不一样——最近偶数、远离零、向下取整轮流出现，而且中间量
// 在 float 与 double 之间来回切。换成任何一种"统一的、更干净的"写法，尺寸就会
// 在某些比例上差一两个像素，而那不报错：拼出来的图只是高了两行。
//
// ## fallback 的方向取决于调用路径
//
// 同步两 seam 的 selector 对未知值（含直接传入 5）退到 `simple`；正式整图渲染
// 对未知值退到 `dynamicFlow`，而 5 在那条路上是独立的四 seam raw ABI。**这两个
// 默认分支不能合并**——合并等于替产品选了一条它不会走的路。

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "pano/core/result.hpp"

namespace pano::recipes::studio1211 {

enum class StudioStitchType : std::int32_t {
    dynamicFlow = 0,
    simple = 1,
    equalWeights = 2,
    aiFlow = 3,
    equalWeightsWithMask = 4,
    // 正式整图应用会为 type 5 初始化四 seam 的 RawStitcher；同步两 seam 的
    // selector 若被直接传入 5，则按它的 default 分支走 simple。
    raw = 5,
};

enum class StudioDeviceType : std::int32_t {
    type2 = 2,
    type3 = 3,
    type4 = 4,
};

// 同步两 seam selector 的映射。未知值（含 5）→ simple。
StudioStitchType resolveStitchType(std::int32_t stitchType) noexcept;

// 正式整图渲染的映射。它认得 5，未知值 → dynamicFlow。
StudioStitchType resolveWholeImageStitchType(std::int32_t stitchType) noexcept;

// 产品版本字符串 → 设备类型。这个值与应用层的 stitchType **无关**：
// stitchType == 3 并不意味着 DEVICE_TYPE 3。
StudioDeviceType resolveDeviceType(std::string_view productVersion) noexcept;

// 并行拼接是否生效。高精度通路一律关闭；产品版本白名单之外一律关闭；
// 剩下只有 dynamicFlow 与 aiFlow 两种类型分别看掩码的第 0、1 位。
bool isParallelStitchingEnabled(std::int32_t stitchType,
                                std::string_view productVersion,
                                bool highPrecision, bool enableParallelStitching,
                                std::uint8_t parallelStitchingMask) noexcept;

struct SeamGeometryOptions {
    // 对应产品 PanoContext 里的半幅尺寸，保留 double。输出宽是 trunc(2*S)。
    double halfSize = 0.0;
    std::int32_t stitchType = 0;
    bool highPrecision = false;
    float seamOverlapRatio = 0.038F;
    float highPrecisionRatio = 0.2F;
    float aiCropRatioTop = 1.0F;
    float aiCropRatioBottom = 1.0F;
    float aiInnerRatio = 0.1F;
};

struct SeamGeometry {
    std::size_t width = 0;
    // PanoRect 输出的 H；AI 路径上这是 Hwide。
    std::size_t extractedHeight = 0;
    // AI 路径可再往里裁出的 H；其余路径与 extractedHeight 相同。
    std::size_t coreHeight = 0;
    bool usesAiWideHeight = false;
};

// 三条互斥的路径：高精度、普通、AI（stitchType 3 或 5）。
//
// 每条路径的舍入方式都不同，**逐字保留**：
//   * 高精度与普通：`nearestEven` —— 乘 0.5、round、自加、截断。注意它是"最近
//     偶数尺寸，半偶数点远离零"，**不是** ties-to-even。
//   * AI 的 inner：double 的远离零舍入；Hwide 的中间量：float 向下取整；
//     最终 Hwide 又回到 `nearestEven`。
//   * AI 的内部 H：float 远离零舍入，再在裁切比例不对称时清掉最低位。
//
// 比例不是"参数"：改一个会让提取出的 seam 与下游的 remap 表对不上。
Result<SeamGeometry> calculateSeamGeometry(const SeamGeometryOptions& options);

}  // namespace pano::recipes::studio1211
