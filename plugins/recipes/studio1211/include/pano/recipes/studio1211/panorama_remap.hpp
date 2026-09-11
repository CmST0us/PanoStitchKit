#pragma once

// 全景 remap：给等距柱面输出的每个像素找出两眼各自的源坐标与融合权重。
//
// 这是拼接几何的核心表。**它只算坐标，不采样**——采样是下一步的事，两者分开才能
// 让同一张表服务 8 位与 16 位两条路径，也才能把"几何对不对"与"重采样对不对"分别
// 验证。
//
// ## 重叠区的两条边界不是对称的
//
// `masterOverlapBegin` / `masterOverlapEnd` 是**归一化的纵向位置**：低于 begin 的
// 行只取 slave，高于 end 的行只取 master，中间两者都算。这两个值来自 Studio 的
// CPU 网格分割（slave 0..65%，master 35..100%），不是可随意调的美学参数。
//
// ## 逐列的有效行边界，搜索方向相反
//
// `slaveLastValidRow` 从**底向顶**搜，`masterFirstValidRow` 从**顶向底**搜——对应
// Studio 的 initSelfiStickMaskInfoShader。方向搞反会让自拍杆遮挡区的边界落在画面
// 另一端，而混合权重正是按这两条边界算的。
//
// ## 权重分两轮
//
// 第一轮只标"仅 master 有效"的像素为 1.0；两眼都有效的留 0.0。等逐列边界搜完之后
// 第二轮才用 `novelLinearMasterWeight` 填它们。合成一轮做不到——权重依赖整列的
// 边界，而边界要扫完整列才知道。

#include <cstddef>
#include <cstdint>
#include <vector>

#include "pano/core/math.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/host/image16.hpp"
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"
#include "pano/recipes/studio1211/view_hold.hpp"

namespace pano::recipes::studio1211 {

struct RemapOptions {
    std::size_t outputWidth = 0;
    std::size_t outputHeight = 0;
    double masterOverlapBegin = 0.35;
    double masterOverlapEnd = 0.65;
};

inline constexpr std::uint8_t kMasterValid = 1U;
inline constexpr std::uint8_t kSlaveValid = 2U;

struct RemapPoint {
    float masterX = 0.0F;
    float masterY = 0.0F;
    float slaveX = 0.0F;
    float slaveY = 0.0F;
    float masterWeight = 0.0F;
    // bit 0：master 坐标有效；bit 1：slave 坐标有效。
    std::uint8_t valid = 0;
};

struct PanoramaRemap {
    std::size_t outputWidth = 0;
    std::size_t outputHeight = 0;
    std::size_t masterWidth = 0;
    std::size_t masterHeight = 0;
    std::size_t slaveWidth = 0;
    std::size_t slaveHeight = 0;
    std::vector<RemapPoint> points;
    // 见抬头：两者的搜索方向相反。
    std::vector<std::int32_t> slaveLastValidRow;
    std::vector<std::int32_t> masterFirstValidRow;
};

// DJI 的外参旋转。pitch/yaw/roll 以**度**为单位，矩阵按行主序返回。
//
// 这不是通用的欧拉角转换：轴序与符号是 DJI 的约定，换一种同样"正确"的约定会让
// 两眼的投影整体偏转，而那不报错。
Matrix3 djiExtrinsicRotation(double pitchDegrees, double yawDegrees,
                            double rollDegrees) noexcept;

// 全景射线 → 某一眼的源像素坐标。
//
// 越界时返回 outOfBounds——**不夹取**。夹取会让视场之外的方向贴到鱼眼边缘，
// 在两眼交界处糊出一圈拉伸的纹理。
Result<Vector2> remapCameraCoordinate(const LensCalibration& camera,
                                      const Matrix3& panoramaToRaw,
                                      const Vector3& panoramaRay,
                                      std::size_t sourceWidth,
                                      std::size_t sourceHeight);

// 按 remap 表把两眼各自 warp 到全景域，**不混合**。
//
// upper 是 slave、lower 是 master——顺序与 PanoRect 一致，下游按这个约定取眼别。
// 无效的像素保持零，不写：调用方靠 `valid` 位判断，写一个"看起来合理"的值会让
// 无效区与有效的黑色像素分不开。
//
// 这里的采样**两个方向都夹取**，与 ViewHold 那条不同——那条的经度方向是环形的。
// 用错一条会让鱼眼图的左右边缘互相污染。
struct WarpedPair {
    platforms::host::ImageBuffer upper;
    platforms::host::ImageBuffer lower;
};

struct WarpedPairRgba16 {
    platforms::host::Rgba16Buffer upper;
    platforms::host::Rgba16Buffer lower;
};

Result<WarpedPair> renderRemapViews(const platforms::host::ImageSpan& master,
                                    const platforms::host::ImageSpan& slave,
                                    const PanoramaRemap& remap);

Result<WarpedPairRgba16> renderRemapViewsRgba16(
    const platforms::host::Rgba16Span& master,
    const platforms::host::Rgba16Span& slave, const PanoramaRemap& remap);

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
};

// RGBA16 通路支持的融合模式。
//
// multiband 与 AI-color 依赖 8 位的产品 shader 与 MNN 推理，这条路上**没有**
// 等价实现——所以它们被明确拒绝，而不是悄悄退化成线性融合。退化会让一次配置
// 失误变成"画面看起来差不多但接缝不对"。
bool isLinearBlendMode(BlendMode mode) noexcept;

// 按权重把两眼合成一幅 RGBA16。
//
// 权重来源随模式不同：novelLinear 直接用表里算好的 `masterWeight`；
// novelLinearShrink 与 seamLinear 用逐列边界**当场**算——因为它们的过渡带取决于
// 调用方给的 seam 行，而那不在建表时已知。
Result<platforms::host::Rgba16Buffer> blendRemapRgba16(
    const platforms::host::Rgba16Span& master,
    const platforms::host::Rgba16Span& slave, const PanoramaRemap& remap,
    const BlendOptions& blend);

// 按权重把两眼合成一幅 RGBA8。与 RGBA16 那支逻辑逐字相同，只差元素类型与量化上限。
//
// **只做线性模式。** multiband 与 AI-color 不在这里实现——它们已经在
// `multiband.hpp` 里，调用方用 `renderRemapViews()` warp 出两张图再交给那边即可。
// 在这里再包一层会把"编排"与"算法"重新缝回一个函数，而那正是旧实现里
// `applyPanoramaRemap` 变成三百行的原因。`tests/test_migration_panorama_remap.cpp`
// 证明了这条组合路径与旧的融合实现逐字节相同。
Result<platforms::host::ImageBuffer> blendRemap(
    const platforms::host::ImageSpan& master,
    const platforms::host::ImageSpan& slave, const PanoramaRemap& remap,
    const BlendOptions& blend);

Result<PanoramaRemap> buildPanoramaRemap(
    const DualLensCalibration& calibration, std::size_t masterWidth,
    std::size_t masterHeight, std::size_t slaveWidth, std::size_t slaveHeight,
    const RemapOptions& options, const ViewHoldOptions& viewHold);

}  // namespace pano::recipes::studio1211
