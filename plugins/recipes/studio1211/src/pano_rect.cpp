// 全景矩形投影：遮罩、网格光栅化与渲染。
//
// 逐位复刻，按机械变换搬运；原有注释全部保留。内部沿用与光流相同的
// View / Image 表示，边界上转换一次。

#include "pano/recipes/studio1211/pano_rect.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>

#include <zlib.h>

#include "pano/platforms/host/parallel_for.hpp"
#include "optical_flow_image.hpp"

namespace pano::recipes::studio1211 {

// CPST payload 的自校验：只管 payload 自身的长度与数值有限性。
// 它与几何是否匹配是调用方的事——那需要知道本次柱面输入的尺寸。
Status AiSepCpstPayload::validate() const {
    if (!valid) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "PISFlowAi_Sep CPST payload 未标记为有效");
    }
    if (factor_width == 0U || ext_alpha_h < 0 || edge_ext_alpha_h < 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PISFlowAi_Sep CPST factor 宽度为空或 alpha 宽度为负");
    }

    const std::array<const std::vector<float>*, 8U> base_factors{{
        &y00,
        &cr00,
        &cb00,
        &y01,
        &cr01,
        &cb01,
        &mean_gray00,
        &mean_gray01,
    }};
    if (!std::all_of(base_factors.begin(),
                     base_factors.end(),
                     [this](const std::vector<float>* values) {
                         return values->size() == factor_width;
                     })) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PISFlowAi_Sep CPST 普通 factor/mean 宽度不一致");
    }
    const std::size_t alpha_width =
        static_cast<std::size_t>(ext_alpha_h);
    if (alpha00.size() != alpha_width || alpha01.size() != alpha_width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "PISFlowAi_Sep CPST alpha 宽度不一致");
    }

    const std::array<const std::vector<float>*, 8U> edge_values{{
        &edge_y_00,
        &edge_cr_00,
        &edge_cb_00,
        &edge_y_01,
        &edge_cr_01,
        &edge_cb_01,
        &edge_alpha_00,
        &edge_alpha_01,
    }};
    const std::size_t edge_alpha_width =
        static_cast<std::size_t>(edge_ext_alpha_h);
    if (edge_alpha_width == 0U) {
        if (!std::all_of(edge_values.begin(),
                         edge_values.end(),
                         [](const std::vector<float>* values) {
                             return values->empty();
                         })) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "PISFlowAi_Sep CPST edge 高度为零但 edge 数据非空");
        }
    } else {
        const std::array<const std::vector<float>*, 6U> edge_factors{{
            &edge_y_00,
            &edge_cr_00,
            &edge_cb_00,
            &edge_y_01,
            &edge_cr_01,
            &edge_cb_01,
        }};
        if (!std::all_of(edge_factors.begin(),
                         edge_factors.end(),
                         [this](const std::vector<float>* values) {
                             return values->size() == factor_width;
                         }) ||
            edge_alpha_00.size() != edge_alpha_width ||
            edge_alpha_01.size() != edge_alpha_width) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "PISFlowAi_Sep CPST edge 宽度不一致");
        }
    }

    const std::array<const std::vector<float>*, 18U> all_values{{
        &y00,
        &cr00,
        &cb00,
        &y01,
        &cr01,
        &cb01,
        &alpha00,
        &alpha01,
        &mean_gray00,
        &mean_gray01,
        &edge_y_00,
        &edge_cr_00,
        &edge_cb_00,
        &edge_y_01,
        &edge_cr_01,
        &edge_cb_01,
        &edge_alpha_00,
        &edge_alpha_01,
    }};
    for (const std::vector<float>* values : all_values) {
        if (!std::all_of(values->begin(), values->end(), [](float value) {
                return std::isfinite(value);
            })) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "PISFlowAi_Sep CPST 包含非有限值");
        }
    }
    const auto alpha_valid = [](const std::vector<float>& values) {
        return std::all_of(values.begin(), values.end(), [](float value) {
            return value >= 0.0F && value <= 1.0F;
        });
    };
    if (!alpha_valid(alpha00) || !alpha_valid(alpha01) ||
        !alpha_valid(edge_alpha_00) || !alpha_valid(edge_alpha_01)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "PISFlowAi_Sep CPST alpha 超出 [0,1]");
    }
    return success();
}

namespace {

// 内部的一对 BGRA8 输出；边界上转成 provider 的 ImageBuffer。
struct Bgra8PairInternal {
    Image upper;
    Image lower;
};

platforms::host::ImageBuffer toImageBuffer(Image&& image) {
    platforms::host::ImageBuffer out;
    out.descriptor.width = static_cast<std::uint32_t>(image.width);
    out.descriptor.height = static_cast<std::uint32_t>(image.height);
    out.descriptor.sample = SampleType::unorm8;
    out.descriptor.channels = image.format;
    out.descriptor.hasAlpha = hasAlpha(image.format);
    out.rowStride = image.row_stride;
    out.pixels = std::move(image.pixels);
    return out;
}

Result<View> toView(const platforms::host::ImageSpan& span) {
    if (Status status = span.validate(); !status) {
        return std::move(status).error();
    }
    if (span.descriptor.sample != SampleType::unorm8) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "全景矩形渲染只实现了 8 bit 输入");
    }
    return View{span.data, span.descriptor.width, span.descriptor.height,
                span.rowStride, span.descriptor.channels};
}

}  // namespace
}  // namespace pano::recipes::studio1211


namespace pano::recipes::studio1211 {
namespace {

using platforms::host::parallelForRows;

constexpr std::uint8_t kMasterValid = 1U;
constexpr std::uint8_t kSlaveValid = 2U;
constexpr std::size_t kChannels = 4U;
constexpr std::size_t kDefaultMaskDimension = 3840U;
constexpr const char* kMask0DerivedFilename =
    "101_mask_fisheye_91_8_l.mtk-bgra8-srgb-r.bin.gz";
constexpr const char* kMask1DerivedFilename =
    "101_mask_fisheye_91_8_r.mtk-bgra8-srgb-r.bin.gz";

float appleLinearSamplerWeight(float fraction) noexcept {
    return std::floor(fraction * 256.0F + 0.5F) * (1.0F / 256.0F);
}

float appleLinearSamplerMix(float first,
                            float second,
                            float weight) noexcept {
    // 固定功能采样器在量化权重落到端点时直接选择 texel，不经过
    // first + (second-first) 的抵消运算。
    if (weight <= 0.0F) return first;
    if (weight >= 1.0F) return second;
    return std::fma(weight, second - first, first);
}

Status validateMask(const PanoRectSrgbMask& mask,
                    const char* label) {
    if (mask.width < 1U || mask.height < 1U ||
        mask.width > std::numeric_limits<std::size_t>::max() / mask.height ||
        mask.encoded_red.size() != mask.width * mask.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            std::string(label) + " 的尺寸或码值数量不一致");
    }
    return success();
}

const std::array<float, 256U>& srgbEotfLut() noexcept {
    // mask 是 8 位 sRGB 码值；整个进程只计算这 256 个离散输入，像素热路径
    // 不再执行 pow。函数内静态对象的初始化由 C++ 保证线程安全。
    static const std::array<float, 256U> table = [] {
        std::array<float, 256U> values{};
        for (std::size_t index = 0U; index < values.size(); ++index) {
            const float encoded = static_cast<float>(index) / 255.0F;
            values[index] = encoded <= 0.04045F
                ? encoded / 12.92F
                : std::pow((encoded + 0.055F) / 1.055F, 2.4F);
        }
        return values;
    }();
    return table;
}

float sampleMaskLinear(const PanoRectSrgbMask& mask,
                       float u,
                       float v) noexcept {
    if (!(u >= 0.0F && u <= 1.0F && v >= 0.0F && v <= 1.0F)) {
        return 0.0F;
    }
    // Metal normalized-linear 采样：先换算到 texel 中心坐标，再 clamp_to_edge。
    const float source_x = std::fma(
        u, static_cast<float>(mask.width), -0.5F);
    const float source_y = std::fma(
        v, static_cast<float>(mask.height), -0.5F);
    const float floor_x = std::floor(source_x);
    const float floor_y = std::floor(source_y);
    const long x0_unclamped = static_cast<long>(floor_x);
    const long y0_unclamped = static_cast<long>(floor_y);
    const long maximum_x = static_cast<long>(mask.width - 1U);
    const long maximum_y = static_cast<long>(mask.height - 1U);
    const std::size_t x0 = static_cast<std::size_t>(
        std::clamp(x0_unclamped, 0L, maximum_x));
    const std::size_t y0 = static_cast<std::size_t>(
        std::clamp(y0_unclamped, 0L, maximum_y));
    const std::size_t x1 = static_cast<std::size_t>(
        std::clamp(x0_unclamped + 1L, 0L, maximum_x));
    const std::size_t y1 = static_cast<std::size_t>(
        std::clamp(y0_unclamped + 1L, 0L, maximum_y));
    const float tx = appleLinearSamplerWeight(source_x - floor_x);
    const float ty = appleLinearSamplerWeight(source_y - floor_y);
    const auto& linear = srgbEotfLut();
    const auto value = [&](std::size_t x, std::size_t y) {
        const auto code = mask.encoded_red[y * mask.width + x];
        return mask.srgb_sampling ? linear[code] : static_cast<float>(code) / 255.0F;
    };
    const float top = appleLinearSamplerMix(
        value(x0, y0), value(x1, y0), tx);
    const float bottom = appleLinearSamplerMix(
        value(x0, y1), value(x1, y1), tx);
    // rectEisCpuMaskSamplingShader 的正式 Metal 探针锁定：sRGB EOTF 和
    // 1/256 权重过滤之后，texture2d<half>::sample 的返回值按 RTZ 收窄。
    // raw/global 的探针锁定的是 sampler 返回的 half4；不能把它外推为
    // RGBA16Float attachment 的舍入模式。
    return platforms::host::roundToBinary16TowardZero(
        appleLinearSamplerMix(top, bottom, ty));
}

PanoMeshTexCoord interpolateTexcoord(
    const std::vector<PanoMeshTexCoord>& texcoords,
    std::size_t width,
    std::size_t row,
    std::size_t column,
    float tx,
    float ty) noexcept {
    const PanoMeshTexCoord& top_left =
        texcoords[row * width + column];
    const PanoMeshTexCoord& top_right =
        texcoords[row * width + column + 1U];
    const PanoMeshTexCoord& bottom_left =
        texcoords[(row + 1U) * width + column];
    const PanoMeshTexCoord& bottom_right =
        texcoords[(row + 1U) * width + column + 1U];
    PanoMeshTexCoord output;
    if (tx + ty <= 1.0F) {
        // triangle strip 的第一片是 TL,BL,TR。
        output.u = std::fma(
            ty,
            bottom_left.u - top_left.u,
            std::fma(tx, top_right.u - top_left.u, top_left.u));
        output.v = std::fma(
            ty,
            bottom_left.v - top_left.v,
            std::fma(tx, top_right.v - top_left.v, top_left.v));
    } else {
        // 第二片是 TR,BL,BR；共享对角线为 BL↔TR。
        const float right_weight = tx + ty - 1.0F;
        output.u = std::fma(
            right_weight,
            bottom_right.u,
            std::fma(1.0F - tx, bottom_left.u,
                     (1.0F - ty) * top_right.u));
        output.v = std::fma(
            right_weight,
            bottom_right.v,
            std::fma(1.0F - tx, bottom_left.v,
                     (1.0F - ty) * top_right.v));
    }
    return output;
}

const std::uint16_t* rowAt(const platforms::host::Rgba16Span& image,
                           std::size_t row) noexcept {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(image.data);
    return reinterpret_cast<const std::uint16_t*>(
        bytes + row * image.rowStride);
}

const std::uint16_t* rowAt(const platforms::host::Rgba16FloatSpan& image,
                           std::size_t row) noexcept {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(image.data);
    return reinterpret_cast<const std::uint16_t*>(
        bytes + row * image.rowStride);
}

// texture2d<half, access::sample> 的 normalized-linear 结果仍先落到 half4，
// fragment 再把它提升为 float32。这里按该顺序解码、插值并收窄一次。
void sampleRgba16FloatNormalized(
    const platforms::host::Rgba16FloatSpan& image,
    float u,
    float v,
    float* output) noexcept {
    const float source_x = std::fma(
        u, static_cast<float>(image.width), -0.5F);
    const float source_y = std::fma(
        v, static_cast<float>(image.height), -0.5F);
    const float floor_x = std::floor(source_x);
    const float floor_y = std::floor(source_y);
    const long x0_unclamped = static_cast<long>(floor_x);
    const long y0_unclamped = static_cast<long>(floor_y);
    const long maximum_x = static_cast<long>(image.width - 1U);
    const long maximum_y = static_cast<long>(image.height - 1U);
    const std::size_t x0 = static_cast<std::size_t>(
        std::clamp(x0_unclamped, 0L, maximum_x));
    const std::size_t y0 = static_cast<std::size_t>(
        std::clamp(y0_unclamped, 0L, maximum_y));
    const std::size_t x1 = static_cast<std::size_t>(
        std::clamp(x0_unclamped + 1L, 0L, maximum_x));
    const std::size_t y1 = static_cast<std::size_t>(
        std::clamp(y0_unclamped + 1L, 0L, maximum_y));
    const float tx = appleLinearSamplerWeight(source_x - floor_x);
    const float ty = appleLinearSamplerWeight(source_y - floor_y);
    const std::uint16_t* row0 = rowAt(image, y0);
    const std::uint16_t* row1 = rowAt(image, y1);
    for (std::size_t channel = 0U; channel < kChannels; ++channel) {
        const float p00 = decodeBinary16(
            row0[x0 * kChannels + channel]);
        const float p10 = decodeBinary16(
            row0[x1 * kChannels + channel]);
        const float p01 = decodeBinary16(
            row1[x0 * kChannels + channel]);
        const float p11 = decodeBinary16(
            row1[x1 * kChannels + channel]);
        const float top = appleLinearSamplerMix(p00, p10, tx);
        const float bottom = appleLinearSamplerMix(p01, p11, tx);
        output[channel] = platforms::host::roundToBinary16(
            appleLinearSamplerMix(top, bottom, ty));
    }
}

void sampleRgba16FloatCylinderShader(
    const platforms::host::Rgba16FloatSpan& image,
    float u,
    float v,
    float* output) noexcept {
    if (!(u >= 0.0F && u <= 1.0F &&
          v >= 0.0F && v <= 1.0F) ||
        !std::isfinite(u) || !std::isfinite(v)) {
        output[0] = 0.0F;
        output[1] = 0.0F;
        output[2] = 0.0F;
        output[3] = 1.0F;
        return;
    }
    sampleRgba16FloatNormalized(image, u, v, output);
}

void sampleBgra8Normalized(const View& image,
                           float u,
                           float v,
                           float* output) noexcept {
    if (!(u >= 0.0F && u <= 1.0F &&
          v >= 0.0F && v <= 1.0F) ||
        !std::isfinite(u) || !std::isfinite(v)) {
        output[0] = 0.0F;
        output[1] = 0.0F;
        output[2] = 0.0F;
        output[3] = 1.0F;
        return;
    }
    const float source_x = std::fma(
        u, static_cast<float>(image.width), -0.5F);
    const float source_y = std::fma(
        v, static_cast<float>(image.height), -0.5F);
    const float floor_x = std::floor(source_x);
    const float floor_y = std::floor(source_y);
    const long x0_unclamped = static_cast<long>(floor_x);
    const long y0_unclamped = static_cast<long>(floor_y);
    const long maximum_x = static_cast<long>(image.width - 1U);
    const long maximum_y = static_cast<long>(image.height - 1U);
    const std::size_t x0 = static_cast<std::size_t>(
        std::clamp(x0_unclamped, 0L, maximum_x));
    const std::size_t y0 = static_cast<std::size_t>(
        std::clamp(y0_unclamped, 0L, maximum_y));
    const std::size_t x1 = static_cast<std::size_t>(
        std::clamp(x0_unclamped + 1L, 0L, maximum_x));
    const std::size_t y1 = static_cast<std::size_t>(
        std::clamp(y0_unclamped + 1L, 0L, maximum_y));
    const float tx = appleLinearSamplerWeight(source_x - floor_x);
    const float ty = appleLinearSamplerWeight(source_y - floor_y);
    const std::uint8_t* row0 = image.data + y0 * image.row_stride;
    const std::uint8_t* row1 = image.data + y1 * image.row_stride;
    constexpr float kInverse255 = 1.0F / 255.0F;
    for (std::size_t channel = 0U; channel < kChannels; ++channel) {
        const std::size_t physical = logicalChannelIndex(
            image.format, channel);
        const float p00 = static_cast<float>(
            row0[x0 * kChannels + physical]) * kInverse255;
        const float p10 = static_cast<float>(
            row0[x1 * kChannels + physical]) * kInverse255;
        const float p01 = static_cast<float>(
            row1[x0 * kChannels + physical]) * kInverse255;
        const float p11 = static_cast<float>(
            row1[x1 * kChannels + physical]) * kInverse255;
        const float top = appleLinearSamplerMix(p00, p10, tx);
        const float bottom = appleLinearSamplerMix(p01, p11, tx);
        output[channel] = platforms::host::roundToBinary16(
            appleLinearSamplerMix(top, bottom, ty));
    }
}

std::uint8_t quantizeUnorm8Rne(float value) noexcept {
    // Metal 的 UNorm render target 使用就近偶数舍入。显式实现 tie-even，
    // 避免结果受调用进程浮点舍入模式影响；NaN 安全收敛为 0。
    if (!(value > 0.0F)) return 0U;
    if (value >= 1.0F) return 255U;
    const float scaled = value * 255.0F;
    const float lower_float = std::floor(scaled);
    unsigned lower = static_cast<unsigned>(lower_float);
    const float fraction = scaled - lower_float;
    if (fraction > 0.5F ||
        (fraction == 0.5F && (lower & 1U) != 0U)) {
        ++lower;
    }
    return static_cast<std::uint8_t>(lower);
}

void writeBgra8(const float* rgba, std::uint8_t* destination) noexcept {
    destination[0] = quantizeUnorm8Rne(rgba[2]);
    destination[1] = quantizeUnorm8Rne(rgba[1]);
    destination[2] = quantizeUnorm8Rne(rgba[0]);
    destination[3] = quantizeUnorm8Rne(rgba[3]);
}

void writeRgba16Float(const float* rgba,
                      std::uint16_t* destination) noexcept {
    for (std::size_t channel = 0U; channel < kChannels; ++channel) {
        // rectEisCpuCylinderSamplingShader 的真实 RGBA16Float render-target
        // oracle 对非 half-exact 的正数按 RTZ 收窄；这与 texture sample 本身
        // 返回的 half4、以及其他 pass 的 CPU 便捷转换不可混用。
        destination[channel] =
            platforms::host::encodeBinary16TowardZero(rgba[channel]);
    }
}

Status validateCylinderEffectControl(
    const EisCpuCylinderEffectControl& control,
    const char* label,
    float* texture_scale) {
    if (control.texture_height < 0 || control.padding < 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            std::string(label) +
                " 的 EffectControl 不接受负 texture_height 或 padding");
    }
    if (control.padding == 0) {
        *texture_scale = 1.0F;
        return success();
    }
    if (control.texture_height <= 0 ||
        static_cast<std::int64_t>(control.padding) * 2LL >=
            static_cast<std::int64_t>(control.texture_height)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            std::string(label) +
                " 的 padding 必须满足 texture_height > 2*padding");
    }
    // AIR 指令顺序是 int->float、padding*2、除以 texture_height、再由 1
    // 相减；保留 float32 中间值，不能先在整数域约分。
    const float doubled_padding =
        static_cast<float>(control.padding) * 2.0F;
    *texture_scale = 1.0F - doubled_padding /
        static_cast<float>(control.texture_height);
    if (!std::isfinite(*texture_scale) || !(*texture_scale > 0.0F)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            std::string(label) + " 的 padding 缩放无效");
    }
    return success();
}

PanoMeshTexCoord applyCylinderPadding(
    PanoMeshTexCoord uv,
    float texture_scale) noexcept {
    uv.u = (uv.u - 0.5F) / texture_scale + 0.5F;
    uv.v = (uv.v - 0.5F) / texture_scale + 0.5F;
    return uv;
}

float sampleFloatTexture1D(const std::vector<float>& values,
                           float normalized_x) noexcept {
    // 7 张 CPST texture 与原图使用同一个 constexpr sampler state
    // 0x807bff0000080a49。真实 Metal oracle 已锁定 normalized-linear、
    // clamp-to-edge 与 Apple 1/256 插值权重；float 纹理采样不经过 half 收窄。
    const float source_x = std::fma(
        normalized_x, static_cast<float>(values.size()), -0.5F);
    const float floor_x = std::floor(source_x);
    const long x0_unclamped = static_cast<long>(floor_x);
    const long maximum_x = static_cast<long>(values.size() - 1U);
    const std::size_t x0 = static_cast<std::size_t>(
        std::clamp(x0_unclamped, 0L, maximum_x));
    const std::size_t x1 = static_cast<std::size_t>(
        std::clamp(x0_unclamped + 1L, 0L, maximum_x));
    const float tx = appleLinearSamplerWeight(source_x - floor_x);
    return appleLinearSamplerMix(values[x0], values[x1], tx);
}

struct DjiCylinderCpstChannels {
    const std::vector<float>* y = nullptr;
    const std::vector<float>* cr = nullptr;
    const std::vector<float>* cb = nullptr;
    const std::vector<float>* alpha = nullptr;
    const std::vector<float>* edge_y = nullptr;
    const std::vector<float>* edge_cr = nullptr;
    const std::vector<float>* edge_cb = nullptr;
    const std::vector<float>* edge_alpha = nullptr;
};

void applyDjiCylinderCpstColorAdjust(
    float* rgba,
    float posx,
    float alpha_position,
    const DjiCylinderCpstChannels& channels,
    bool apply_edge,
    float edge_alpha_position) noexcept {
    constexpr float kRedLuma = 0.29899999499320984F;
    constexpr float kGreenLuma = 0.5870000123977661F;
    constexpr float kBlueLuma = 0.11400000005960464F;
    constexpr float kCr100Scale = 71.30000305175781F;
    constexpr float kCb100Scale = 56.400001525878906F;
    constexpr float kCrScale = 0.71299999952316284F;
    constexpr float kCbScale = 0.56400001049041748F;
    constexpr float kHundredInverse = 0.009999999776482582F;
    constexpr float kRedFromCr = 1.4025245904922485F;
    constexpr float kBlueFromCb = 1.7730495929718018F;
    constexpr float kGreenInverse = 1.7035775184631348F;

    const float original[3]{rgba[0], rgba[1], rgba[2]};
    const float luminance = original[0] * kRedLuma +
        original[1] * kGreenLuma + original[2] * kBlueLuma;
    const float y100 = luminance * 100.0F;
    const float cr100 =
        (original[0] - luminance) * kCr100Scale + 50.0F;
    const float cb100 =
        (original[2] - luminance) * kCb100Scale + 50.0F;
    const float corrected_y = std::min(
        y100 * sampleFloatTexture1D(*channels.y, posx), 100.0F) *
        kHundredInverse;
    const float corrected_cr = std::min(
        cr100 * sampleFloatTexture1D(*channels.cr, posx), 100.0F);
    const float corrected_cb = std::min(
        cb100 * sampleFloatTexture1D(*channels.cb, posx), 100.0F);
    const float corrected_red = corrected_y - 0.70126229524612427F +
        corrected_cr * 0.014025245793163776F;
    const float corrected_blue = corrected_y - 0.88652479648590088F +
        corrected_cb * 0.017730494961142540F;
    const float corrected_green =
        (corrected_y - corrected_red * kRedLuma -
         corrected_blue * kBlueLuma) * kGreenInverse;
    const float alpha = sampleFloatTexture1D(
        *channels.alpha, alpha_position);
    rgba[0] = std::fma(alpha, corrected_red - original[0], original[0]);
    rgba[1] = std::fma(alpha, corrected_green - original[1], original[1]);
    rgba[2] = std::fma(alpha, corrected_blue - original[2], original[2]);

    if (!apply_edge) return;

    // Edge factor 是归一化 Y/Cr/Cb 的加性偏移，不是上面 0..100 factor 的
    // 第二次乘法。先乘纵向 edge alpha，再逐通道 clamp，最后转回 RGB。
    const float edge_alpha = sampleFloatTexture1D(
        *channels.edge_alpha, edge_alpha_position);
    const float edge_luminance = rgba[0] * kRedLuma +
        rgba[1] * kGreenLuma + rgba[2] * kBlueLuma;
    const float edge_cr =
        (rgba[0] - edge_luminance) * kCrScale + 0.5F;
    const float edge_cb =
        (rgba[2] - edge_luminance) * kCbScale + 0.5F;
    const float adjusted_y = std::clamp(
        edge_luminance +
            sampleFloatTexture1D(*channels.edge_y, posx) * edge_alpha,
        0.0F,
        1.0F);
    const float adjusted_cr = std::clamp(
        edge_cr +
            sampleFloatTexture1D(*channels.edge_cr, posx) * edge_alpha,
        0.0F,
        1.0F);
    const float adjusted_cb = std::clamp(
        edge_cb +
            sampleFloatTexture1D(*channels.edge_cb, posx) * edge_alpha,
        0.0F,
        1.0F);
    const float red = adjusted_y +
        (adjusted_cr - 0.5F) * kRedFromCr;
    const float blue = adjusted_y +
        (adjusted_cb - 0.5F) * kBlueFromCb;
    const float green =
        (adjusted_y - red * kRedLuma - blue * kBlueLuma) *
        kGreenInverse;
    rgba[0] = std::clamp(red, 0.0F, 1.0F);
    rgba[1] = std::clamp(green, 0.0F, 1.0F);
    rgba[2] = std::clamp(blue, 0.0F, 1.0F);
}

void sampleRgba16Normalized(const platforms::host::Rgba16Span& image,
                            float u,
                            float v,
                            std::uint16_t* output) noexcept {
    const float source_x = std::fma(
        u, static_cast<float>(image.width), -0.5F);
    const float source_y = std::fma(
        v, static_cast<float>(image.height), -0.5F);
    const float floor_x = std::floor(source_x);
    const float floor_y = std::floor(source_y);
    const long x0_unclamped = static_cast<long>(floor_x);
    const long y0_unclamped = static_cast<long>(floor_y);
    const long maximum_x = static_cast<long>(image.width - 1U);
    const long maximum_y = static_cast<long>(image.height - 1U);
    const std::size_t x0 = static_cast<std::size_t>(
        std::clamp(x0_unclamped, 0L, maximum_x));
    const std::size_t y0 = static_cast<std::size_t>(
        std::clamp(y0_unclamped, 0L, maximum_y));
    const std::size_t x1 = static_cast<std::size_t>(
        std::clamp(x0_unclamped + 1L, 0L, maximum_x));
    const std::size_t y1 = static_cast<std::size_t>(
        std::clamp(y0_unclamped + 1L, 0L, maximum_y));
    const float tx = source_x - floor_x;
    const float ty = source_y - floor_y;
    const std::uint16_t* row0 = rowAt(image, y0);
    const std::uint16_t* row1 = rowAt(image, y1);
    for (std::size_t channel = 0U; channel < kChannels; ++channel) {
        const float p00 = static_cast<float>(row0[x0 * kChannels + channel]);
        const float p10 = static_cast<float>(row0[x1 * kChannels + channel]);
        const float p01 = static_cast<float>(row1[x0 * kChannels + channel]);
        const float p11 = static_cast<float>(row1[x1 * kChannels + channel]);
        const float top = std::fma(tx, p10 - p00, p00);
        const float bottom = std::fma(tx, p11 - p01, p01);
        const float sampled = std::clamp(
            std::fma(ty, bottom - top, top), 0.0F, 65535.0F);
        output[channel] = static_cast<std::uint16_t>(sampled);
    }
}

void sampleRgba16CylinderShader(const platforms::host::Rgba16Span& image,
                                float u,
                                float v,
                                std::uint16_t* output) noexcept {
    // bilinearRead16UIFloat 对闭区间外的坐标返回 (0,0,0,1)，不会 wrap，
    // 也不会把无效坐标 clamp 回鱼眼边缘。
    if (!(u >= 0.0F && u <= 1.0F &&
          v >= 0.0F && v <= 1.0F) ||
        !std::isfinite(u) || !std::isfinite(v)) {
        output[0] = 0U;
        output[1] = 0U;
        output[2] = 0U;
        output[3] = std::numeric_limits<std::uint16_t>::max();
        return;
    }

    const float source_x = std::fma(
        u, static_cast<float>(image.width), -0.5F);
    const float source_y = std::fma(
        v, static_cast<float>(image.height), -0.5F);
    const float floor_x = std::floor(source_x);
    const float floor_y = std::floor(source_y);
    const long x0_unclamped = static_cast<long>(floor_x);
    const long y0_unclamped = static_cast<long>(floor_y);
    const long maximum_x = static_cast<long>(image.width - 1U);
    const long maximum_y = static_cast<long>(image.height - 1U);
    const std::size_t x0 = static_cast<std::size_t>(
        std::clamp(x0_unclamped, 0L, maximum_x));
    const std::size_t y0 = static_cast<std::size_t>(
        std::clamp(y0_unclamped, 0L, maximum_y));
    const std::size_t x1 = static_cast<std::size_t>(
        std::clamp(x0_unclamped + 1L, 0L, maximum_x));
    const std::size_t y1 = static_cast<std::size_t>(
        std::clamp(y0_unclamped + 1L, 0L, maximum_y));
    const float tx = source_x - floor_x;
    const float ty = source_y - floor_y;
    const std::uint16_t* row0 = rowAt(image, y0);
    const std::uint16_t* row1 = rowAt(image, y1);
    constexpr float kU16Scale = 65535.0F;
    constexpr float kU16InverseScale = 1.0F / kU16Scale;
    for (std::size_t channel = 0U; channel < kChannels; ++channel) {
        // bilinearRead16UIFloat 先以精确 binary32 常量 1/65535
        // 归一化，在 normalized float 域 mix，fragment 末尾再乘回
        // 65535 并向零转 ushort。这两次缩放不能在 CPU 代数消去；
        // 真实 metallib 在部分码值上会因此产生 1 LSB 的向下截断。
        const float p00 = static_cast<float>(
            row0[x0 * kChannels + channel]) * kU16InverseScale;
        const float p10 = static_cast<float>(
            row0[x1 * kChannels + channel]) * kU16InverseScale;
        const float p01 = static_cast<float>(
            row1[x0 * kChannels + channel]) * kU16InverseScale;
        const float p11 = static_cast<float>(
            row1[x1 * kChannels + channel]) * kU16InverseScale;
        const float top = std::fma(tx, p10 - p00, p00);
        const float bottom = std::fma(tx, p11 - p01, p01);
        const float sampled = std::clamp(
            std::fma(ty, bottom - top, top) * kU16Scale,
            0.0F,
            kU16Scale);
        output[channel] = static_cast<std::uint16_t>(sampled);
    }
}

std::uint16_t alphaToU16(float alpha) noexcept {
    const float scaled = std::clamp(alpha, 0.0F, 1.0F) * 65535.0F;
    return static_cast<std::uint16_t>(scaled);
}

struct RasterAxisCoordinate {
    std::size_t cell = 0U;
    float fraction = 0.0F;
};

Result<std::vector<RasterAxisCoordinate>> buildRasterAxisCoordinates(
    const std::vector<double>& screen_coordinates,
    std::size_t output_size) {
    if (screen_coordinates.size() < 2U || output_size < 1U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PanoRect 栅格坐标轴尺寸无效");
    }
    std::vector<RasterAxisCoordinate> output(output_size);
    for (std::size_t pixel = 0U; pixel < output_size; ++pixel) {
        const double pixel_center = static_cast<double>(pixel) + 0.5;
        const auto iterator = std::upper_bound(
            screen_coordinates.begin(),
            screen_coordinates.end(),
            pixel_center);
        std::size_t cell = iterator == screen_coordinates.begin()
            ? 0U
            : static_cast<std::size_t>(
                iterator - screen_coordinates.begin() - 1);
        cell = std::min(cell, screen_coordinates.size() - 2U);
        const double denominator =
            screen_coordinates[cell + 1U] - screen_coordinates[cell];
        if (!(denominator > 0.0) || !std::isfinite(denominator)) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                "PanoRect 栅格顶点不是严格递增的有限坐标");
        }
        output[pixel].cell = cell;
        output[pixel].fraction = static_cast<float>(
            (pixel_center - screen_coordinates[cell]) / denominator);
    }
    return output;
}

struct RasterLookup {
    std::vector<RasterAxisCoordinate> x;
    std::vector<RasterAxisCoordinate> y;
};

Result<RasterLookup> buildRasterLookup(
    std::size_t mesh_width,
    std::size_t mesh_height,
    std::size_t output_width,
    std::size_t output_height) {
    auto geometry = buildPanoRectCpuGrid(mesh_width, mesh_height);
    if (!geometry) return std::move(geometry).error();

    // 必须先使用产品构建出的 binary32 顶点，再提升为 double 做 viewport
    // 换算；直接用 column/(W-1) 会改变边界处的 tx/ty 位模式。
    std::vector<double> screen_x(mesh_width);
    std::vector<double> screen_y(mesh_height);
    for (std::size_t column = 0U; column < mesh_width; ++column) {
        screen_x[column] =
            (static_cast<double>(geometry.value().vertices[column].x) + 1.0) *
            0.5 * static_cast<double>(output_width);
    }
    for (std::size_t row = 0U; row < mesh_height; ++row) {
        screen_y[row] =
            (1.0 - static_cast<double>(
                geometry.value().vertices[row * mesh_width].y)) *
            0.5 * static_cast<double>(output_height);
    }
    auto x = buildRasterAxisCoordinates(screen_x, output_width);
    if (!x) return std::move(x).error();
    auto y = buildRasterAxisCoordinates(screen_y, output_height);
    if (!y) return std::move(y).error();
    return RasterLookup{std::move(x).value(), std::move(y).value()};
}


Status validateMeshAndOutput(const EisDualCameraCpuMesh& mesh,
                             std::size_t output_width,
                             std::size_t output_height) {
    if (mesh.width < 2U || mesh.height < 2U ||
        mesh.width > std::numeric_limits<std::size_t>::max() / mesh.height ||
        mesh.master.size() != mesh.width * mesh.height ||
        mesh.slave.size() != mesh.width * mesh.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PanoRect CPU mesh 的尺寸或两眼 UV 数量不一致");
    }
    if (output_width < 1U || output_height < 1U ||
        output_width > std::numeric_limits<std::size_t>::max() /
                           output_height) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "PanoRect 输出尺寸为空或发生乘法溢出");
    }
    return success();
}

}  // namespace

// 三个"按版本从资源目录找遮罩文件"的便捷入口没有随迁：从哪个目录找文件
// 需要知道安装布局与版本锁定的资源包，那是组合层的事。配方只解析给定路径。
Result<PanoRectSrgbMask> loadPanoRectSrgbMaskGzip(
    const std::string& path,
    std::size_t width,
    std::size_t height) {
    if (path.empty() || width < 1U || height < 1U ||
        width > std::numeric_limits<std::size_t>::max() / height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PanoRect mask gzip 的路径或尺寸无效");
    }
    const std::size_t count = width * height;
    PanoRectSrgbMask output;
    output.width = width;
    output.height = height;
    output.encoded_red.resize(count);
    gzFile file = gzopen(path.c_str(), "rb");
    if (file == nullptr) {
        return makeError(domain::contracts, ErrorCode::ioError,
            "无法打开 PanoRect mask gzip: " + path);
    }
    std::size_t offset = 0U;
    while (offset < count) {
        const std::size_t remaining = count - offset;
        const unsigned request = static_cast<unsigned>(std::min<std::size_t>(
            remaining,
            static_cast<std::size_t>(std::numeric_limits<unsigned>::max())));
        const int received = gzread(
            file, output.encoded_red.data() + offset, request);
        if (received <= 0) {
            int zlib_error = Z_OK;
            const char* message = gzerror(file, &zlib_error);
            gzclose(file);
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                std::string("PanoRect mask gzip 提前结束或解压失败: ") +
                    (message == nullptr ? path : message));
        }
        offset += static_cast<std::size_t>(received);
    }
    std::uint8_t trailing = 0U;
    const int trailing_count = gzread(file, &trailing, 1U);
    const int close_status = gzclose(file);
    if (trailing_count != 0 || close_status != Z_OK) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "PanoRect mask gzip 含尾随解压数据或校验失败: " + path);
    }
    return output;
}

Result<PanoRectCpuRemap> rasterizePanoRectCpuMesh(
    const EisDualCameraCpuMesh& mesh,
    const PanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height) {
    const Status mesh_status = validateMeshAndOutput(
        mesh, output_width, output_height);
    if (!mesh_status) return std::move(mesh_status).error();
    const Status mask_0_status = validateMask(
        masks.camera_0_master, "camera 0/master mask");
    if (!mask_0_status) return std::move(mask_0_status).error();
    const Status mask_1_status = validateMask(
        masks.camera_1_slave, "camera 1/slave mask");
    if (!mask_1_status) return std::move(mask_1_status).error();
    auto lookup = buildRasterLookup(
        mesh.width, mesh.height, output_width, output_height);
    if (!lookup) return std::move(lookup).error();

    PanoRectCpuRemap output;
    output.output_width = output_width;
    output.output_height = output_height;
    output.mesh_width = mesh.width;
    output.mesh_height = mesh.height;
    output.points.resize(output_width * output_height);
    parallelForRows(output_height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const std::size_t row = lookup.value().y[y].cell;
            const float ty = lookup.value().y[y].fraction;
            for (std::size_t x = 0U; x < output_width; ++x) {
                const std::size_t column = lookup.value().x[x].cell;
                const float tx = lookup.value().x[x].fraction;
            const PanoMeshTexCoord master = interpolateTexcoord(
                mesh.master, mesh.width, row, column, tx, ty);
            const PanoMeshTexCoord slave = interpolateTexcoord(
                mesh.slave, mesh.width, row, column, tx, ty);
            PanoRectCpuRemapPoint& point =
                output.points[y * output_width + x];
            point.master_u = master.u;
            point.master_v = master.v;
            point.slave_u = slave.u;
            point.slave_v = slave.v;
            if (master.u >= 0.0F && master.u <= 1.0F &&
                master.v >= 0.0F && master.v <= 1.0F) {
                point.valid |= kMasterValid;
                point.master_alpha = sampleMaskLinear(
                    masks.camera_0_master, master.u, master.v);
            }
            if (slave.u >= 0.0F && slave.u <= 1.0F &&
                slave.v >= 0.0F && slave.v <= 1.0F) {
                point.valid |= kSlaveValid;
                point.slave_alpha = sampleMaskLinear(
                    masks.camera_1_slave, slave.u, slave.v);
            }
        }
        }
    });
    return output;
}
// rasterizeOq101PanoRectCpuMesh1145 同样留给组合层：它要先按版本找遮罩。

Result<PanoRectBgra8Pair> renderPanoRectCpuMeshBgra8Rows(
    const EisDualCameraCpuMesh& mesh, const PanoRectMaskPair& masks,
    std::size_t rowBegin, std::size_t rowEnd, std::size_t outputWidth,
    std::size_t outputHeight, const platforms::host::Rgba16FloatSpan& master,
    const platforms::host::Rgba16FloatSpan& slave);

Result<PanoRectBgra8Pair> renderPanoRectCpuRemapBgra8(
    const platforms::host::Rgba16FloatSpan& master,
    const platforms::host::Rgba16FloatSpan& slave,
    const PanoRectCpuRemap& remap) {
    const Status master_status = master.validate();
    if (!master_status) return std::move(master_status).error();
    const Status slave_status = slave.validate();
    if (!slave_status) return std::move(slave_status).error();
    if (remap.output_width < 1U || remap.output_height < 1U ||
        remap.output_width > std::numeric_limits<std::size_t>::max() /
                                 remap.output_height ||
        remap.points.size() != remap.output_width * remap.output_height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "ordinary PanoRect CPU remap 的输出尺寸或点数不一致");
    }
    auto upper_allocated = Image::allocate(
        remap.output_width, remap.output_height, ChannelOrder::bgra);
    if (!upper_allocated) return std::move(upper_allocated).error();
    auto lower_allocated = Image::allocate(
        remap.output_width, remap.output_height, ChannelOrder::bgra);
    if (!lower_allocated) return std::move(lower_allocated).error();
    Bgra8PairInternal output{
        std::move(upper_allocated).value(),
        std::move(lower_allocated).value()};

    parallelForRows(remap.output_height, [&](std::size_t begin,
                                             std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            for (std::size_t x = 0U; x < remap.output_width; ++x) {
                const std::size_t index = y * remap.output_width + x;
                const PanoRectCpuRemapPoint& point = remap.points[index];
                std::uint8_t* upper = output.upper.pixels.data() +
                    y * output.upper.row_stride + x * kChannels;
                std::uint8_t* lower = output.lower.pixels.data() +
                    y * output.lower.row_stride + x * kChannels;
                float sampled[kChannels]{};
                if ((point.valid & kSlaveValid) != 0U &&
                    point.slave_u >= 0.0F && point.slave_u <= 1.0F &&
                    point.slave_v >= 0.0F && point.slave_v <= 1.0F &&
                    std::isfinite(point.slave_u) &&
                    std::isfinite(point.slave_v)) {
                    sampleRgba16FloatNormalized(
                        slave, point.slave_u, point.slave_v, sampled);
                    sampled[3] = point.slave_alpha;
                    writeBgra8(sampled, upper);
                }
                if ((point.valid & kMasterValid) != 0U &&
                    point.master_u >= 0.0F && point.master_u <= 1.0F &&
                    point.master_v >= 0.0F && point.master_v <= 1.0F &&
                    std::isfinite(point.master_u) &&
                    std::isfinite(point.master_v)) {
                    sampleRgba16FloatNormalized(
                        master, point.master_u, point.master_v, sampled);
                    sampled[3] = point.master_alpha;
                    writeBgra8(sampled, lower);
                }
            }
        }
    });
    return PanoRectBgra8Pair{toImageBuffer(std::move(output.upper)),
                             toImageBuffer(std::move(output.lower))};
}

Result<PanoRectBgra8Pair> renderPanoRectCpuMeshBgra8(
    const EisDualCameraCpuMesh& mesh,
    const PanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    const platforms::host::Rgba16FloatSpan& master,
    const platforms::host::Rgba16FloatSpan& slave) {
    return renderPanoRectCpuMeshBgra8Rows(
        mesh,
        masks,
        output_width,
        output_height,
        0U,
        output_height,
        master,
        slave);
}

Result<PanoRectBgra8Pair> renderPanoRectCpuMeshBgra8Rows(
    const EisDualCameraCpuMesh& mesh,
    const PanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    std::size_t first_row,
    std::size_t row_count,
    const platforms::host::Rgba16FloatSpan& master,
    const platforms::host::Rgba16FloatSpan& slave) {
    const Status master_status = master.validate();
    if (!master_status) return std::move(master_status).error();
    const Status slave_status = slave.validate();
    if (!slave_status) return std::move(slave_status).error();
    const Status mesh_status = validateMeshAndOutput(
        mesh, output_width, output_height);
    if (!mesh_status) return std::move(mesh_status).error();
    const Status mask_0_status = validateMask(
        masks.camera_0_master, "camera 0/master mask");
    if (!mask_0_status) return std::move(mask_0_status).error();
    const Status mask_1_status = validateMask(
        masks.camera_1_slave, "camera 1/slave mask");
    if (!mask_1_status) return std::move(mask_1_status).error();
    if (row_count == 0U || first_row > output_height ||
        row_count > output_height - first_row) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "ordinary PanoRect 行区间必须非空且位于完整输出高度内");
    }
    auto lookup = buildRasterLookup(
        mesh.width, mesh.height, output_width, output_height);
    if (!lookup) return std::move(lookup).error();

    auto upper_allocated = Image::allocate(
        output_width, row_count, ChannelOrder::bgra);
    if (!upper_allocated) return std::move(upper_allocated).error();
    auto lower_allocated = Image::allocate(
        output_width, row_count, ChannelOrder::bgra);
    if (!lower_allocated) return std::move(lower_allocated).error();
    Bgra8PairInternal output{
        std::move(upper_allocated).value(),
        std::move(lower_allocated).value()};

    parallelForRows(row_count, [&](std::size_t begin, std::size_t end) {
        for (std::size_t local_y = begin; local_y < end; ++local_y) {
            const std::size_t full_y = first_row + local_y;
            const std::size_t row = lookup.value().y[full_y].cell;
            const float ty = lookup.value().y[full_y].fraction;
            for (std::size_t x = 0U; x < output_width; ++x) {
                const std::size_t column = lookup.value().x[x].cell;
                const float tx = lookup.value().x[x].fraction;
                const PanoMeshTexCoord master_uv = interpolateTexcoord(
                    mesh.master, mesh.width, row, column, tx, ty);
                const PanoMeshTexCoord slave_uv = interpolateTexcoord(
                    mesh.slave, mesh.width, row, column, tx, ty);
                std::uint8_t* upper = output.upper.pixels.data() +
                    local_y * output.upper.row_stride + x * kChannels;
                std::uint8_t* lower = output.lower.pixels.data() +
                    local_y * output.lower.row_stride + x * kChannels;
                float sampled[kChannels]{};
                if (slave_uv.u >= 0.0F && slave_uv.u <= 1.0F &&
                    slave_uv.v >= 0.0F && slave_uv.v <= 1.0F) {
                    sampleRgba16FloatNormalized(
                        slave, slave_uv.u, slave_uv.v, sampled);
                    sampled[3] = sampleMaskLinear(
                        masks.camera_1_slave, slave_uv.u, slave_uv.v);
                    writeBgra8(sampled, upper);
                }
                if (master_uv.u >= 0.0F && master_uv.u <= 1.0F &&
                    master_uv.v >= 0.0F && master_uv.v <= 1.0F) {
                    sampleRgba16FloatNormalized(
                        master, master_uv.u, master_uv.v, sampled);
                    sampled[3] = sampleMaskLinear(
                        masks.camera_0_master, master_uv.u, master_uv.v);
                    writeBgra8(sampled, lower);
                }
            }
        }
    });
    return PanoRectBgra8Pair{toImageBuffer(std::move(output.upper)),
                             toImageBuffer(std::move(output.lower))};
}

Result<platforms::host::Rgba16WarpedPair> renderPanoRectCpuRemapRgba16(
    const platforms::host::Rgba16Span& master,
    const platforms::host::Rgba16Span& slave,
    const PanoRectCpuRemap& remap) {
    const Status master_status = master.validate();
    if (!master_status) return std::move(master_status).error();
    const Status slave_status = slave.validate();
    if (!slave_status) return std::move(slave_status).error();
    if (remap.output_width < 1U || remap.output_height < 1U ||
        remap.output_width > std::numeric_limits<std::size_t>::max() /
                                 remap.output_height ||
        remap.points.size() != remap.output_width * remap.output_height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "PanoRect CPU remap 的输出尺寸或点数不一致");
    }
    auto upper_allocated = platforms::host::Rgba16Buffer::allocate(
        remap.output_width, remap.output_height);
    if (!upper_allocated) return std::move(upper_allocated).error();
    auto lower_allocated = platforms::host::Rgba16Buffer::allocate(
        remap.output_width, remap.output_height);
    if (!lower_allocated) return std::move(lower_allocated).error();
    platforms::host::Rgba16WarpedPair output{
        std::move(upper_allocated).value(),
        std::move(lower_allocated).value()};
    parallelForRows(remap.output_height, [&](std::size_t begin,
                                             std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const std::size_t row_offset = y * remap.output_width;
            for (std::size_t x = 0U; x < remap.output_width; ++x) {
                const std::size_t index = row_offset + x;
                const PanoRectCpuRemapPoint& point = remap.points[index];
                std::uint16_t* upper =
                    output.upper.pixels.data() + index * kChannels;
                std::uint16_t* lower =
                    output.lower.pixels.data() + index * kChannels;
                if ((point.valid & kSlaveValid) != 0U) {
                    sampleRgba16Normalized(
                        slave, point.slave_u, point.slave_v, upper);
                    upper[3] = alphaToU16(point.slave_alpha);
                }
                if ((point.valid & kMasterValid) != 0U) {
                    sampleRgba16Normalized(
                        master, point.master_u, point.master_v, lower);
                    lower[3] = alphaToU16(point.master_alpha);
                }
            }
        }
    });
    return output;
}

Result<platforms::host::Rgba16WarpedPair> renderPanoRectCpuMeshRgba16(
    const EisDualCameraCpuMesh& mesh,
    const PanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    const platforms::host::Rgba16Span& master,
    const platforms::host::Rgba16Span& slave) {
    const Status master_status = master.validate();
    if (!master_status) return std::move(master_status).error();
    const Status slave_status = slave.validate();
    if (!slave_status) return std::move(slave_status).error();
    const Status mesh_status = validateMeshAndOutput(
        mesh, output_width, output_height);
    if (!mesh_status) return std::move(mesh_status).error();
    const Status mask_0_status = validateMask(
        masks.camera_0_master, "camera 0/master mask");
    if (!mask_0_status) return std::move(mask_0_status).error();
    const Status mask_1_status = validateMask(
        masks.camera_1_slave, "camera 1/slave mask");
    if (!mask_1_status) return std::move(mask_1_status).error();
    auto lookup = buildRasterLookup(
        mesh.width, mesh.height, output_width, output_height);
    if (!lookup) return std::move(lookup).error();

    auto upper_allocated = platforms::host::Rgba16Buffer::allocate(output_width, output_height);
    if (!upper_allocated) return std::move(upper_allocated).error();
    auto lower_allocated = platforms::host::Rgba16Buffer::allocate(output_width, output_height);
    if (!lower_allocated) return std::move(lower_allocated).error();
    platforms::host::Rgba16WarpedPair output{
        std::move(upper_allocated).value(),
        std::move(lower_allocated).value()};

    parallelForRows(output_height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const std::size_t row = lookup.value().y[y].cell;
            const float ty = lookup.value().y[y].fraction;
            const std::size_t row_offset = y * output_width;
            for (std::size_t x = 0U; x < output_width; ++x) {
                const std::size_t column = lookup.value().x[x].cell;
                const float tx = lookup.value().x[x].fraction;
                const PanoMeshTexCoord master_uv = interpolateTexcoord(
                    mesh.master, mesh.width, row, column, tx, ty);
                const PanoMeshTexCoord slave_uv = interpolateTexcoord(
                    mesh.slave, mesh.width, row, column, tx, ty);
                const std::size_t index = row_offset + x;
                std::uint16_t* upper =
                    output.upper.pixels.data() + index * kChannels;
                std::uint16_t* lower =
                    output.lower.pixels.data() + index * kChannels;
                if (slave_uv.u >= 0.0F && slave_uv.u <= 1.0F &&
                    slave_uv.v >= 0.0F && slave_uv.v <= 1.0F) {
                    sampleRgba16Normalized(
                        slave, slave_uv.u, slave_uv.v, upper);
                    upper[3] = alphaToU16(sampleMaskLinear(
                        masks.camera_1_slave, slave_uv.u, slave_uv.v));
                }
                if (master_uv.u >= 0.0F && master_uv.u <= 1.0F &&
                    master_uv.v >= 0.0F && master_uv.v <= 1.0F) {
                    sampleRgba16Normalized(
                        master, master_uv.u, master_uv.v, lower);
                    lower[3] = alphaToU16(sampleMaskLinear(
                        masks.camera_0_master, master_uv.u, master_uv.v));
                }
            }
        }
    });
    return output;
}

Result<platforms::host::Rgba16Buffer> renderEisCpuCylinderRgba16(
    const EisDualCameraCpuMesh& mesh,
    const platforms::host::Rgba16Span& color_texture_0_slave,
    const platforms::host::Rgba16Span& color_texture_1_master,
    const platforms::host::Rgba16Span& stitched_seam,
    std::size_t output_width,
    std::size_t output_height,
    const EisCpuCylinderOptions& options) {
    const Status texture_0_status = color_texture_0_slave.validate();
    if (!texture_0_status) return std::move(texture_0_status).error();
    const Status texture_1_status = color_texture_1_master.validate();
    if (!texture_1_status) return std::move(texture_1_status).error();
    const Status seam_status = stitched_seam.validate();
    if (!seam_status) return std::move(seam_status).error();
    const Status mesh_status = validateMeshAndOutput(
        mesh, output_width, output_height);
    if (!mesh_status) return std::move(mesh_status).error();
    if (!std::isfinite(options.stitch_width) ||
        !(options.stitch_width > 0.0F) ||
        options.stitch_width > 1.0F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "eisCylinderPass 的 stitch_width 必须位于 (0,1]");
    }
    if (stitched_seam.width != output_width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "eisCylinderPass 的 seam 宽度必须与输出宽度一致");
    }
    float texture_scale = 1.0F;
    const Status effect_status = validateCylinderEffectControl(
        options.effect_control, "eisCylinderPass", &texture_scale);
    if (!effect_status) return std::move(effect_status).error();

    auto lookup = buildRasterLookup(
        mesh.width, mesh.height, output_width, output_height);
    if (!lookup) return std::move(lookup).error();

    auto allocated = platforms::host::Rgba16Buffer::allocate(output_width, output_height);
    if (!allocated) return std::move(allocated).error();
    platforms::host::Rgba16Buffer output = std::move(allocated).value();
    const float half_stitch_width = options.stitch_width * 0.5F;
    const float lower_boundary = 0.5F - half_stitch_width;
    const float upper_boundary = 0.5F + half_stitch_width;
    (void)options.mesh_contains_intra_frame_stabilization;

    parallelForRows(output_height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const std::size_t row = lookup.value().y[y].cell;
            const float ty = lookup.value().y[y].fraction;
            for (std::size_t x = 0U; x < output_width; ++x) {
                const std::size_t column = lookup.value().x[x].cell;
                const float tx = lookup.value().x[x].fraction;
                // texCoord02 的网格属性与 clip-space 是同一个规则平面，
                // fragment 像素中心可直接写成该归一坐标。若再走 float
                // triangle 插值，lower/upper 恰落像素中心时会产生伪 ULP，
                // 与真实 rasterizer 的严格分支结果不一致。
                const PanoMeshTexCoord model{
                    (static_cast<float>(x) + 0.5F) /
                        static_cast<float>(output_width),
                    (static_cast<float>(y) + 0.5F) /
                        static_cast<float>(output_height),
                };
                std::uint16_t* destination =
                    output.pixels.data() +
                    (y * output_width + x) * kChannels;
                // Apple GPU 光栅子在这个 triangle-strip 上产生的
                // varying 比直接 CPU 重心插值低一个 16-bit 子像素级。
                // 真实 4x4 metallib oracle 在 raw 和 seam 两个分支都能
                // 观察到该差值，因此统一在采样 V 上保留。
                constexpr float kMetalRasterSubpixel = 1.0F / 65536.0F;

                if (model.v < lower_boundary) {
                    // framebuffer 顶部：colorTexture0 + texCoordinate01。
                    // 产品 Camera01 是 slave 的活动网格。
                    PanoMeshTexCoord uv = interpolateTexcoord(
                        mesh.slave, mesh.width, row, column, tx, ty);
                    uv.v -= kMetalRasterSubpixel;
                    uv = applyCylinderPadding(uv, texture_scale);
                    sampleRgba16CylinderShader(
                        color_texture_0_slave,
                        uv.u,
                        uv.v,
                        destination);
                } else if (model.v > upper_boundary) {
                    // framebuffer 底部：colorTexture1 + texCoordinate00。
                    // 产品 Camera00 是 master 的活动网格。
                    PanoMeshTexCoord uv = interpolateTexcoord(
                        mesh.master, mesh.width, row, column, tx, ty);
                    uv.v -= kMetalRasterSubpixel;
                    uv = applyCylinderPadding(uv, texture_scale);
                    sampleRgba16CylinderShader(
                        color_texture_1_master,
                        uv.u,
                        uv.v,
                        destination);
                } else {
                    // Metal 光栅插值在正好落到 seam texel 边界时从边界下侧
                    // 到达。真实 metallib 的 4x4 探针把 v=.75 量化到下一个
                    // 16-bit 子像素步，故在 CPU 侧显式保留这一级光栅精度。
                    const float exact_seam_v =
                        (model.v - 0.5F) / options.stitch_width + 0.5F;
                    // interior oracle 需要一个 16-bit 子像素补偿；但归一坐标
                    // 恰为 0/1 时 sampler clamp 会精确落在端点，不能把 0 推成
                    // 越界黑或把 1 错混入倒数第二行。
                    const float seam_v =
                        exact_seam_v > 0.0F && exact_seam_v < 1.0F
                        ? exact_seam_v - kMetalRasterSubpixel
                        : exact_seam_v;
                    sampleRgba16CylinderShader(
                        stitched_seam, model.u, seam_v, destination);
                }
            }
        }
    });
    return output;
}

namespace {

// ImageSpan 与 View 描述同一件事，只是一个带 ImageDescriptor、一个带
// PixelFormat。转换在这里做一次，而不是让公开签名泄漏内部类型。
View viewFromImageSpan(const platforms::host::ImageSpan& span) {
    View view;
    view.data = span.data;
    view.width = span.descriptor.width;
    view.height = span.descriptor.height;
    view.row_stride = span.rowStride;
    view.format = span.descriptor.channels;
    return view;
}

Result<platforms::host::Rgba16FloatBuffer> renderEisCpuCylinderRgba16FloatImpl(
    const EisDualCameraCpuMesh& mesh,
    const platforms::host::Rgba16FloatSpan& color_texture_0_slave,
    const platforms::host::Rgba16FloatSpan& color_texture_1_master,
    const View& stitched_seam_bgra8,
    std::size_t output_width,
    std::size_t output_height,
    const AiSepCpstPayload* cpst,
    const EisCpuCylinderOptions& options) {
    const Status texture_0_status = color_texture_0_slave.validate();
    if (!texture_0_status) return std::move(texture_0_status).error();
    const Status texture_1_status = color_texture_1_master.validate();
    if (!texture_1_status) return std::move(texture_1_status).error();
    const Status seam_status = stitched_seam_bgra8.validate();
    if (!seam_status) return std::move(seam_status).error();
    if (stitched_seam_bgra8.format != ChannelOrder::bgra) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "ordinary eisCylinderPass 的 AI seam 必须是 BGRA8Unorm");
    }
    const Status mesh_status = validateMeshAndOutput(
        mesh, output_width, output_height);
    if (!mesh_status) return std::move(mesh_status).error();
    if (!std::isfinite(options.stitch_width) ||
        !(options.stitch_width > 0.0F) ||
        options.stitch_width > 1.0F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "ordinary eisCylinderPass 的 stitch_width 必须位于 (0,1]");
    }

    float texture_scale = 1.0F;
    const Status effect_status = validateCylinderEffectControl(
        options.effect_control,
        "ordinary eisCylinderPass",
        &texture_scale);
    if (!effect_status) return std::move(effect_status).error();
    if (cpst != nullptr) {
        const Status cpst_status = cpst->validate();
        if (!cpst_status) return std::move(cpst_status).error();
        if (cpst->factor_width != stitched_seam_bgra8.width) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "ordinary cylinder CPST factor 宽度必须等于 seam 宽度");
        }
        if (color_texture_0_slave.height !=
            color_texture_1_master.height) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "ordinary cylinder CPST 要求两眼原图高度一致");
        }
        const std::size_t source_height = color_texture_0_slave.height;
        if (static_cast<std::size_t>(cpst->ext_alpha_h) > source_height ||
            static_cast<std::size_t>(cpst->edge_ext_alpha_h) >
                source_height) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "ordinary cylinder CPST alpha 高度超过原图高度");
        }
    }

    auto lookup = buildRasterLookup(
        mesh.width, mesh.height, output_width, output_height);
    if (!lookup) return std::move(lookup).error();

    auto allocated = platforms::host::Rgba16FloatBuffer::allocate(
        output_width, output_height);
    if (!allocated) return std::move(allocated).error();
    platforms::host::Rgba16FloatBuffer output = std::move(allocated).value();
    const float half_stitch_width = options.stitch_width * 0.5F;
    const float lower_boundary = 0.5F - half_stitch_width;
    const float upper_boundary = 0.5F + half_stitch_width;
    const float ext_alpha_ratio = cpst == nullptr ? 0.0F :
        static_cast<float>(cpst->ext_alpha_h) /
            static_cast<float>(color_texture_0_slave.height);
    const float edge_ext_alpha_ratio = cpst == nullptr ? 0.0F :
        static_cast<float>(cpst->edge_ext_alpha_h) /
            static_cast<float>(color_texture_0_slave.height);
    (void)options.mesh_contains_intra_frame_stabilization;

    parallelForRows(output_height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const std::size_t row = lookup.value().y[y].cell;
            const float ty = lookup.value().y[y].fraction;
            for (std::size_t x = 0U; x < output_width; ++x) {
                const std::size_t column = lookup.value().x[x].cell;
                const float tx = lookup.value().x[x].fraction;
                // 与 16UI 路径使用同一个 texCoord02 像素中心；raw/seam 分支
                // 与 CPST 分支必须读取同一 model.v，不能只给其中一条减 eps。
                const PanoMeshTexCoord model{
                    (static_cast<float>(x) + 0.5F) /
                        static_cast<float>(output_width),
                    (static_cast<float>(y) + 0.5F) /
                        static_cast<float>(output_height),
                };
                float sampled[kChannels]{};
                constexpr float kMetalRasterSubpixel = 1.0F / 65536.0F;

                if (model.v < lower_boundary) {
                    PanoMeshTexCoord uv = interpolateTexcoord(
                        mesh.slave, mesh.width, row, column, tx, ty);
                    uv.v -= kMetalRasterSubpixel;
                    uv = applyCylinderPadding(uv, texture_scale);
                    sampleRgba16FloatCylinderShader(
                        color_texture_0_slave,
                        uv.u,
                        uv.v,
                        sampled);
                } else if (model.v > upper_boundary) {
                    PanoMeshTexCoord uv = interpolateTexcoord(
                        mesh.master, mesh.width, row, column, tx, ty);
                    uv.v -= kMetalRasterSubpixel;
                    uv = applyCylinderPadding(uv, texture_scale);
                    sampleRgba16FloatCylinderShader(
                        color_texture_1_master,
                        uv.u,
                        uv.v,
                        sampled);
                } else {
                    const float exact_seam_v =
                        (model.v - 0.5F) / options.stitch_width + 0.5F;
                    const float seam_v =
                        exact_seam_v > 0.0F && exact_seam_v < 1.0F
                        ? exact_seam_v - kMetalRasterSubpixel
                        : exact_seam_v;
                    sampleBgra8Normalized(
                        stitched_seam_bgra8, model.u, seam_v, sampled);
                }

                // CPST 分支直接比较 texCoordinate02.y。边界探针确认像素中心
                // 正好等于 lower/upper 时严格区间不执行校正，因此这里不能
                // 套原图/seam 采样路径的 16-bit 子像素补偿。
                const float cpst_model_v = model.v;
                if (cpst != nullptr &&
                    cpst_model_v > upper_boundary &&
                    cpst_model_v < upper_boundary + ext_alpha_ratio) {
                    // AIR 的正 Y 侧：texture1 factor、texture2.R alpha；
                    // edge 对应 texture5 与 texture6.R。
                    const float alpha_position = 1.0F -
                        (cpst_model_v - upper_boundary) / ext_alpha_ratio;
                    const bool apply_edge = edge_ext_alpha_ratio > 0.0F &&
                        cpst_model_v <
                            upper_boundary + edge_ext_alpha_ratio;
                    const float edge_alpha_position = apply_edge
                        ? 1.0F - (cpst_model_v - upper_boundary) /
                            edge_ext_alpha_ratio
                        : 0.0F;
                    const DjiCylinderCpstChannels channels{
                        &cpst->y01,
                        &cpst->cr01,
                        &cpst->cb01,
                        &cpst->alpha00,
                        &cpst->edge_y_01,
                        &cpst->edge_cr_01,
                        &cpst->edge_cb_01,
                        &cpst->edge_alpha_00,
                    };
                    applyDjiCylinderCpstColorAdjust(
                        sampled,
                        model.u,
                        alpha_position,
                        channels,
                        apply_edge,
                        edge_alpha_position);
                } else if (cpst != nullptr &&
                           cpst_model_v >
                               lower_boundary - ext_alpha_ratio &&
                           cpst_model_v < lower_boundary) {
                    // AIR 的负 Y 侧：texture0 factor、texture2.G alpha；
                    // edge 对应 texture4 与 texture6.G。两侧 alpha 纹理的
                    // 横向方向不同，此处必须保留 shader 的 1-(v-start)/h。
                    const float alpha_position = 1.0F -
                        (cpst_model_v -
                         (lower_boundary - ext_alpha_ratio)) /
                            ext_alpha_ratio;
                    const bool apply_edge = edge_ext_alpha_ratio > 0.0F &&
                        cpst_model_v >
                            lower_boundary - edge_ext_alpha_ratio;
                    const float edge_alpha_position = apply_edge
                        ? 1.0F -
                            (cpst_model_v -
                             (lower_boundary - edge_ext_alpha_ratio)) /
                                edge_ext_alpha_ratio
                        : 0.0F;
                    const DjiCylinderCpstChannels channels{
                        &cpst->y00,
                        &cpst->cr00,
                        &cpst->cb00,
                        &cpst->alpha01,
                        &cpst->edge_y_00,
                        &cpst->edge_cr_00,
                        &cpst->edge_cb_00,
                        &cpst->edge_alpha_01,
                    };
                    applyDjiCylinderCpstColorAdjust(
                        sampled,
                        model.u,
                        alpha_position,
                        channels,
                        apply_edge,
                        edge_alpha_position);
                }
                std::uint16_t* destination = output.half_bits.data() +
                    (y * output_width + x) * kChannels;
                // fragment 在 float32 域返回，RGBA16Float attachment 最后收窄。
                writeRgba16Float(sampled, destination);
            }
        }
    });
    return output;
}

}  // namespace

// 公开签名收 `platforms::host::ImageSpan`，内部转成 `View`。
//
// 这两个重载的**声明**（pano_rect.hpp）一直写的是 ImageSpan，而定义写的是
// 内部的 `View`——两者从不匹配，于是公开 API 一直是一对未定义符号。没人发现是
// 因为没人调用过：`View` 声明在 `src/optical_flow_image.hpp` 里，外部根本
// 命不了这个名，而库内的调用者都直接用 View 版。名字级的符号审计查不出这种
// 情况——名字在、签名不在。第一个真正的调用者（host_compute.cpp）一链接就炸。
Result<platforms::host::Rgba16FloatBuffer> renderEisCpuCylinderRgba16Float(
    const EisDualCameraCpuMesh& mesh,
    const platforms::host::Rgba16FloatSpan& color_texture_0_slave,
    const platforms::host::Rgba16FloatSpan& color_texture_1_master,
    const platforms::host::ImageSpan& stitched_seam_bgra8,
    std::size_t output_width,
    std::size_t output_height,
    const EisCpuCylinderOptions& options) {
    return renderEisCpuCylinderRgba16FloatImpl(
        mesh,
        color_texture_0_slave,
        color_texture_1_master,
        viewFromImageSpan(stitched_seam_bgra8),
        output_width,
        output_height,
        nullptr,
        options);
}

Result<platforms::host::Rgba16FloatBuffer> renderEisCpuCylinderRgba16Float(
    const EisDualCameraCpuMesh& mesh,
    const platforms::host::Rgba16FloatSpan& color_texture_0_slave,
    const platforms::host::Rgba16FloatSpan& color_texture_1_master,
    const platforms::host::ImageSpan& stitched_seam_bgra8,
    std::size_t output_width,
    std::size_t output_height,
    const AiSepCpstPayload& cpst,
    const EisCpuCylinderOptions& options) {
    return renderEisCpuCylinderRgba16FloatImpl(
        mesh,
        color_texture_0_slave,
        color_texture_1_master,
        viewFromImageSpan(stitched_seam_bgra8),
        output_width,
        output_height,
        &cpst,
        options);
}



Status validateCpstAlphaHeights(std::int32_t extAlphaHeight,
                                std::int32_t edgeExtAlphaHeight,
                                std::size_t cpstSourceHeight) {
    if (cpstSourceHeight == 0U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "CPST 源图高度不能为零");
    }
    if (extAlphaHeight < 0 || edgeExtAlphaHeight < 0 ||
        static_cast<std::size_t>(extAlphaHeight) > cpstSourceHeight ||
        static_cast<std::size_t>(edgeExtAlphaHeight) > cpstSourceHeight) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "CPST alpha 高度超出源图高度");
    }
    return success();
}

}  // namespace pano::recipes::studio1211
