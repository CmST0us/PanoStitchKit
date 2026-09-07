#include "panostitchkit/metal_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)
#include <dlfcn.h>
#endif

namespace panostitchkit {
#if defined(__APPLE__) && defined(__aarch64__)
void* createSourceGlobalRotationLibrary(void*, std::string&);
#endif
namespace {

bool isFiniteNonDegenerate(
    const DjiEisGlobalRotation3& rotation) noexcept {
    for (float value : rotation.values) {
        if (!std::isfinite(value)) return false;
    }
    const auto& m = rotation.values;
    const float determinant =
        m[0] * (m[4] * m[8] - m[5] * m[7]) -
        m[1] * (m[3] * m[8] - m[5] * m[6]) +
        m[2] * (m[3] * m[7] - m[4] * m[6]);
    return std::isfinite(determinant) &&
           std::abs(determinant) > 1.0e-8F;
}

Status validateGlobalRotationDimensions(
    std::size_t input_width,
    std::size_t input_height,
    const DjiEisGlobalRotation3& rotation,
    std::size_t& output_width,
    std::size_t& output_height);

Status validateGlobalRotationArguments(
    ConstRgba16FloatImageView input,
    const DjiEisGlobalRotation3& rotation,
    std::size_t& output_width,
    std::size_t& output_height) {
    const Status input_status = input.validate();
    if (!input_status) return input_status;
    return validateGlobalRotationDimensions(
        input.width,
        input.height,
        rotation,
        output_width,
        output_height);
}

Status validateGlobalRotationDimensions(
    std::size_t input_width,
    std::size_t input_height,
    const DjiEisGlobalRotation3& rotation,
    std::size_t& output_width,
    std::size_t& output_height) {
    if (!isFiniteNonDegenerate(rotation)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal 全局旋转矩阵包含非有限值或已经退化");
    }
    if (output_width == 0U) output_width = input_width;
    if (output_height == 0U) output_height = input_height;
    constexpr std::size_t kMaximumKernelDimension =
        static_cast<std::size_t>(
            std::numeric_limits<std::uint32_t>::max());
    if (input_width == 0U || input_height == 0U ||
        input_width > kMaximumKernelDimension ||
        input_height > kMaximumKernelDimension ||
        output_width > kMaximumKernelDimension ||
        output_height > kMaximumKernelDimension) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "Metal 全局旋转尺寸超过 kernel 的 uint32 表示范围");
    }
    return Status::success();
}

Status validateMetalMesh(const DjiEisDualCameraCpuMesh& mesh,
                         std::size_t output_width,
                         std::size_t output_height) {
    if (mesh.width < 2U || mesh.height < 2U ||
        mesh.width > std::numeric_limits<std::size_t>::max() / mesh.height ||
        mesh.master.size() != mesh.width * mesh.height ||
        mesh.slave.size() != mesh.width * mesh.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal mesh 的尺寸或两眼 UV 数量不一致");
    }
    constexpr std::size_t kMaximumDimension =
        static_cast<std::size_t>(
            std::numeric_limits<std::uint32_t>::max());
    if (output_width == 0U || output_height == 0U ||
        output_width > kMaximumDimension || output_height > kMaximumDimension ||
        output_width > std::numeric_limits<std::size_t>::max() /
                           output_height) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "Metal mesh 输出尺寸为空、溢出或超过 uint32 范围");
    }
    return Status::success();
}

Status validateMetalMask(const DjiPanoRectSrgbMask& mask,
                         const char* label) {
    if (mask.width == 0U || mask.height == 0U ||
        mask.width > std::numeric_limits<std::size_t>::max() / mask.height ||
        mask.encoded_red.size() != mask.width * mask.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string(label) + " 的尺寸或 sRGB 码值数量不一致");
    }
    return Status::success();
}

Status validateMetalNativeFrame(
    const MetalRgba16FloatFrame& frame,
    MetalRgba16FloatTextureUsage required_usage,
    const char* label) {
    if (!frame.valid() || frame.width() == 0U || frame.height() == 0U ||
        frame.deviceIdentity() == 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string(label) + " 不是有效的 GPU-native frame");
    }
    if (frame.pixelFormat() !=
        MetalRgba16FloatPixelFormat::rgba16_float) {
        return Status::error(
            ErrorCode::invalid_format,
            std::string(label) + " 必须是 RGBA16Float");
    }
    if (!hasMetalRgba16FloatTextureUsage(frame.usage(), required_usage)) {
        return Status::error(
            ErrorCode::invalid_format,
            std::string(label) + " 缺少要求的 Metal texture usage");
    }
    return Status::success();
}

Status validateMetalNativeBgraFrame(
    const MetalBgra8UnormFrame& frame,
    MetalBgra8UnormTextureUsage required_usage,
    const char* label) {
    if (!frame.valid() || frame.width() == 0U || frame.height() == 0U ||
        frame.deviceIdentity() == 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            std::string(label) + " 不是有效的 GPU-native BGRA frame");
    }
    if (frame.pixelFormat() != MetalBgra8UnormPixelFormat::bgra8_unorm) {
        return Status::error(
            ErrorCode::invalid_format,
            std::string(label) + " 必须是 BGRA8Unorm");
    }
    if (!hasMetalBgra8UnormTextureUsage(frame.usage(), required_usage)) {
        return Status::error(
            ErrorCode::invalid_format,
            std::string(label) + " 缺少要求的 Metal texture usage");
    }
    return Status::success();
}

Status validateMetalCylinderEffectControl(
    const DjiEisCpuCylinderEffectControl& control,
    float& texture_scale) {
    if (control.texture_height < 0 || control.padding < 0) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal Cylinder EffectControl 不接受负高度或 padding");
    }
    if (control.padding == 0) {
        texture_scale = 1.0F;
        return Status::success();
    }
    if (control.texture_height <= 0 ||
        static_cast<std::int64_t>(control.padding) * 2LL >=
            static_cast<std::int64_t>(control.texture_height)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal Cylinder padding 必须满足 texture_height > 2*padding");
    }
    texture_scale = 1.0F -
        static_cast<float>(control.padding) * 2.0F /
            static_cast<float>(control.texture_height);
    if (!std::isfinite(texture_scale) || !(texture_scale > 0.0F)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal Cylinder padding 缩放无效");
    }
    return Status::success();
}

Status validateMetalCpstCylinderMetadata(
    const DjiEisDualCameraCpuMesh& mesh,
    std::size_t slave_height,
    std::size_t master_height,
    std::size_t seam_width,
    std::size_t output_width,
    std::size_t output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisCpuCylinderOptions& options,
    float& texture_scale) {
    const Status mesh_status = validateMetalMesh(
        mesh, output_width, output_height);
    if (!mesh_status) return mesh_status;
    if (!std::isfinite(options.stitch_width) ||
        !(options.stitch_width > 0.0F) || options.stitch_width > 1.0F) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal ordinary Cylinder 的 stitch_width 必须位于 (0,1]");
    }
    // Native 1.2.11 can render a 7680-wide seam into a 3840x2160
    // intermediate target. CPST tracks seam geometry, not target geometry.
    if (seam_width == 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal ordinary Cylinder 的 seam 宽度必须非零");
    }
    const Status effect_status = validateMetalCylinderEffectControl(
        options.effect_control, texture_scale);
    if (!effect_status) return effect_status;

    // colorAdjust=1 是公开 CPST 入口的唯一语义。完整 payload 未通过校验时，
    // 调用方必须在触及任何 Metal 资源和输出分配前失败。
    const Status cpst_status = cpst.validate();
    if (!cpst_status) return cpst_status;
    if (cpst.factor_width != seam_width) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal ordinary Cylinder 的 CPST factor 宽度必须等于 seam 宽度");
    }
    if (slave_height == 0U || slave_height != master_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal ordinary Cylinder 的 CPST 要求两眼原图高度一致");
    }
    if (static_cast<std::size_t>(cpst.ext_alpha_h) > slave_height ||
        static_cast<std::size_t>(cpst.edge_ext_alpha_h) > slave_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal ordinary Cylinder 的 CPST alpha 高度超过原图高度");
    }
    return Status::success();
}

Status validateMetalCpstCylinderDimensions(
    const DjiEisDualCameraCpuMesh& mesh,
    std::size_t slave_height,
    std::size_t master_height,
    ConstImageView seam,
    std::size_t output_width,
    std::size_t output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisCpuCylinderOptions& options,
    float& texture_scale) {
    const Status seam_status = seam.validate();
    if (!seam_status) return seam_status;
    if (seam.format != PixelFormat::bgra8) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal ordinary Cylinder 的 AI seam 必须是 BGRA8Unorm");
    }
    return validateMetalCpstCylinderMetadata(
        mesh,
        slave_height,
        master_height,
        seam.width,
        output_width,
        output_height,
        cpst,
        options,
        texture_scale);
}

Status validateMetalCpstCylinderArguments(
    const DjiEisDualCameraCpuMesh& mesh,
    ConstRgba16FloatImageView slave,
    ConstRgba16FloatImageView master,
    ConstImageView seam,
    std::size_t output_width,
    std::size_t output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisCpuCylinderOptions& options,
    float& texture_scale) {
    const Status slave_status = slave.validate();
    if (!slave_status) return slave_status;
    const Status master_status = master.validate();
    if (!master_status) return master_status;
    return validateMetalCpstCylinderDimensions(
        mesh,
        slave.height,
        master.height,
        seam,
        output_width,
        output_height,
        cpst,
        options,
        texture_scale);
}

#if defined(__APPLE__) && defined(__aarch64__)

constexpr std::size_t kMtlPixelFormatRgba16Float = 115U;
constexpr std::size_t kMtlPixelFormatBgra8Unorm = 80U;
constexpr std::size_t kMtlPixelFormatBgra8UnormSrgb = 81U;
constexpr std::size_t kMtlPixelFormatRg32Float = 105U;
constexpr std::size_t kMtlPixelFormatRgba32Float = 125U;
constexpr std::size_t kMtlTextureUsageShaderRead = 1U;
constexpr std::size_t kMtlTextureUsageShaderWrite = 2U;
constexpr std::size_t kMtlTextureUsageRenderTarget = 4U;
constexpr std::size_t kMtlStorageModeShared = 0U;
constexpr std::size_t kMtlStorageModePrivate = 2U;
constexpr std::size_t kMtlCommandBufferStatusCompleted = 4U;
constexpr std::size_t kMtlLoadActionDontCare = 0U;
constexpr std::size_t kMtlStoreActionStore = 1U;
constexpr std::size_t kMtlPrimitiveTypeTriangleStrip = 4U;
constexpr std::size_t kMtlIndexTypeUInt32 = 1U;
constexpr const char* kGlobalRotationPipelineName =
    "panostitchkit_global_rotation_rgba16f";
constexpr const char* kPanoRectPipelineName =
    "panostitchkit.pano_rect_bgra8_rows";
constexpr const char* kPanoRectVertexName =
    "panostitchkit_pano_rect_vertex";
constexpr const char* kPanoRectFragmentName =
    "panostitchkit_pano_rect_fragment";
constexpr const char* kCpstCylinderPipelineName =
    "panostitchkit.cpst_cylinder_rgba16f";
constexpr const char* kCylinderVertexName =
    "panostitchkit_cylinder_vertex";
constexpr const char* kCpstCylinderFragmentName =
    "panostitchkit_cpst_cylinder_fragment";

// 这份 library 是自有 GPU 后端的统一扩展点。新增 PanoRect、Cylinder 或
// remap kernel 时继续放入同一 source，使每个 Session 只承担一次运行期编译。
constexpr const char* kPanostitchKitMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct PanoRectRasterData {
    float4 position [[position]];
    float2 master_uv;
    float2 slave_uv;
};

vertex PanoRectRasterData panostitchkit_pano_rect_vertex(
    device const float4* positions [[buffer(0)]],
    device const float2* master_uv [[buffer(1)]],
    device const float2* slave_uv [[buffer(2)]],
    uint vertex_id [[vertex_id]]) {
    PanoRectRasterData output;
    output.position = positions[vertex_id];
    output.master_uv = master_uv[vertex_id];
    output.slave_uv = slave_uv[vertex_id];
    return output;
}

struct PanoRectMrtOutput {
    float4 upper [[color(0)]];
    float4 lower [[color(1)]];
};

inline bool panostitchkit_valid_uv(float2 uv) {
    return all(isfinite(uv)) &&
           all(uv >= float2(0.0f)) && all(uv <= float2(1.0f));
}

fragment PanoRectMrtOutput panostitchkit_pano_rect_fragment(
    PanoRectRasterData input [[stage_in]],
    texture2d<half, access::sample> master [[texture(0)]],
    texture2d<half, access::sample> slave [[texture(1)]],
    texture2d<half, access::sample> master_mask [[texture(2)]],
    texture2d<half, access::sample> slave_mask [[texture(3)]],
    constant int2& effect_control [[buffer(0)]]) {
    constexpr sampler linear_clamp_sampler(
        coord::normalized, address::clamp_to_edge, filter::linear);
    // Preserve the native padding-coordinate round trip even for zero padding.
    // (uv - .5) + .5 has observable sampling rounding on real P010 frames.
    const float scale = 1.0f - float(effect_control.y) * 2.0f / float(effect_control.x);
    const float2 master_uv = (input.master_uv - .5f) / scale + .5f;
    const float2 slave_uv = (input.slave_uv - .5f) / scale + .5f;
    PanoRectMrtOutput output;
    output.upper = float4(0.0f);
    output.lower = float4(0.0f);
    if (panostitchkit_valid_uv(slave_uv)) {
        const half4 raw = slave.sample(linear_clamp_sampler, slave_uv);
        const half alpha =
            slave_mask.sample(linear_clamp_sampler, slave_uv).r;
        output.upper = float4(float3(raw.rgb), float(alpha));
    }
    if (panostitchkit_valid_uv(master_uv)) {
        const half4 raw = master.sample(linear_clamp_sampler, master_uv);
        const half alpha =
            master_mask.sample(linear_clamp_sampler, master_uv).r;
        output.lower = float4(float3(raw.rgb), float(alpha));
    }
    return output;
}

struct CylinderRasterData {
    float4 position [[position]];
    // Native Cylinder interpolates model position separately from model UV.
    // Replacing (position.x + 1) / 2 with UV.x changes CPST sampling on dense grids.
    float3 model_position;
    float2 master_uv;
    float2 slave_uv;
    float2 model_uv;
};

vertex CylinderRasterData panostitchkit_cylinder_vertex(
    device const float4* positions [[buffer(0)]],
    device const float2* master_uv [[buffer(1)]],
    device const float2* slave_uv [[buffer(2)]],
    device const float2* model_uv [[buffer(3)]],
    uint vertex_id [[vertex_id]]) {
    CylinderRasterData output;
    output.position = positions[vertex_id];
    output.model_position = positions[vertex_id].xyz;
    output.master_uv = master_uv[vertex_id];
    output.slave_uv = slave_uv[vertex_id];
    output.model_uv = model_uv[vertex_id];
    return output;
}

struct CpstCylinderParams {
    float stitch_width;
    float texture_scale;
    float ext_alpha_ratio;
    float edge_ext_alpha_ratio;
};

inline float4 panostitchkit_apply_cpst(
    float4 color,
    float posx,
    float alpha_position,
    texture2d<float, access::sample> factor_texture,
    texture2d<float, access::sample> alpha_texture,
    uint alpha_channel,
    bool apply_edge,
    float edge_alpha_position,
    texture2d<float, access::sample> edge_factor_texture,
    texture2d<float, access::sample> edge_alpha_texture,
    uint edge_alpha_channel,
    sampler linear_clamp_sampler) {
    constexpr float3 luma = float3(
        0.29899999499320984f,
        0.5870000123977661f,
        0.11400000005960464f);
    constexpr float cr100_scale = 71.30000305175781f;
    constexpr float cb100_scale = 56.400001525878906f;
    constexpr float cr_scale = 0.71299999952316284f;
    constexpr float cb_scale = 0.56400001049041748f;
    constexpr float hundred_inverse = 0.009999999776482582f;
    constexpr float red_from_cr = 1.4025245904922485f;
    constexpr float blue_from_cb = 1.7730495929718018f;
    constexpr float green_inverse = 1.7035775184631348f;

    const float3 original = color.rgb;
    const float luminance = dot(original, luma);
    const float y100 = luminance * 100.0f;
    const float cr100 =
        (original.r - luminance) * cr100_scale + 50.0f;
    const float cb100 =
        (original.b - luminance) * cb100_scale + 50.0f;
    const float3 factor = factor_texture.sample(
        linear_clamp_sampler, float2(posx, 0.5f)).rgb;
    const float corrected_y = min(y100 * factor.r, 100.0f) *
        hundred_inverse;
    const float corrected_cr = min(cr100 * factor.g, 100.0f);
    const float corrected_cb = min(cb100 * factor.b, 100.0f);
    const float corrected_red = corrected_y - 0.70126229524612427f +
        corrected_cr * 0.014025245793163776f;
    const float corrected_blue = corrected_y - 0.88652479648590088f +
        corrected_cb * 0.017730494961142540f;
    const float corrected_green =
        (corrected_y - corrected_red * luma.r -
         corrected_blue * luma.b) * green_inverse;
    const float alpha = alpha_texture.sample(
        linear_clamp_sampler, float2(alpha_position, 0.5f))[alpha_channel];
    // Preserve the native AIR mix intrinsic, including its rounding behavior.
    color.rgb = mix(
        original,
        float3(corrected_red, corrected_green, corrected_blue),
        float3(alpha));
    if (!apply_edge) return color;

    const float edge_alpha = edge_alpha_texture.sample(
        linear_clamp_sampler,
        float2(edge_alpha_position, 0.5f))[edge_alpha_channel];
    const float edge_luminance = dot(color.rgb, luma);
    const float edge_cr =
        (color.r - edge_luminance) * cr_scale + 0.5f;
    const float edge_cb =
        (color.b - edge_luminance) * cb_scale + 0.5f;
    const float3 edge_factor = edge_factor_texture.sample(
        linear_clamp_sampler, float2(posx, 0.5f)).rgb;
    const float adjusted_y = clamp(
        edge_luminance + edge_factor.r * edge_alpha, 0.0f, 1.0f);
    const float adjusted_cr = clamp(
        edge_cr + edge_factor.g * edge_alpha, 0.0f, 1.0f);
    const float adjusted_cb = clamp(
        edge_cb + edge_factor.b * edge_alpha, 0.0f, 1.0f);
    const float red = adjusted_y +
        (adjusted_cr - 0.5f) * red_from_cr;
    const float blue = adjusted_y +
        (adjusted_cb - 0.5f) * blue_from_cb;
    const float green =
        (adjusted_y - red * luma.r - blue * luma.b) * green_inverse;
    color.rgb = clamp(float3(red, green, blue), 0.0f, 1.0f);
    return color;
}

fragment float4 panostitchkit_cpst_cylinder_fragment(
    CylinderRasterData input [[stage_in]],
    texture2d<half, access::sample> slave [[texture(0)]],
    texture2d<half, access::sample> master [[texture(1)]],
    texture2d<half, access::sample> seam [[texture(2)]],
    texture2d<float, access::sample> factor00 [[texture(3)]],
    texture2d<float, access::sample> factor01 [[texture(4)]],
    texture2d<float, access::sample> alpha [[texture(5)]],
    texture2d<float, access::sample> mean_gray [[texture(6)]],
    texture2d<float, access::sample> edge_factor00 [[texture(7)]],
    texture2d<float, access::sample> edge_factor01 [[texture(8)]],
    texture2d<float, access::sample> edge_alpha [[texture(9)]],
    constant CpstCylinderParams& params [[buffer(0)]]) {
    constexpr sampler linear_clamp_sampler(
        coord::normalized, address::clamp_to_edge, filter::linear);
    const float lower = 0.5f - params.stitch_width * 0.5f;
    const float upper = 0.5f + params.stitch_width * 0.5f;
    const float model_v = input.model_uv.y;
    float4 color;
    if (model_v < lower) {
        const float2 uv =
            (input.slave_uv - 0.5f) / params.texture_scale + 0.5f;
        color = panostitchkit_valid_uv(uv)
            ? float4(slave.sample(linear_clamp_sampler, uv))
            : float4(0.0f, 0.0f, 0.0f, 1.0f);
    } else if (model_v > upper) {
        const float2 uv =
            (input.master_uv - 0.5f) / params.texture_scale + 0.5f;
        color = panostitchkit_valid_uv(uv)
            ? float4(master.sample(linear_clamp_sampler, uv))
            : float4(0.0f, 0.0f, 0.0f, 1.0f);
    } else {
        const float seam_v =
            (model_v - 0.5f) / params.stitch_width + 0.5f;
        const float2 uv = float2(input.model_uv.x, seam_v);
        color = panostitchkit_valid_uv(uv)
            ? float4(seam.sample(linear_clamp_sampler, uv))
            : float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    // mean-gray 是正式 texture 3，但该 fragment 不读取；保持绑定槽位，
    // payload 仍在 Host 侧完整校验和上传。
    (void)mean_gray;
    if (params.ext_alpha_ratio > 0.0f &&
        model_v > upper &&
        model_v < upper + params.ext_alpha_ratio) {
        const float alpha_position = 1.0f -
            (model_v - upper) / params.ext_alpha_ratio;
        const bool apply_edge = params.edge_ext_alpha_ratio > 0.0f &&
            model_v < upper + params.edge_ext_alpha_ratio;
        const float edge_position = apply_edge
            ? 1.0f - (model_v - upper) /
                params.edge_ext_alpha_ratio
            : 0.0f;
        color = panostitchkit_apply_cpst(
            color, (input.model_position.x + 1.0f) * 0.5f, alpha_position,
            factor01, alpha, 0u, apply_edge, edge_position,
            edge_factor01, edge_alpha, 0u, linear_clamp_sampler);
    } else if (params.ext_alpha_ratio > 0.0f &&
               model_v > lower - params.ext_alpha_ratio &&
               model_v < lower) {
        const float alpha_position = 1.0f -
            (model_v - (lower - params.ext_alpha_ratio)) /
                params.ext_alpha_ratio;
        const bool apply_edge = params.edge_ext_alpha_ratio > 0.0f &&
            model_v > lower - params.edge_ext_alpha_ratio;
        const float edge_position = apply_edge
            ? 1.0f -
                (model_v - (lower - params.edge_ext_alpha_ratio)) /
                    params.edge_ext_alpha_ratio
            : 0.0f;
        color = panostitchkit_apply_cpst(
            color, (input.model_position.x + 1.0f) * 0.5f, alpha_position,
            factor00, alpha, 1u, apply_edge, edge_position,
            edge_factor00, edge_alpha, 1u, linear_clamp_sampler);
    }
    return color;
}
)METAL";

struct MtlOrigin {
    std::size_t x;
    std::size_t y;
    std::size_t z;
};

struct MtlSize {
    std::size_t width;
    std::size_t height;
    std::size_t depth;
};

struct MtlRegion {
    MtlOrigin origin;
    MtlSize size;
};

struct MtlViewport {
    double origin_x;
    double origin_y;
    double width;
    double height;
    double near_z;
    double far_z;
};

struct CpstCylinderParams {
    float stitch_width;
    float texture_scale;
    float ext_alpha_ratio;
    float edge_ext_alpha_ratio;
};

static_assert(sizeof(MtlOrigin) == 3U * sizeof(std::size_t));
static_assert(sizeof(MtlSize) == 3U * sizeof(std::size_t));
static_assert(sizeof(MtlRegion) == 6U * sizeof(std::size_t));
static_assert(sizeof(MtlViewport) == 6U * sizeof(double));
static_assert(sizeof(CpstCylinderParams) == 16U);

class ObjcRuntime {
public:
    using GetClass = void* (*)(const char*);
    using RegisterSelector = void* (*)(const char*);
    using MessageSend = void (*)();
    using MetalCreateDevice = void* (*)();

    Status resolve(void* metal_handle) {
        get_class_ = reinterpret_cast<GetClass>(
            dlsym(RTLD_DEFAULT, "objc_getClass"));
        register_selector_ = reinterpret_cast<RegisterSelector>(
            dlsym(RTLD_DEFAULT, "sel_registerName"));
        message_send_ = reinterpret_cast<MessageSend>(
            dlsym(RTLD_DEFAULT, "objc_msgSend"));
        create_device_ = reinterpret_cast<MetalCreateDevice>(
            dlsym(metal_handle, "MTLCreateSystemDefaultDevice"));
        if (get_class_ == nullptr || register_selector_ == nullptr ||
            message_send_ == nullptr || create_device_ == nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "当前进程无法解析 Objective-C/Metal runtime ABI");
        }
        return Status::success();
    }

    void* objectClass(const char* name) const noexcept {
        return get_class_ != nullptr ? get_class_(name) : nullptr;
    }

    void* selector(const char* name) const noexcept {
        return register_selector_ != nullptr ? register_selector_(name)
                                             : nullptr;
    }

    void* createDevice() const noexcept {
        return create_device_ != nullptr ? create_device_() : nullptr;
    }

    template <typename Return, typename... Args>
    Return send(void* object, const char* name, Args... args) const {
        using Function = Return (*)(void*, void*, Args...);
        const auto function = reinterpret_cast<Function>(message_send_);
        return function(object, selector(name), args...);
    }

private:
    GetClass get_class_ = nullptr;
    RegisterSelector register_selector_ = nullptr;
    MessageSend message_send_ = nullptr;
    MetalCreateDevice create_device_ = nullptr;
};

class AutoreleasePool {
public:
    explicit AutoreleasePool(const ObjcRuntime& runtime) : runtime_(runtime) {
        void* pool_class = runtime_.objectClass("NSAutoreleasePool");
        if (pool_class != nullptr) {
            void* allocated = runtime_.send<void*>(pool_class, "alloc");
            pool_ = runtime_.send<void*>(allocated, "init");
        }
    }

    ~AutoreleasePool() {
        if (pool_ != nullptr) runtime_.send<void>(pool_, "release");
    }

    AutoreleasePool(const AutoreleasePool&) = delete;
    AutoreleasePool& operator=(const AutoreleasePool&) = delete;

private:
    const ObjcRuntime& runtime_;
    void* pool_ = nullptr;
};

class RetainedMetalObject {
public:
    explicit RetainedMetalObject(const ObjcRuntime& runtime)
        : runtime_(runtime) {}

    ~RetainedMetalObject() { reset(); }

    RetainedMetalObject(const RetainedMetalObject&) = delete;
    RetainedMetalObject& operator=(const RetainedMetalObject&) = delete;

    void reset(void* object = nullptr) noexcept {
        if (object_ != nullptr) runtime_.send<void>(object_, "release");
        object_ = object;
    }

    void* get() const noexcept { return object_; }

private:
    const ObjcRuntime& runtime_;
    void* object_ = nullptr;
};

std::string objectiveCString(const ObjcRuntime& runtime,
                             void* string_object) {
    if (string_object == nullptr) return {};
    const char* utf8 =
        runtime.send<const char*>(string_object, "UTF8String");
    return utf8 != nullptr ? std::string(utf8) : std::string{};
}

std::string errorDescription(const ObjcRuntime& runtime, void* error) {
    if (error == nullptr) return "Metal 未返回详细错误";
    void* description =
        runtime.send<void*>(error, "localizedDescription");
    const std::string text = objectiveCString(runtime, description);
    return text.empty() ? "Metal 未返回可读错误" : text;
}

Status dynamicLibraryError(const char* label) {
    const char* detail = dlerror();
    return Status::error(
        ErrorCode::unsupported,
        std::string("无法加载 ") + label + ": " +
            (detail != nullptr ? detail : "未知 dyld 错误"));
}

#endif

}  // namespace

class MetalGpuSession::Impl {
    std::size_t native_bgra_capacity_ = 3U;
public:
    ~Impl() { reset(); }

    Status initialize() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ == MetalGpuSessionState::ready) {
            return Status::success();
        }
        releaseResourcesUnlocked();
#if defined(__APPLE__) && defined(__aarch64__)
        foundation_handle_ = dlopen(
            "/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation",
            RTLD_NOW | RTLD_LOCAL);
        if (foundation_handle_ == nullptr) {
            return failInitializationUnlocked(
                dynamicLibraryError("Foundation.framework"));
        }
        metal_handle_ = dlopen(
            "/System/Library/Frameworks/Metal.framework/Versions/A/Metal",
            RTLD_NOW | RTLD_LOCAL);
        if (metal_handle_ == nullptr) {
            return failInitializationUnlocked(
                dynamicLibraryError("Metal.framework"));
        }
        const Status runtime_status = runtime_.resolve(metal_handle_);
        if (!runtime_status) {
            return failInitializationUnlocked(runtime_status);
        }

        // 错误清理必须发生在 autorelease pool 和局部 retained object 析构
        // 之后；否则先 dlclose Metal/Foundation 会让它们的 release 失去 ABI。
        const Status metal_setup_status = [this]() -> Status {
            AutoreleasePool pool(runtime_);
            device_ = runtime_.createDevice();
            if (device_ == nullptr) {
                return Status::error(
                    ErrorCode::unsupported,
                    "系统没有可用的 Metal GPU 设备");
            }
            command_queue_ =
                runtime_.send<void*>(device_, "newCommandQueue");
            if (command_queue_ == nullptr) {
                return Status::error(
                    ErrorCode::unsupported,
                    "Metal 设备无法创建 command queue");
            }

            void* device_name = runtime_.send<void*>(device_, "name");
            device_name_ = objectiveCString(runtime_, device_name);

            void* ns_string_class = runtime_.objectClass("NSString");
            void* compile_options_class =
                runtime_.objectClass("MTLCompileOptions");
            if (ns_string_class == nullptr ||
                compile_options_class == nullptr) {
                return Status::error(
                    ErrorCode::unsupported,
                    "Metal 运行期缺少 NSString 或 MTLCompileOptions");
            }
            void* source = runtime_.send<void*>(
                ns_string_class,
                "stringWithUTF8String:",
                kPanostitchKitMetalSource);
            if (source == nullptr) {
                return Status::error(
                    ErrorCode::invalid_format,
                    "无法建立 PanoStitchKit MSL source 字符串");
            }

            RetainedMetalObject compile_options(runtime_);
            void* allocated_options =
                runtime_.send<void*>(compile_options_class, "alloc");
            compile_options.reset(
                runtime_.send<void*>(allocated_options, "init"));
            if (compile_options.get() == nullptr) {
                return Status::error(
                    ErrorCode::unsupported,
                    "无法创建 Metal 编译选项");
            }
            runtime_.send<void>(compile_options.get(),
                                "setFastMathEnabled:",
                                static_cast<signed char>(1));
            void* compile_error = nullptr;
            library_ = runtime_.send<void*>(
                device_,
                "newLibraryWithSource:options:error:",
                source,
                compile_options.get(),
                &compile_error);
            if (library_ == nullptr) {
                return Status::error(
                    ErrorCode::invalid_format,
                    "PanoStitchKit MSL 运行期编译失败: " +
                        errorDescription(runtime_, compile_error));
            }

            void* pipeline = nullptr;
            std::string air_error;
            RetainedMetalObject global_library(runtime_);
            global_library.reset(createSourceGlobalRotationLibrary(device_, air_error));
            if (!global_library.get()) return Status::error(ErrorCode::invalid_format, air_error);
            Status status = renderPipelineForUnlocked(
                kGlobalRotationPipelineName, "psk_global_rotation_vertex",
                "psk_global_rotation_fragment", {kMtlPixelFormatRgba16Float},
                pipeline, global_library.get());
            if (!status) return status;
            status = renderPipelineForUnlocked(
                kPanoRectPipelineName,
                kPanoRectVertexName,
                kPanoRectFragmentName,
                {kMtlPixelFormatBgra8Unorm,
                 kMtlPixelFormatBgra8Unorm},
                pipeline);
            if (!status) return status;
            return renderPipelineForUnlocked(
                kCpstCylinderPipelineName,
                kCylinderVertexName,
                kCpstCylinderFragmentName,
                {kMtlPixelFormatRgba16Float},
                pipeline);
        }();
        if (!metal_setup_status) {
            return failInitializationUnlocked(metal_setup_status);
        }
        state_ = MetalGpuSessionState::ready;
        return Status::success();
#else
        state_ = MetalGpuSessionState::initialization_failed;
        return Status::error(
            ErrorCode::unsupported,
            "PanoStitchKit Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

    Status setNativeBgraPoolCapacity(std::size_t capacity) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (capacity != 3U && capacity != 4U)
            return Status::error(ErrorCode::invalid_argument, "BGRA pool capacity must be 3 or 4");
        if (state_ != MetalGpuSessionState::uninitialized)
            return Status::error(ErrorCode::invalid_argument, "Configure BGRA pool before initialize or after reset");
        native_bgra_capacity_ = capacity;
        return Status::success();
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        releaseResourcesUnlocked();
        state_ = MetalGpuSessionState::uninitialized;
    }

    void trimTextureCache() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
#if defined(__APPLE__) && defined(__aarch64__)
        releaseTextureCacheUnlocked(true);
#endif
    }

    void trimBufferCache() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
#if defined(__APPLE__) && defined(__aarch64__)
        releaseBufferCacheUnlocked();
#endif
    }

    MetalGpuSessionState state() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return state_;
    }

    std::string deviceName() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return device_name_;
    }

    std::size_t cachedPipelineCount() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
#if defined(__APPLE__) && defined(__aarch64__)
        return pipelines_.size();
#else
        return 0U;
#endif
    }

    std::size_t cachedTextureCount() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
#if defined(__APPLE__) && defined(__aarch64__)
        return textures_.size() + native_output_slots_.size() +
            native_bgra_output_slots_.size();
#else
        return 0U;
#endif
    }

    std::size_t cachedBufferCount() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
#if defined(__APPLE__) && defined(__aarch64__)
        return buffers_.size();
#else
        return 0U;
#endif
    }

    MetalGpuTransferCounters transferCounters() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return transfer_counters_;
    }

    void resetTransferCounters() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        transfer_counters_ = {};
    }

    Result<MetalRgba16FloatFrame> renderGlobalRotation(
        const MetalRgba16FloatFrame& input,
        const DjiEisGlobalRotation3& rotation,
        std::size_t output_width,
        std::size_t output_height) {
        Status status = validateGlobalRotationDimensions(
            input.width(), input.height(), rotation, output_width, output_height);
        if (!status) return status;
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != MetalGpuSessionState::ready) {
            return Status::error(ErrorCode::unsupported,
                                 "Metal GPU Session 尚未成功初始化");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);
        void* source = nullptr;
        status = validateNativeTextureForSessionUnlocked(
            input, MetalRgba16FloatTextureUsage::shader_read,
            "Metal Global input", source);
        if (!status) return status;
        const auto pipeline = pipelines_.find(kGlobalRotationPipelineName);
        if (pipeline == pipelines_.end() || pipeline->second == nullptr)
            return executionStatusUnlocked("Metal Global pipeline 缺失");
        void* output = nullptr;
        std::shared_ptr<void> lease;
        status = nativeOutputTextureUnlocked(
            output_width, output_height, output, lease);
        if (!status) return status;
        void* command = runtime_.send<void*>(command_queue_, "commandBuffer");
        status = encodeGlobalRotationUnlocked(
            command, pipeline->second, source, input.width(), input.height(),
            output, output_width, output_height, rotation);
        if (!status) return executionStatusUnlocked(status.message);
        status = commitAndWaitUnlocked(command, "Metal GPU-native Global");
        if (!status) return status;
        return MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
            output, std::move(lease));
#else
        return Status::error(ErrorCode::unsupported,
                             "Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

    Result<Rgba16FloatImage> renderGlobalRotation(
        ConstRgba16FloatImageView input,
        const DjiEisGlobalRotation3& rotation,
        std::size_t output_width,
        std::size_t output_height) {
        const Status argument_status = validateGlobalRotationArguments(
            input, rotation, output_width, output_height);
        if (!argument_status) return argument_status;

        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != MetalGpuSessionState::ready) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal GPU Session 尚未成功初始化；不会隐式回退 CPU");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);
        const auto pipeline_iterator =
            pipelines_.find(kGlobalRotationPipelineName);
        if (pipeline_iterator == pipelines_.end() ||
            pipeline_iterator->second == nullptr) {
            state_ = MetalGpuSessionState::execution_failed;
            return Status::error(
                ErrorCode::unsupported,
                "Metal 全局旋转 pipeline 不在会话缓存中");
        }
        auto allocated =
            Rgba16FloatImage::allocate(output_width, output_height);
        if (!allocated) return allocated.status();
        Rgba16FloatImage output = std::move(allocated).value();

        void* input_texture = nullptr;
        const Status input_texture_status = textureForSlotUnlocked(
            "global_rotation.input",
            input.width,
            input.height,
            kMtlPixelFormatRgba16Float,
            kMtlTextureUsageShaderRead,
            input_texture);
        if (!input_texture_status) {
            return executionFailureUnlocked(
                input_texture_status.message.c_str());
        }
        void* output_texture = nullptr;
        const Status output_texture_status = textureForSlotUnlocked(
            "global_rotation.output",
            output_width,
            output_height,
            kMtlPixelFormatRgba16Float,
            kMtlTextureUsageShaderRead | kMtlTextureUsageRenderTarget,
            output_texture);
        if (!output_texture_status) {
            return executionFailureUnlocked(
                output_texture_status.message.c_str());
        }

        const MtlRegion input_region{{0U, 0U, 0U},
                                     {input.width, input.height, 1U}};
        runtime_.send<void>(input_texture,
                            "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
                            input_region,
                            static_cast<std::size_t>(0U),
                            static_cast<const void*>(input.data),
                            input.row_stride);
        ++transfer_counters_.original_rgba16float_upload_count;

        void* command_buffer =
            runtime_.send<void*>(command_queue_, "commandBuffer");
        if (command_buffer == nullptr) {
            return executionFailureUnlocked(
                "Metal command queue 无法创建 command buffer");
        }
        Status encode_status = encodeGlobalRotationUnlocked(
            command_buffer,
            pipeline_iterator->second,
            input_texture,
            input.width,
            input.height,
            output_texture,
            output_width,
            output_height,
            rotation);
        if (!encode_status) {
            return executionStatusUnlocked(encode_status.message);
        }
        encode_status = commitAndWaitUnlocked(
            command_buffer, "Metal 全局旋转");
        if (!encode_status) return encode_status;

        const MtlRegion output_region{{0U, 0U, 0U},
                                      {output_width, output_height, 1U}};
        runtime_.send<void>(output_texture,
                            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                            static_cast<void*>(output.half_bits.data()),
                            output.row_stride,
                            output_region,
                            static_cast<std::size_t>(0U));
        ++transfer_counters_.final_rgba16float_readback_count;
        return output;
#else
        return Status::error(
            ErrorCode::unsupported,
            "PanoStitchKit Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

    Result<DjiPanoRectBgra8Pair> renderPanoRectRows(
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        ConstRgba16FloatImageView master,
        ConstRgba16FloatImageView slave) {
        const Status master_status = master.validate();
        if (!master_status) return master_status;
        const Status slave_status = slave.validate();
        if (!slave_status) return slave_status;
        const Status mesh_status = validateMetalMesh(
            mesh, output_width, output_height);
        if (!mesh_status) return mesh_status;
        const Status master_mask_status = validateMetalMask(
            masks.camera_0_master, "Metal camera 0/master mask");
        if (!master_mask_status) return master_mask_status;
        const Status slave_mask_status = validateMetalMask(
            masks.camera_1_slave, "Metal camera 1/slave mask");
        if (!slave_mask_status) return slave_mask_status;
        if (row_count == 0U || first_row > output_height ||
            row_count > output_height - first_row) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Metal PanoRect 行区间必须非空且位于完整输出高度内");
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != MetalGpuSessionState::ready) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal GPU Session 尚未成功初始化；PanoRect 不会回退 CPU");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);
        const auto pipeline_iterator = pipelines_.find(kPanoRectPipelineName);
        if (pipeline_iterator == pipelines_.end() ||
            pipeline_iterator->second == nullptr) {
            return executionStatusUnlocked(
                "Metal PanoRect render pipeline 不在会话缓存中");
        }
        auto upper_allocated =
            Image::allocate(output_width, row_count, PixelFormat::bgra8);
        if (!upper_allocated) return upper_allocated.status();
        auto lower_allocated =
            Image::allocate(output_width, row_count, PixelFormat::bgra8);
        if (!lower_allocated) return lower_allocated.status();
        DjiPanoRectBgra8Pair output{
            std::move(upper_allocated).value(),
            std::move(lower_allocated).value()};

        void* master_texture = nullptr;
        Status status = uploadTextureUnlocked(
            "pano_rect.master",
            master.width,
            master.height,
            kMtlPixelFormatRgba16Float,
            master.data,
            master.row_stride,
            master_texture);
        if (!status) return executionStatusUnlocked(status.message);
        void* slave_texture = nullptr;
        status = uploadTextureUnlocked(
            "pano_rect.slave",
            slave.width,
            slave.height,
            kMtlPixelFormatRgba16Float,
            slave.data,
            slave.row_stride,
            slave_texture);
        if (!status) return executionStatusUnlocked(status.message);
        transfer_counters_.original_rgba16float_upload_count += 2U;
        status = renderPanoRectRowsTexturesUnlocked(
            pipeline_iterator->second,
            mesh,
            masks,
            output_width,
            output_height,
            first_row,
            row_count,
            master_texture,
            slave_texture,
            output);
        if (!status) return executionStatusUnlocked(status.message);
        return output;
#else
        return Status::error(
            ErrorCode::unsupported,
            "PanoStitchKit Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

    Result<DjiPanoRectBgra8Pair> renderPanoRectRows(
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        const MetalRgba16FloatFrame& master,
        const MetalRgba16FloatFrame& slave) {
        const Status master_status = validateMetalNativeFrame(
            master,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal PanoRect master");
        if (!master_status) return master_status;
        const Status slave_status = validateMetalNativeFrame(
            slave,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal PanoRect slave");
        if (!slave_status) return slave_status;
        if (master.width() != slave.width() ||
            master.height() != slave.height()) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal PanoRect 两眼 GPU 纹理尺寸必须完全一致");
        }
        const Status mesh_status = validateMetalMesh(
            mesh, output_width, output_height);
        if (!mesh_status) return mesh_status;
        const Status master_mask_status = validateMetalMask(
            masks.camera_0_master, "Metal camera 0/master mask");
        if (!master_mask_status) return master_mask_status;
        const Status slave_mask_status = validateMetalMask(
            masks.camera_1_slave, "Metal camera 1/slave mask");
        if (!slave_mask_status) return slave_mask_status;
        if (row_count == 0U || first_row > output_height ||
            row_count > output_height - first_row) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Metal PanoRect 行区间必须非空且位于完整输出高度内");
        }

        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != MetalGpuSessionState::ready) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal GPU Session 尚未成功初始化；PanoRect 不会回退 CPU");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);
        const auto pipeline_iterator = pipelines_.find(kPanoRectPipelineName);
        if (pipeline_iterator == pipelines_.end() ||
            pipeline_iterator->second == nullptr) {
            return executionStatusUnlocked(
                "Metal PanoRect render pipeline 不在会话缓存中");
        }
        void* master_texture = nullptr;
        Status status = validateNativeTextureForSessionUnlocked(
            master,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal PanoRect master",
            master_texture);
        if (!status) return status;
        void* slave_texture = nullptr;
        status = validateNativeTextureForSessionUnlocked(
            slave,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal PanoRect slave",
            slave_texture);
        if (!status) return status;

        auto upper_allocated =
            Image::allocate(output_width, row_count, PixelFormat::bgra8);
        if (!upper_allocated) return upper_allocated.status();
        auto lower_allocated =
            Image::allocate(output_width, row_count, PixelFormat::bgra8);
        if (!lower_allocated) return lower_allocated.status();
        DjiPanoRectBgra8Pair output{
            std::move(upper_allocated).value(),
            std::move(lower_allocated).value()};

        status = renderPanoRectRowsTexturesUnlocked(
            pipeline_iterator->second,
            mesh,
            masks,
            output_width,
            output_height,
            first_row,
            row_count,
            master_texture,
            slave_texture,
            output);
        if (!status) return executionStatusUnlocked(status.message);
        return output;
#else
        return Status::error(
            ErrorCode::unsupported,
            "PanoStitchKit Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

    Result<DjiPanoRectMetalBgra8Pair> renderPanoRectMetalRows(
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        const MetalRgba16FloatFrame& master,
        const MetalRgba16FloatFrame& slave,
        bool masks_are_immutable) {
        const Status master_status = validateMetalNativeFrame(
            master,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal GPU PanoRect master");
        if (!master_status) return master_status;
        const Status slave_status = validateMetalNativeFrame(
            slave,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal GPU PanoRect slave");
        if (!slave_status) return slave_status;
        if (master.width() != slave.width() ||
            master.height() != slave.height() ||
            master.deviceIdentity() != slave.deviceIdentity()) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal GPU PanoRect 两眼纹理的尺寸和 device 必须一致");
        }
        const Status mesh_status = validateMetalMesh(
            mesh, output_width, output_height);
        if (!mesh_status) return mesh_status;
        const Status master_mask_status = validateMetalMask(
            masks.camera_0_master, "Metal camera 0/master mask");
        if (!master_mask_status) return master_mask_status;
        const Status slave_mask_status = validateMetalMask(
            masks.camera_1_slave, "Metal camera 1/slave mask");
        if (!slave_mask_status) return slave_mask_status;
        if (row_count == 0U || first_row > output_height ||
            row_count > output_height - first_row) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Metal GPU PanoRect 行区间必须非空且位于完整输出高度内");
        }

        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != MetalGpuSessionState::ready) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal GPU Session 尚未成功初始化；GPU PanoRect 不会回退 CPU");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);
        const auto pipeline_iterator = pipelines_.find(kPanoRectPipelineName);
        if (pipeline_iterator == pipelines_.end() ||
            pipeline_iterator->second == nullptr) {
            return executionStatusUnlocked(
                "Metal GPU PanoRect render pipeline 不在会话缓存中");
        }
        void* master_texture = nullptr;
        Status status = validateNativeTextureForSessionUnlocked(
            master,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal GPU PanoRect master",
            master_texture);
        if (!status) return status;
        void* slave_texture = nullptr;
        status = validateNativeTextureForSessionUnlocked(
            slave,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal GPU PanoRect slave",
            slave_texture);
        if (!status) return status;

        void* upper_texture = nullptr;
        std::shared_ptr<void> upper_lease;
        if (!hasNativeBgraOutputCapacityUnlocked(2U)) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Metal GPU PanoRect 需要两个空闲 BGRA 槽，但有界池容量不足");
        }
        status = nativeBgraOutputTextureUnlocked(
            output_width, row_count, upper_texture, upper_lease);
        if (!status) {
            if (status.code == ErrorCode::out_of_bounds) return status;
            return executionStatusUnlocked(status.message);
        }
        void* lower_texture = nullptr;
        std::shared_ptr<void> lower_lease;
        status = nativeBgraOutputTextureUnlocked(
            output_width, row_count, lower_texture, lower_lease);
        if (!status) {
            if (status.code == ErrorCode::out_of_bounds) return status;
            return executionStatusUnlocked(status.message);
        }
        status = encodePanoRectRowsTexturesUnlocked(
            pipeline_iterator->second,
            mesh,
            masks,
            output_width,
            output_height,
            first_row,
            master_texture,
            slave_texture,
            upper_texture,
            lower_texture,
            masks_are_immutable);
        if (!status) return executionStatusUnlocked(status.message);

        auto upper_frame =
            MetalBgra8UnormFrameAppleBridge::retainAppleTexture(
                upper_texture, std::move(upper_lease));
        if (!upper_frame) {
            return executionStatusUnlocked(
                "Metal GPU PanoRect upper frame 封装失败: " +
                upper_frame.status().message);
        }
        auto lower_frame =
            MetalBgra8UnormFrameAppleBridge::retainAppleTexture(
                lower_texture, std::move(lower_lease));
        if (!lower_frame) {
            return executionStatusUnlocked(
                "Metal GPU PanoRect lower frame 封装失败: " +
                lower_frame.status().message);
        }
        return DjiPanoRectMetalBgra8Pair{
            std::move(upper_frame).value(),
            std::move(lower_frame).value()};
#else
        (void)masks_are_immutable;
        return Status::error(
            ErrorCode::unsupported,
            "PanoStitchKit Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

    Result<Image> readbackBgra(const MetalBgra8UnormFrame& frame) {
        std::lock_guard<std::mutex> lock(mutex_);
        if(state_!=MetalGpuSessionState::ready)return Status::error(ErrorCode::unsupported,"Metal session is not ready");
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);void* texture=nullptr;
        auto status=validateNativeBgraTextureForSessionUnlocked(frame,MetalBgra8UnormTextureUsage::shader_read,"Source NN readback",texture);if(!status)return status;
        auto result=Image::allocate(frame.width(),frame.height(),PixelFormat::bgra8);if(!result)return result.status();
        const std::size_t row_bytes=frame.width()*4;
        const std::size_t alignment=std::max<std::size_t>(256,runtime_.send<std::size_t>(device_,"minimumLinearTextureAlignmentForPixelFormat:",kMtlPixelFormatBgra8Unorm));
        const std::size_t stride=(row_bytes+alignment-1)/alignment*alignment;
        void* buffer=nullptr;void* contents=nullptr;
        status=bufferForSlotUnlocked("source_bgra.readback.linear",stride*frame.height(),buffer,contents);if(!status)return status;
        auto command=runtime_.send<void*>(command_queue_,"commandBuffer");
        if(!command)return Status::error(ErrorCode::io_error,"Cannot create BGRA readback command");
        auto encoder=runtime_.send<void*>(command,"blitCommandEncoder");
        if(!encoder)return Status::error(ErrorCode::io_error,"Cannot create BGRA readback encoder");
        const MtlOrigin origin{0,0,0};const MtlSize size{frame.width(),frame.height(),1};
        runtime_.send<void>(encoder,"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:",texture,std::size_t(0),std::size_t(0),origin,size,buffer,std::size_t(0),stride,stride*frame.height());
        runtime_.send<void>(encoder,"endEncoding");
        status=commitAndWaitUnlocked(command,"Source NN linear readback");if(!status)return status;
        for(std::size_t y=0;y<frame.height();++y)
            std::memcpy(result.value().pixels.data()+y*result.value().row_stride,
                        static_cast<const std::uint8_t*>(contents)+y*stride,row_bytes);
        ++transfer_counters_.pano_bgra8_readback_count;return result;
#else
        return Status::error(ErrorCode::unsupported,"Metal requires Apple arm64");
#endif
    }
    Result<MetalBgra8UnormFrame> uploadBgra(ConstImageView image) {
        if(!image.validate()||image.format!=PixelFormat::bgra8)return Status::error(ErrorCode::invalid_argument,"Source NN upload requires BGRA8");
        auto frame=acquireMetalBgraFrame(image.width,image.height);if(!frame)return frame.status();
        std::lock_guard<std::mutex> lock(mutex_);
        if(state_!=MetalGpuSessionState::ready)return Status::error(ErrorCode::unsupported,"Metal session is not ready");
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);void* texture=nullptr;
        auto status=validateNativeBgraTextureForSessionUnlocked(frame.value(),MetalBgra8UnormTextureUsage::shader_read,"Source NN upload",texture);if(!status)return status;
        const std::size_t alignment=std::max<std::size_t>(256,runtime_.send<std::size_t>(device_,"minimumLinearTextureAlignmentForPixelFormat:",kMtlPixelFormatBgra8Unorm));
        const std::size_t row_bytes=image.width*4,stride=(row_bytes+alignment-1)/alignment*alignment,length=stride*image.height;
        void* buffer=nullptr;void* contents=nullptr;
        status=bufferForSlotUnlocked("source_bgra.upload.linear",length,buffer,contents);if(!status)return status;
        for(std::size_t y=0;y<image.height;++y)std::memcpy(static_cast<std::uint8_t*>(contents)+y*stride,image.data+y*image.row_stride,row_bytes);
        auto command=runtime_.send<void*>(command_queue_,"commandBuffer");
        if(!command)return Status::error(ErrorCode::io_error,"Cannot create BGRA upload command");
        auto encoder=runtime_.send<void*>(command,"blitCommandEncoder");
        if(!encoder)return Status::error(ErrorCode::io_error,"Cannot create BGRA upload encoder");
        const MtlOrigin origin{0,0,0};const MtlSize size{image.width,image.height,1};
        runtime_.send<void>(encoder,"copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:",buffer,std::size_t(0),stride,length,size,texture,std::size_t(0),std::size_t(0),origin);
        runtime_.send<void>(encoder,"endEncoding");
        status=commitAndWaitUnlocked(command,"Source NN linear upload");if(!status)return status;
        ++transfer_counters_.cylinder_seam_bgra8_upload_count;return std::move(frame.value());
#else
        return Status::error(ErrorCode::unsupported,"Metal requires Apple arm64");
#endif
    }

#if defined(__APPLE__) && defined(__aarch64__)
    Status copyBgraTexturesUnlocked(void* source,void* destination,std::size_t width,std::size_t height){
        auto command=runtime_.send<void*>(command_queue_,"commandBuffer");if(!command)return Status::error(ErrorCode::io_error,"Cannot create BGRA blit command");
        auto encoder=runtime_.send<void*>(command,"blitCommandEncoder");if(!encoder)return Status::error(ErrorCode::io_error,"Cannot create BGRA blit encoder");
        const MtlOrigin origin{0,0,0};const MtlSize size{width,height,1};
        runtime_.send<void>(encoder,"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:",source,std::size_t(0),std::size_t(0),origin,size,destination,std::size_t(0),std::size_t(0),origin);
        runtime_.send<void>(encoder,"endEncoding");return commitAndWaitUnlocked(command,"Source NN BGRA bridge");
    }
#endif

    Result<MetalBgra8UnormFrame> acquireMetalBgraFrame(
        std::size_t width,
        std::size_t height) {
        constexpr std::size_t maximum_dimension =
            static_cast<std::size_t>(
                std::numeric_limits<std::uint32_t>::max());
        if (width == 0U || height == 0U ||
            width > maximum_dimension || height > maximum_dimension ||
            width > std::numeric_limits<std::size_t>::max() / height) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Metal GPU-native BGRA 输出尺寸为空、溢出或超过 uint32");
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != MetalGpuSessionState::ready) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal GPU Session 尚未成功初始化；不能取得 BGRA 输出槽");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);
        void* texture = nullptr;
        std::shared_ptr<void> owner_lease;
        const Status status = nativeBgraOutputTextureUnlocked(
            width, height, texture, owner_lease);
        if (!status) {
            if (status.code == ErrorCode::out_of_bounds) return status;
            return executionStatusUnlocked(status.message);
        }
        auto frame = MetalBgra8UnormFrameAppleBridge::retainAppleTexture(
            texture, std::move(owner_lease));
        if (!frame) {
            return executionStatusUnlocked(
                "Metal GPU-native BGRA frame 封装失败: " +
                frame.status().message);
        }
        return std::move(frame).value();
#else
        return Status::error(
            ErrorCode::unsupported,
            "PanoStitchKit Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

    Result<Rgba16FloatImage> renderCpstCylinder(
        const DjiEisDualCameraCpuMesh& mesh,
        ConstRgba16FloatImageView slave,
        ConstRgba16FloatImageView master,
        ConstImageView seam,
        std::size_t output_width,
        std::size_t output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options) {
        float texture_scale = 1.0F;
        const Status argument_status = validateMetalCpstCylinderArguments(
            mesh,
            slave,
            master,
            seam,
            output_width,
            output_height,
            cpst,
            options,
            texture_scale);
        if (!argument_status) return argument_status;

        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != MetalGpuSessionState::ready) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal GPU Session 尚未成功初始化；Cylinder 不会回退 CPU");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        const std::size_t source_height = slave.height;
        AutoreleasePool pool(runtime_);
        const auto pipeline_iterator =
            pipelines_.find(kCpstCylinderPipelineName);
        if (pipeline_iterator == pipelines_.end() ||
            pipeline_iterator->second == nullptr) {
            return executionStatusUnlocked(
                "Metal CPST Cylinder render pipeline 不在会话缓存中");
        }

        auto cached_geometry = meshGeometryUnlocked(mesh);
        if (!cached_geometry) return cached_geometry.status();
        const CachedMeshGeometry& geometry = *cached_geometry.value();
        const std::vector<DjiPanoMeshTexCoord>& model_uv =
            geometry.model_uv;

        auto allocated =
            Rgba16FloatImage::allocate(output_width, output_height);
        if (!allocated) return allocated.status();
        Rgba16FloatImage output = std::move(allocated).value();

        void* slave_texture = nullptr;
        Status status = uploadTextureUnlocked(
            "cpst_cylinder.slave",
            slave.width,
            slave.height,
            kMtlPixelFormatRgba16Float,
            slave.data,
            slave.row_stride,
            slave_texture);
        if (!status) return executionStatusUnlocked(status.message);
        void* master_texture = nullptr;
        status = uploadTextureUnlocked(
            "cpst_cylinder.master",
            master.width,
            master.height,
            kMtlPixelFormatRgba16Float,
            master.data,
            master.row_stride,
            master_texture);
        if (!status) return executionStatusUnlocked(status.message);
        transfer_counters_.original_rgba16float_upload_count += 2U;
        void* seam_texture = nullptr;
        status = uploadTextureUnlocked(
            "cpst_cylinder.seam",
            seam.width,
            seam.height,
            kMtlPixelFormatBgra8Unorm,
            seam.data,
            seam.row_stride,
            seam_texture);
        if (!status) return executionStatusUnlocked(status.message);
        ++transfer_counters_.cylinder_seam_bgra8_upload_count;

        void* factor00_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.factor00",
            cpst.factor_width,
            kMtlPixelFormatRgba32Float,
            4U,
            {&cpst.y00, &cpst.cr00, &cpst.cb00},
            factor00_texture);
        if (!status) return executionStatusUnlocked(status.message);
        void* factor01_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.factor01",
            cpst.factor_width,
            kMtlPixelFormatRgba32Float,
            4U,
            {&cpst.y01, &cpst.cr01, &cpst.cb01},
            factor01_texture);
        if (!status) return executionStatusUnlocked(status.message);

        const std::size_t alpha_width =
            static_cast<std::size_t>(cpst.ext_alpha_h);
        void* alpha_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.alpha",
            std::max<std::size_t>(1U, alpha_width),
            kMtlPixelFormatRg32Float,
            2U,
            alpha_width == 0U
                ? std::initializer_list<const std::vector<float>*>{}
                : std::initializer_list<const std::vector<float>*>{
                      &cpst.alpha00, &cpst.alpha01},
            alpha_texture);
        if (!status) return executionStatusUnlocked(status.message);

        void* mean_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.mean_gray",
            cpst.factor_width,
            kMtlPixelFormatRg32Float,
            2U,
            {&cpst.mean_gray00, &cpst.mean_gray01},
            mean_texture);
        if (!status) return executionStatusUnlocked(status.message);

        const std::size_t edge_alpha_width =
            static_cast<std::size_t>(cpst.edge_ext_alpha_h);
        const std::size_t edge_factor_width =
            edge_alpha_width == 0U ? 1U : cpst.factor_width;
        void* edge_factor00_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.edge_factor00",
            edge_factor_width,
            kMtlPixelFormatRgba32Float,
            4U,
            edge_alpha_width == 0U
                ? std::initializer_list<const std::vector<float>*>{}
                : std::initializer_list<const std::vector<float>*>{
                      &cpst.edge_y_00,
                      &cpst.edge_cr_00,
                      &cpst.edge_cb_00},
            edge_factor00_texture);
        if (!status) return executionStatusUnlocked(status.message);
        void* edge_factor01_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.edge_factor01",
            edge_factor_width,
            kMtlPixelFormatRgba32Float,
            4U,
            edge_alpha_width == 0U
                ? std::initializer_list<const std::vector<float>*>{}
                : std::initializer_list<const std::vector<float>*>{
                      &cpst.edge_y_01,
                      &cpst.edge_cr_01,
                      &cpst.edge_cb_01},
            edge_factor01_texture);
        if (!status) return executionStatusUnlocked(status.message);
        void* edge_alpha_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.edge_alpha",
            std::max<std::size_t>(1U, edge_alpha_width),
            kMtlPixelFormatRg32Float,
            2U,
            edge_alpha_width == 0U
                ? std::initializer_list<const std::vector<float>*>{}
                : std::initializer_list<const std::vector<float>*>{
                      &cpst.edge_alpha_00, &cpst.edge_alpha_01},
            edge_alpha_texture);
        if (!status) return executionStatusUnlocked(status.message);

        void* output_texture = nullptr;
        status = textureForSlotUnlocked(
            "cpst_cylinder.output",
            output_width,
            output_height,
            kMtlPixelFormatRgba16Float,
            kMtlTextureUsageRenderTarget | kMtlTextureUsageShaderRead,
            output_texture);
        if (!status) return executionStatusUnlocked(status.message);

        void* position_buffer = nullptr;
        status = uploadStaticMeshBufferUnlocked(
            "cpst_cylinder.positions",
            geometry.generation,
            geometry.grid.vertices.data(),
            geometry.grid.vertices.size() * sizeof(DjiPanoMeshVertex),
            position_buffer);
        if (!status) return executionStatusUnlocked(status.message);
        void* master_uv_buffer = nullptr;
        status = uploadBufferUnlocked(
            "cpst_cylinder.master_uv",
            mesh.master.data(),
            mesh.master.size() * sizeof(DjiPanoMeshTexCoord),
            master_uv_buffer);
        if (!status) return executionStatusUnlocked(status.message);
        void* slave_uv_buffer = nullptr;
        status = uploadBufferUnlocked(
            "cpst_cylinder.slave_uv",
            mesh.slave.data(),
            mesh.slave.size() * sizeof(DjiPanoMeshTexCoord),
            slave_uv_buffer);
        if (!status) return executionStatusUnlocked(status.message);
        void* model_uv_buffer = nullptr;
        status = uploadStaticMeshBufferUnlocked(
            "cpst_cylinder.model_uv",
            geometry.generation,
            model_uv.data(),
            model_uv.size() * sizeof(DjiPanoMeshTexCoord),
            model_uv_buffer);
        if (!status) return executionStatusUnlocked(status.message);
        void* index_buffer = nullptr;
        status = uploadStaticMeshBufferUnlocked(
            "cpst_cylinder.indices",
            geometry.generation,
            geometry.grid.indices.data(),
            geometry.grid.indices.size() * sizeof(std::uint32_t),
            index_buffer);
        if (!status) return executionStatusUnlocked(status.message);

        void* pass = renderPassDescriptorUnlocked({output_texture});
        if (pass == nullptr) {
            return executionStatusUnlocked(
                "Metal CPST Cylinder 无法创建 render pass");
        }
        void* command_buffer =
            runtime_.send<void*>(command_queue_, "commandBuffer");
        void* encoder = command_buffer == nullptr
            ? nullptr
            : runtime_.send<void*>(
                command_buffer,
                "renderCommandEncoderWithDescriptor:",
                pass);
        if (encoder == nullptr) {
            return executionStatusUnlocked(
                "Metal CPST Cylinder 无法创建 render encoder");
        }
        runtime_.send<void>(encoder,
                            "setRenderPipelineState:",
                            pipeline_iterator->second);
        const MtlViewport viewport{
            0.0,
            0.0,
            static_cast<double>(output_width),
            static_cast<double>(output_height),
            0.0,
            1.0,
        };
        runtime_.send<void>(encoder, "setViewport:", viewport);
        setVertexBufferUnlocked(encoder, position_buffer, 0U);
        setVertexBufferUnlocked(encoder, master_uv_buffer, 1U);
        setVertexBufferUnlocked(encoder, slave_uv_buffer, 2U);
        setVertexBufferUnlocked(encoder, model_uv_buffer, 3U);
        setFragmentTextureUnlocked(encoder, slave_texture, 0U);
        setFragmentTextureUnlocked(encoder, master_texture, 1U);
        setFragmentTextureUnlocked(encoder, seam_texture, 2U);
        setFragmentTextureUnlocked(encoder, factor00_texture, 3U);
        setFragmentTextureUnlocked(encoder, factor01_texture, 4U);
        setFragmentTextureUnlocked(encoder, alpha_texture, 5U);
        setFragmentTextureUnlocked(encoder, mean_texture, 6U);
        setFragmentTextureUnlocked(encoder, edge_factor00_texture, 7U);
        setFragmentTextureUnlocked(encoder, edge_factor01_texture, 8U);
        setFragmentTextureUnlocked(encoder, edge_alpha_texture, 9U);
        const CpstCylinderParams params{
            options.stitch_width,
            texture_scale,
            static_cast<float>(cpst.ext_alpha_h) /
                static_cast<float>(source_height),
            static_cast<float>(cpst.edge_ext_alpha_h) /
                static_cast<float>(source_height),
        };
        runtime_.send<void>(encoder,
                            "setFragmentBytes:length:atIndex:",
                            static_cast<const void*>(&params),
                            sizeof(params),
                            static_cast<std::size_t>(0U));
        runtime_.send<void>(
            encoder,
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:",
            kMtlPrimitiveTypeTriangleStrip,
            geometry.grid.indices.size(),
            kMtlIndexTypeUInt32,
            index_buffer,
            static_cast<std::size_t>(0U));
        runtime_.send<void>(encoder, "endEncoding");
        status = commitAndWaitUnlocked(
            command_buffer, "Metal CPST Cylinder");
        if (!status) return status;

        const MtlRegion output_region{
            {0U, 0U, 0U}, {output_width, output_height, 1U}};
        runtime_.send<void>(output_texture,
                            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                            static_cast<void*>(output.half_bits.data()),
                            output.row_stride,
                            output_region,
                            static_cast<std::size_t>(0U));
        ++transfer_counters_.final_rgba16float_readback_count;
        return output;
#else
        return Status::error(
            ErrorCode::unsupported,
            "PanoStitchKit Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

    Result<MetalRgba16FloatFrame> renderCpstCylinder(
        const DjiEisDualCameraCpuMesh& mesh,
        const MetalRgba16FloatFrame& slave,
        const MetalRgba16FloatFrame& master,
        const MetalBgra8UnormFrame& seam,
        std::size_t output_width,
        std::size_t output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options) {
        const Status slave_status = validateMetalNativeFrame(
            slave,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal Cylinder slave");
        if (!slave_status) return slave_status;
        const Status master_status = validateMetalNativeFrame(
            master,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal Cylinder master");
        if (!master_status) return master_status;
        constexpr MetalBgra8UnormTextureUsage required_seam_usage =
            MetalBgra8UnormTextureUsage::shader_read |
            MetalBgra8UnormTextureUsage::shader_write |
            MetalBgra8UnormTextureUsage::render_target;
        const Status seam_status = validateMetalNativeBgraFrame(
            seam, required_seam_usage, "Metal Cylinder seam");
        if (!seam_status) return seam_status;
        if (slave.width() != master.width() ||
            slave.height() != master.height() ||
            slave.deviceIdentity() != master.deviceIdentity() ||
            slave.deviceIdentity() != seam.deviceIdentity()) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal Cylinder 双眼与 seam 的尺寸/device 契约不一致");
        }

        float texture_scale = 1.0F;
        const Status cylinder_status = validateMetalCpstCylinderMetadata(
            mesh,
            slave.height(),
            master.height(),
            seam.width(),
            output_width,
            output_height,
            cpst,
            options,
            texture_scale);
        if (!cylinder_status) return cylinder_status;

        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != MetalGpuSessionState::ready) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal GPU Session 尚未成功初始化；GPU-native Cylinder 不会回退 CPU");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);
        const auto cylinder_pipeline =
            pipelines_.find(kCpstCylinderPipelineName);
        if (cylinder_pipeline == pipelines_.end() ||
            cylinder_pipeline->second == nullptr) {
            return executionStatusUnlocked(
                "Metal GPU-native Cylinder 缺少已缓存的 render pipeline");
        }

        void* slave_texture = nullptr;
        Status status = validateNativeTextureForSessionUnlocked(
            slave,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal Cylinder slave",
            slave_texture);
        if (!status) return status;
        void* master_texture = nullptr;
        status = validateNativeTextureForSessionUnlocked(
            master,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal Cylinder master",
            master_texture);
        if (!status) return status;
        void* seam_texture = nullptr;
        status = validateNativeBgraTextureForSessionUnlocked(
            seam,
            required_seam_usage,
            "Metal Cylinder seam",
            seam_texture);
        if (!status) return status;

        auto cached_geometry = meshGeometryUnlocked(mesh);
        if (!cached_geometry) return cached_geometry.status();
        const CachedMeshGeometry& geometry = *cached_geometry.value();
        const std::vector<DjiPanoMeshTexCoord>& model_uv =
            geometry.model_uv;

        // Cylinder-only 与 fused 路径共用同一个两槽池；不另建
        // 临时纹理，也不在槽仍有 lease 时覆盖其内容。
        void* output_texture = nullptr;
        std::shared_ptr<void> output_lease;
        status = nativeOutputTextureUnlocked(
            output_width,
            output_height,
            output_texture,
            output_lease);
        if (!status) {
            if (status.code == ErrorCode::out_of_bounds) return status;
            return executionStatusUnlocked(status.message);
        }

        void* command_buffer =
            runtime_.send<void*>(command_queue_, "commandBuffer");
        if (command_buffer == nullptr) {
            return executionStatusUnlocked(
                "Metal GPU-native Cylinder 无法创建 command buffer");
        }
        status = encodeCpstCylinderTexturesUnlocked(
            command_buffer,
            cylinder_pipeline->second,
            mesh,
            slave_texture,
            master_texture,
            slave.height(),
            seam_texture,
            cpst,
            options,
            texture_scale,
            geometry.grid,
            model_uv,
            geometry.generation,
            output_width,
            output_height,
            output_texture);
        if (!status) return executionStatusUnlocked(status.message);
        status = commitAndWaitUnlocked(
            command_buffer, "Metal GPU-native CPST Cylinder");
        if (!status) return status;

        auto frame = MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
            output_texture, std::move(output_lease));
        if (!frame) {
            return executionStatusUnlocked(
                "Metal GPU-native Cylinder 输出 frame 封装失败: " +
                frame.status().message);
        }
        return std::move(frame).value();
#else
        return Status::error(
            ErrorCode::unsupported,
            "PanoStitchKit Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

    Result<Rgba16FloatImage> renderCpstCylinderGlobalRotation(
        const DjiEisDualCameraCpuMesh& mesh,
        ConstRgba16FloatImageView slave,
        ConstRgba16FloatImageView master,
        ConstImageView seam,
        std::size_t cylinder_width,
        std::size_t cylinder_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisGlobalRotation3& rotation,
        const DjiEisCpuCylinderOptions& options,
        std::size_t rotated_width,
        std::size_t rotated_height) {
        float texture_scale = 1.0F;
        const Status cylinder_status = validateMetalCpstCylinderArguments(
            mesh,
            slave,
            master,
            seam,
            cylinder_width,
            cylinder_height,
            cpst,
            options,
            texture_scale);
        if (!cylinder_status) return cylinder_status;
        const Status rotation_status = validateGlobalRotationDimensions(
            cylinder_width,
            cylinder_height,
            rotation,
            rotated_width,
            rotated_height);
        if (!rotation_status) return rotation_status;

        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != MetalGpuSessionState::ready) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal GPU Session 尚未成功初始化；fused Cylinder→Global 不会回退 CPU");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);
        const auto cylinder_pipeline =
            pipelines_.find(kCpstCylinderPipelineName);
        const auto global_pipeline =
            pipelines_.find(kGlobalRotationPipelineName);
        if (cylinder_pipeline == pipelines_.end() ||
            cylinder_pipeline->second == nullptr ||
            global_pipeline == pipelines_.end() ||
            global_pipeline->second == nullptr) {
            return executionStatusUnlocked(
                "Metal fused Cylinder→Global 缺少已缓存的 render pipeline");
        }

        auto cached_geometry = meshGeometryUnlocked(mesh);
        if (!cached_geometry) return cached_geometry.status();
        const CachedMeshGeometry& geometry = *cached_geometry.value();
        const std::vector<DjiPanoMeshTexCoord>& model_uv =
            geometry.model_uv;

        auto allocated =
            Rgba16FloatImage::allocate(rotated_width, rotated_height);
        if (!allocated) return allocated.status();
        Rgba16FloatImage output = std::move(allocated).value();

        // 该槽位也供独立 Cylinder API 使用；像素格式与 usage 完全相同，
        // fused 路径只是不调用 getBytes，直接交给随后的 Global render encoder。
        void* intermediate_texture = nullptr;
        Status status = textureForSlotUnlocked(
            "cpst_cylinder.output",
            cylinder_width,
            cylinder_height,
            kMtlPixelFormatRgba16Float,
            kMtlTextureUsageRenderTarget | kMtlTextureUsageShaderRead,
            intermediate_texture);
        if (!status) return executionStatusUnlocked(status.message);
        void* output_texture = nullptr;
        status = textureForSlotUnlocked(
            "cpst_cylinder_global.output",
            rotated_width,
            rotated_height,
            kMtlPixelFormatRgba16Float,
            kMtlTextureUsageShaderRead | kMtlTextureUsageRenderTarget,
            output_texture);
        if (!status) return executionStatusUnlocked(status.message);

        void* command_buffer =
            runtime_.send<void*>(command_queue_, "commandBuffer");
        if (command_buffer == nullptr) {
            return executionStatusUnlocked(
                "Metal fused Cylinder→Global 无法创建 command buffer");
        }
        status = uploadAndEncodeCpstCylinderUnlocked(
            command_buffer,
            cylinder_pipeline->second,
            mesh,
            slave,
            master,
            seam,
            cpst,
            options,
            texture_scale,
            geometry.grid,
            model_uv,
            geometry.generation,
            cylinder_width,
            cylinder_height,
            intermediate_texture);
        if (!status) return executionStatusUnlocked(status.message);
        status = encodeGlobalRotationUnlocked(
            command_buffer,
            global_pipeline->second,
            intermediate_texture,
            cylinder_width,
            cylinder_height,
            output_texture,
            rotated_width,
            rotated_height,
            rotation);
        if (!status) return executionStatusUnlocked(status.message);
        status = commitAndWaitUnlocked(
            command_buffer, "Metal fused Cylinder→Global");
        if (!status) return status;

        const MtlRegion output_region{
            {0U, 0U, 0U}, {rotated_width, rotated_height, 1U}};
        runtime_.send<void>(output_texture,
                            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                            static_cast<void*>(output.half_bits.data()),
                            output.row_stride,
                            output_region,
                            static_cast<std::size_t>(0U));
        ++transfer_counters_.final_rgba16float_readback_count;
        return output;
#else
        return Status::error(
            ErrorCode::unsupported,
            "PanoStitchKit Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

    Result<MetalRgba16FloatFrame> renderCpstCylinderGlobalRotation(
        const DjiEisDualCameraCpuMesh& mesh,
        const MetalRgba16FloatFrame& slave,
        const MetalRgba16FloatFrame& master,
        ConstImageView seam,
        std::size_t cylinder_width,
        std::size_t cylinder_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisGlobalRotation3& rotation,
        const DjiEisCpuCylinderOptions& options,
        std::size_t rotated_width,
        std::size_t rotated_height) {
        const Status slave_status = validateMetalNativeFrame(
            slave,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal fused slave");
        if (!slave_status) return slave_status;
        const Status master_status = validateMetalNativeFrame(
            master,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal fused master");
        if (!master_status) return master_status;
        if (slave.width() != master.width() ||
            slave.height() != master.height()) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal fused 两眼 GPU 纹理尺寸必须完全一致");
        }
        if (slave.deviceIdentity() != master.deviceIdentity()) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal fused 两眼 GPU 纹理必须来自同一 Metal device");
        }

        float texture_scale = 1.0F;
        const Status cylinder_status = validateMetalCpstCylinderDimensions(
            mesh,
            slave.height(),
            master.height(),
            seam,
            cylinder_width,
            cylinder_height,
            cpst,
            options,
            texture_scale);
        if (!cylinder_status) return cylinder_status;
        const Status rotation_status = validateGlobalRotationDimensions(
            cylinder_width,
            cylinder_height,
            rotation,
            rotated_width,
            rotated_height);
        if (!rotation_status) return rotation_status;

        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != MetalGpuSessionState::ready) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal GPU Session 尚未成功初始化；GPU-native fused 不会回退 CPU");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);
        const auto cylinder_pipeline =
            pipelines_.find(kCpstCylinderPipelineName);
        const auto global_pipeline =
            pipelines_.find(kGlobalRotationPipelineName);
        if (cylinder_pipeline == pipelines_.end() ||
            cylinder_pipeline->second == nullptr ||
            global_pipeline == pipelines_.end() ||
            global_pipeline->second == nullptr) {
            return executionStatusUnlocked(
                "Metal GPU-native fused 缺少已缓存的 render pipeline");
        }

        void* slave_texture = nullptr;
        Status status = validateNativeTextureForSessionUnlocked(
            slave,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal fused slave",
            slave_texture);
        if (!status) return status;
        void* master_texture = nullptr;
        status = validateNativeTextureForSessionUnlocked(
            master,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal fused master",
            master_texture);
        if (!status) return status;

        auto cached_geometry = meshGeometryUnlocked(mesh);
        if (!cached_geometry) return cached_geometry.status();
        const CachedMeshGeometry& geometry = *cached_geometry.value();
        const std::vector<DjiPanoMeshTexCoord>& model_uv =
            geometry.model_uv;

        void* output_texture = nullptr;
        std::shared_ptr<void> output_lease;
        status = nativeOutputTextureUnlocked(
            rotated_width,
            rotated_height,
            output_texture,
            output_lease);
        if (!status) {
            if (status.code == ErrorCode::out_of_bounds) return status;
            return executionStatusUnlocked(status.message);
        }
        void* intermediate_texture = nullptr;
        // GPU-native fused 路径的 8K 中间图只会被随后的 Global render pass
        // 采样，绝不做 CPU readback；使用 Private 避免 Shared 大纹理的
        // CPU-visible 映射开销。其他兼容 API 继续使用原 Shared 槽。
        status = textureForSlotUnlocked(
            "cpst_cylinder.gpu_native_intermediate",
            cylinder_width,
            cylinder_height,
            kMtlPixelFormatRgba16Float,
            kMtlTextureUsageRenderTarget | kMtlTextureUsageShaderRead,
            intermediate_texture,
            kMtlStorageModePrivate);
        if (!status) return executionStatusUnlocked(status.message);

        void* command_buffer =
            runtime_.send<void*>(command_queue_, "commandBuffer");
        if (command_buffer == nullptr) {
            return executionStatusUnlocked(
                "Metal GPU-native fused 无法创建 command buffer");
        }
        status = uploadAndEncodeCpstCylinderSeamUnlocked(
            command_buffer,
            cylinder_pipeline->second,
            mesh,
            slave_texture,
            master_texture,
            slave.height(),
            seam,
            cpst,
            options,
            texture_scale,
            geometry.grid,
            model_uv,
            geometry.generation,
            cylinder_width,
            cylinder_height,
            intermediate_texture);
        if (!status) return executionStatusUnlocked(status.message);
        status = encodeGlobalRotationUnlocked(
            command_buffer,
            global_pipeline->second,
            intermediate_texture,
            cylinder_width,
            cylinder_height,
            output_texture,
            rotated_width,
            rotated_height,
            rotation);
        if (!status) return executionStatusUnlocked(status.message);
        status = commitAndWaitUnlocked(
            command_buffer, "Metal GPU-native fused Cylinder→Global");
        if (!status) return status;

        auto frame = MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
            output_texture, std::move(output_lease));
        if (!frame) {
            return executionStatusUnlocked(
                "Metal GPU-native 输出 frame 封装失败: " +
                frame.status().message);
        }
        return std::move(frame).value();
#else
        return Status::error(
            ErrorCode::unsupported,
            "PanoStitchKit Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

    Result<MetalRgba16FloatFrame> renderCpstCylinderGlobalRotation(
        const DjiEisDualCameraCpuMesh& mesh,
        const MetalRgba16FloatFrame& slave,
        const MetalRgba16FloatFrame& master,
        const MetalBgra8UnormFrame& seam,
        std::size_t cylinder_width,
        std::size_t cylinder_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisGlobalRotation3& rotation,
        const DjiEisCpuCylinderOptions& options,
        std::size_t rotated_width,
        std::size_t rotated_height) {
        const Status slave_status = validateMetalNativeFrame(
            slave,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal fused slave");
        if (!slave_status) return slave_status;
        const Status master_status = validateMetalNativeFrame(
            master,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal fused master");
        if (!master_status) return master_status;
        constexpr MetalBgra8UnormTextureUsage required_seam_usage =
            MetalBgra8UnormTextureUsage::shader_read |
            MetalBgra8UnormTextureUsage::shader_write |
            MetalBgra8UnormTextureUsage::render_target;
        const Status seam_status = validateMetalNativeBgraFrame(
            seam, required_seam_usage, "Metal fused seam");
        if (!seam_status) return seam_status;
        if (slave.width() != master.width() ||
            slave.height() != master.height() ||
            slave.deviceIdentity() != master.deviceIdentity() ||
            slave.deviceIdentity() != seam.deviceIdentity()) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal fused 双眼与 seam 的尺寸/device 契约不一致");
        }

        float texture_scale = 1.0F;
        const Status cylinder_status = validateMetalCpstCylinderMetadata(
            mesh,
            slave.height(),
            master.height(),
            seam.width(),
            cylinder_width,
            cylinder_height,
            cpst,
            options,
            texture_scale);
        if (!cylinder_status) return cylinder_status;
        const Status rotation_status = validateGlobalRotationDimensions(
            cylinder_width,
            cylinder_height,
            rotation,
            rotated_width,
            rotated_height);
        if (!rotation_status) return rotation_status;

        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != MetalGpuSessionState::ready) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal GPU Session 尚未成功初始化；全 GPU fused 不会回退 CPU");
        }
#if defined(__APPLE__) && defined(__aarch64__)
        AutoreleasePool pool(runtime_);
        const auto cylinder_pipeline =
            pipelines_.find(kCpstCylinderPipelineName);
        const auto global_pipeline =
            pipelines_.find(kGlobalRotationPipelineName);
        if (cylinder_pipeline == pipelines_.end() ||
            cylinder_pipeline->second == nullptr ||
            global_pipeline == pipelines_.end() ||
            global_pipeline->second == nullptr) {
            return executionStatusUnlocked(
                "Metal 全 GPU fused 缺少已缓存的 render pipeline");
        }

        void* slave_texture = nullptr;
        Status status = validateNativeTextureForSessionUnlocked(
            slave,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal fused slave",
            slave_texture);
        if (!status) return status;
        void* master_texture = nullptr;
        status = validateNativeTextureForSessionUnlocked(
            master,
            MetalRgba16FloatTextureUsage::shader_read,
            "Metal fused master",
            master_texture);
        if (!status) return status;
        void* seam_texture = nullptr;
        status = validateNativeBgraTextureForSessionUnlocked(
            seam, required_seam_usage, "Metal fused seam", seam_texture);
        if (!status) return status;

        auto cached_geometry = meshGeometryUnlocked(mesh);
        if (!cached_geometry) return cached_geometry.status();
        const CachedMeshGeometry& geometry = *cached_geometry.value();
        const std::vector<DjiPanoMeshTexCoord>& model_uv =
            geometry.model_uv;

        void* output_texture = nullptr;
        std::shared_ptr<void> output_lease;
        status = nativeOutputTextureUnlocked(
            rotated_width,
            rotated_height,
            output_texture,
            output_lease);
        if (!status) {
            if (status.code == ErrorCode::out_of_bounds) return status;
            return executionStatusUnlocked(status.message);
        }
        void* intermediate_texture = nullptr;
        // 全 GPU seam 路径同样只在 GPU 内消费 8K 中间图。
        status = textureForSlotUnlocked(
            "cpst_cylinder.gpu_native_intermediate",
            cylinder_width,
            cylinder_height,
            kMtlPixelFormatRgba16Float,
            kMtlTextureUsageRenderTarget | kMtlTextureUsageShaderRead,
            intermediate_texture,
            kMtlStorageModePrivate);
        if (!status) return executionStatusUnlocked(status.message);

        void* command_buffer =
            runtime_.send<void*>(command_queue_, "commandBuffer");
        if (command_buffer == nullptr) {
            return executionStatusUnlocked(
                "Metal 全 GPU fused 无法创建 command buffer");
        }
        status = encodeCpstCylinderTexturesUnlocked(
            command_buffer,
            cylinder_pipeline->second,
            mesh,
            slave_texture,
            master_texture,
            slave.height(),
            seam_texture,
            cpst,
            options,
            texture_scale,
            geometry.grid,
            model_uv,
            geometry.generation,
            cylinder_width,
            cylinder_height,
            intermediate_texture);
        if (!status) return executionStatusUnlocked(status.message);
        status = encodeGlobalRotationUnlocked(
            command_buffer,
            global_pipeline->second,
            intermediate_texture,
            cylinder_width,
            cylinder_height,
            output_texture,
            rotated_width,
            rotated_height,
            rotation);
        if (!status) return executionStatusUnlocked(status.message);
        status = commitAndWaitUnlocked(
            command_buffer, "Metal 全 GPU fused Cylinder→Global");
        if (!status) return status;

        auto frame = MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
            output_texture, std::move(output_lease));
        if (!frame) {
            return executionStatusUnlocked(
                "Metal 全 GPU fused 输出 frame 封装失败: " +
                frame.status().message);
        }
        return std::move(frame).value();
#else
        return Status::error(
            ErrorCode::unsupported,
            "PanoStitchKit Metal GPU 后端当前只支持 Apple arm64");
#endif
    }

private:
#if defined(__APPLE__) && defined(__aarch64__)
    struct CachedTexture {
        void* object = nullptr;
        std::size_t width = 0U;
        std::size_t height = 0U;
        std::size_t pixel_format = 0U;
        std::size_t usage = 0U;
        std::size_t storage_mode = kMtlStorageModeShared;
    };

    struct NativeOutputSlot {
        void* object = nullptr;
        std::size_t width = 0U;
        std::size_t height = 0U;
        std::shared_ptr<void> lease_anchor;
    };

    static constexpr std::size_t kNativeOutputSlotCapacity = 2U;

    struct NativeBgraOutputSlot {
        void* object = nullptr;
        std::size_t width = 0U;
        std::size_t height = 0U;
        std::shared_ptr<void> lease_anchor;
    };



    struct CachedBuffer {
        void* object = nullptr;
        std::size_t capacity = 0U;
    };

    // buildDjiPanoRectCpuGrid 的顶点与 triangle-strip 索引、以及 Cylinder 的
    // model texcoord 都只依赖网格尺寸。产品网格逐帧不变（正式路径 240x120），
    // 此前每个 stage 每帧都重新计算这三样并整块重传。按尺寸缓存 CPU 侧结果，
    // 并用 generation 让对应的静态 buffer 槽位跳过重复 memcpy；两眼 UV 不在
    // 此列，它们随 EIS 每帧变化，仍逐帧上传。
    struct CachedMeshGeometry {
        std::size_t width = 0U;
        std::size_t height = 0U;
        std::uint64_t generation = 0U;
        DjiPanoCpuGrid grid;
        std::vector<DjiPanoMeshTexCoord> model_uv;
    };

    struct StaticBufferState {
        void* object = nullptr;
        std::uint64_t generation = 0U;
    };

    Result<const CachedMeshGeometry*> meshGeometryUnlocked(
        const DjiEisDualCameraCpuMesh& mesh) {
        if (mesh_geometry_.generation != 0U &&
            mesh_geometry_.width == mesh.width &&
            mesh_geometry_.height == mesh.height) {
            return &mesh_geometry_;
        }
        auto built = buildDjiPanoRectCpuGrid(mesh.width, mesh.height);
        if (!built) return built.status();
        std::vector<DjiPanoMeshTexCoord> model_uv(
            mesh.width * mesh.height);
        for (std::size_t row = 0U; row < mesh.height; ++row) {
            for (std::size_t column = 0U; column < mesh.width; ++column) {
                model_uv[row * mesh.width + column] = {
                    static_cast<float>(
                        static_cast<double>(column) /
                        static_cast<double>(mesh.width - 1U)),
                    static_cast<float>(
                        static_cast<double>(row) /
                        static_cast<double>(mesh.height - 1U)),
                };
            }
        }
        mesh_geometry_.width = mesh.width;
        mesh_geometry_.height = mesh.height;
        ++mesh_geometry_.generation;
        mesh_geometry_.grid = std::move(built).value();
        mesh_geometry_.model_uv = std::move(model_uv);
        return &mesh_geometry_;
    }

    // 与 uploadBufferUnlocked 的差别只在于：当槽位仍是同一个 MTLBuffer
    // 对象、且承载的仍是同一代网格时跳过 memcpy。必须同时比较对象指针，
    // 因为 bufferForSlotUnlocked 在容量不足时会重建 buffer，trim 之后也会
    // 换成新对象。
    Status uploadStaticMeshBufferUnlocked(const std::string& slot,
                                          std::uint64_t generation,
                                          const void* bytes,
                                          std::size_t byte_count,
                                          void*& buffer) {
        if (bytes == nullptr || byte_count == 0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal 静态网格 buffer 上传缺少数据: " + slot);
        }
        void* contents = nullptr;
        const Status status = bufferForSlotUnlocked(
            slot, byte_count, buffer, contents);
        if (!status) return status;
        const auto cached = static_buffer_state_.find(slot);
        if (cached != static_buffer_state_.end() &&
            cached->second.object == buffer &&
            cached->second.generation == generation) {
            return Status::success();
        }
        std::memcpy(contents, bytes, byte_count);
        static_buffer_state_[slot] = StaticBufferState{buffer, generation};
        return Status::success();
    }

    Status computePipelineForUnlocked(const std::string& function_name,
                                      void*& pipeline) {
        const auto existing = pipelines_.find(function_name);
        if (existing != pipelines_.end()) {
            pipeline = existing->second;
            return Status::success();
        }
        void* ns_string_class = runtime_.objectClass("NSString");
        if (library_ == nullptr || ns_string_class == nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal library 或 NSString 尚未初始化");
        }
        void* function_name_string = runtime_.send<void*>(
            ns_string_class,
            "stringWithUTF8String:",
            function_name.c_str());
        RetainedMetalObject function(runtime_);
        function.reset(runtime_.send<void*>(
            library_, "newFunctionWithName:", function_name_string));
        if (function.get() == nullptr) {
            return Status::error(
                ErrorCode::invalid_format,
                "Metal library 缺少 kernel: " + function_name);
        }
        void* pipeline_error = nullptr;
        pipeline = runtime_.send<void*>(
            device_,
            "newComputePipelineStateWithFunction:error:",
            function.get(),
            &pipeline_error);
        if (pipeline == nullptr) {
            return Status::error(
                ErrorCode::invalid_format,
                "Metal 无法创建 kernel pipeline " + function_name +
                    ": " + errorDescription(runtime_, pipeline_error));
        }
        pipelines_.emplace(function_name, pipeline);
        return Status::success();
    }

    Status renderPipelineForUnlocked(
        const std::string& cache_name,
        const std::string& vertex_name,
        const std::string& fragment_name,
        const std::vector<std::size_t>& color_formats,
        void*& pipeline, void* source_library = nullptr) {
        const auto existing = pipelines_.find(cache_name);
        if (existing != pipelines_.end()) {
            pipeline = existing->second;
            return Status::success();
        }
        if (!source_library) source_library = library_;
        void* ns_string_class = runtime_.objectClass("NSString");
        void* descriptor_class =
            runtime_.objectClass("MTLRenderPipelineDescriptor");
        if (source_library == nullptr || ns_string_class == nullptr ||
            descriptor_class == nullptr || color_formats.empty()) {
            return Status::error(
                ErrorCode::unsupported,
                "Metal render pipeline 的 library/descriptor 尚未初始化");
        }
        const auto function_for_name = [&](const std::string& name) {
            void* name_string = runtime_.send<void*>(
                ns_string_class,
                "stringWithUTF8String:",
                name.c_str());
            return runtime_.send<void*>(
                source_library, "newFunctionWithName:", name_string);
        };
        RetainedMetalObject vertex(runtime_);
        RetainedMetalObject fragment(runtime_);
        RetainedMetalObject descriptor(runtime_);
        vertex.reset(function_for_name(vertex_name));
        fragment.reset(function_for_name(fragment_name));
        void* allocated = runtime_.send<void*>(descriptor_class, "alloc");
        descriptor.reset(runtime_.send<void*>(allocated, "init"));
        if (vertex.get() == nullptr || fragment.get() == nullptr ||
            descriptor.get() == nullptr) {
            return Status::error(
                ErrorCode::invalid_format,
                "Metal library 缺少 render function 或 descriptor 创建失败: " +
                    cache_name);
        }
        runtime_.send<void>(descriptor.get(),
                            "setVertexFunction:", vertex.get());
        runtime_.send<void>(descriptor.get(),
                            "setFragmentFunction:", fragment.get());
        void* attachments = runtime_.send<void*>(
            descriptor.get(), "colorAttachments");
        for (std::size_t index = 0U; index < color_formats.size(); ++index) {
            void* attachment = runtime_.send<void*>(
                attachments,
                "objectAtIndexedSubscript:",
                index);
            if (attachment == nullptr) {
                return Status::error(
                    ErrorCode::unsupported,
                    "Metal render pipeline 无法取得 color attachment");
            }
            runtime_.send<void>(attachment,
                                "setPixelFormat:",
                                color_formats[index]);
        }
        void* pipeline_error = nullptr;
        pipeline = runtime_.send<void*>(
            device_,
            "newRenderPipelineStateWithDescriptor:error:",
            descriptor.get(),
            &pipeline_error);
        if (pipeline == nullptr) {
            return Status::error(
                ErrorCode::invalid_format,
                "Metal 无法创建 render pipeline " + cache_name + ": " +
                    errorDescription(runtime_, pipeline_error));
        }
        pipelines_.emplace(cache_name, pipeline);
        return Status::success();
    }

    Status validateNativeTextureForSessionUnlocked(
        const MetalRgba16FloatFrame& frame,
        MetalRgba16FloatTextureUsage required_usage,
        const char* label,
        void*& texture) {
        texture = MetalRgba16FloatFrameAppleBridge::borrowedAppleTexture(
            frame);
        void* frame_device =
            MetalRgba16FloatFrameAppleBridge::borrowedAppleDevice(frame);
        if (texture == nullptr || frame_device == nullptr ||
            frame_device != device_ ||
            runtime_.send<void*>(texture, "device") != device_) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string(label) + " 不属于当前 Metal device");
        }
        const std::uint64_t session_identity =
            runtime_.send<std::uint64_t>(device_, "registryID");
        if (session_identity == 0U ||
            frame.deviceIdentity() != session_identity) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string(label) + " 的 device identity 与会话不一致");
        }

        const std::size_t width =
            runtime_.send<std::size_t>(texture, "width");
        const std::size_t height =
            runtime_.send<std::size_t>(texture, "height");
        const std::size_t pixel_format =
            runtime_.send<std::size_t>(texture, "pixelFormat");
        const std::size_t metal_usage =
            runtime_.send<std::size_t>(texture, "usage");
        MetalRgba16FloatTextureUsage public_usage =
            MetalRgba16FloatTextureUsage::none;
        if ((metal_usage & kMtlTextureUsageShaderRead) != 0U) {
            public_usage = public_usage |
                MetalRgba16FloatTextureUsage::shader_read;
        }
        if ((metal_usage & kMtlTextureUsageShaderWrite) != 0U) {
            public_usage = public_usage |
                MetalRgba16FloatTextureUsage::shader_write;
        }
        if ((metal_usage & kMtlTextureUsageRenderTarget) != 0U) {
            public_usage = public_usage |
                MetalRgba16FloatTextureUsage::render_target;
        }
        if (width != frame.width() || height != frame.height() ||
            pixel_format != kMtlPixelFormatRgba16Float ||
            public_usage != frame.usage() ||
            !hasMetalRgba16FloatTextureUsage(public_usage,
                                             required_usage)) {
            texture = nullptr;
            return Status::error(
                ErrorCode::invalid_format,
                std::string(label) +
                    " 的底层尺寸、RGBA16Float 格式或 usage 与契约不一致");
        }
        return Status::success();
    }

    Status validateNativeBgraTextureForSessionUnlocked(
        const MetalBgra8UnormFrame& frame,
        MetalBgra8UnormTextureUsage required_usage,
        const char* label,
        void*& texture) {
        texture = MetalBgra8UnormFrameAppleBridge::borrowedAppleTexture(
            frame);
        void* frame_device =
            MetalBgra8UnormFrameAppleBridge::borrowedAppleDevice(frame);
        if (texture == nullptr || frame_device == nullptr ||
            frame_device != device_ ||
            runtime_.send<void*>(texture, "device") != device_) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string(label) + " 不属于当前 Metal device");
        }
        const std::uint64_t session_identity =
            runtime_.send<std::uint64_t>(device_, "registryID");
        if (session_identity == 0U ||
            frame.deviceIdentity() != session_identity) {
            return Status::error(
                ErrorCode::invalid_argument,
                std::string(label) + " 的 device identity 与会话不一致");
        }

        const std::size_t width =
            runtime_.send<std::size_t>(texture, "width");
        const std::size_t height =
            runtime_.send<std::size_t>(texture, "height");
        const std::size_t pixel_format =
            runtime_.send<std::size_t>(texture, "pixelFormat");
        const std::size_t metal_usage =
            runtime_.send<std::size_t>(texture, "usage");
        MetalBgra8UnormTextureUsage public_usage =
            MetalBgra8UnormTextureUsage::none;
        if ((metal_usage & kMtlTextureUsageShaderRead) != 0U) {
            public_usage = public_usage |
                MetalBgra8UnormTextureUsage::shader_read;
        }
        if ((metal_usage & kMtlTextureUsageShaderWrite) != 0U) {
            public_usage = public_usage |
                MetalBgra8UnormTextureUsage::shader_write;
        }
        if ((metal_usage & kMtlTextureUsageRenderTarget) != 0U) {
            public_usage = public_usage |
                MetalBgra8UnormTextureUsage::render_target;
        }
        if (width != frame.width() || height != frame.height() ||
            pixel_format != kMtlPixelFormatBgra8Unorm ||
            public_usage != frame.usage() ||
            !hasMetalBgra8UnormTextureUsage(public_usage,
                                            required_usage)) {
            texture = nullptr;
            return Status::error(
                ErrorCode::invalid_format,
                std::string(label) +
                    " 的底层尺寸、BGRA8Unorm 格式或 usage 与契约不一致");
        }
        return Status::success();
    }

    void* createTextureUnlocked(std::size_t width,
                                std::size_t height,
                                std::size_t pixel_format,
                                std::size_t usage,
                                std::size_t storage_mode =
                                    kMtlStorageModeShared) {
        void* descriptor_class =
            runtime_.objectClass("MTLTextureDescriptor");
        if (descriptor_class == nullptr) return nullptr;
        void* descriptor = runtime_.send<void*>(
            descriptor_class,
            "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            pixel_format,
            width,
            height,
            static_cast<signed char>(0));
        if (descriptor == nullptr) return nullptr;
        runtime_.send<void>(descriptor, "setUsage:", usage);
        runtime_.send<void>(descriptor, "setStorageMode:", storage_mode);
        return runtime_.send<void*>(
            device_, "newTextureWithDescriptor:", descriptor);
    }

    Status nativeOutputTextureUnlocked(
        std::size_t width,
        std::size_t height,
        void*& texture,
        std::shared_ptr<void>& owner_lease) {
        texture = nullptr;
        owner_lease.reset();
        NativeOutputSlot* reusable = nullptr;
        for (auto& slot : native_output_slots_) {
            if (slot.object == nullptr || !slot.lease_anchor ||
                slot.lease_anchor.use_count() != 1L) {
                continue;
            }
            if (slot.width == width && slot.height == height) {
                reusable = &slot;
                break;
            }
            if (reusable == nullptr) reusable = &slot;
        }

        if (reusable == nullptr &&
            native_output_slots_.size() >= kNativeOutputSlotCapacity) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Metal GPU-native 全景的两个输出槽仍被占用；请先释放旧 frame");
        }

        if (reusable == nullptr) {
            std::shared_ptr<void> lease_anchor;
            try {
                lease_anchor = std::make_shared<unsigned char>(0U);
            } catch (const std::bad_alloc&) {
                return Status::error(
                    ErrorCode::io_error,
                    "Metal 无法分配 GPU-native 全景输出 lease");
            }
            void* created = createTextureUnlocked(
                width,
                height,
                kMtlPixelFormatRgba16Float,
                kMtlTextureUsageShaderRead | kMtlTextureUsageShaderWrite |
                    kMtlTextureUsageRenderTarget,
                kMtlStorageModePrivate);
            if (created == nullptr) {
                return Status::error(
                    ErrorCode::io_error,
                    "Metal 无法分配 GPU-native 全景输出纹理");
            }
            NativeOutputSlot slot;
            slot.object = created;
            slot.width = width;
            slot.height = height;
            slot.lease_anchor = std::move(lease_anchor);
            try {
                native_output_slots_.push_back(std::move(slot));
            } catch (const std::bad_alloc&) {
                runtime_.send<void>(created, "release");
                return Status::error(
                    ErrorCode::io_error,
                    "Metal 无法记录 GPU-native 全景输出槽");
            }
            reusable = &native_output_slots_.back();
        } else if (reusable->width != width ||
                   reusable->height != height) {
            void* created = createTextureUnlocked(
                width,
                height,
                kMtlPixelFormatRgba16Float,
                kMtlTextureUsageShaderRead | kMtlTextureUsageShaderWrite |
                    kMtlTextureUsageRenderTarget,
                kMtlStorageModePrivate);
            if (created == nullptr) {
                return Status::error(
                    ErrorCode::io_error,
                    "Metal 无法按新尺寸重建 GPU-native 全景输出纹理");
            }
            runtime_.send<void>(reusable->object, "release");
            reusable->object = created;
            reusable->width = width;
            reusable->height = height;
        }

        texture = reusable->object;
        owner_lease = reusable->lease_anchor;
        return Status::success();
    }

    Status nativeBgraOutputTextureUnlocked(
        std::size_t width,
        std::size_t height,
        void*& texture,
        std::shared_ptr<void>& owner_lease) {
        texture = nullptr;
        owner_lease.reset();
        NativeBgraOutputSlot* reusable = nullptr;
        for (auto& slot : native_bgra_output_slots_) {
            if (slot.object == nullptr || !slot.lease_anchor ||
                slot.lease_anchor.use_count() != 1L) {
                continue;
            }
            if (slot.width == width && slot.height == height) {
                reusable = &slot;
                break;
            }
            if (reusable == nullptr) reusable = &slot;
        }

        if (reusable == nullptr &&
            native_bgra_output_slots_.size() >=
                native_bgra_capacity_) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Metal GPU-native BGRA 的三个输出槽仍被占用；请先释放旧 frame");
        }

        if (reusable == nullptr) {
            std::shared_ptr<void> lease_anchor;
            try {
                lease_anchor = std::make_shared<unsigned char>(0U);
            } catch (const std::bad_alloc&) {
                return Status::error(
                    ErrorCode::io_error,
                    "Metal 无法分配 GPU-native BGRA 输出 lease");
            }
            void* created = createTextureUnlocked(
                width,
                height,
                kMtlPixelFormatBgra8Unorm,
                kMtlTextureUsageShaderRead | kMtlTextureUsageShaderWrite |
                    kMtlTextureUsageRenderTarget,
                kMtlStorageModePrivate);
            if (created == nullptr) {
                return Status::error(
                    ErrorCode::io_error,
                    "Metal 无法分配 GPU-native BGRA 输出纹理");
            }
            NativeBgraOutputSlot slot;
            slot.object = created;
            slot.width = width;
            slot.height = height;
            slot.lease_anchor = std::move(lease_anchor);
            try {
                native_bgra_output_slots_.push_back(std::move(slot));
            } catch (const std::bad_alloc&) {
                runtime_.send<void>(created, "release");
                return Status::error(
                    ErrorCode::io_error,
                    "Metal 无法记录 GPU-native BGRA 输出槽");
            }
            reusable = &native_bgra_output_slots_.back();
        } else if (reusable->width != width ||
                   reusable->height != height) {
            void* created = createTextureUnlocked(
                width,
                height,
                kMtlPixelFormatBgra8Unorm,
                kMtlTextureUsageShaderRead | kMtlTextureUsageShaderWrite |
                    kMtlTextureUsageRenderTarget,
                kMtlStorageModePrivate);
            if (created == nullptr) {
                return Status::error(
                    ErrorCode::io_error,
                    "Metal 无法按新尺寸重建 GPU-native BGRA 输出纹理");
            }
            runtime_.send<void>(reusable->object, "release");
            reusable->object = created;
            reusable->width = width;
            reusable->height = height;
        }

        texture = reusable->object;
        owner_lease = reusable->lease_anchor;
        return Status::success();
    }

    bool hasNativeBgraOutputCapacityUnlocked(
        std::size_t required_slots) const noexcept {
        std::size_t available = native_bgra_capacity_ -
            native_bgra_output_slots_.size();
        for (const auto& slot : native_bgra_output_slots_) {
            if (slot.object != nullptr && slot.lease_anchor &&
                slot.lease_anchor.use_count() == 1L) {
                ++available;
            }
        }
        return available >= required_slots;
    }

    Status textureForSlotUnlocked(const std::string& slot,
                                  std::size_t width,
                                  std::size_t height,
                                  std::size_t pixel_format,
                                  std::size_t usage,
                                  void*& texture,
                                  std::size_t storage_mode =
                                      kMtlStorageModeShared) {
        const auto existing = textures_.find(slot);
        if (existing != textures_.end() &&
            existing->second.object != nullptr &&
            existing->second.width == width &&
            existing->second.height == height &&
            existing->second.pixel_format == pixel_format &&
            existing->second.usage == usage &&
            existing->second.storage_mode == storage_mode) {
            texture = existing->second.object;
            return Status::success();
        }

        void* created = createTextureUnlocked(
            width, height, pixel_format, usage, storage_mode);
        if (created == nullptr) {
            return Status::error(
                ErrorCode::io_error,
                "Metal 无法分配纹理槽位 " + slot);
        }
        if (existing != textures_.end()) {
            if (existing->second.object != nullptr) {
                runtime_.send<void>(existing->second.object, "release");
            }
            existing->second = {
                created, width, height, pixel_format, usage, storage_mode};
        } else {
            textures_.emplace(
                slot,
                CachedTexture{
                    created, width, height, pixel_format, usage,
                    storage_mode});
        }
        texture = created;
        return Status::success();
    }

    Status bufferForSlotUnlocked(const std::string& slot,
                                 std::size_t required_size,
                                 void*& buffer,
                                 void*& contents) {
        if (required_size == 0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal buffer 槽位不接受零字节: " + slot);
        }
        auto existing = buffers_.find(slot);
        if (existing == buffers_.end() ||
            existing->second.object == nullptr ||
            existing->second.capacity < required_size) {
            void* created = runtime_.send<void*>(
                device_,
                "newBufferWithLength:options:",
                required_size,
                static_cast<std::size_t>(kMtlStorageModeShared));
            if (created == nullptr) {
                return Status::error(
                    ErrorCode::io_error,
                    "Metal 无法分配 buffer 槽位 " + slot);
            }
            if (existing != buffers_.end()) {
                if (existing->second.object != nullptr) {
                    runtime_.send<void>(
                        existing->second.object, "release");
                }
                existing->second = {created, required_size};
            } else {
                existing = buffers_.emplace(
                    slot, CachedBuffer{created, required_size}).first;
            }
        }
        buffer = existing->second.object;
        contents = runtime_.send<void*>(buffer, "contents");
        if (contents == nullptr) {
            return Status::error(
                ErrorCode::io_error,
                "Metal shared buffer 没有可写 contents: " + slot);
        }
        return Status::success();
    }

    Status uploadBufferUnlocked(const std::string& slot,
                                const void* bytes,
                                std::size_t byte_count,
                                void*& buffer) {
        if (bytes == nullptr || byte_count == 0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal buffer 上传缺少数据: " + slot);
        }
        void* contents = nullptr;
        const Status status = bufferForSlotUnlocked(
            slot, byte_count, buffer, contents);
        if (!status) return status;
        std::memcpy(contents, bytes, byte_count);
        return Status::success();
    }

    Status uploadTextureUnlocked(const std::string& slot,
                                 std::size_t width,
                                 std::size_t height,
                                 std::size_t pixel_format,
                                 const void* bytes,
                                 std::size_t bytes_per_row,
                                 void*& texture) {
        if (bytes == nullptr || bytes_per_row == 0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal 纹理上传缺少数据: " + slot);
        }
        const Status status = textureForSlotUnlocked(
            slot,
            width,
            height,
            pixel_format,
            kMtlTextureUsageShaderRead,
            texture);
        if (!status) return status;
        const MtlRegion region{{0U, 0U, 0U}, {width, height, 1U}};
        runtime_.send<void>(texture,
                            "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
                            region,
                            static_cast<std::size_t>(0U),
                            bytes,
                            bytes_per_row);
        return Status::success();
    }

    Status uploadFloatTextureChannelsUnlocked(
        const std::string& slot,
        std::size_t width,
        std::size_t pixel_format,
        std::size_t component_count,
        std::initializer_list<const std::vector<float>*> channels,
        void*& texture) {
        if (width == 0U ||
            (component_count != 2U && component_count != 4U) ||
            channels.size() > component_count ||
            width > std::numeric_limits<std::size_t>::max() /
                        component_count / sizeof(float)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal CPST float 纹理尺寸或通道数量无效: " + slot);
        }
        for (const std::vector<float>* channel : channels) {
            if (channel == nullptr || channel->size() != width) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "Metal CPST float 纹理通道宽度不一致: " + slot);
            }
        }

        const std::size_t byte_count =
            width * component_count * sizeof(float);
        void* staging_buffer = nullptr;
        void* staging_contents = nullptr;
        Status status = bufferForSlotUnlocked(
            slot + ".staging",
            byte_count,
            staging_buffer,
            staging_contents);
        if (!status) return status;
        (void)staging_buffer;
        auto* packed = static_cast<float*>(staging_contents);
        std::fill(packed, packed + width * component_count, 0.0F);
        std::size_t channel_index = 0U;
        for (const std::vector<float>* channel : channels) {
            for (std::size_t x = 0U; x < width; ++x) {
                packed[x * component_count + channel_index] = (*channel)[x];
            }
            ++channel_index;
        }

        status = textureForSlotUnlocked(
            slot,
            width,
            1U,
            pixel_format,
            kMtlTextureUsageShaderRead,
            texture);
        if (!status) return status;
        const MtlRegion region{{0U, 0U, 0U}, {width, 1U, 1U}};
        runtime_.send<void>(texture,
                            "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
                            region,
                            static_cast<std::size_t>(0U),
                            staging_contents,
                            byte_count);
        return Status::success();
    }

    Status uploadSrgbMaskUnlocked(const std::string& base_slot,
                                  const DjiPanoRectSrgbMask& mask,
                                  void*& texture,
                                  bool immutable) {
        const std::string slot = base_slot + (mask.srgb_sampling ? ".srgb" : ".linear");
        const Status texture_status = textureForSlotUnlocked(
            slot,
            mask.width,
            mask.height,
            mask.srgb_sampling ? kMtlPixelFormatBgra8UnormSrgb : kMtlPixelFormatBgra8Unorm,
            kMtlTextureUsageShaderRead,
            texture);
        if (!texture_status) return texture_status;
        if (immutable) {
            const auto cached = immutable_mask_texture_cache_.find(slot);
            if (cached != immutable_mask_texture_cache_.end() &&
                cached->second == texture) {
                return Status::success();
            }
        } else {
            const auto cached = mask_upload_cache_.find(slot);
            if (cached != mask_upload_cache_.end() &&
                cached->second == mask.encoded_red) {
                return Status::success();
            }
        }
        if (mask.encoded_red.size() >
            std::numeric_limits<std::size_t>::max() / 4U) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Metal sRGB mask BGRA 展开大小溢出");
        }
        std::vector<std::uint8_t> bgra(mask.encoded_red.size() * 4U);
        for (std::size_t index = 0U;
             index < mask.encoded_red.size(); ++index) {
            const std::uint8_t code = mask.encoded_red[index];
            bgra[index * 4U] = code;
            bgra[index * 4U + 1U] = code;
            bgra[index * 4U + 2U] = code;
            bgra[index * 4U + 3U] = 255U;
        }
        const MtlRegion region{
            {0U, 0U, 0U}, {mask.width, mask.height, 1U}};
        runtime_.send<void>(texture,
                            "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
                            region,
                            static_cast<std::size_t>(0U),
                            static_cast<const void*>(bgra.data()),
                            mask.width * 4U);
        if (immutable) {
            immutable_mask_texture_cache_[slot] = texture;
            mask_upload_cache_.erase(slot);
        } else {
            mask_upload_cache_[slot] = mask.encoded_red;
            immutable_mask_texture_cache_.erase(slot);
        }
        return Status::success();
    }

    void* renderPassDescriptorUnlocked(
        const std::vector<void*>& color_textures) {
        void* descriptor_class =
            runtime_.objectClass("MTLRenderPassDescriptor");
        if (descriptor_class == nullptr || color_textures.empty()) {
            return nullptr;
        }
        void* descriptor = runtime_.send<void*>(
            descriptor_class, "renderPassDescriptor");
        if (descriptor == nullptr) return nullptr;
        void* attachments = runtime_.send<void*>(
            descriptor, "colorAttachments");
        for (std::size_t index = 0U;
             index < color_textures.size(); ++index) {
            void* attachment = runtime_.send<void*>(
                attachments,
                "objectAtIndexedSubscript:",
                index);
            if (attachment == nullptr || color_textures[index] == nullptr) {
                return nullptr;
            }
            runtime_.send<void>(attachment,
                                "setTexture:",
                                color_textures[index]);
            runtime_.send<void>(attachment,
                                "setLoadAction:",
                                kMtlLoadActionDontCare);
            runtime_.send<void>(attachment,
                                "setStoreAction:",
                                kMtlStoreActionStore);
        }
        return descriptor;
    }

    void setVertexBufferUnlocked(void* encoder,
                                 void* buffer,
                                 std::size_t index) {
        runtime_.send<void>(encoder,
                            "setVertexBuffer:offset:atIndex:",
                            buffer,
                            static_cast<std::size_t>(0U),
                            index);
    }

    void setFragmentTextureUnlocked(void* encoder,
                                    void* texture,
                                    std::size_t index) {
        runtime_.send<void>(
            encoder, "setFragmentTexture:atIndex:", texture, index);
    }

    Status renderPanoRectRowsTexturesUnlocked(
        void* pipeline,
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        void* master_texture,
        void* slave_texture,
        DjiPanoRectBgra8Pair& output) {
        void* upper_texture = nullptr;
        Status status = textureForSlotUnlocked(
            "pano_rect.upper_rows",
            output_width,
            row_count,
            kMtlPixelFormatBgra8Unorm,
            kMtlTextureUsageRenderTarget | kMtlTextureUsageShaderRead,
            upper_texture);
        if (!status) return status;
        void* lower_texture = nullptr;
        status = textureForSlotUnlocked(
            "pano_rect.lower_rows",
            output_width,
            row_count,
            kMtlPixelFormatBgra8Unorm,
            kMtlTextureUsageRenderTarget | kMtlTextureUsageShaderRead,
            lower_texture);
        if (!status) return status;
        status = encodePanoRectRowsTexturesUnlocked(
            pipeline,
            mesh,
            masks,
            output_width,
            output_height,
            first_row,
            master_texture,
            slave_texture,
            upper_texture,
            lower_texture,
            false);
        if (!status) return status;

        const MtlRegion output_region{
            {0U, 0U, 0U}, {output_width, row_count, 1U}};
        runtime_.send<void>(upper_texture,
                            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                            static_cast<void*>(output.upper.pixels.data()),
                            output.upper.row_stride,
                            output_region,
                            static_cast<std::size_t>(0U));
        runtime_.send<void>(lower_texture,
                            "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                            static_cast<void*>(output.lower.pixels.data()),
                            output.lower.row_stride,
                            output_region,
                            static_cast<std::size_t>(0U));
        transfer_counters_.pano_bgra8_readback_count += 2U;
        return Status::success();
    }

    // CPU 读回与 GPU-native 输出共用的 PanoRect MRT 编码。两眼与两张输出
    // attachment 都由调用方准备；本 helper 只处理 mask/mesh 和 GPU 提交。
    Status encodePanoRectRowsTexturesUnlocked(
        void* pipeline,
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        void* master_texture,
        void* slave_texture,
        void* upper_texture,
        void* lower_texture,
        bool masks_are_immutable) {
        if (pipeline == nullptr || master_texture == nullptr ||
            slave_texture == nullptr || upper_texture == nullptr ||
            lower_texture == nullptr) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal PanoRect 编码缺少 pipeline 或双眼纹理");
        }
        auto cached_geometry = meshGeometryUnlocked(mesh);
        if (!cached_geometry) return cached_geometry.status();
        const CachedMeshGeometry& geometry = *cached_geometry.value();

        void* master_mask_texture = nullptr;
        Status status = uploadSrgbMaskUnlocked(
            "pano_rect.master_mask",
            masks.camera_0_master,
            master_mask_texture,
            masks_are_immutable);
        if (!status) return status;
        void* slave_mask_texture = nullptr;
        status = uploadSrgbMaskUnlocked(
            "pano_rect.slave_mask",
            masks.camera_1_slave,
            slave_mask_texture,
            masks_are_immutable);
        if (!status) return status;

        void* position_buffer = nullptr;
        status = uploadStaticMeshBufferUnlocked(
            "pano_rect.positions",
            geometry.generation,
            geometry.grid.vertices.data(),
            geometry.grid.vertices.size() * sizeof(DjiPanoMeshVertex),
            position_buffer);
        if (!status) return status;
        void* master_uv_buffer = nullptr;
        status = uploadBufferUnlocked(
            "pano_rect.master_uv",
            mesh.master.data(),
            mesh.master.size() * sizeof(DjiPanoMeshTexCoord),
            master_uv_buffer);
        if (!status) return status;
        void* slave_uv_buffer = nullptr;
        status = uploadBufferUnlocked(
            "pano_rect.slave_uv",
            mesh.slave.data(),
            mesh.slave.size() * sizeof(DjiPanoMeshTexCoord),
            slave_uv_buffer);
        if (!status) return status;
        void* index_buffer = nullptr;
        status = uploadStaticMeshBufferUnlocked(
            "pano_rect.indices",
            geometry.generation,
            geometry.grid.indices.data(),
            geometry.grid.indices.size() * sizeof(std::uint32_t),
            index_buffer);
        if (!status) return status;

        void* pass = renderPassDescriptorUnlocked(
            {upper_texture, lower_texture});
        if (pass == nullptr) {
            return Status::error(
                ErrorCode::io_error,
                "Metal PanoRect 无法创建双 MRT render pass");
        }
        void* command_buffer =
            runtime_.send<void*>(command_queue_, "commandBuffer");
        void* encoder = command_buffer == nullptr
            ? nullptr
            : runtime_.send<void*>(
                command_buffer,
                "renderCommandEncoderWithDescriptor:",
                pass);
        if (encoder == nullptr) {
            return Status::error(
                ErrorCode::io_error,
                "Metal PanoRect 无法创建 render encoder");
        }
        runtime_.send<void>(encoder, "setRenderPipelineState:", pipeline);
        const MtlViewport viewport{
            0.0,
            -static_cast<double>(first_row),
            static_cast<double>(output_width),
            static_cast<double>(output_height),
            0.0,
            1.0,
        };
        runtime_.send<void>(encoder, "setViewport:", viewport);
        setVertexBufferUnlocked(encoder, position_buffer, 0U);
        setVertexBufferUnlocked(encoder, master_uv_buffer, 1U);
        setVertexBufferUnlocked(encoder, slave_uv_buffer, 2U);
        setFragmentTextureUnlocked(encoder, master_texture, 0U);
        setFragmentTextureUnlocked(encoder, slave_texture, 1U);
        setFragmentTextureUnlocked(encoder, master_mask_texture, 2U);
        setFragmentTextureUnlocked(encoder, slave_mask_texture, 3U);
        const std::array<std::int32_t, 2> effect_control{1, 0};
        runtime_.send<void>(encoder, "setFragmentBytes:length:atIndex:",
            static_cast<const void*>(effect_control.data()), sizeof(effect_control), std::size_t(0));
        runtime_.send<void>(
            encoder,
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:",
            kMtlPrimitiveTypeTriangleStrip,
            geometry.grid.indices.size(),
            kMtlIndexTypeUInt32,
            index_buffer,
            static_cast<std::size_t>(0U));
        runtime_.send<void>(encoder, "endEncoding");
        status = commitAndWaitUnlocked(command_buffer, "Metal PanoRect");
        if (!status) return status;
        return Status::success();
    }

    Status uploadAndEncodeCpstCylinderUnlocked(
        void* command_buffer,
        void* pipeline,
        const DjiEisDualCameraCpuMesh& mesh,
        ConstRgba16FloatImageView slave,
        ConstRgba16FloatImageView master,
        ConstImageView seam,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options,
        float texture_scale,
        const DjiPanoCpuGrid& geometry,
        const std::vector<DjiPanoMeshTexCoord>& model_uv,
        // 网格代数：positions/model_uv/indices 只随尺寸变化，据此跳过重传。
        std::uint64_t geometry_generation,
        std::size_t output_width,
        std::size_t output_height,
        void* output_texture) {
        void* slave_texture = nullptr;
        Status status = uploadTextureUnlocked(
            "cpst_cylinder.slave",
            slave.width,
            slave.height,
            kMtlPixelFormatRgba16Float,
            slave.data,
            slave.row_stride,
            slave_texture);
        if (!status) return status;
        void* master_texture = nullptr;
        status = uploadTextureUnlocked(
            "cpst_cylinder.master",
            master.width,
            master.height,
            kMtlPixelFormatRgba16Float,
            master.data,
            master.row_stride,
            master_texture);
        if (!status) return status;
        transfer_counters_.original_rgba16float_upload_count += 2U;
        return uploadAndEncodeCpstCylinderSeamUnlocked(
            command_buffer,
            pipeline,
            mesh,
            slave_texture,
            master_texture,
            slave.height,
            seam,
            cpst,
            options,
            texture_scale,
            geometry,
            model_uv,
            geometry_generation,
            output_width,
            output_height,
            output_texture);
    }

    Status uploadAndEncodeCpstCylinderSeamUnlocked(
        void* command_buffer,
        void* pipeline,
        const DjiEisDualCameraCpuMesh& mesh,
        void* slave_texture,
        void* master_texture,
        std::size_t source_height,
        ConstImageView seam,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options,
        float texture_scale,
        const DjiPanoCpuGrid& geometry,
        const std::vector<DjiPanoMeshTexCoord>& model_uv,
        // 网格代数：positions/model_uv/indices 只随尺寸变化，据此跳过重传。
        std::uint64_t geometry_generation,
        std::size_t output_width,
        std::size_t output_height,
        void* output_texture) {
        if (command_buffer == nullptr || pipeline == nullptr ||
            slave_texture == nullptr || master_texture == nullptr ||
            source_height == 0U || output_texture == nullptr) {
            return Status::error(
                ErrorCode::io_error,
                "Metal CPST Cylinder 编码缺少 command buffer、pipeline 或纹理");
        }

        Status status;
        void* seam_texture = nullptr;
        status = uploadTextureUnlocked(
            "cpst_cylinder.seam",
            seam.width,
            seam.height,
            kMtlPixelFormatBgra8Unorm,
            seam.data,
            seam.row_stride,
            seam_texture);
        if (!status) return status;
        ++transfer_counters_.cylinder_seam_bgra8_upload_count;
        return encodeCpstCylinderTexturesUnlocked(
            command_buffer,
            pipeline,
            mesh,
            slave_texture,
            master_texture,
            source_height,
            seam_texture,
            cpst,
            options,
            texture_scale,
            geometry,
            model_uv,
            geometry_generation,
            output_width,
            output_height,
            output_texture);
    }

    Status encodeCpstCylinderTexturesUnlocked(
        void* command_buffer,
        void* pipeline,
        const DjiEisDualCameraCpuMesh& mesh,
        void* slave_texture,
        void* master_texture,
        std::size_t source_height,
        void* seam_texture,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options,
        float texture_scale,
        const DjiPanoCpuGrid& geometry,
        const std::vector<DjiPanoMeshTexCoord>& model_uv,
        // 网格代数：positions/model_uv/indices 只随尺寸变化，据此跳过重传。
        std::uint64_t geometry_generation,
        std::size_t output_width,
        std::size_t output_height,
        void* output_texture) {
        if (command_buffer == nullptr || pipeline == nullptr ||
            slave_texture == nullptr || master_texture == nullptr ||
            source_height == 0U || seam_texture == nullptr ||
            output_texture == nullptr) {
            return Status::error(
                ErrorCode::io_error,
                "Metal CPST Cylinder 编码缺少 command buffer、pipeline 或纹理");
        }

        Status status;
        void* factor00_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.factor00",
            cpst.factor_width,
            kMtlPixelFormatRgba32Float,
            4U,
            {&cpst.y00, &cpst.cr00, &cpst.cb00},
            factor00_texture);
        if (!status) return status;
        void* factor01_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.factor01",
            cpst.factor_width,
            kMtlPixelFormatRgba32Float,
            4U,
            {&cpst.y01, &cpst.cr01, &cpst.cb01},
            factor01_texture);
        if (!status) return status;

        const std::size_t alpha_width =
            static_cast<std::size_t>(cpst.ext_alpha_h);
        void* alpha_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.alpha",
            std::max<std::size_t>(1U, alpha_width),
            kMtlPixelFormatRg32Float,
            2U,
            alpha_width == 0U
                ? std::initializer_list<const std::vector<float>*>{}
                : std::initializer_list<const std::vector<float>*>{
                      &cpst.alpha00, &cpst.alpha01},
            alpha_texture);
        if (!status) return status;

        void* mean_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.mean_gray",
            cpst.factor_width,
            kMtlPixelFormatRg32Float,
            2U,
            {&cpst.mean_gray00, &cpst.mean_gray01},
            mean_texture);
        if (!status) return status;

        const std::size_t edge_alpha_width =
            static_cast<std::size_t>(cpst.edge_ext_alpha_h);
        const std::size_t edge_factor_width =
            edge_alpha_width == 0U ? 1U : cpst.factor_width;
        void* edge_factor00_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.edge_factor00",
            edge_factor_width,
            kMtlPixelFormatRgba32Float,
            4U,
            edge_alpha_width == 0U
                ? std::initializer_list<const std::vector<float>*>{}
                : std::initializer_list<const std::vector<float>*>{
                      &cpst.edge_y_00,
                      &cpst.edge_cr_00,
                      &cpst.edge_cb_00},
            edge_factor00_texture);
        if (!status) return status;
        void* edge_factor01_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.edge_factor01",
            edge_factor_width,
            kMtlPixelFormatRgba32Float,
            4U,
            edge_alpha_width == 0U
                ? std::initializer_list<const std::vector<float>*>{}
                : std::initializer_list<const std::vector<float>*>{
                      &cpst.edge_y_01,
                      &cpst.edge_cr_01,
                      &cpst.edge_cb_01},
            edge_factor01_texture);
        if (!status) return status;
        void* edge_alpha_texture = nullptr;
        status = uploadFloatTextureChannelsUnlocked(
            "cpst_cylinder.edge_alpha",
            std::max<std::size_t>(1U, edge_alpha_width),
            kMtlPixelFormatRg32Float,
            2U,
            edge_alpha_width == 0U
                ? std::initializer_list<const std::vector<float>*>{}
                : std::initializer_list<const std::vector<float>*>{
                      &cpst.edge_alpha_00, &cpst.edge_alpha_01},
            edge_alpha_texture);
        if (!status) return status;

        void* position_buffer = nullptr;
        status = uploadStaticMeshBufferUnlocked(
            "cpst_cylinder.positions",
            geometry_generation,
            geometry.vertices.data(),
            geometry.vertices.size() * sizeof(DjiPanoMeshVertex),
            position_buffer);
        if (!status) return status;
        void* master_uv_buffer = nullptr;
        status = uploadBufferUnlocked(
            "cpst_cylinder.master_uv",
            mesh.master.data(),
            mesh.master.size() * sizeof(DjiPanoMeshTexCoord),
            master_uv_buffer);
        if (!status) return status;
        void* slave_uv_buffer = nullptr;
        status = uploadBufferUnlocked(
            "cpst_cylinder.slave_uv",
            mesh.slave.data(),
            mesh.slave.size() * sizeof(DjiPanoMeshTexCoord),
            slave_uv_buffer);
        if (!status) return status;
        void* model_uv_buffer = nullptr;
        status = uploadStaticMeshBufferUnlocked(
            "cpst_cylinder.model_uv",
            geometry_generation,
            model_uv.data(),
            model_uv.size() * sizeof(DjiPanoMeshTexCoord),
            model_uv_buffer);
        if (!status) return status;
        void* index_buffer = nullptr;
        status = uploadStaticMeshBufferUnlocked(
            "cpst_cylinder.indices",
            geometry_generation,
            geometry.indices.data(),
            geometry.indices.size() * sizeof(std::uint32_t),
            index_buffer);
        if (!status) return status;

        void* pass = renderPassDescriptorUnlocked({output_texture});
        if (pass == nullptr) {
            return Status::error(
                ErrorCode::io_error,
                "Metal CPST Cylinder 无法创建 render pass");
        }
        void* encoder = runtime_.send<void*>(
            command_buffer,
            "renderCommandEncoderWithDescriptor:",
            pass);
        if (encoder == nullptr) {
            return Status::error(
                ErrorCode::io_error,
                "Metal CPST Cylinder 无法创建 render encoder");
        }
        runtime_.send<void>(encoder, "setRenderPipelineState:", pipeline);
        const MtlViewport viewport{
            0.0,
            0.0,
            static_cast<double>(output_width),
            static_cast<double>(output_height),
            0.0,
            1.0,
        };
        runtime_.send<void>(encoder, "setViewport:", viewport);
        setVertexBufferUnlocked(encoder, position_buffer, 0U);
        setVertexBufferUnlocked(encoder, master_uv_buffer, 1U);
        setVertexBufferUnlocked(encoder, slave_uv_buffer, 2U);
        setVertexBufferUnlocked(encoder, model_uv_buffer, 3U);
        setFragmentTextureUnlocked(encoder, slave_texture, 0U);
        setFragmentTextureUnlocked(encoder, master_texture, 1U);
        setFragmentTextureUnlocked(encoder, seam_texture, 2U);
        setFragmentTextureUnlocked(encoder, factor00_texture, 3U);
        setFragmentTextureUnlocked(encoder, factor01_texture, 4U);
        setFragmentTextureUnlocked(encoder, alpha_texture, 5U);
        setFragmentTextureUnlocked(encoder, mean_texture, 6U);
        setFragmentTextureUnlocked(encoder, edge_factor00_texture, 7U);
        setFragmentTextureUnlocked(encoder, edge_factor01_texture, 8U);
        setFragmentTextureUnlocked(encoder, edge_alpha_texture, 9U);
        const CpstCylinderParams params{
            options.stitch_width,
            texture_scale,
            static_cast<float>(cpst.ext_alpha_h) /
                static_cast<float>(source_height),
            static_cast<float>(cpst.edge_ext_alpha_h) /
                static_cast<float>(source_height),
        };
        runtime_.send<void>(encoder,
                            "setFragmentBytes:length:atIndex:",
                            static_cast<const void*>(&params),
                            sizeof(params),
                            static_cast<std::size_t>(0U));
        runtime_.send<void>(
            encoder,
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:",
            kMtlPrimitiveTypeTriangleStrip,
            geometry.indices.size(),
            kMtlIndexTypeUInt32,
            index_buffer,
            static_cast<std::size_t>(0U));
        runtime_.send<void>(encoder, "endEncoding");
        return Status::success();
    }

    Status encodeGlobalRotationUnlocked(
        void* command_buffer,
        void* pipeline,
        void* input_texture,
        std::size_t input_width,
        std::size_t input_height,
        void* output_texture,
        std::size_t output_width,
        std::size_t output_height,
        const DjiEisGlobalRotation3& rotation) {
        if (command_buffer == nullptr || pipeline == nullptr ||
            input_texture == nullptr || output_texture == nullptr) {
            return Status::error(
                ErrorCode::io_error,
                "Metal 全局旋转编码缺少 command buffer、pipeline 或纹理");
        }
        // initCylinderRotate constructs in double before narrowing to float.
        // The 1.2.11 valid-innate host passes getInnateMeta(240)'s 240x120
        // fields through context+0x140 to initCylinderRotate. See the pinned
        // research_global_host_1211_contract.py audit.
        constexpr unsigned grid_width = 240U;
        constexpr unsigned grid_height = 120U;
        static const auto positions = [] {
            std::vector<DjiPanoMeshVertex> values;
            values.reserve(grid_width * grid_height);
            for (unsigned y = 0; y < grid_height; ++y) {
                for (unsigned x = 0; x < grid_width; ++x) {
                    values.push_back({
                        float((double(x) / (grid_width - 1) - .5) * 2),
                        float((double(y) / (grid_height - 1) - .5) * 2),
                        0.0F, 1.0F});
                }
            }
            return values;
        }();
        static const auto coordinates = [] {
            std::vector<DjiPanoMeshTexCoord> values;
            values.reserve(grid_width * grid_height);
            for (unsigned y = 0; y < grid_height; ++y) {
                for (unsigned x = 0; x < grid_width; ++x) {
                    values.push_back({float(double(x) / (grid_width - 1)),
                                      float(double(y) / (grid_height - 1))});
                }
            }
            return values;
        }();
        static const auto indices = [] {
            std::vector<std::uint32_t> values;
            for (unsigned y = 0; y < grid_height - 1; ++y) {
                if (y != 0U) {
                    values.push_back((y + 1) * grid_width - 1);
                    values.push_back(y * grid_width);
                }
                for (unsigned x = 0; x < grid_width; ++x) {
                    values.push_back(y * grid_width + x);
                    values.push_back((y + 1) * grid_width + x);
                }
            }
            return values;
        }();
        void* vertices = nullptr;
        void* uv = nullptr;
        void* elements = nullptr;
        Status status = uploadStaticMeshBufferUnlocked(
            "global.positions", 1, positions.data(),
            positions.size() * sizeof(DjiPanoMeshVertex), vertices);
        if (!status) return status;
        status = uploadStaticMeshBufferUnlocked(
            "global.uv", 1, coordinates.data(),
            coordinates.size() * sizeof(DjiPanoMeshTexCoord), uv);
        if (!status) return status;
        status = uploadStaticMeshBufferUnlocked(
            "global.indices", 1, indices.data(),
            indices.size() * sizeof(std::uint32_t), elements);
        if (!status) return status;
        void* pass = renderPassDescriptorUnlocked({output_texture});
        if (!pass) return Status::error(ErrorCode::io_error,
                                        "Cannot create global render pass");
        void* encoder = runtime_.send<void*>(
            command_buffer, "renderCommandEncoderWithDescriptor:", pass);
        if (!encoder) return Status::error(ErrorCode::io_error,
                                           "Cannot create global render encoder");
        runtime_.send<void>(encoder, "setRenderPipelineState:", pipeline);
        const MtlViewport viewport{
            0, 0, double(output_width), double(output_height), 0, 1};
        runtime_.send<void>(encoder, "setViewport:", viewport);
        setVertexBufferUnlocked(encoder, vertices, 0);
        setVertexBufferUnlocked(encoder, uv, 1);
        setFragmentTextureUnlocked(encoder, input_texture, 0);
        std::array<float, 12> matrix{};
        for (unsigned c = 0; c < 3; ++c) {
            for (unsigned r = 0; r < 3; ++r)
                matrix[c * 4 + r] = rotation.values[r * 3 + c];
        }
        const std::array<float, 2> destination{
            float(output_width), float(output_height)};
        const std::array<float, 2> source{
            float(input_width), float(input_height)};
        runtime_.send<void>(encoder, "setFragmentBytes:length:atIndex:",
            static_cast<const void*>(matrix.data()), sizeof(matrix), std::size_t(0));
        runtime_.send<void>(encoder, "setFragmentBytes:length:atIndex:",
            static_cast<const void*>(destination.data()), sizeof(destination), std::size_t(1));
        runtime_.send<void>(encoder, "setFragmentBytes:length:atIndex:",
            static_cast<const void*>(source.data()), sizeof(source), std::size_t(2));
        runtime_.send<void>(encoder,
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:",
            kMtlPrimitiveTypeTriangleStrip, indices.size(), kMtlIndexTypeUInt32,
            elements, std::size_t(0));
        runtime_.send<void>(encoder, "endEncoding");
        return Status::success();
    }

    Status commitAndWaitUnlocked(void* command_buffer,
                                 const char* label) {
        if (command_buffer == nullptr) {
            return executionStatusUnlocked(
                std::string(label) + " 缺少 command buffer");
        }
        runtime_.send<void>(command_buffer, "commit");
        runtime_.send<void>(command_buffer, "waitUntilCompleted");
        const std::size_t command_status =
            runtime_.send<std::size_t>(command_buffer, "status");
        if (command_status != kMtlCommandBufferStatusCompleted) {
            void* command_error =
                runtime_.send<void*>(command_buffer, "error");
            return executionStatusUnlocked(
                std::string(label) + " command buffer 执行失败: " +
                errorDescription(runtime_, command_error));
        }
        return Status::success();
    }

    Status executionStatusUnlocked(const std::string& message) {
        state_ = MetalGpuSessionState::execution_failed;
        return Status::error(ErrorCode::io_error, message);
    }

    Result<Rgba16FloatImage> executionFailureUnlocked(
        const char* message) {
        state_ = MetalGpuSessionState::execution_failed;
        return Status::error(ErrorCode::io_error, message);
    }
#endif

    Status failInitializationUnlocked(Status status) {
        releaseResourcesUnlocked();
        state_ = MetalGpuSessionState::initialization_failed;
        return status;
    }

    void releaseResourcesUnlocked() noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
        releaseBufferCacheUnlocked();
        releaseTextureCacheUnlocked(false);
        for (auto& entry : pipelines_) {
            if (entry.second != nullptr) {
                runtime_.send<void>(entry.second, "release");
            }
        }
        pipelines_.clear();
        releaseObjectUnlocked(library_);
        releaseObjectUnlocked(command_queue_);
        releaseObjectUnlocked(device_);
        if (metal_handle_ != nullptr) {
            dlclose(metal_handle_);
            metal_handle_ = nullptr;
        }
        if (foundation_handle_ != nullptr) {
            dlclose(foundation_handle_);
            foundation_handle_ = nullptr;
        }
        runtime_ = {};
#endif
        device_name_.clear();
        transfer_counters_ = {};
    }

#if defined(__APPLE__) && defined(__aarch64__)
    void releaseTextureCacheUnlocked(bool preserve_leased_outputs) noexcept {
        for (auto& entry : textures_) {
            if (entry.second.object != nullptr) {
                runtime_.send<void>(entry.second.object, "release");
            }
        }
        textures_.clear();
        mask_upload_cache_.clear();
        immutable_mask_texture_cache_.clear();
        for (auto iterator = native_output_slots_.begin();
             iterator != native_output_slots_.end();) {
            const bool leased = iterator->lease_anchor &&
                iterator->lease_anchor.use_count() > 1L;
            if (preserve_leased_outputs && leased) {
                ++iterator;
                continue;
            }
            if (iterator->object != nullptr) {
                runtime_.send<void>(iterator->object, "release");
            }
            iterator = native_output_slots_.erase(iterator);
        }
        for (auto iterator = native_bgra_output_slots_.begin();
             iterator != native_bgra_output_slots_.end();) {
            const bool leased = iterator->lease_anchor &&
                iterator->lease_anchor.use_count() > 1L;
            if (preserve_leased_outputs && leased) {
                ++iterator;
                continue;
            }
            if (iterator->object != nullptr) {
                runtime_.send<void>(iterator->object, "release");
            }
            iterator = native_bgra_output_slots_.erase(iterator);
        }
    }

    void releaseBufferCacheUnlocked() noexcept {
        for (auto& entry : buffers_) {
            if (entry.second.object != nullptr) {
                runtime_.send<void>(entry.second.object, "release");
            }
        }
        buffers_.clear();
        // Metal 可能复用刚释放的对象地址，因此不能只靠指针比较判断槽位
        // 是否仍持有旧内容；这里显式失效。
        static_buffer_state_.clear();
    }

    void releaseObjectUnlocked(void*& object) noexcept {
        if (object != nullptr) {
            runtime_.send<void>(object, "release");
            object = nullptr;
        }
    }

    ObjcRuntime runtime_;
    void* foundation_handle_ = nullptr;
    void* metal_handle_ = nullptr;
    void* device_ = nullptr;
    void* command_queue_ = nullptr;
    void* library_ = nullptr;
    std::unordered_map<std::string, void*> pipelines_;
    std::unordered_map<std::string, CachedTexture> textures_;
    std::vector<NativeOutputSlot> native_output_slots_;
    std::vector<NativeBgraOutputSlot> native_bgra_output_slots_;
    std::unordered_map<std::string, CachedBuffer> buffers_;
    CachedMeshGeometry mesh_geometry_;
    std::unordered_map<std::string, StaticBufferState>
        static_buffer_state_;
    std::unordered_map<std::string, std::vector<std::uint8_t>>
        mask_upload_cache_;
    std::unordered_map<std::string, void*>
        immutable_mask_texture_cache_;
#endif
    mutable std::mutex mutex_;
    MetalGpuSessionState state_ = MetalGpuSessionState::uninitialized;
    std::string device_name_;
    MetalGpuTransferCounters transfer_counters_;
};

MetalGpuSession::MetalGpuSession() : impl_(std::make_unique<Impl>()) {}

MetalGpuSession::~MetalGpuSession() = default;

MetalGpuSession::MetalGpuSession(MetalGpuSession&&) noexcept = default;

MetalGpuSession& MetalGpuSession::operator=(MetalGpuSession&&) noexcept =
    default;

Status MetalGpuSession::initialize() {
    if (!impl_) impl_ = std::make_unique<Impl>();
    return impl_->initialize();
}

Status MetalGpuSession::setNativeBgraPoolCapacity(std::size_t capacity) {
    if (!impl_) impl_ = std::make_unique<Impl>();
    return impl_->setNativeBgraPoolCapacity(capacity);
}

void MetalGpuSession::reset() noexcept {
    if (impl_) impl_->reset();
}

void MetalGpuSession::trimTextureCache() noexcept {
    if (impl_) impl_->trimTextureCache();
}

void MetalGpuSession::trimBufferCache() noexcept {
    if (impl_) impl_->trimBufferCache();
}

MetalGpuSessionState MetalGpuSession::state() const noexcept {
    return impl_ ? impl_->state() : MetalGpuSessionState::uninitialized;
}

std::string MetalGpuSession::deviceName() const {
    return impl_ ? impl_->deviceName() : std::string{};
}

std::size_t MetalGpuSession::cachedPipelineCount() const noexcept {
    return impl_ ? impl_->cachedPipelineCount() : 0U;
}

std::size_t MetalGpuSession::cachedTextureCount() const noexcept {
    return impl_ ? impl_->cachedTextureCount() : 0U;
}

std::size_t MetalGpuSession::cachedBufferCount() const noexcept {
    return impl_ ? impl_->cachedBufferCount() : 0U;
}

MetalGpuTransferCounters MetalGpuSession::transferCounters() const noexcept {
    return impl_ ? impl_->transferCounters() : MetalGpuTransferCounters{};
}

void MetalGpuSession::resetTransferCounters() noexcept {
    if (impl_) impl_->resetTransferCounters();
}

Result<Image> MetalGpuSession::readbackMetalBgra8UnormFrame(const MetalBgra8UnormFrame& frame){
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"Moved-from Metal session");return impl_->readbackBgra(frame);
}
Result<MetalBgra8UnormFrame> MetalGpuSession::uploadMetalBgra8UnormFrame(ConstImageView image){
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"Moved-from Metal session");return impl_->uploadBgra(image);
}

Result<DjiPanoRectBgra8Pair>
MetalGpuSession::renderDjiPanoRectBgra8Rows(
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    std::size_t first_row,
    std::size_t row_count,
    ConstRgba16FloatImageView master,
    ConstRgba16FloatImageView slave) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal GPU Session 已被移动且尚未重新初始化");
    }
    return impl_->renderPanoRectRows(mesh,
                                     masks,
                                     output_width,
                                     output_height,
                                     first_row,
                                     row_count,
                                     master,
                                     slave);
}

Result<DjiPanoRectMetalBgra8Pair>
MetalGpuSession::renderDjiPanoRectMetalBgra8Rows(
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    std::size_t first_row,
    std::size_t row_count,
    const MetalRgba16FloatFrame& master,
    const MetalRgba16FloatFrame& slave,
    bool masks_are_immutable) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal GPU Session 已被移动且尚未重新初始化");
    }
    return impl_->renderPanoRectMetalRows(mesh,
                                          masks,
                                          output_width,
                                          output_height,
                                          first_row,
                                          row_count,
                                          master,
                                          slave,
                                          masks_are_immutable);
}

Result<MetalBgra8UnormFrame>
MetalGpuSession::acquireMetalBgra8UnormFrame(
    std::size_t width,
    std::size_t height) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal GPU Session 已被移动且尚未重新初始化");
    }
    return impl_->acquireMetalBgraFrame(width, height);
}

Result<DjiPanoRectBgra8Pair>
MetalGpuSession::renderDjiPanoRectBgra8Rows(
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    std::size_t first_row,
    std::size_t row_count,
    const MetalRgba16FloatFrame& master,
    const MetalRgba16FloatFrame& slave) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal GPU Session 已被移动且尚未重新初始化");
    }
    return impl_->renderPanoRectRows(mesh,
                                     masks,
                                     output_width,
                                     output_height,
                                     first_row,
                                     row_count,
                                     master,
                                     slave);
}

Result<Rgba16FloatImage>
MetalGpuSession::renderDjiEisCpstCylinderRgba16Float(
    const DjiEisDualCameraCpuMesh& mesh,
    ConstRgba16FloatImageView color_texture_0_slave,
    ConstRgba16FloatImageView color_texture_1_master,
    ConstImageView stitched_seam_bgra8,
    std::size_t output_width,
    std::size_t output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisCpuCylinderOptions& options) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal GPU Session 已被移动且尚未重新初始化");
    }
    return impl_->renderCpstCylinder(mesh,
                                     color_texture_0_slave,
                                     color_texture_1_master,
                                     stitched_seam_bgra8,
                                     output_width,
                                     output_height,
                                     cpst,
                                     options);
}

Result<MetalRgba16FloatFrame>
MetalGpuSession::renderDjiEisCpstCylinderRgba16Float(
    const DjiEisDualCameraCpuMesh& mesh,
    const MetalRgba16FloatFrame& color_texture_0_slave,
    const MetalRgba16FloatFrame& color_texture_1_master,
    const MetalBgra8UnormFrame& stitched_seam_bgra8,
    std::size_t output_width,
    std::size_t output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisCpuCylinderOptions& options) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal GPU Session 已被移动且尚未重新初始化");
    }
    return impl_->renderCpstCylinder(mesh,
                                     color_texture_0_slave,
                                     color_texture_1_master,
                                     stitched_seam_bgra8,
                                     output_width,
                                     output_height,
                                     cpst,
                                     options);
}

Result<Rgba16FloatImage>
MetalGpuSession::renderDjiEisCpstCylinderGlobalRotationRgba16Float(
    const DjiEisDualCameraCpuMesh& mesh,
    ConstRgba16FloatImageView color_texture_0_slave,
    ConstRgba16FloatImageView color_texture_1_master,
    ConstImageView stitched_seam_bgra8,
    std::size_t cylinder_output_width,
    std::size_t cylinder_output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisGlobalRotation3& row_major_rotation,
    const DjiEisCpuCylinderOptions& options,
    std::size_t rotated_output_width,
    std::size_t rotated_output_height) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal GPU Session 已被移动且尚未重新初始化");
    }
    return impl_->renderCpstCylinderGlobalRotation(
        mesh,
        color_texture_0_slave,
        color_texture_1_master,
        stitched_seam_bgra8,
        cylinder_output_width,
        cylinder_output_height,
        cpst,
        row_major_rotation,
        options,
        rotated_output_width,
        rotated_output_height);
}

Result<MetalRgba16FloatFrame>
MetalGpuSession::renderDjiEisCpstCylinderGlobalRotationRgba16Float(
    const DjiEisDualCameraCpuMesh& mesh,
    const MetalRgba16FloatFrame& color_texture_0_slave,
    const MetalRgba16FloatFrame& color_texture_1_master,
    ConstImageView stitched_seam_bgra8,
    std::size_t cylinder_output_width,
    std::size_t cylinder_output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisGlobalRotation3& row_major_rotation,
    const DjiEisCpuCylinderOptions& options,
    std::size_t rotated_output_width,
    std::size_t rotated_output_height) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal GPU Session 已被移动且尚未重新初始化");
    }
    return impl_->renderCpstCylinderGlobalRotation(
        mesh,
        color_texture_0_slave,
        color_texture_1_master,
        stitched_seam_bgra8,
        cylinder_output_width,
        cylinder_output_height,
        cpst,
        row_major_rotation,
        options,
        rotated_output_width,
        rotated_output_height);
}

Result<MetalRgba16FloatFrame>
MetalGpuSession::renderDjiEisCpstCylinderGlobalRotationRgba16Float(
    const DjiEisDualCameraCpuMesh& mesh,
    const MetalRgba16FloatFrame& color_texture_0_slave,
    const MetalRgba16FloatFrame& color_texture_1_master,
    const MetalBgra8UnormFrame& stitched_seam_bgra8,
    std::size_t cylinder_output_width,
    std::size_t cylinder_output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisGlobalRotation3& row_major_rotation,
    const DjiEisCpuCylinderOptions& options,
    std::size_t rotated_output_width,
    std::size_t rotated_output_height) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal GPU Session 已被移动且尚未重新初始化");
    }
    return impl_->renderCpstCylinderGlobalRotation(
        mesh,
        color_texture_0_slave,
        color_texture_1_master,
        stitched_seam_bgra8,
        cylinder_output_width,
        cylinder_output_height,
        cpst,
        row_major_rotation,
        options,
        rotated_output_width,
        rotated_output_height);
}

Result<Rgba16FloatImage>
MetalGpuSession::renderDjiOsmo360GlobalRotationRgba16Float(
    ConstRgba16FloatImageView input,
    const DjiEisGlobalRotation3& row_major_rotation,
    std::size_t output_width,
    std::size_t output_height) {
    if (!impl_) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Metal GPU Session 已被移动且尚未重新初始化");
    }
    return impl_->renderGlobalRotation(input,
                                       row_major_rotation,
                                       output_width,
                                       output_height);
}

Result<MetalRgba16FloatFrame>
MetalGpuSession::renderDjiOsmo360GlobalRotationRgba16Float(
    const MetalRgba16FloatFrame& input,
    const DjiEisGlobalRotation3& row_major_rotation,
    std::size_t output_width,
    std::size_t output_height) {
    if (!impl_) return Status::error(ErrorCode::invalid_argument,
                                     "Metal GPU Session 已被移动");
    return impl_->renderGlobalRotation(
        input, row_major_rotation, output_width, output_height);
}

}  // namespace panostitchkit
