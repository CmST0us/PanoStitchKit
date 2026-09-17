#include "pano/platforms/metal/kernels/cylinder.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "pano/platforms/metal/render_pass.hpp"

namespace pano::platforms::metal::kernels {
namespace {

constexpr const char* kPipelineName = "cpst_cylinder";

// 源码逐字取自 src/metal_gpu.cpp 的 kPanostitchKitMetalSource：公共前导、
// panostitchkit_valid_uv，以及第 64 行之后的柱面部分。不重打。
//
// `panostitchkit_valid_uv` 带包含保护，**因为组合根会把这份源码与 PanoRect 那份
// 拼进同一个 Metal 默认库**：一个 `MetalContext` 只有一个默认库，而两个 kernel 各有
// 自己的源码。没有保护时拼接直接编译失败（"redefinition of
// panostitchkit_valid_uv"）——两份源码各自都编得过，只是从来没有人把它们放进过同一个
// 库。这就是 `assembly/` 那一层一装起来就撞到的第一件事。
constexpr const char* kCylinderShader = R"METAL(
#include <metal_stdlib>
using namespace metal;

#ifndef PANOSTITCHKIT_VALID_UV
#define PANOSTITCHKIT_VALID_UV
inline bool panostitchkit_valid_uv(float2 uv) {
    return all(isfinite(uv)) &&
           all(uv >= float2(0.0f)) && all(uv <= float2(1.0f));
}
#endif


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

fragment half4 panostitchkit_ordinary_cylinder_fragment(
    CylinderRasterData input [[stage_in]],
    texture2d<half, access::sample> slave [[texture(0)]],
    texture2d<half, access::sample> master [[texture(1)]],
    texture2d<half, access::sample> seam [[texture(2)]],
    constant CpstCylinderParams& params [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    const float lower = 0.5f - params.stitch_width * 0.5f;
    const float upper = 0.5f + params.stitch_width * 0.5f;
    const float v = input.model_uv.y;
    if (v < lower) {
        const float2 uv = (input.slave_uv - 0.5f) / params.texture_scale + 0.5f;
        return panostitchkit_valid_uv(uv) ? slave.sample(s, uv) : half4(0, 0, 0, 1);
    }
    if (v > upper) {
        const float2 uv = (input.master_uv - 0.5f) / params.texture_scale + 0.5f;
        return panostitchkit_valid_uv(uv) ? master.sample(s, uv) : half4(0, 0, 0, 1);
    }
    const float2 uv(input.model_uv.x, (v - 0.5f) / params.stitch_width + 0.5f);
    return panostitchkit_valid_uv(uv) ? seam.sample(s, uv) : half4(0, 0, 0, 1);
}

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

// 模型 UV 是 column/(W-1)、row/(H-1)。
// 两个整数分母先各自转 double 再相除，与旧实现逐字一致。
//
// 但要说清：这一条**不是**承重的。反向验证时把它换成 float 除法，一个用例都
// 不失败——这是预期而非覆盖漏洞。除法的双舍入是无害的：double 有 53 位有效，
// 而 2×24+2 = 50 ≤ 53，因此对任意 float 操作数，`float(double(a)/double(b))`
// 恒等于 `float(a)/float(b)`。1,250 万组穷举验证过，零差异。
//
// 两者真正会分叉的地方在 2²⁴ 之外——那时 `size_t → float` 的转换本身就已经
// 舍入了（例如 16777217/16777219 两条路径不同）。网格尺寸离那里差好几个数量级。
// 保留 double 写法是因为迁移期的规则是逐字搬运，不是因为它改变结果。
// 详见 docs/validation/fp-contract-hypothesis.md 末节。
std::vector<float> makeModelUv(std::size_t width, std::size_t height) {
    std::vector<float> uv(width * height * 2U);
    for (std::size_t row = 0; row < height; ++row) {
        for (std::size_t column = 0; column < width; ++column) {
            const std::size_t at = (row * width + column) * 2U;
            uv[at] = static_cast<float>(static_cast<double>(column) /
                                        static_cast<double>(width - 1U));
            uv[at + 1U] = static_cast<float>(static_cast<double>(row) /
                                             static_cast<double>(height - 1U));
        }
    }
    return uv;
}

}  // namespace

const char* cylinderShaderSource() noexcept { return kCylinderShader; }

Status CylinderOptions::validate() const {
    if (!std::isfinite(stitchWidth) || stitchWidth <= 0.0F || stitchWidth > 1.0F) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的 stitch_width 必须落在 (0, 1]");
    }
    if (!std::isfinite(textureScale) || textureScale <= 0.0F) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的 texture_scale 必须为正");
    }
    // sourceHeight 是 ext_alpha_ratio 的分母；为零会得到 inf 或 NaN，而那在
    // 着色器里不报错，只会整片变黑或变白。
    if (applyCompensation && (!std::isfinite(sourceHeight) || sourceHeight <= 0.0F)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的 source_height 必须为正");
    }
    return success();
}

Status prepareCylinder(MetalContext& context) {
    auto pipeline = context.renderPipeline(MetalContext::RenderPipelineRequest{
        kPipelineName, kCylinderVertex, kCylinderFragment,
        {kPixelFormatRgba16Float}, {}});
    if (!pipeline) return std::move(pipeline).error();
    return success();
}

#if defined(__APPLE__)

namespace {

struct CpstCylinderParams {
    float stitchWidth;
    float textureScale;
    float extAlphaRatio;
    float edgeExtAlphaRatio;
};

// 把最多四路 float 行打包成 width×1 的浮点纹理。
//
// 通道数决定像素格式：因子表是三路走 RGBA32Float，alpha 与 mean_gray 是两路走
// RG32Float。用错格式不会报错——采样时多出来的通道读到 0，表现为某一路补偿
// 整体失效。
Result<void*> uploadFactorRow(MetalResourceCache& cache, const std::string& slot,
                              std::size_t width, unsigned channels,
                              std::initializer_list<std::span<const float>> rows) {
    const unsigned long long format =
        channels <= 2U ? kPixelFormatRg32Float : kPixelFormatRgba32Float;
    const std::size_t stride = width * channels * sizeof(float);
    std::vector<float> packed(width * channels, 0.0F);
    unsigned channel = 0;
    for (const std::span<const float> row : rows) {
        if (channel >= channels) break;
        const std::size_t count = std::min(width, row.size());
        for (std::size_t index = 0; index < count; ++index) {
            packed[index * channels + channel] = row[index];
        }
        ++channel;
    }
    return cache.uploadTexture(slot, width, 1U, format, packed.data(), stride);
}

}  // namespace

Status CylinderResources::validate(bool applyCompensation) const {
    const void* const required[] = {positions, masterUv,     slaveUv,
                                    modelUv,   indices,      slaveTexture,
                                    masterTexture, seamTexture,
                                    target};
    for (const void* handle : required) {
        if (handle == nullptr) {
            // **逐样都要有。** 少一张纹理会让后面每一张都错位，而错位不报错。
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "Cylinder 的原生资源不完整");
        }
    }
    if (applyCompensation && (!factor00 || !factor01 || !alpha || !meanGray ||
                             !edgeFactor00 || !edgeFactor01 || !edgeAlpha)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder CPST tables are incomplete");
    }
    if (indexCount == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的索引数不能为零");
    }
    return success();
}

Status encodeCylinderInto(MetalContext& context,
                          const CylinderResources& resources,
                          const CylinderOptions& options,
                          const CylinderCompensationScalars& scalars,
                          std::size_t outputWidth, std::size_t outputHeight,
                          std::size_t indexCount, void* commandBuffer) {
    if (Status ok = resources.validate(options.applyCompensation); !ok) return ok;
    if (Status ok = options.validate(); !ok) return ok;
    if (outputWidth == 0 || outputHeight == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的输出尺寸为空");
    }
    if (indexCount == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的索引数不能为零");
    }
    auto pipeline = context.renderPipeline(MetalContext::RenderPipelineRequest{
        options.applyCompensation ? kPipelineName : "ordinary_cylinder", kCylinderVertex,
        options.applyCompensation ? kCylinderFragment : "panostitchkit_ordinary_cylinder_fragment",
        {kPixelFormatRgba16Float}, {}});
    if (!pipeline) return std::move(pipeline).error();

    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);

    void* attachments[] = {resources.target};
    auto pass = makeColorRenderPass(runtime, attachments);
    if (!pass) return std::move(pass).error();

    void* command = commandBuffer ? commandBuffer : runtime.send<void*>(context.commandQueue(), "commandBuffer");
    if (command == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "无法创建 command buffer");
    }
    void* encoder = runtime.send<void*>(
        command, "renderCommandEncoderWithDescriptor:", pass.value());
    if (encoder == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "无法创建 Cylinder render encoder");
    }
    runtime.send<void>(encoder, "setRenderPipelineState:", pipeline.value());
    const MtlViewport viewport{0.0, 0.0, static_cast<double>(outputWidth),
                               static_cast<double>(outputHeight), 0.0, 1.0};
    runtime.send<void>(encoder, "setViewport:", viewport);
    const auto setVertexBuffer = [&](void* buffer, std::size_t index) {
        runtime.send<void>(encoder, "setVertexBuffer:offset:atIndex:", buffer,
                           std::size_t(0), index);
    };
    setVertexBuffer(resources.positions, 0U);
    setVertexBuffer(resources.masterUv, 1U);
    setVertexBuffer(resources.slaveUv, 2U);
    setVertexBuffer(resources.modelUv, 3U);
    const auto setFragmentTexture = [&](void* texture, std::size_t index) {
        runtime.send<void>(encoder, "setFragmentTexture:atIndex:", texture, index);
    };
    // 顺序是 slave 在前、master 在后——与 PanoRect 相反。柱面 framebuffer
    // 顶部用 slave/Camera01，底部用 master/Camera00。
    setFragmentTexture(resources.slaveTexture, 0U);
    setFragmentTexture(resources.masterTexture, 1U);
    setFragmentTexture(resources.seamTexture, 2U);
    if (options.applyCompensation) {
    setFragmentTexture(resources.factor00, 3U);
    setFragmentTexture(resources.factor01, 4U);
    setFragmentTexture(resources.alpha, 5U);
    setFragmentTexture(resources.meanGray, 6U);
    setFragmentTexture(resources.edgeFactor00, 7U);
    setFragmentTexture(resources.edgeFactor01, 8U);
    setFragmentTexture(resources.edgeAlpha, 9U);
    }

    const CpstCylinderParams params{
        options.stitchWidth, options.textureScale,
        options.applyCompensation ? static_cast<float>(scalars.extAlphaHeight) / options.sourceHeight : 0.0F,
        options.applyCompensation ? static_cast<float>(scalars.edgeExtAlphaHeight) / options.sourceHeight : 0.0F};
    runtime.send<void>(encoder, "setFragmentBytes:length:atIndex:",
                       static_cast<const void*>(&params), sizeof(params),
                       std::size_t(0));
    runtime.send<void>(
        encoder,
        "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:",
        kPrimitiveTypeTriangleStrip, indexCount, kIndexTypeUInt32,
        resources.indices, std::size_t(0));
    runtime.send<void>(encoder, "endEncoding");

    return commandBuffer ? success() : commitAndWait(runtime, command, "Metal CPST Cylinder");
}

Result<void*> encodeCylinder(MetalContext& context, MetalResourceCache& cache,
                             const WarpMeshView& mesh,
                             const ColumnCompensationView& compensation,
                             const CylinderOptions& options,
                             std::size_t outputWidth, std::size_t outputHeight,
                             void* masterTexture, void* slaveTexture,
                             void* seamTexture, std::size_t seamWidth,
                             const std::string& slotPrefix) {
    if (masterTexture == nullptr || slaveTexture == nullptr ||
        seamTexture == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 缺少两眼或 seam 纹理");
    }
    if (outputWidth == 0 || outputHeight == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的输出尺寸为空");
    }
    if (Status ok = options.validate(); !ok) return std::move(ok).error();
    if (Status ok = mesh.validate(); !ok) return std::move(ok).error();
    if (Status ok = compensation.validate(); !ok) return std::move(ok).error();
    if (seamWidth != compensation.factorWidth) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的 CPST 因子宽度必须等于 seam 宽度")
            .with("factorWidth", std::to_string(compensation.factorWidth))
            .with("seamWidth", std::to_string(seamWidth));
    }

    auto pipeline = context.renderPipeline(MetalContext::RenderPipelineRequest{
        kPipelineName, kCylinderVertex, kCylinderFragment,
        {kPixelFormatRgba16Float}, {}});
    if (!pipeline) return std::move(pipeline).error();

    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);

    const std::size_t factorWidth = compensation.factorWidth;
    const std::size_t alphaWidth = compensation.alphaWidth();
    const std::size_t edgeAlphaWidth = compensation.edgeAlphaWidth();
    const std::size_t edgeFactorWidth = compensation.edgeFactorWidth();
    const bool hasAlpha = compensation.hasAlpha();
    const bool hasEdge = compensation.hasEdge();

    auto factor00 = uploadFactorRow(cache, slotPrefix + ".factor00", factorWidth, 4U,
                                    {compensation.master.luma,
                                     compensation.master.chromaRed,
                                     compensation.master.chromaBlue});
    if (!factor00) return std::move(factor00).error();
    auto factor01 = uploadFactorRow(cache, slotPrefix + ".factor01", factorWidth, 4U,
                                    {compensation.slave.luma,
                                     compensation.slave.chromaRed,
                                     compensation.slave.chromaBlue});
    if (!factor01) return std::move(factor01).error();
    auto alpha = hasAlpha
        ? uploadFactorRow(cache, slotPrefix + ".alpha", alphaWidth, 2U,
                          {compensation.alphas.master, compensation.alphas.slave})
        : uploadFactorRow(cache, slotPrefix + ".alpha", alphaWidth, 2U, {});
    if (!alpha) return std::move(alpha).error();
    // mean_gray 着色器不用，但必须占住 texture 6。
    auto meanGray = uploadFactorRow(cache, slotPrefix + ".mean_gray", factorWidth,
                                    2U,
                                    {compensation.meanGray.master,
                                     compensation.meanGray.slave});
    if (!meanGray) return std::move(meanGray).error();
    auto edgeFactor00 = hasEdge
        ? uploadFactorRow(cache, slotPrefix + ".edge_factor00", edgeFactorWidth, 4U,
                          {compensation.edgeMaster.luma,
                           compensation.edgeMaster.chromaRed,
                           compensation.edgeMaster.chromaBlue})
        : uploadFactorRow(cache, slotPrefix + ".edge_factor00", edgeFactorWidth, 4U,
                          {});
    if (!edgeFactor00) return std::move(edgeFactor00).error();
    auto edgeFactor01 = hasEdge
        ? uploadFactorRow(cache, slotPrefix + ".edge_factor01", edgeFactorWidth, 4U,
                          {compensation.edgeSlave.luma,
                           compensation.edgeSlave.chromaRed,
                           compensation.edgeSlave.chromaBlue})
        : uploadFactorRow(cache, slotPrefix + ".edge_factor01", edgeFactorWidth, 4U,
                          {});
    if (!edgeFactor01) return std::move(edgeFactor01).error();
    auto edgeAlpha = hasEdge
        ? uploadFactorRow(cache, slotPrefix + ".edge_alpha", edgeAlphaWidth, 2U,
                          {compensation.edgeAlphas.master,
                           compensation.edgeAlphas.slave})
        : uploadFactorRow(cache, slotPrefix + ".edge_alpha", edgeAlphaWidth, 2U, {});
    if (!edgeAlpha) return std::move(edgeAlpha).error();

    const std::vector<float> modelUv = makeModelUv(mesh.width, mesh.height);
    const std::pair<const char*, std::pair<const void*, std::size_t>> uploads[] = {
        {".positions", {mesh.positions.data(), mesh.positions.size_bytes()}},
        {".master_uv", {mesh.masterUv.data(), mesh.masterUv.size_bytes()}},
        {".slave_uv", {mesh.slaveUv.data(), mesh.slaveUv.size_bytes()}},
        {".model_uv", {modelUv.data(), modelUv.size() * sizeof(float)}},
        {".indices", {mesh.indices.data(), mesh.indices.size_bytes()}},
    };
    for (const auto& entry : uploads) {
        if (Status ok = cache.uploadBuffer(slotPrefix + entry.first,
                                          entry.second.first, entry.second.second);
            !ok) {
            return std::move(ok).error();
        }
    }
    const auto bufferFor = [&](const char* suffix, std::size_t bytes) {
        return cache.buffer(slotPrefix + suffix, bytes);
    };
    auto positions = bufferFor(".positions", mesh.positions.size_bytes());
    if (!positions) return std::move(positions).error();
    auto masterUv = bufferFor(".master_uv", mesh.masterUv.size_bytes());
    if (!masterUv) return std::move(masterUv).error();
    auto slaveUv = bufferFor(".slave_uv", mesh.slaveUv.size_bytes());
    if (!slaveUv) return std::move(slaveUv).error();
    auto modelUvBuffer = bufferFor(".model_uv", modelUv.size() * sizeof(float));
    if (!modelUvBuffer) return std::move(modelUvBuffer).error();
    auto indices = bufferFor(".indices", mesh.indices.size_bytes());
    if (!indices) return std::move(indices).error();

    auto target = cache.texture(
        slotPrefix + ".output",
        TextureDescriptor{outputWidth, outputHeight, kPixelFormatRgba16Float,
                          kTextureUsageRenderTarget | kTextureUsageShaderRead,
                          kStorageModeShared});
    if (!target) return std::move(target).error();

    CylinderResources resources;
    resources.positions = positions.value().buffer;
    resources.masterUv = masterUv.value().buffer;
    resources.slaveUv = slaveUv.value().buffer;
    resources.modelUv = modelUvBuffer.value().buffer;
    resources.indices = indices.value().buffer;
    resources.indexCount = mesh.indices.size();
    resources.slaveTexture = slaveTexture;
    resources.masterTexture = masterTexture;
    resources.seamTexture = seamTexture;
    resources.factor00 = factor00.value();
    resources.factor01 = factor01.value();
    resources.alpha = alpha.value();
    resources.meanGray = meanGray.value();
    resources.edgeFactor00 = edgeFactor00.value();
    resources.edgeFactor01 = edgeFactor01.value();
    resources.edgeAlpha = edgeAlpha.value();
    resources.target = target.value();

    const CylinderCompensationScalars scalars{compensation.extAlphaHeight,
                                              compensation.edgeExtAlphaHeight};
    // **两条路走同一段编码逻辑。** 各写一份的话纹理编号迟早会在其中一份上错位，
    // 而错位不报错。
    if (Status done = encodeCylinderInto(context, resources, options, scalars,
                                         outputWidth, outputHeight,
                                         mesh.indices.size());
        !done) {
        return std::move(done).error();
    }
    return target.value();
}

Result<Rgba16FloatBuffer> cylinder(MetalContext& context,
                                   MetalResourceCache& cache,
                                   const WarpMeshView& mesh,
                                   const ColumnCompensationView& compensation,
                                   const CylinderOptions& options,
                                   std::size_t outputWidth,
                                   std::size_t outputHeight,
                                   const Rgba16FloatSpan& master,
                                   const Rgba16FloatSpan& slave,
                                   std::span<const std::uint8_t> seam,
                                   std::size_t seamWidth, std::size_t seamHeight,
                                   std::size_t seamRowStride) {
    if (Status ok = master.validate(); !ok) return std::move(ok).error();
    if (Status ok = slave.validate(); !ok) return std::move(ok).error();
    if (seamWidth == 0 || seamHeight == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的 seam 尺寸为空");
    }
    const std::size_t tightRow = seamWidth * 4U;
    if (seamRowStride < tightRow ||
        seam.size() < seamRowStride * (seamHeight - 1U) + tightRow) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "Cylinder 的 seam 缓冲不足以容纳全部行");
    }

    const ObjcRuntime& runtime = context.runtime();
    AutoreleasePool pool(runtime);
    auto masterTexture = cache.uploadTexture("cpst_cylinder.master", master.width,
                                             master.height,
                                             kPixelFormatRgba16Float, master.data,
                                             master.rowStride);
    if (!masterTexture) return std::move(masterTexture).error();
    auto slaveTexture = cache.uploadTexture("cpst_cylinder.slave", slave.width,
                                            slave.height, kPixelFormatRgba16Float,
                                            slave.data, slave.rowStride);
    if (!slaveTexture) return std::move(slaveTexture).error();
    // Metal 直接消费产品的 BGRA 物理字节序，不像 GLES 那样要在 CPU 上换序。
    auto seamTexture = cache.uploadTexture("cpst_cylinder.seam", seamWidth,
                                           seamHeight, kPixelFormatBgra8Unorm,
                                           seam.data(), seamRowStride);
    if (!seamTexture) return std::move(seamTexture).error();

    auto target = encodeCylinder(context, cache, mesh, compensation, options,
                                 outputWidth, outputHeight, masterTexture.value(),
                                 slaveTexture.value(), seamTexture.value(),
                                 seamWidth);
    if (!target) return std::move(target).error();

    auto allocated = Rgba16FloatBuffer::allocate(outputWidth, outputHeight);
    if (!allocated) return std::move(allocated).error();
    Rgba16FloatBuffer image = std::move(allocated).value();
    runtime.send<void>(target.value(),
                       "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
                       static_cast<void*>(image.half_bits.data()), image.rowStride,
                       region2d(outputWidth, outputHeight), std::size_t(0));
    return image;
}

#else

// 非 Apple 上的那一份。**不是空壳**：它的契约是"如实报告不可用"——编译得过、
// 链接得上，于是"这台机器上没有 Metal"是一个可以返回的结果，而不是构建失败。
Status CylinderResources::validate(bool) const {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Status encodeCylinderInto(MetalContext&, const CylinderResources&,
                          const CylinderOptions&,
                          const CylinderCompensationScalars&, std::size_t,
                          std::size_t, std::size_t, void*) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Result<void*> encodeCylinder(MetalContext&, MetalResourceCache&,
                             const WarpMeshView&, const ColumnCompensationView&,
                             const CylinderOptions&, std::size_t, std::size_t,
                             void*, void*, void*, std::size_t,
                             const std::string&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

Result<Rgba16FloatBuffer> cylinder(MetalContext&, MetalResourceCache&,
                                   const WarpMeshView&,
                                   const ColumnCompensationView&,
                                   const CylinderOptions&, std::size_t,
                                   std::size_t, const Rgba16FloatSpan&,
                                   const Rgba16FloatSpan&,
                                   std::span<const std::uint8_t>, std::size_t,
                                   std::size_t, std::size_t) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "Metal 只在 Apple 平台可用");
}

#endif

}  // namespace pano::platforms::metal::kernels
