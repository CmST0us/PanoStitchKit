#include "pano/platforms/gles/kernels/cylinder.hpp"

#include "pano/platforms/gles/external_sampling.hpp"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "pano/platforms/gles/transfer.hpp"

namespace pano::platforms::gles::kernels {
namespace {

constexpr const char* kProgramName = "cpst_cylinder";
// 外部采样那一份是**改写出来的**，所以必须另一个 program 名：同名不同源会被
// program 缓存拒绝，而那正是它该做的。
constexpr const char* kExternalProgramName = "cpst_cylinder.external";

// 两段源码逐字取自旧实现的 kCylinderVertex / kCpstCylinderFragment，不重打。
constexpr const char* kCylinderVertex = R"GLSL(#version 310 es
precision highp float;
layout(location = 0) in vec4 in_position;
layout(location = 1) in vec2 in_master_uv;
layout(location = 2) in vec2 in_slave_uv;
layout(location = 3) in vec2 in_model_uv;
out vec2 v_master_uv;
out vec2 v_slave_uv;
out vec2 v_model_uv;
void main() {
    v_master_uv = in_master_uv;
    v_slave_uv = in_slave_uv;
    v_model_uv = in_model_uv;
    // 纵向翻一下，让光栅化直接写成自上而下——理由见 `pano_rect.cpp` 里同一处
    // 的那一段（D-8）。model_uv 是顶点属性，不跟着翻，所以分支边界不变。
    gl_Position = vec4(in_position.x, -in_position.y, in_position.zw);
}
)GLSL";

constexpr const char* kCpstCylinderFragment = R"GLSL(#version 310 es
precision highp float;
precision highp int;
precision highp sampler2D;
in vec2 v_master_uv;
in vec2 v_slave_uv;
in vec2 v_model_uv;
out vec4 out_color;

uniform highp sampler2D slave_texture;
uniform highp sampler2D master_texture;
uniform highp sampler2D seam_texture;
uniform highp sampler2D factor00_texture;
uniform highp sampler2D factor01_texture;
uniform highp sampler2D alpha_texture;
uniform highp sampler2D edge_factor00_texture;
uniform highp sampler2D edge_factor01_texture;
uniform highp sampler2D edge_alpha_texture;

uniform float stitch_width;
uniform float texture_scale;
uniform float ext_alpha_ratio;
uniform float edge_ext_alpha_ratio;
uniform int factor_width;
uniform int alpha_width;
uniform int edge_factor_width;
uniform int edge_alpha_width;

bool validUv(vec2 uv) {
    return !any(isinf(uv)) && !any(isnan(uv)) &&
           all(greaterThanEqual(uv, vec2(0.0))) &&
           all(lessThanEqual(uv, vec2(1.0)));
}

vec4 sampleRow1D(highp sampler2D tex, float u, int width) {
    float coord = u * float(width) - 0.5;
    float base = floor(coord);
    float weight = coord - base;
    int i0 = clamp(int(base), 0, width - 1);
    int i1 = clamp(int(base) + 1, 0, width - 1);
    return mix(texelFetch(tex, ivec2(i0, 0), 0),
               texelFetch(tex, ivec2(i1, 0), 0), weight);
}

const vec3 kLuma = vec3(0.29899999499320984,
                        0.5870000123977661,
                        0.11400000005960464);

vec4 applyCpst(vec4 color,
               float posx,
               float alpha_position,
               highp sampler2D factor_texture,
               int factor_texture_width,
               int alpha_channel,
               bool apply_edge,
               float edge_alpha_position,
               highp sampler2D edge_factor_texture,
               int edge_factor_texture_width,
               int edge_alpha_channel) {
    const float cr100_scale = 71.30000305175781;
    const float cb100_scale = 56.400001525878906;
    const float cr_scale = 0.71299999952316284;
    const float cb_scale = 0.56400001049041748;
    const float hundred_inverse = 0.009999999776482582;
    const float red_from_cr = 1.4025245904922485;
    const float blue_from_cb = 1.7730495929718018;
    const float green_inverse = 1.7035775184631348;

    vec3 original = color.rgb;
    float luminance = dot(original, kLuma);
    float y100 = luminance * 100.0;
    float cr100 = (original.r - luminance) * cr100_scale + 50.0;
    float cb100 = (original.b - luminance) * cb100_scale + 50.0;
    vec3 factor =
        sampleRow1D(factor_texture, posx, factor_texture_width).rgb;
    float corrected_y = min(y100 * factor.r, 100.0) * hundred_inverse;
    float corrected_cr = min(cr100 * factor.g, 100.0);
    float corrected_cb = min(cb100 * factor.b, 100.0);
    float corrected_red = corrected_y - 0.70126229524612427 +
        corrected_cr * 0.014025245793163776;
    float corrected_blue = corrected_y - 0.88652479648590088 +
        corrected_cb * 0.017730494961142540;
    float corrected_green =
        (corrected_y - corrected_red * kLuma.r -
         corrected_blue * kLuma.b) * green_inverse;
    vec4 alpha_texel =
        sampleRow1D(alpha_texture, alpha_position, alpha_width);
    float alpha = alpha_channel == 0 ? alpha_texel.r : alpha_texel.g;
    color.rgb = vec3(alpha) *
        (vec3(corrected_red, corrected_green, corrected_blue) - original) +
        original;
    if (!apply_edge) {
        return color;
    }

    vec4 edge_alpha_texel =
        sampleRow1D(edge_alpha_texture, edge_alpha_position, edge_alpha_width);
    float edge_alpha =
        edge_alpha_channel == 0 ? edge_alpha_texel.r : edge_alpha_texel.g;
    float edge_luminance = dot(color.rgb, kLuma);
    float edge_cr = (color.r - edge_luminance) * cr_scale + 0.5;
    float edge_cb = (color.b - edge_luminance) * cb_scale + 0.5;
    vec3 edge_factor =
        sampleRow1D(edge_factor_texture, posx, edge_factor_texture_width).rgb;
    float adjusted_y =
        clamp(edge_luminance + edge_factor.r * edge_alpha, 0.0, 1.0);
    float adjusted_cr = clamp(edge_cr + edge_factor.g * edge_alpha, 0.0, 1.0);
    float adjusted_cb = clamp(edge_cb + edge_factor.b * edge_alpha, 0.0, 1.0);
    float red = adjusted_y + (adjusted_cr - 0.5) * red_from_cr;
    float blue = adjusted_y + (adjusted_cb - 0.5) * blue_from_cb;
    float green =
        (adjusted_y - red * kLuma.r - blue * kLuma.b) * green_inverse;
    color.rgb = clamp(vec3(red, green, blue), 0.0, 1.0);
    return color;
}

void main() {
    float lower = 0.5 - stitch_width * 0.5;
    float upper = 0.5 + stitch_width * 0.5;
    float model_v = v_model_uv.y;
    vec4 color;
    if (model_v < lower) {
        vec2 uv = (v_slave_uv - 0.5) / texture_scale + 0.5;
        color = validUv(uv) ? texture(slave_texture, uv)
                            : vec4(0.0, 0.0, 0.0, 1.0);
    } else if (model_v > upper) {
        vec2 uv = (v_master_uv - 0.5) / texture_scale + 0.5;
        color = validUv(uv) ? texture(master_texture, uv)
                            : vec4(0.0, 0.0, 0.0, 1.0);
    } else {
        float seam_v = (model_v - 0.5) / stitch_width + 0.5;
        vec2 uv = vec2(v_model_uv.x, seam_v);
        color = validUv(uv) ? texture(seam_texture, uv)
                            : vec4(0.0, 0.0, 0.0, 1.0);
    }

    if (ext_alpha_ratio > 0.0 && model_v > upper &&
        model_v < upper + ext_alpha_ratio) {
        float alpha_position = 1.0 - (model_v - upper) / ext_alpha_ratio;
        bool apply_edge = edge_ext_alpha_ratio > 0.0 &&
            model_v < upper + edge_ext_alpha_ratio;
        float edge_position = apply_edge
            ? 1.0 - (model_v - upper) / edge_ext_alpha_ratio
            : 0.0;
        color = applyCpst(color, v_model_uv.x, alpha_position,
                          factor01_texture, factor_width, 0,
                          apply_edge, edge_position,
                          edge_factor01_texture, edge_factor_width, 0);
    } else if (ext_alpha_ratio > 0.0 &&
               model_v > lower - ext_alpha_ratio && model_v < lower) {
        float alpha_position = 1.0 -
            (model_v - (lower - ext_alpha_ratio)) / ext_alpha_ratio;
        bool apply_edge = edge_ext_alpha_ratio > 0.0 &&
            model_v > lower - edge_ext_alpha_ratio;
        float edge_position = apply_edge
            ? 1.0 - (model_v - (lower - edge_ext_alpha_ratio)) /
                edge_ext_alpha_ratio
            : 0.0;
        color = applyCpst(color, v_model_uv.x, alpha_position,
                          factor00_texture, factor_width, 1,
                          apply_edge, edge_position,
                          edge_factor00_texture, edge_factor_width, 1);
    }
    out_color = color;
}
)GLSL";

// 把最多四路 float 行打包成 width×1 的 RGBA32F 纹理。
//
// 行数少于 4 时其余通道保持全零，对应 `extAlphaHeight == 0` 的占位纹理。
// 行比 width 短时只填前面那些——旧实现就是这么做的（`std::min`），保留它，
// 因为"表比声明的宽度短"在产品数据里确实出现过。
Result<GlUint> uploadFactorRow(const GlApi& api, GlesResourceCache& cache,
                               const std::string& slot, std::size_t width,
                               std::initializer_list<std::span<const float>> rows) {
    auto lease = cache.texture(slot, TextureDescriptor{kGlRgba32f, width, 1U, false});
    if (!lease) return std::move(lease).error();
    std::vector<float> packed(width * 4U, 0.0F);
    std::size_t channel = 0;
    for (const std::span<const float> row : rows) {
        if (channel >= 4U) break;
        const std::size_t count = std::min(width, row.size());
        for (std::size_t index = 0; index < count; ++index) {
            packed[index * 4U + channel] = row[index];
        }
        ++channel;
    }
    api.glBindTexture(kGlTexture2d, lease.value().object);
    api.glPixelStorei(kGlUnpackAlignment, 4);
    api.glPixelStorei(kGlUnpackRowLength, 0);
    api.glTexSubImage2D(kGlTexture2d, 0, 0, 0, static_cast<GlSizei>(width), 1,
                        kGlRgba, kGlFloat, packed.data());
    if (Status ok = checkGlError(api, "上传逐列补偿查表纹理"); !ok) {
        return std::move(ok).error();
    }
    return lease.value().object;
}

}  // namespace

Status CylinderOptions::validate() const {
    if (!std::isfinite(stitchWidth) || stitchWidth <= 0.0F || stitchWidth > 1.0F) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的 stitch_width 必须落在 (0, 1]");
    }
    if (!std::isfinite(textureScale) || textureScale <= 0.0F) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的 texture_scale 必须为正");
    }
    // sourceHeight 是 ext_alpha_ratio 的分母，为零会得到 inf 或 NaN，
    // 而那会在着色器里变成整片黑或整片白，不会报错。
    if (!std::isfinite(sourceHeight) || sourceHeight <= 0.0F) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的 source_height 必须为正");
    }
    return {};
}

Status CylinderBindings::validate() const {
    if (slaveTexture == 0 || masterTexture == 0 || seamTexture == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 缺少两眼或 seam 纹理");
    }
    // 七张表**一张都不能缺**，包括不参与时的占位。中间少一张会让后面每一张
    // 都错位，而错位不报错，只会让某个 stage 采到别人的表。
    if (factor00 == 0 || factor01 == 0 || alpha == 0 || edgeFactor00 == 0 ||
        edgeFactor01 == 0 || edgeAlpha == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 缺少逐列补偿表（不参与时也要占位纹理）");
    }
    if (target == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 缺少渲染目标");
    }
    if (framebuffer == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 缺少调用方持有的 framebuffer");
    }
    // external 与两个描述必须同时有或同时无——判据与 `PanoRectBindings` 逐字
    // 相同。只给一半会编译通过，而后果是采样到错误的坐标系且不报错。
    if (external != (masterImage != nullptr) ||
        external != (slaveImage != nullptr)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "external 与两眼的原生描述必须同时给或同时不给");
    }
    return success();
}

Status CylinderCompensationScalars::validate() const {
    if (factorWidth == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "CPST 因子宽度不能为零");
    }
    if (extAlphaHeight < 0 || edgeExtAlphaHeight < 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "CPST 的 alpha 高度不能为负");
    }
    // alpha / edge 那几张不参与时宽度为零是合法的：占位纹理仍然绑着，着色器
    // 按宽度为零跳过插值。
    return success();
}

Status encodeCylinderInto(GlesContext& context, GlesMeshSlot& meshSlot,
                          const CylinderBindings& bindings,
                          const CylinderOptions& options,
                          const CylinderCompensationScalars& scalars,
                          std::size_t outputWidth, std::size_t outputHeight) {
    if (Status ok = bindings.validate(); !ok) return ok;
    if (Status ok = options.validate(); !ok) return ok;
    if (Status ok = scalars.validate(); !ok) return ok;
    if (outputWidth == 0 || outputHeight == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的输出尺寸为空");
    }
    if (Status current = context.makeCurrent(); !current) {
        return std::move(current).error();
    }
    // 外部采样：两眼是 DMA-BUF 导入的。改写那份片元着色器而不是另写一份——
    // 理由在 `external_sampling.hpp` 的抬头：两个变体必须逐行对应。
    std::string externalFragment;
    if (bindings.external) {
        if (!externalSamplingSupported(context.api())) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "外部纹理输入需要 GL_OES_EGL_image_external_essl3");
        }
        auto rewritten = externalSamplingSource(kCpstCylinderFragment);
        if (!rewritten) return std::move(rewritten).error();
        externalFragment = std::move(rewritten).value();
    }
    auto program = context.renderProgram(
        bindings.external ? kExternalProgramName : kProgramName, kCylinderVertex,
        bindings.external ? externalFragment.c_str() : kCpstCylinderFragment);
    if (!program) return std::move(program).error();

    const GlApi& api = context.api();
    api.glBindFramebuffer(kGlFramebuffer, bindings.framebuffer);
    api.glFramebufferTexture2D(kGlFramebuffer, kGlColorAttachment0, kGlTexture2d,
                               bindings.target, 0);
    const GlEnum drawBuffer[] = {kGlColorAttachment0};
    api.glDrawBuffers(1, drawBuffer);
    if (api.glCheckFramebufferStatus(kGlFramebuffer) != kGlFramebufferComplete) {
        return makeError(domain::platform, ErrorCode::ioError,
                         "Cylinder RGBA16Float 渲染目标不完整");
    }

    api.glDisable(kGlDepthTest);
    api.glDisable(kGlBlend);
    api.glDisable(kGlCullFace);
    api.glViewport(0, 0, static_cast<GlSizei>(outputWidth),
                   static_cast<GlSizei>(outputHeight));
    api.glClearColor(0.0F, 0.0F, 0.0F, 0.0F);
    api.glClear(kGlColorBufferBit);

    api.glUseProgram(program.value());
    const auto bind = [&](GlUint texture, GlUint unit,
                          GlEnum target = kGlTexture2d) {
        api.glActiveTexture(kGlTexture0 + unit);
        api.glBindTexture(target, texture);
    };
    // 两眼按 external 绑到不同的目标；seam 与七张表**永远是普通纹理**——它们不是
    // 解码器给的，而是这条链自己产的。
    const GlEnum eyeTarget =
        bindings.external ? kGlTextureExternalOes : kGlTexture2d;
    bind(bindings.slaveTexture, 0U, eyeTarget);
    bind(bindings.masterTexture, 1U, eyeTarget);
    bind(bindings.seamTexture, 2U);
    // 常驻的混合目标初始是 nearest 过滤（为了 imageStore）；Cylinder 必须
    // 像采样一张线性过滤的 CPU 上传那样采它，否则接缝会错一个量化级。
    api.glTexParameteri(kGlTexture2d, kGlTextureMinFilter, kGlLinear);
    api.glTexParameteri(kGlTexture2d, kGlTextureMagFilter, kGlLinear);
    bind(bindings.factor00, 3U);
    bind(bindings.factor01, 4U);
    bind(bindings.alpha, 5U);
    bind(bindings.edgeFactor00, 6U);
    bind(bindings.edgeFactor01, 7U);
    bind(bindings.edgeAlpha, 8U);

    const auto uniform = [&](const char* name) {
        return api.glGetUniformLocation(program.value(), name);
    };
    if (bindings.external) {
        // 裁剪原点与存储尺寸：EGL 图像覆盖整块存储，导入时没把 crop 告诉驱动。
        if (Status ok = bindExternalSampling(api, program.value(),
                                            kMasterSamplerName,
                                            *bindings.masterImage);
            !ok) {
            return std::move(ok).error();
        }
        if (Status ok = bindExternalSampling(api, program.value(),
                                            kSlaveSamplerName,
                                            *bindings.slaveImage);
            !ok) {
            return std::move(ok).error();
        }
        api.glUseProgram(program.value());
    }
    api.glUniform1i(uniform("slave_texture"), 0);
    api.glUniform1i(uniform("master_texture"), 1);
    api.glUniform1i(uniform("seam_texture"), 2);
    api.glUniform1i(uniform("factor00_texture"), 3);
    api.glUniform1i(uniform("factor01_texture"), 4);
    api.glUniform1i(uniform("alpha_texture"), 5);
    api.glUniform1i(uniform("edge_factor00_texture"), 6);
    api.glUniform1i(uniform("edge_factor01_texture"), 7);
    api.glUniform1i(uniform("edge_alpha_texture"), 8);
    api.glUniform1f(uniform("stitch_width"), options.stitchWidth);
    api.glUniform1f(uniform("texture_scale"), options.textureScale);
    // ext_alpha_ratio 与 Metal 的 CpstCylinderParams 完全同义：alpha 高度相对
    // **两眼原图**高度的比例，不是 seam 高度。
    api.glUniform1f(uniform("ext_alpha_ratio"),
                    static_cast<float>(scalars.extAlphaHeight) /
                        options.sourceHeight);
    api.glUniform1f(uniform("edge_ext_alpha_ratio"),
                    static_cast<float>(scalars.edgeExtAlphaHeight) /
                        options.sourceHeight);
    api.glUniform1i(uniform("factor_width"),
                    static_cast<GlInt>(scalars.factorWidth));
    api.glUniform1i(uniform("alpha_width"),
                    static_cast<GlInt>(scalars.alphaWidth));
    api.glUniform1i(uniform("edge_factor_width"),
                    static_cast<GlInt>(scalars.edgeFactorWidth));
    api.glUniform1i(uniform("edge_alpha_width"),
                    static_cast<GlInt>(scalars.edgeAlphaWidth));

    api.glDrawElements(kGlTriangleStrip, meshSlot.indexCount(), kGlUnsignedInt,
                       nullptr);
    if (Status ok = checkGlError(api, "Cylinder 绘制"); !ok) {
        return std::move(ok).error();
    }
    api.glMemoryBarrier(kGlFramebufferBarrierBit | kGlTextureFetchBarrierBit);
    return success();
}

Result<GlUint> encodeCylinder(GlesContext& context, GlesResourceCache& cache,
                              GlesMeshSlot& meshSlot, const WarpMeshView& mesh,
                              const ColumnCompensationView& compensation,
                              const CylinderOptions& options,
                              std::size_t outputWidth, std::size_t outputHeight,
                              GlUint masterTexture, GlUint slaveTexture,
                              GlUint seamTexture, std::size_t seamWidth,
                              const std::string& slotPrefix) {
    if (masterTexture == 0 || slaveTexture == 0 || seamTexture == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 缺少两眼或 seam 纹理");
    }
    if (outputWidth == 0 || outputHeight == 0) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的输出尺寸为空");
    }
    if (Status ok = options.validate(); !ok) return std::move(ok).error();
    if (Status ok = compensation.validate(); !ok) return std::move(ok).error();
    // 着色器把因子的列索引直接当 seam 的列索引用。错位不报错，只会让接缝处
    // 颜色整体偏移。
    if (seamWidth != compensation.factorWidth) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Cylinder 的 CPST 因子宽度必须等于 seam 宽度")
            .with("factorWidth", std::to_string(compensation.factorWidth))
            .with("seamWidth", std::to_string(seamWidth));
    }
    if (Status current = context.makeCurrent(); !current) {
        return std::move(current).error();
    }
    // 先把着色器编出来。`encodeCylinderInto` 也会做这一步（缓存命中），这里
    // 提前做是为了**在七次上传之前**就发现编译失败——不然那七次全是白付。
    if (auto program = context.renderProgram(kProgramName, kCylinderVertex,
                                             kCpstCylinderFragment);
        !program) {
        return std::move(program).error();
    }

    const GlApi& api = context.api();
    const std::size_t alphaWidth = compensation.alphaWidth();
    const std::size_t edgeAlphaWidth = compensation.edgeAlphaWidth();
    const std::size_t edgeFactorWidth = compensation.edgeFactorWidth();
    const bool hasAlpha = compensation.hasAlpha();
    const bool hasEdge = compensation.hasEdge();

    auto factor00 = uploadFactorRow(
        api, cache, slotPrefix + ".factor00", compensation.factorWidth,
        {compensation.master.luma, compensation.master.chromaRed,
         compensation.master.chromaBlue});
    if (!factor00) return std::move(factor00).error();
    auto factor01 = uploadFactorRow(
        api, cache, slotPrefix + ".factor01", compensation.factorWidth,
        {compensation.slave.luma, compensation.slave.chromaRed,
         compensation.slave.chromaBlue});
    if (!factor01) return std::move(factor01).error();
    // 不参与时传空行：纹理照建，内容全零。着色器的绑定编号必须对齐。
    auto alpha = hasAlpha
        ? uploadFactorRow(api, cache, slotPrefix + ".alpha", alphaWidth,
                          {compensation.alphas.master, compensation.alphas.slave})
        : uploadFactorRow(api, cache, slotPrefix + ".alpha", alphaWidth, {});
    if (!alpha) return std::move(alpha).error();
    auto edgeFactor00 = hasEdge
        ? uploadFactorRow(api, cache, slotPrefix + ".edge_factor00",
                          edgeFactorWidth,
                          {compensation.edgeMaster.luma,
                           compensation.edgeMaster.chromaRed,
                           compensation.edgeMaster.chromaBlue})
        : uploadFactorRow(api, cache, slotPrefix + ".edge_factor00",
                          edgeFactorWidth, {});
    if (!edgeFactor00) return std::move(edgeFactor00).error();
    auto edgeFactor01 = hasEdge
        ? uploadFactorRow(api, cache, slotPrefix + ".edge_factor01",
                          edgeFactorWidth,
                          {compensation.edgeSlave.luma,
                           compensation.edgeSlave.chromaRed,
                           compensation.edgeSlave.chromaBlue})
        : uploadFactorRow(api, cache, slotPrefix + ".edge_factor01",
                          edgeFactorWidth, {});
    if (!edgeFactor01) return std::move(edgeFactor01).error();
    auto edgeAlpha = hasEdge
        ? uploadFactorRow(api, cache, slotPrefix + ".edge_alpha", edgeAlphaWidth,
                          {compensation.edgeAlphas.master,
                           compensation.edgeAlphas.slave})
        : uploadFactorRow(api, cache, slotPrefix + ".edge_alpha", edgeAlphaWidth,
                          {});
    if (!edgeAlpha) return std::move(edgeAlpha).error();

    auto target = cache.texture(
        slotPrefix + ".output",
        TextureDescriptor{kGlRgba16f, outputWidth, outputHeight, false});
    if (!target) return std::move(target).error();

    // 柱面路径要 model UV——顶点着色器取 attribute 3。
    if (Status ok = meshSlot.upload(mesh, true); !ok) return std::move(ok).error();

    auto framebuffer = cache.framebuffer(slotPrefix + ".render");
    if (!framebuffer) return std::move(framebuffer).error();

    CylinderBindings bindings;
    bindings.slaveTexture = slaveTexture;
    bindings.masterTexture = masterTexture;
    bindings.seamTexture = seamTexture;
    bindings.factor00 = factor00.value();
    bindings.factor01 = factor01.value();
    bindings.alpha = alpha.value();
    bindings.edgeFactor00 = edgeFactor00.value();
    bindings.edgeFactor01 = edgeFactor01.value();
    bindings.edgeAlpha = edgeAlpha.value();
    bindings.target = target.value().object;
    bindings.framebuffer = framebuffer.value();

    CylinderCompensationScalars scalars;
    scalars.extAlphaHeight = static_cast<std::int32_t>(compensation.extAlphaHeight);
    scalars.edgeExtAlphaHeight =
        static_cast<std::int32_t>(compensation.edgeExtAlphaHeight);
    scalars.factorWidth = compensation.factorWidth;
    scalars.alphaWidth = alphaWidth;
    scalars.edgeFactorWidth = edgeFactorWidth;
    scalars.edgeAlphaWidth = edgeAlphaWidth;

    // 两条路走**同一段**编码逻辑。各写一份的那天两份会各自漂移，而漂移处
    // 恰好是"哪张表绑在哪个单元"——那种错位不报错。
    if (Status ok = encodeCylinderInto(context, meshSlot, bindings, options,
                                      scalars, outputWidth, outputHeight);
        !ok) {
        return std::move(ok).error();
    }
    return target.value().object;
}


Result<Rgba16FloatBuffer> cylinder(GlesContext& context, GlesResourceCache& cache,
                                   GlesMeshSlot& meshSlot,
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
    if (Status current = context.makeCurrent(); !current) {
        return std::move(current).error();
    }
    const GlApi& api = context.api();
    auto masterTexture = uploadRgba16Float(api, cache, "cylinder.master", master);
    if (!masterTexture) return std::move(masterTexture).error();
    auto slaveTexture = uploadRgba16Float(api, cache, "cylinder.slave", slave);
    if (!slaveTexture) return std::move(slaveTexture).error();
    auto seamTexture = uploadBgra8(api, cache, "cylinder.seam", seam, seamWidth,
                                   seamHeight, seamRowStride);
    if (!seamTexture) return std::move(seamTexture).error();

    auto target = encodeCylinder(context, cache, meshSlot, mesh, compensation,
                                 options, outputWidth, outputHeight,
                                 masterTexture.value(), slaveTexture.value(),
                                 seamTexture.value(), seamWidth);
    if (!target) return std::move(target).error();

    auto framebuffer = cache.framebuffer("cylinder.readback");
    if (!framebuffer) return std::move(framebuffer).error();
    // 光栅化现在就写成自上而下（见顶点着色器里那一段），读回**不再翻**。
    return readBackRgba16Float(api, framebuffer.value(), target.value(),
                               outputWidth, outputHeight, false);
}

}  // namespace pano::platforms::gles::kernels
