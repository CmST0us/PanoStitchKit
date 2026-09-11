#include "pano/platforms/gles/kernels/global_rotation.hpp"

#include <cmath>
#include <limits>
#include <utility>

#include "pano/platforms/gles/transfer.hpp"

namespace pano::platforms::gles::kernels {
namespace {

constexpr const char* kProgramName = "global_rotation";

// 源码逐字取自旧实现的 kGlobalRotationCompute，不重打。
constexpr const char* kGlobalRotationCompute = R"GLSL(#version 310 es
precision highp float;
precision highp int;
precision highp sampler2D;
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) writeonly uniform highp image2D dst;
uniform highp sampler2D src;
uniform vec3 row0;
uniform vec3 row1;
uniform vec3 row2;
uniform uvec2 output_size;

bool allFinite(vec3 v) {
    return !any(isinf(v)) && !any(isnan(v));
}

void main() {
    uvec2 gid = gl_GlobalInvocationID.xy;
    if (gid.x >= output_size.x || gid.y >= output_size.y) {
        return;
    }
    // Exact constants from global_rotation_fragment.air.ll. Rounded mathematical
    // pi is one ULP higher. These constants alone do not align driver trig or
    // raster coordinates; the remaining longitude seam difference is tracked.
    float pi = uintBitsToFloat(0x40490fdau);
    float two_pi = uintBitsToFloat(0x40c90fdau);
    float u = (float(gid.x) + 0.5) / float(output_size.x);
    float longitude = two_pi - u * two_pi;
    float raster_v = 1.0 - (float(gid.y) + 0.5) / float(output_size.y);
    float half_width = float(output_size.x) * 0.5;
    float adjusted_v =
        (((half_width - float(output_size.y)) * 0.5) +
         float(output_size.y) * raster_v) / half_width;
    float theta = adjusted_v * pi;
    float sin_theta = sin(theta);
    vec3 direction = vec3(cos(longitude) * sin_theta,
                          sin(longitude) * sin_theta,
                          cos(theta));
    vec3 rotated = vec3(dot(row0, direction),
                        dot(row1, direction),
                        dot(row2, direction));
    float length_squared = dot(rotated, rotated);
    if (!(length_squared > 0.0) || !allFinite(rotated)) {
        imageStore(dst, ivec2(gid), vec4(0.0, 0.0, 0.0, 1.0));
        return;
    }
    rotated *= inversesqrt(length_squared);
    float angle = atan(rotated.y, rotated.x);
    float shifted = angle + pi;
    float wrapped = shifted;
    if (shifted < 0.0) {
        wrapped = angle + uintBitsToFloat(0x4116cbe4u);
    } else if (shifted > two_pi) {
        wrapped = angle - pi;
    }
    vec2 source_uv = vec2(wrapped * uintBitsToFloat(0x3e22f984u),
                          acos(clamp(rotated.z, -1.0, 1.0)) *
                          uintBitsToFloat(0x3ea2f984u));
    if (any(isinf(source_uv)) || any(isnan(source_uv)) ||
        any(lessThan(source_uv, vec2(0.0))) ||
        any(greaterThan(source_uv, vec2(1.0)))) {
        imageStore(dst, ivec2(gid), vec4(0.0, 0.0, 0.0, 1.0));
        return;
    }
    imageStore(dst, ivec2(gid), texture(src, source_uv));
}
)GLSL";

bool finiteNonDegenerate(const GlobalRotation3& rotation) noexcept {
    for (const float value : rotation.values) {
        if (!std::isfinite(value)) return false;
    }
    const auto& m = rotation.values;
    const float determinant = m[0] * (m[4] * m[8] - m[5] * m[7]) -
                              m[1] * (m[3] * m[8] - m[5] * m[6]) +
                              m[2] * (m[3] * m[7] - m[4] * m[6]);
    return std::isfinite(determinant) && std::abs(determinant) > 1.0e-8F;
}

}  // namespace

Status validateGlobalRotation(const GlobalRotation3& rotation,
                              std::size_t inputWidth, std::size_t inputHeight,
                              std::size_t& outputWidth,
                              std::size_t& outputHeight) {
    if (!finiteNonDegenerate(rotation)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "全局旋转矩阵包含非有限值或已经退化");
    }
    if (outputWidth == 0U) outputWidth = inputWidth;
    if (outputHeight == 0U) outputHeight = inputHeight;
    // 着色器把尺寸放进 uvec2，超过 uint32 就会静默截断。
    constexpr std::size_t kMaximum =
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    if (inputWidth == 0U || inputHeight == 0U || inputWidth > kMaximum ||
        inputHeight > kMaximum || outputWidth > kMaximum ||
        outputHeight > kMaximum) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "全局旋转尺寸超出着色器的 uint32 表示范围");
    }
    return {};
}

Result<GlUint> encodeGlobalRotation(GlesContext& context,
                                   GlesResourceCache& cache, GlUint inputTexture,
                                   const GlobalRotation3& rotation,
                                   std::size_t outputWidth,
                                   std::size_t outputHeight) {
    if (inputTexture == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "全局旋转缺少输入纹理");
    }
    if (outputWidth == 0U || outputHeight == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "全局旋转的输出尺寸为空");
    }
    if (Status current = context.makeCurrent(); !current) {
        return std::move(current).error();
    }
    auto program = context.computeProgram(kProgramName, kGlobalRotationCompute);
    if (!program) return std::move(program).error();
    auto target = cache.texture(
        "global_rotation.output",
        TextureDescriptor{kGlRgba16f, outputWidth, outputHeight, false});
    if (!target) return std::move(target).error();

    const GlApi& api = context.api();
    api.glUseProgram(program.value());
    api.glActiveTexture(kGlTexture0);
    api.glBindTexture(kGlTexture2d, inputTexture);
    api.glUniform1i(api.glGetUniformLocation(program.value(), "src"), 0);
    const auto& m = rotation.values;
    api.glUniform3f(api.glGetUniformLocation(program.value(), "row0"), m[0], m[1],
                    m[2]);
    api.glUniform3f(api.glGetUniformLocation(program.value(), "row1"), m[3], m[4],
                    m[5]);
    api.glUniform3f(api.glGetUniformLocation(program.value(), "row2"), m[6], m[7],
                    m[8]);
    api.glUniform2ui(api.glGetUniformLocation(program.value(), "output_size"),
                     static_cast<GlUint>(outputWidth),
                     static_cast<GlUint>(outputHeight));
    api.glBindImageTexture(0, target.value().object, 0, kGlFalse, 0, kGlWriteOnly,
                           kGlRgba16f);
    // 工作组是 8×8，向上取整覆盖边界；着色器自己丢弃越界的调用。
    api.glDispatchCompute(static_cast<GlUint>((outputWidth + 7U) / 8U),
                          static_cast<GlUint>((outputHeight + 7U) / 8U), 1U);
    // glReadPixels 自带同步；这里只需保证 imageStore 对后续 framebuffer
    // 读取可见，不再额外 glFinish。
    api.glMemoryBarrier(kGlTextureUpdateBarrierBit | kGlFramebufferBarrierBit);
    if (Status ok = checkGlError(api, "全局旋转 compute dispatch"); !ok) {
        return std::move(ok).error();
    }
    return target.value().object;
}

Result<Rgba16FloatBuffer> globalRotation(GlesContext& context,
                                         GlesResourceCache& cache,
                                         const Rgba16FloatSpan& input,
                                         const GlobalRotation3& rotation,
                                         std::size_t outputWidth,
                                         std::size_t outputHeight) {
    if (Status valid = input.validate(); !valid) return std::move(valid).error();
    if (Status ok = validateGlobalRotation(rotation, input.width, input.height,
                                          outputWidth, outputHeight);
        !ok) {
        return std::move(ok).error();
    }
    if (Status current = context.makeCurrent(); !current) {
        return std::move(current).error();
    }
    auto source =
        uploadRgba16Float(context.api(), cache, "global_rotation.input", input);
    if (!source) return std::move(source).error();
    auto target = encodeGlobalRotation(context, cache, source.value(), rotation,
                                       outputWidth, outputHeight);
    if (!target) return std::move(target).error();
    auto framebuffer = cache.framebuffer("global_rotation.readback");
    if (!framebuffer) return std::move(framebuffer).error();
    // compute 写出的纹理首行在顶部，不需要翻转——只有光栅化产生的才需要。
    return readBackRgba16Float(context.api(), framebuffer.value(), target.value(),
                               outputWidth, outputHeight, false);
}

}  // namespace pano::platforms::gles::kernels
