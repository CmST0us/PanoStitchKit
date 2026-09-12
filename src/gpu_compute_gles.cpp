#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpu_compute_backend.hpp"
#include "internal/stage_profile.hpp"
#include "internal/gles_timer_profile.hpp"
#include "internal/native_dma_completion.hpp"
#include "panostitchkit/eis_mesh.hpp"
#include "internal/metal_reciprocal.hpp"
#include "internal/egl_display_lease.hpp"
#include "internal/dma_buf_identity.hpp"
#include "internal/gpu_bgra8_frame.hpp"
#include "internal/ai_model_dma_input.hpp"
#include "internal/gles_edge_statistics.hpp"
#include "internal/gles_ordinary_statistics.hpp"
#include "internal/pano_mask_snapshot.hpp"

namespace panostitchkit {
namespace internal {
namespace {

// EGL 与 GLES 都通过 dlopen 解析，libpanostitchkit 因此不会把 libEGL /
// libGLESv2 变成硬链接依赖：没有 GPU 栈的部署仍能加载库，只是该后端在
// create 时返回 unsupported。
#define PANOSTITCHKIT_EGL_FUNCTIONS(X)                                       \
    X(eglGetError)                                                           \
    X(eglGetDisplay)                                                         \
    X(eglInitialize)                                                         \
    X(eglTerminate)                                                          \
    X(eglBindAPI)                                                            \
    X(eglChooseConfig)                                                       \
    X(eglCreateContext)                                                      \
    X(eglDestroyContext)                                                     \
    X(eglMakeCurrent)                                                        \
    X(eglQueryString)                                                        \
    X(eglGetProcAddress)

#define PANOSTITCHKIT_GL_FUNCTIONS(X)                                        \
    X(glGetString)                                                           \
    X(glGetStringi)                                                          \
    X(glGetIntegerv)                                                         \
    X(glGetError)                                                            \
    X(glGenTextures)                                                         \
    X(glDeleteTextures)                                                      \
    X(glBindTexture)                                                         \
    X(glTexStorage2D)                                                        \
    X(glTexSubImage2D)                                                       \
    X(glTexParameteri)                                                       \
    X(glPixelStorei)                                                         \
    X(glGenFramebuffers)                                                     \
    X(glDeleteFramebuffers)                                                  \
    X(glBindFramebuffer)                                                     \
    X(glFramebufferTexture2D)                                                \
    X(glCheckFramebufferStatus)                                              \
    X(glDrawBuffers)                                                         \
    X(glReadBuffer)                                                          \
    X(glReadPixels)                                                          \
    X(glViewport)                                                            \
    X(glDisable)                                                             \
    X(glClearColor)                                                          \
    X(glClear)                                                               \
    X(glCreateShader)                                                        \
    X(glShaderSource)                                                        \
    X(glCompileShader)                                                       \
    X(glGetShaderiv)                                                         \
    X(glGetShaderInfoLog)                                                    \
    X(glDeleteShader)                                                        \
    X(glCreateProgram)                                                       \
    X(glAttachShader)                                                        \
    X(glLinkProgram)                                                         \
    X(glGetProgramiv)                                                        \
    X(glGetProgramInfoLog)                                                   \
    X(glDeleteProgram)                                                       \
    X(glUseProgram)                                                          \
    X(glGetUniformLocation)                                                  \
    X(glUniform1i)                                                           \
    X(glUniform1ui)                                                          \
    X(glUniform2ui)                                                          \
    X(glUniform1f)                                                           \
    X(glUniform2f)                                                           \
    X(glUniform3f)                                                           \
    X(glUniform3i)                                                           \
    X(glUniform4f)                                                           \
    X(glGenBuffers)                                                          \
    X(glDeleteBuffers)                                                       \
    X(glBindBufferBase)                                                       \
    X(glBindBuffer)                                                          \
    X(glBufferData)                                                          \
    X(glMapBufferRange)                                                      \
    X(glUnmapBuffer)                                                         \
    X(glBufferSubData)                                                       \
    X(glGenVertexArrays)                                                     \
    X(glDeleteVertexArrays)                                                  \
    X(glBindVertexArray)                                                     \
    X(glVertexAttribPointer)                                                 \
    X(glEnableVertexAttribArray)                                             \
    X(glDrawArrays)                                                         \
    X(glDrawElements)                                                        \
    X(glActiveTexture)                                                       \
    X(glBindImageTexture)                                                    \
    X(glDispatchCompute)                                                     \
    X(glMemoryBarrier)                                                       \
    X(glFlush)                                                              \
    X(glFinish)

struct GlApi {
#define PANOSTITCHKIT_DECLARE(name) decltype(&::name) name = nullptr;
    PANOSTITCHKIT_EGL_FUNCTIONS(PANOSTITCHKIT_DECLARE)
    PANOSTITCHKIT_GL_FUNCTIONS(PANOSTITCHKIT_DECLARE)
#undef PANOSTITCHKIT_DECLARE

    void* egl_handle = nullptr;
    void* gles_handle = nullptr;

    ~GlApi() {
        if (gles_handle != nullptr) dlclose(gles_handle);
        if (egl_handle != nullptr) dlclose(egl_handle);
    }

    Status load() {
        egl_handle = dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
        if (egl_handle == nullptr) {
            egl_handle = dlopen("libEGL.so", RTLD_NOW | RTLD_LOCAL);
        }
        if (egl_handle == nullptr) {
            return Status::error(ErrorCode::unsupported,
                                 "无法加载 libEGL，OpenGL ES 后端不可用");
        }
        gles_handle = dlopen("libGLESv2.so.2", RTLD_NOW | RTLD_LOCAL);
        if (gles_handle == nullptr) {
            gles_handle = dlopen("libGLESv2.so", RTLD_NOW | RTLD_LOCAL);
        }
        if (gles_handle == nullptr) {
            return Status::error(ErrorCode::unsupported,
                                 "无法加载 libGLESv2，OpenGL ES 后端不可用");
        }
#define PANOSTITCHKIT_RESOLVE(handle, name)                                  \
    name = reinterpret_cast<decltype(&::name)>(dlsym(handle, #name));        \
    if (name == nullptr) {                                                   \
        return Status::error(ErrorCode::unsupported,                         \
                             "OpenGL ES 后端缺少符号 " #name);               \
    }
#define PANOSTITCHKIT_RESOLVE_EGL(name) PANOSTITCHKIT_RESOLVE(egl_handle, name)
#define PANOSTITCHKIT_RESOLVE_GL(name) PANOSTITCHKIT_RESOLVE(gles_handle, name)
        PANOSTITCHKIT_EGL_FUNCTIONS(PANOSTITCHKIT_RESOLVE_EGL)
        PANOSTITCHKIT_GL_FUNCTIONS(PANOSTITCHKIT_RESOLVE_GL)
#undef PANOSTITCHKIT_RESOLVE_GL
#undef PANOSTITCHKIT_RESOLVE_EGL
#undef PANOSTITCHKIT_RESOLVE
        return Status::success();
    }
};

// ---------------------------------------------------------------------------
// 着色器
// ---------------------------------------------------------------------------

// 与 src/metal_gpu.cpp 的 panostitchkit_global_rotation_rgba16f 逐语句对应。
// gl_GlobalInvocationID.y 与 Metal 的 gid.y 一样按“第 0 行在图像首行”解释：
// 输入纹理按行 0 → texel y=0 上传，imageStore 也按同一约定写回，因此计算
// 路径不需要任何纵向翻转。
constexpr const char* kP010Compute = R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=16) in;
uniform highp usampler2D y_texture;
uniform highp usampler2D uv_texture;
layout(rgba16f,binding=0) writeonly uniform highp image2D destination;
layout(std430,binding=3) readonly buffer Parameters {
 vec4 ycbcr_to_r;vec4 ycbcr_to_g;vec4 ycbcr_to_b;
 vec4 rgb_to_y;vec4 rgb_to_cb;vec4 rgb_to_cr;
 vec4 decode_code;vec4 encode_code;vec4 code_limits;uvec4 storage;
};
float dot3(vec3 a,vec3 b){return fma(a.z,b.z,fma(a.y,b.y,a.x*b.x));}
void main(){
 ivec2 p=ivec2(gl_GlobalInvocationID.xy);
 if(any(greaterThanEqual(p,imageSize(destination))))return;
 uint y=(texelFetch(y_texture,p,0).r>>storage.x)&storage.y;
 uvec2 uv=(texelFetch(uv_texture,p/2,0).rg>>storage.x)&uvec2(storage.y);
 vec3 v=vec3((clamp(float(y),code_limits.x,code_limits.y)-decode_code.x)*decode_code.y,
 (clamp(float(uv.x),code_limits.z,code_limits.w)-decode_code.z)*decode_code.w,
 (clamp(float(uv.y),code_limits.z,code_limits.w)-decode_code.z)*decode_code.w);
 vec3 rgb=clamp(vec3(dot3(ycbcr_to_r.xyz,v),dot3(ycbcr_to_g.xyz,v),dot3(ycbcr_to_b.xyz,v)),0.0,1.0);
 imageStore(destination,p,vec4(rgb,1.0));
}
)GLSL";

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

// DMA output only: longitude is constant down each column and theta across
// each row. Generate both trigonometric pairs on this GPU with the same
// highp expressions as kGlobalRotationCompute; no CPU approximation or upload.
constexpr const char* kDmaGlobalTrigCompute = R"GLSL(#version 310 es
precision highp float;
precision highp int;
layout(local_size_x = 64, local_size_y = 1) in;
layout(rgba32f, binding = 0) writeonly uniform highp image2D trig_table;
uniform uvec2 output_size;
void main() {
    uint at = gl_GlobalInvocationID.x;
    float pi = uintBitsToFloat(0x40490fdau);
    float two_pi = uintBitsToFloat(0x40c90fdau);
    if (at < output_size.x) {
        float u = (float(at) + 0.5) / float(output_size.x);
        float longitude = two_pi - u * two_pi;
        imageStore(trig_table, ivec2(at, 0),
                   vec4(sin(longitude), cos(longitude), 0.0, 0.0));
    }
    if (at < output_size.y) {
        float raster_v = 1.0 - (float(at) + 0.5) / float(output_size.y);
        float half_width = float(output_size.x) * 0.5;
        float adjusted_v =
            (((half_width - float(output_size.y)) * 0.5) +
             float(output_size.y) * raster_v) / half_width;
        float theta = adjusted_v * pi;
        imageStore(trig_table, ivec2(at, 1),
                   vec4(sin(theta), cos(theta), 0.0, 0.0));
    }
}
)GLSL";

// PanoRect / Cylinder 都沿用 buildDjiPanoRectCpuGrid 的 [-1,1]x[1,-1] 顶点与
// triangle-strip 索引，顶点位置原样送进 gl_Position。Metal 的 NDC y 向下映射
// 到 attachment 行号，GL 则向上，因此 mesh 第 0 行会落在 framebuffer 的最后
// 一行；这一次纵向差异统一在读回时按行倒序还原，着色器里不再翻转，避免与
// viewport 原点的符号叠加成二次翻转。
constexpr const char* kPanoRectVertex = R"GLSL(#version 310 es
precision highp float;
layout(location = 0) in vec4 in_position;
layout(location = 1) in vec2 in_master_uv;
layout(location = 2) in vec2 in_slave_uv;
out vec2 v_master_uv;
out vec2 v_slave_uv;
void main() {
    v_master_uv = in_master_uv;
    v_slave_uv = in_slave_uv;
    gl_Position = in_position;
}
)GLSL";

constexpr const char* kPanoRectFragment = R"GLSL(#version 310 es
precision highp float;
precision highp sampler2D;
in vec2 v_master_uv;
in vec2 v_slave_uv;
layout(location = 0) out vec4 out_upper;
layout(location = 1) out vec4 out_lower;
uniform highp sampler2D master_texture;
uniform highp sampler2D slave_texture;
uniform highp sampler2D master_mask;
uniform highp sampler2D slave_mask;

bool validUv(vec2 uv) {
    return !any(isinf(uv)) && !any(isnan(uv)) &&
           all(greaterThanEqual(uv, vec2(0.0))) &&
           all(lessThanEqual(uv, vec2(1.0)));
}

void main() {
    out_upper = vec4(0.0);
    out_lower = vec4(0.0);
    if (validUv(v_slave_uv)) {
        vec4 raw = texture(slave_texture, v_slave_uv);
        float alpha = texture(slave_mask, v_slave_uv).r;
        out_upper = vec4(raw.rgb, alpha);
    }
    if (validUv(v_master_uv)) {
        vec4 raw = texture(master_texture, v_master_uv);
        float alpha = texture(master_mask, v_master_uv).r;
        out_lower = vec4(raw.rgb, alpha);
    }
}
)GLSL";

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
    gl_Position = in_position;
}
)GLSL";

// CPST 的 factor/alpha 是 float32 的 width x 1 查表。GL ES 3.1 不保证
// float32 纹理可线性过滤（GL_OES_texture_float_linear 是扩展），因此这里用
// texelFetch 手工复刻 Metal linear sampler 在 clamp_to_edge 下的行为：
// 采样位置 u*width-0.5，在相邻两 texel 之间线性插值，两端各自 clamp。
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

}  // namespace

// ---------------------------------------------------------------------------
// 后端实现
// ---------------------------------------------------------------------------

// 所有 GL 对象都按命名槽位跨帧缓存：纹理在尺寸/格式不变时只做
// glTexSubImage2D 内容更新，framebuffer/VAO/顶点缓冲同理。真实驱动上纹理
// 分配与释放是慢路径，逐帧 8K 输入下的分配 churn 会盖过渲染本身。
// 槽位在 destroy() 统一回收；本后端实例只被 GpuComputeSession 串行使用，
// 不需要租约模型。

class GlesComputeBackend final : public GpuComputeBackendImpl {
public:
    ~GlesComputeBackend() override { destroy(); }

    Status create() {
        if(dma_rotation_grid_step_<0)
            return Status::error(ErrorCode::invalid_argument,"PSK_DMA_ROTATION_GRID must be 0, 8, 16 or 32");
        if(dma_rotation_grid_step_ && !dma_direct_mesh_)
            return Status::error(ErrorCode::invalid_argument,"Rotation grid requires PSK_DMA_DIRECT_MESH=1");
        Status loaded = api_.load();
        if (!loaded) return loaded;
        Status context = createContext();
        if (!context) return context;
        Status programs = buildPrograms();
        if (!programs) {
            destroy();
            return programs;
        }
        collectDeviceInfo();
        gpu_profile_.initialize(api_);
        return Status::success();
    }

    // 只建立上下文并读取设备信息，不编译着色器；供 probe 使用。
    Status createForProbe() {
        Status loaded = api_.load();
        if (!loaded) return loaded;
        Status context = createContext();
        if (!context) return context;
        collectDeviceInfo();
        return Status::success();
    }

    GpuComputeDeviceInfo deviceInfo() const override { return info_; }
    Result<std::array<Image,2>> aiResample(ConstImageView,ConstImageView,std::size_t,std::size_t,DjiAiImageResampling) override;

    Result<std::array<Image,2>> aiWarp(ConstImageView,ConstImageView,const FlowField&,const std::vector<float>&,std::size_t,std::size_t,float,float,bool) override;
    Result<std::array<GLuint,2>> dispatchAiWarp(ConstImageView,ConstImageView,const FlowField&,const std::vector<float>&,std::size_t,std::size_t,float,float,bool);
    Result<AiGpuOverlap> aiOverlap(ConstImageView,ConstImageView,const FlowField&,const std::vector<std::int32_t>&,float,float,DjiAiCompensationAnalyzer&,std::int32_t,bool) override;
    Result<GpuAiOverlap> aiOverlapGpu(const DjiPanoRectGpuBgra8Pair&,const FlowField&,const std::vector<std::int32_t>&,float,float,DjiAiCompensationAnalyzer&,std::int32_t,bool) override;
    Result<DjiAiPreparedImages> aiPrepareGpu(const DjiPanoRectGpuBgra8Pair&,std::size_t,std::size_t,const DjiAiModelDmaInput&) override;
    Result<GpuAiOverlapPreparation> aiPrepareOverlapGpu(const DjiPanoRectGpuBgra8Pair&,const FlowField&,float,float,const GpuAiStatisticsRequest&) override;
    Result<GpuBgra8Frame> aiBlendOverlapGpu(const GpuAiOverlapPreparation&,const std::vector<std::int32_t>&,const DjiAiCompensationRenderFrame&,std::int32_t) override;
    Result<Image> readBgra8Frame(const GpuBgra8Frame&) override;
    GpuComputeTransferCounters transferCounters() const override {return transfer_counters_;}
    void resetTransferCounters() noexcept override {transfer_counters_={};}
    Result<FlowField> aiFinishFlow(const FlowField&) override;
    Result<DjiAiPreparedImages> aiPrepare(ConstImageView,ConstImageView,std::size_t,std::size_t) override;
    Result<DjiCompensationPreparedImages> aiPrepareCompensation(ConstImageView,ConstImageView,std::size_t,std::size_t,bool) override;
    Result<Rgba16FloatImage> convertP010(ConstP010Bt709LimitedView input) override;
    Result<DjiPanoRectBgra8Pair> panoRectDmaBufRows(
        const DjiEisDualCameraCpuMesh&,const DjiPanoRectMaskPair&,
        std::size_t,std::size_t,std::size_t,std::size_t,const DmaBufImage&,const DmaBufImage&) override;
    Result<DjiPanoRectGpuBgra8Pair> panoRectDmaBufGpuRows(
        const DjiEisDualCameraCpuMesh&,const DjiPanoRectMaskPair&,
        std::size_t,std::size_t,std::size_t,std::size_t,const DmaBufImage&,const DmaBufImage&) override;
    Status cylinderGlobalDmaBuf(
        const DjiEisDualCameraCpuMesh&,const DmaBufImage&,const DmaBufImage&,ConstImageView,
        std::size_t,std::size_t,const DjiPisFlowAiSepCpstPayload&,const DjiEisGlobalRotation3&,
        const DjiEisCpuCylinderOptions&,float,const DmaBufImage&,std::shared_ptr<DmaBufCompletion>*) override;
    Status cylinderGlobalDmaBufGpu(
        const DjiEisDualCameraCpuMesh&,const DmaBufImage&,const DmaBufImage&,const GpuBgra8Frame&,
        std::size_t,std::size_t,const DjiPisFlowAiSepCpstPayload&,const DjiEisGlobalRotation3&,
        const DjiEisCpuCylinderOptions&,float,const DmaBufImage&,std::shared_ptr<DmaBufCompletion>*) override;

    Result<DjiPanoRectBgra8Pair> panoRectP010Rows(
        const DjiEisDualCameraCpuMesh&,const DjiPanoRectMaskPair&,
        std::size_t,std::size_t,std::size_t,std::size_t,
        ConstP010Bt709LimitedView,ConstP010Bt709LimitedView) override;
    Result<Rgba16FloatImage> globalRotation(
        ConstRgba16FloatImageView input,
        const DjiEisGlobalRotation3& rotation,
        std::size_t output_width,
        std::size_t output_height) override;

    Result<Rgba16FloatImage> cpstCylinder(
        const DjiEisDualCameraCpuMesh& mesh,
        ConstRgba16FloatImageView slave,
        ConstRgba16FloatImageView master,
        ConstImageView seam,
        std::size_t output_width,
        std::size_t output_height,
        const DjiPisFlowAiSepCpstPayload& cpst,
        const DjiEisCpuCylinderOptions& options,
        float texture_scale) override;

    Result<DjiPanoRectBgra8Pair> panoRectRows(
        const DjiEisDualCameraCpuMesh& mesh,
        const DjiPanoRectMaskPair& masks,
        std::size_t output_width,
        std::size_t output_height,
        std::size_t first_row,
        std::size_t row_count,
        ConstRgba16FloatImageView master,
        ConstRgba16FloatImageView slave) override;

private:
    // Storage destruction never calls GL. The backend owns textures, while
    // these leases prevent pool reuse and the weak epoch rejects stale frames.
    struct GlesBgra8Storage final : GpuBgra8FrameStorage {
        std::weak_ptr<void> epoch;
        std::shared_ptr<void> lease;
        GLuint texture=0;
        bool flipped=false;
        // 1/2 identify the two eyes of one immutable overlap preparation.
        // Ordinary PanoRect and seam frames have zero and cannot be substituted.
        unsigned overlap_eye=0;
        bool valid() const noexcept override {return texture && lease && !epoch.expired();}
    };
    struct ResidentSlot {std::weak_ptr<void> lease;};
    std::array<ResidentSlot,3> pano_gpu_slots_;
    std::array<ResidentSlot,2> seam_gpu_slots_;
    std::array<ResidentSlot,2> overlap_gpu_slots_;
    std::shared_ptr<void> frame_epoch_=std::make_shared<int>(0);
    GpuComputeTransferCounters transfer_counters_;
    Result<std::shared_ptr<GlesBgra8Storage>> frameStorage(const GpuBgra8Frame&) const;
    GpuBgra8Frame makeFrame(GLuint,std::size_t,std::size_t,bool,std::shared_ptr<void>,unsigned overlap_eye=0);
    Result<std::array<GLuint,2>> panoRectTextureTargets(
        const DjiEisDualCameraCpuMesh&,const DjiPanoRectMaskPair&,
        std::size_t,std::size_t,std::size_t,std::size_t,GLuint,GLuint,bool,const std::string&);
    Result<DjiAiPreparedImages> aiPrepareTextures(const std::array<GLuint,2>&,std::size_t,std::size_t,bool,PixelFormat,std::size_t,std::size_t,const DjiAiModelDmaInput& = {});
    Status writeAiModelDma(const std::array<GLuint,2>&,const DjiAiModelDmaInput&);
    Result<std::array<GLuint,2>> dispatchAiWarpTextures(const std::array<GLuint,2>&,std::size_t,std::size_t,bool,const FlowField&,GLuint,std::size_t,std::size_t,float,float,bool,const std::string& output_prefix="ai.warp.output.");
    Result<GLuint> dispatchAiWarpThresholds(const std::array<GLuint,2>&,std::size_t,std::size_t,bool);
    static Result<std::string> parallelAlphaShaderSource(const char*,bool threshold_scan);
    struct TextureOverlap {DjiWarpedMaskBoundaries boundaries;DjiAiCompensationRenderFrame compensation;GLuint image;};
    struct TextureOverlapPreparation {DjiWarpedMaskBoundaries boundaries;std::array<Image,2> statistics;
        std::optional<DjiPreparedEdgeStatistics> edge_statistics;std::optional<DjiPreparedOrdinaryStatistics> ordinary_statistics;};
    Result<TextureOverlapPreparation> packOverlapReadback(const std::array<GLuint,2>&,std::size_t,std::size_t,std::size_t);
    Result<TextureOverlapPreparation> prepareOverlapWarpedTextures(const std::array<GLuint,2>&,std::size_t,std::size_t,const GpuAiStatisticsRequest&);
    Status validateOrdinaryNormalization();
    Status dispatchOrdinaryStatistics(const std::array<GLuint,2>&,std::size_t,std::size_t,std::array<float,2>);
    Result<DjiPreparedOrdinaryStatistics> readOrdinaryStatistics(std::size_t,std::size_t,std::array<float,2>);
    Status dispatchEdgeStatistics(const std::array<GLuint,2>&,std::size_t,std::size_t,float);
    Result<DjiPreparedEdgeStatistics> readEdgeStatistics(std::size_t,std::size_t,float);
    static Status validateOverlapBlend(std::size_t,std::size_t,const DjiWarpedMaskBoundaries&,const std::vector<std::int32_t>&,const DjiAiCompensation&,std::int32_t);
    Status blendOverlapWarpedTextures(const std::array<GLuint,2>&,std::size_t,std::size_t,const DjiWarpedMaskBoundaries&,const std::vector<std::int32_t>&,const DjiAiCompensation&,std::int32_t,GLuint,bool);
    Result<TextureOverlap> overlapWarpedTextures(const std::array<GLuint,2>&,std::size_t,std::size_t,const std::vector<std::int32_t>&,DjiAiCompensationAnalyzer&,std::int32_t,bool,GLuint,bool);
    Status cylinderGlobalDmaBufTexture(const DjiEisDualCameraCpuMesh&,const DmaBufImage&,const DmaBufImage&,GLuint,
        std::size_t,std::size_t,const DjiPisFlowAiSepCpstPayload&,const DjiEisGlobalRotation3&,
        const DjiEisCpuCylinderOptions&,float,const DmaBufImage&,std::shared_ptr<DmaBufCompletion>*);
    Result<GLuint> dispatchAiResample(GLuint,std::size_t,std::size_t,DjiAiImageResampling,
        const std::string&,bool,bool,float=0.f,float=1.f);
    Result<Image> readAiTexture(GLuint,std::size_t,std::size_t,PixelFormat);
    Result<DjiAiPreparedImages> packAiPreparation(const std::array<GLuint,2>&,
        const std::array<GLuint,2>&,const std::array<GLuint,2>&,PixelFormat,std::size_t,std::size_t,bool);
    Result<GLuint> uploadP010(const std::string& slot,ConstP010Bt709LimitedView input);
    Result<DjiPanoRectBgra8Pair> panoRectTextures(
        const DjiEisDualCameraCpuMesh&,const DjiPanoRectMaskPair&,
        std::size_t,std::size_t,std::size_t,std::size_t,GLuint,GLuint,bool external=false);
    Result<GLuint> importDma(const std::string&,const DmaBufImage&,bool allocation_only=false);
    static Result<std::string> externalRawSource(std::string);
    void bindDmaCrop(GLuint,const DmaBufImage&,const DmaBufImage&);
    Status retainDmaFrames(std::initializer_list<const DmaBufImage*>);
    Status finishDmaWork(const char* operation);
    Status submitDmaWork(std::shared_ptr<DmaBufCompletion>& completion,
        const DmaBufImage&,const DmaBufImage&,const DmaBufImage&);
    Status submitDmaWork(std::shared_ptr<DmaBufCompletion>&,std::initializer_list<const DmaBufImage*>);
    Status validateDmaOutputAllocation(const DmaBufImage&,const DmaBufImage&,const DmaBufImage&) const;
    // Called only after this backend's context has been made current.
    Result<GLuint> dmaGlobalTrig(std::size_t width,std::size_t height);
    Result<GLuint> cylinderTextures(const DjiEisDualCameraCpuMesh&,GLuint,GLuint,GLuint,
        std::size_t,std::size_t,const DjiPisFlowAiSepCpstPayload&,
        const DjiEisCpuCylinderOptions&,float,float,bool external=false,bool direct_mesh=false);
    // A duplicated DMA-BUF fd retains the kernel allocation without holding an
    // MPP frame reference. The latter must reach zero for decoder pool reuse.
    struct DmaAllocation {
        int fd=-1;
        struct stat identity{};
        ~DmaAllocation(){if(fd>=0)::close(fd);}
    };
    static bool sameDmaAllocation(const struct stat& a,const struct stat& b) noexcept {
        return a.st_dev==b.st_dev && a.st_ino==b.st_ino && a.st_mode==b.st_mode &&
               a.st_rdev==b.st_rdev && a.st_size==b.st_size;
    }
    static bool sameDmaLayout(const DmaBufImage& a,const DmaBufImage& b) noexcept {
        // Single-fd images have implicit linear planes or fixed sparse AFBC.
        // YUV color/range hints are fixed to BT.709 limited by importDma.
        return a.width==b.width && a.height==b.height &&
               a.stride_bytes==b.stride_bytes && a.storage_height==b.storage_height &&
               a.size_bytes==b.size_bytes && a.format==b.format &&
               a.storage_width==b.storage_width && a.crop_left==b.crop_left && a.crop_top==b.crop_top;
    }
    static Result<struct stat> dmaAllocationIdentity(int fd) {
        struct stat identity{};
        if(::fstat(fd,&identity)!=0 || identity.st_ino==0)
            return Status::error(ErrorCode::invalid_argument,"DMA-BUF allocation identity is unavailable");
        return identity;
    }
    struct ImportedDma {
        GLuint texture=0;
        EGLImageKHR image=EGL_NO_IMAGE_KHR;
        DmaBufImage buffer;
        GLenum target=GL_TEXTURE_2D;
        std::shared_ptr<DmaAllocation> allocation;
    };
    struct DmaCache {
        // MRU first. Allocation mode holds only duplicated fds; legacy mode
        // retains the original frame lease and preserves its strict identity.
        std::vector<ImportedDma> slots;
        std::uint64_t hits=0,imports=0,evictions=0;
        static void count(std::uint64_t& value) noexcept {
            if(value!=std::numeric_limits<std::uint64_t>::max())++value;
        }
    };
    std::unordered_map<std::string,DmaCache> dma_slots_;
    const bool dma_allocation_cache_=[] {
        const char* value=std::getenv("PSK_DMA_ALLOCATION_CACHE");
        return !value || std::strcmp(value,"0")!=0;
    }();
    // MPP negotiates at most 24 output allocations per decoder. Cover that
    // working set without pinning its decoded frames; retain legacy's 3 slots.
    static constexpr std::size_t dma_allocation_capacity_=24;
    // PanoRect can return before GPU completion, even when no Cylinder follows.
    // Bound those dependencies independently of import-cache hits/evictions.
    static constexpr std::size_t dma_pending_capacity_=8;
    std::vector<std::shared_ptr<void>> dma_pending_leases_;
    std::vector<std::shared_ptr<NativeDmaCompletion>> dma_submissions_;
    std::uint64_t dma_lease_finishes_=0;
    std::size_t dma_pending_peak_=0;
    const bool dma_cache_front_=[] {
        const char* value=std::getenv("PSK_DMA_CACHE_FRONT");
        return value && std::strcmp(value,"1")==0;
    }();
    const bool dma_cache_profile_=[] {
        const char* value=std::getenv("PSK_PROFILE");
        return value && *value=='1';
    }();
    GLuint ai_overlap_bounds_program_=0,ai_overlap_blend_program_=0;
    GLuint ai_overlap_bounds_buffer_=0,ai_overlap_params_buffer_=0,ai_overlap_blend_buffer_=0;
    GLuint dma_global_program_=0;
    bool dma_global_external_=false;
    GLuint dma_direct_vao_=0;
    GLuint dma_rotation_grid_program_=0;
    const int dma_rotation_grid_step_=[] {
        const char* v=std::getenv("PSK_DMA_ROTATION_GRID");
        if(!v || !std::strcmp(v,"0"))return 0;
        if(!std::strcmp(v,"8"))return 8;
        if(!std::strcmp(v,"16"))return 16;
        if(!std::strcmp(v,"32"))return 32;
        return -1;
    }();
    static Result<std::string> rotationGridGlobalSource(std::string);
    Result<GLuint> dmaRotationGrid(const DjiEisGlobalRotation3&,std::size_t,std::size_t);
    const bool dma_direct_mesh_=[] {
        const char* value=std::getenv("PSK_DMA_DIRECT_MESH");return value && !std::strcmp(value,"1");
    }();
    static Result<std::string> directMeshGlobalSource(std::string,bool);
    Status bindDirectMeshInputs(GLuint,GLuint,GLuint,const DjiPisFlowAiSepCpstPayload&,
        const DjiEisCpuCylinderOptions&,float,float,bool);

    GLuint ai_warp_threshold_program_=0;
    const bool gles_parallel_alpha_=[] {
        const char* value=std::getenv("PSK_GLES_PARALLEL_ALPHA");
        return value && std::strcmp(value,"1")==0;
    }();
    struct WarpThresholdContent {GLuint texture=0;std::size_t height=0;} warp_threshold_content_;
    GLuint dma_global_trig_program_=0;
    GLint dma_global_trig_output_size_=-1;
    const bool dma_global_trig_enabled_=[] {
        const char* value=std::getenv("PSK_DMA_GLOBAL_TRIG");
        return !value || std::strcmp(value,"0")!=0;
    }();
    struct DmaGlobalTrigContent {
        GLuint texture=0;
        std::size_t width=0,height=0;
    } dma_global_trig_content_;
    GLuint p010_program_=0, p010_parameters_=0, ai_resample_program_=0, ai_native_resample_program_=0, ai_box_program_=0, ai_warp_program_=0, ai_warp_thresholds_=0;
    GLuint ai_pack_program_=0,ai_pack_buffer_=0,ai_model_dma_program_=0;
    GLuint ai_statistics_pack_program_=0,ai_statistics_pack_buffer_=0;
    GLint ai_statistics_pack_columns_=-1,ai_statistics_pack_size_=-1;
    std::size_t ai_statistics_pack_bytes_=0;
    GLuint ai_edge_program_=0,ai_edge_tables_=0,ai_edge_output_=0;
    std::size_t ai_edge_table_height_=0,ai_edge_output_bytes_=0;
    float ai_edge_table_threshold_=0;
    std::vector<std::uint32_t> ai_edge_bins_;
    GLuint ai_ordinary_program_=0,ai_ordinary_buffers_[3]{};
    std::size_t ai_ordinary_table_height_=0,ai_ordinary_raw_bytes_=0,ai_ordinary_compact_bytes_=0;
    std::array<float,2> ai_ordinary_thresholds_{};
    std::vector<std::uint32_t> ai_ordinary_words_;
    bool ai_ordinary_normalization_valid_=false;
    const bool ai_ordinary_statistics_enabled_=[] {
        const auto* value=std::getenv("PSK_GLES_ORDINARY_STATISTICS");
        return value && std::strcmp(value,"1")==0;
    }();
    const bool ai_edge_statistics_enabled_=[] {
        const auto* value=std::getenv("PSK_GLES_EDGE_STATISTICS");
        return value && std::strcmp(value,"1")==0;
    }();
    const bool ai_statistics_pack_enabled_=[] {
        const auto* value=std::getenv("PSK_GLES_PACK_STATISTICS");
        return !value || std::strcmp(value,"0")!=0;
    }();
    GLint ai_pack_motion_size_=-1,ai_pack_skip_model_=-1;
    std::size_t ai_pack_bytes_=0;
    const bool ai_pack_readback_enabled_=[] {
        const auto* value=std::getenv("PSK_GLES_PACK_READBACK");
        return !value || std::strcmp(value,"0")!=0;
    }();
    struct TextureSlot {
        GLuint id = 0U;
        GLenum format = 0U;
        std::size_t width = 0U;
        std::size_t height = 0U;
    };

    // PanoRect 与 Cylinder 的网格缓冲。positions/model_uv/indices 只依赖网格
    // 尺寸，尺寸不变时跨帧保留；两眼 UV 每帧 glBufferSubData 重传。
    struct MeshSlot {
        GLuint vertex_array = 0U;
        GLuint positions = 0U;
        GLuint master_uv = 0U;
        GLuint slave_uv = 0U;
        GLuint model_uv = 0U;
        GLuint indices = 0U;
        std::size_t grid_width = 0U;
        std::size_t grid_height = 0U;
        bool with_model_uv = false;
        GLsizei index_count = 0;
    };

    GlApi api_;
    GlesTimerProfile gpu_profile_;
    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLContext context_ = EGL_NO_CONTEXT;
    GpuComputeDeviceInfo info_;
    GLuint global_rotation_program_ = 0U;
    GLuint pano_rect_program_ = 0U;
    GLuint cylinder_program_ = 0U;
    GLuint external_pano_rect_program_ = 0U;
    GLuint external_cylinder_program_ = 0U;

    std::unordered_map<std::string, TextureSlot> texture_slots_;
    struct MaskContent {
        GLuint texture = 0;
        std::size_t width = 0, height = 0;
        std::vector<std::uint8_t> encoded_red;
        std::weak_ptr<const void> immutable_owner;
    };
    std::unordered_map<std::string, MaskContent> mask_content_slots_;
    std::unordered_map<std::string, GLuint> framebuffer_slots_;
    MeshSlot pano_rect_mesh_;
    MeshSlot cylinder_mesh_;

    // 每帧变化的 uniform 位置在 link 时缓存；sampler 单元在 link 时一次性
    // 绑定（它们从不改变），不进入逐帧路径。
    struct GlobalRotationUniforms {
        GLint row0 = -1;
        GLint row1 = -1;
        GLint row2 = -1;
        GLint output_size = -1;
    };
    struct CylinderUniforms {
        GLint stitch_width = -1;
        GLint texture_scale = -1;
        GLint ext_alpha_ratio = -1;
        GLint edge_ext_alpha_ratio = -1;
        GLint factor_width = -1;
        GLint alpha_width = -1;
        GLint edge_factor_width = -1;
        GLint edge_alpha_width = -1;
    };
    GlobalRotationUniforms global_rotation_uniforms_;
    GlobalRotationUniforms dma_global_uniforms_;
    CylinderUniforms cylinder_uniforms_;
    CylinderUniforms external_cylinder_uniforms_;

    Status createContext();
    Status buildPrograms();
    Status ensureExternalPrograms();
    void collectDeviceInfo();
    void destroy();

    Status makeCurrent() {
        if (api_.eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE,
                                context_) != EGL_TRUE) {
            return Status::error(ErrorCode::io_error,
                                 "无法把 OpenGL ES 上下文设为当前");
        }
        return Status::success();
    }

    Status checkGl(const char* stage) {
        GLenum error = api_.glGetError();
        if (error == GL_NO_ERROR) return Status::success();
        // 排空错误队列，避免下一次调用误报上一次的失败。
        while (api_.glGetError() != GL_NO_ERROR) {
        }
        return Status::error(
            ErrorCode::io_error,
            std::string("OpenGL ES ") + stage + " 失败，glGetError=0x" +
                [](GLenum value) {
                    static const char* digits = "0123456789abcdef";
                    std::string text;
                    for (int shift = 12; shift >= 0; shift -= 4) {
                        text.push_back(digits[(value >> shift) & 0xfU]);
                    }
                    return text;
                }(error));
    }

    Result<GLuint> compileShader(GLenum type, const char* source,
                                 const char* label);
    Result<GLuint> linkProgram(std::vector<GLuint> shaders,
                               const char* label);

    // 尺寸/格式一致时复用既有纹理，否则重建 immutable storage。sampler
    // 参数只在创建时设置一次。
    Result<GLuint> textureForSlot(const char* slot,
                                  GLenum internal_format,
                                  std::size_t width,
                                  std::size_t height,
                                  bool linear_filter);
    Result<GLuint> framebufferForSlot(const char* slot);

    // 上传 RGBA16Float：行 0 → texel y=0，与 Metal 的纹理行序一致。
    Status uploadRgba16Float(const char* slot,
                             ConstRgba16FloatImageView view,
                             GLuint& texture);
    // BGRA8 物理字节序在上传时换成 GL 的 RGBA8。
    Status uploadBgra8(const char* slot, ConstImageView view,
                       GLuint& texture);
    // sRGB 单通道 mask，复刻 Metal 的 BGRA8Unorm_sRGB 采样 EOTF。
    Status uploadSrgbMask(const char* slot,
                          const DjiPanoRectSrgbMask& mask,
                          GLuint& texture);
    Status uploadFloatRow(
        const char* slot,
        std::size_t width,
        const std::vector<const std::vector<float>*>& sources,
        GLuint& texture);

    Status updateMeshSlot(MeshSlot& slot,
                          const DjiEisDualCameraCpuMesh& mesh,
                          bool with_model_uv);

    // flip_rows=true 用于光栅化路径：GL 的 framebuffer 原点在左下，产品图像
    // 的第 0 行在最上，因此读回时按行倒序还原。compute 路径按 texel 行号直接
    // 写入，不需要翻转。实现优先按 GL_HALF_FLOAT 直接读回（半带宽且免去
    // CPU 收窄循环），实现不支持时回退 float32 + RNE 收窄。
    Result<Rgba16FloatImage> readBackRgba16Float(GLuint framebuffer,
                                                 GLuint texture,
                                                 std::size_t width,
                                                 std::size_t height,
                                                 bool flip_rows);
    Result<Image> readBackBgra8(GLuint framebuffer,
                                GLenum attachment,
                                std::size_t width,
                                std::size_t height,bool flipped=true);
};

Status GlesComputeBackend::createContext() {
    // 依次尝试 surfaceless（Mesa）、EGL device（无 X 的 NVIDIA）与默认显示，
    // 让同一份实现覆盖容器、无头服务器与桌面会话。
    auto tryDisplay = [&](EGLDisplay candidate) {
        if (candidate == EGL_NO_DISPLAY) return false;
        if (!retainEglDisplay(api_, candidate)) return false;
        display_ = candidate;
        return true;
    };

    auto get_platform_display =
        reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
            api_.eglGetProcAddress("eglGetPlatformDisplayEXT"));
    if (get_platform_display != nullptr) {
        tryDisplay(get_platform_display(
            EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr));
        if (display_ == EGL_NO_DISPLAY) {
            tryDisplay(get_platform_display(
                EGL_PLATFORM_DEVICE_EXT, EGL_DEFAULT_DISPLAY, nullptr));
        }
    }
    if (display_ == EGL_NO_DISPLAY) {
        tryDisplay(api_.eglGetDisplay(EGL_DEFAULT_DISPLAY));
    }
    if (display_ == EGL_NO_DISPLAY) {
        return Status::error(ErrorCode::unsupported,
                             "没有可用的 EGL display，无法建立无头 GLES 上下文");
    }
    if (api_.eglBindAPI(EGL_OPENGL_ES_API) != EGL_TRUE) {
        return Status::error(ErrorCode::unsupported,
                             "当前 EGL 实现不支持 OpenGL ES API");
    }
    const EGLint config_attributes[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_NONE,
    };
    EGLConfig config = nullptr;
    EGLint config_count = 0;
    if (api_.eglChooseConfig(display_, config_attributes, &config, 1,
                             &config_count) != EGL_TRUE ||
        config_count < 1) {
        return Status::error(ErrorCode::unsupported,
                             "没有可用的 OpenGL ES 3 EGLConfig");
    }
    // compute shader 需要 ES 3.1；不接受降级到 3.0。
    const EGLint context_attributes[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3,
        EGL_CONTEXT_MINOR_VERSION, 1,
        EGL_NONE,
    };
    context_ = api_.eglCreateContext(display_, config, EGL_NO_CONTEXT,
                                     context_attributes);
    if (context_ == EGL_NO_CONTEXT) {
        return Status::error(
            ErrorCode::unsupported,
            "无法创建 OpenGL ES 3.1 上下文；GPU 计算需要 compute shader");
    }
    return makeCurrent();
}

void GlesComputeBackend::collectDeviceInfo() {
    info_.backend = GpuComputeBackend::opengl_es;
    const GLubyte* renderer = api_.glGetString(GL_RENDERER);
    const GLubyte* version = api_.glGetString(GL_VERSION);
    info_.device_name =
        renderer != nullptr ? reinterpret_cast<const char*>(renderer) : "";
    info_.api_version =
        version != nullptr ? reinterpret_cast<const char*>(version) : "";
    GLint max_texture = 0;
    api_.glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_texture);
    info_.max_texture_size =
        max_texture > 0 ? static_cast<std::size_t>(max_texture) : 0U;
    // llvmpipe / swiftshader / softpipe 都是 CPU 光栅化实现；调用方需要据此
    // 判断这条链路不能当作硬件加速使用。
    std::string lowered = info_.device_name;
    std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    info_.software_rasterizer =
        lowered.find("llvmpipe") != std::string::npos ||
        lowered.find("softpipe") != std::string::npos ||
        lowered.find("swiftshader") != std::string::npos ||
        lowered.find("swrast") != std::string::npos;
}

Result<GLuint> GlesComputeBackend::compileShader(GLenum type,
                                                 const char* source,
                                                 const char* label) {
    const GLuint shader = api_.glCreateShader(type);
    if (shader == 0U) {
        return Status::error(ErrorCode::io_error,
                             std::string("无法创建着色器 ") + label);
    }
    api_.glShaderSource(shader, 1, &source, nullptr);
    api_.glCompileShader(shader);
    GLint compiled = GL_FALSE;
    api_.glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (compiled != GL_TRUE) {
        GLint length = 0;
        api_.glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
        std::string log(static_cast<std::size_t>(std::max(length, 1)), '\0');
        api_.glGetShaderInfoLog(shader, length, nullptr, log.data());
        api_.glDeleteShader(shader);
        return Status::error(
            ErrorCode::io_error,
            std::string("着色器 ") + label + " 编译失败: " + log);
    }
    return shader;
}

Result<GLuint> GlesComputeBackend::linkProgram(std::vector<GLuint> shaders,
                                               const char* label) {
    const GLuint program = api_.glCreateProgram();
    if (program == 0U) {
        for (const GLuint shader : shaders) api_.glDeleteShader(shader);
        return Status::error(ErrorCode::io_error,
                             std::string("无法创建 program ") + label);
    }
    for (const GLuint shader : shaders) api_.glAttachShader(program, shader);
    api_.glLinkProgram(program);
    for (const GLuint shader : shaders) api_.glDeleteShader(shader);
    GLint linked = GL_FALSE;
    api_.glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (linked != GL_TRUE) {
        GLint length = 0;
        api_.glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
        std::string log(static_cast<std::size_t>(std::max(length, 1)), '\0');
        api_.glGetProgramInfoLog(program, length, nullptr, log.data());
        api_.glDeleteProgram(program);
        return Status::error(
            ErrorCode::io_error,
            std::string("program ") + label + " 链接失败: " + log);
    }
    return program;
}

Status GlesComputeBackend::buildPrograms() {
    auto compute = compileShader(
        GL_COMPUTE_SHADER, kGlobalRotationCompute, "global_rotation");
    if (!compute) return compute.status();
    auto compute_program = linkProgram({compute.value()}, "global_rotation");
    if (!compute_program) return compute_program.status();
    global_rotation_program_ = compute_program.value();

    auto rect_vertex =
        compileShader(GL_VERTEX_SHADER, kPanoRectVertex, "pano_rect.vertex");
    if (!rect_vertex) return rect_vertex.status();
    auto rect_fragment = compileShader(
        GL_FRAGMENT_SHADER, kPanoRectFragment, "pano_rect.fragment");
    if (!rect_fragment) {
        api_.glDeleteShader(rect_vertex.value());
        return rect_fragment.status();
    }
    auto rect_program = linkProgram(
        {rect_vertex.value(), rect_fragment.value()}, "pano_rect");
    if (!rect_program) return rect_program.status();
    pano_rect_program_ = rect_program.value();

    auto cylinder_vertex =
        compileShader(GL_VERTEX_SHADER, kCylinderVertex, "cylinder.vertex");
    if (!cylinder_vertex) return cylinder_vertex.status();
    auto cylinder_fragment = compileShader(
        GL_FRAGMENT_SHADER, kCpstCylinderFragment, "cylinder.fragment");
    if (!cylinder_fragment) {
        api_.glDeleteShader(cylinder_vertex.value());
        return cylinder_fragment.status();
    }
    auto cylinder_program = linkProgram(
        {cylinder_vertex.value(), cylinder_fragment.value()}, "cpst_cylinder");
    if (!cylinder_program) return cylinder_program.status();
    cylinder_program_ = cylinder_program.value();

    // sampler 单元恒定，link 后一次性绑定；每帧变化的 uniform 只缓存位置。
    const auto location = [&](GLuint program, const char* name) {
        return api_.glGetUniformLocation(program, name);
    };
    api_.glUseProgram(global_rotation_program_);
    api_.glUniform1i(location(global_rotation_program_, "src"), 0);
    global_rotation_uniforms_.row0 =
        location(global_rotation_program_, "row0");
    global_rotation_uniforms_.row1 =
        location(global_rotation_program_, "row1");
    global_rotation_uniforms_.row2 =
        location(global_rotation_program_, "row2");
    global_rotation_uniforms_.output_size =
        location(global_rotation_program_, "output_size");

    api_.glUseProgram(pano_rect_program_);
    api_.glUniform1i(location(pano_rect_program_, "master_texture"), 0);
    api_.glUniform1i(location(pano_rect_program_, "slave_texture"), 1);
    api_.glUniform1i(location(pano_rect_program_, "master_mask"), 2);
    api_.glUniform1i(location(pano_rect_program_, "slave_mask"), 3);

    api_.glUseProgram(cylinder_program_);
    api_.glUniform1i(location(cylinder_program_, "slave_texture"), 0);
    api_.glUniform1i(location(cylinder_program_, "master_texture"), 1);
    api_.glUniform1i(location(cylinder_program_, "seam_texture"), 2);
    api_.glUniform1i(location(cylinder_program_, "factor00_texture"), 3);
    api_.glUniform1i(location(cylinder_program_, "factor01_texture"), 4);
    api_.glUniform1i(location(cylinder_program_, "alpha_texture"), 5);
    api_.glUniform1i(location(cylinder_program_, "edge_factor00_texture"), 6);
    api_.glUniform1i(location(cylinder_program_, "edge_factor01_texture"), 7);
    api_.glUniform1i(location(cylinder_program_, "edge_alpha_texture"), 8);
    cylinder_uniforms_.stitch_width =
        location(cylinder_program_, "stitch_width");
    cylinder_uniforms_.texture_scale =
        location(cylinder_program_, "texture_scale");
    cylinder_uniforms_.ext_alpha_ratio =
        location(cylinder_program_, "ext_alpha_ratio");
    cylinder_uniforms_.edge_ext_alpha_ratio =
        location(cylinder_program_, "edge_ext_alpha_ratio");
    cylinder_uniforms_.factor_width =
        location(cylinder_program_, "factor_width");
    cylinder_uniforms_.alpha_width =
        location(cylinder_program_, "alpha_width");
    cylinder_uniforms_.edge_factor_width =
        location(cylinder_program_, "edge_factor_width");
    cylinder_uniforms_.edge_alpha_width =
        location(cylinder_program_, "edge_alpha_width");
    return checkGl("初始化 program 与 uniform 缓存");
}

Result<std::string> GlesComputeBackend::externalRawSource(std::string source) {
    for(const std::string name:{"master_texture","slave_texture"}) {
        const std::string sample="texture("+name+", ";
        auto at=source.find(sample);
        if(at==std::string::npos)
            return Status::error(ErrorCode::invalid_format,"External shader raw sample anchor missing");
        const std::string call="sample_"+name+"(";
        while(at!=std::string::npos){source.replace(at,sample.size(),call);at=source.find(sample,at+call.size());}
        const std::string declaration="uniform highp sampler2D "+name+";";
        at=source.find(declaration);
        if(at==std::string::npos)
            return Status::error(ErrorCode::invalid_format,"External shader raw sampler anchor missing");
        // Validate/clamp in visible coordinates first. The linear branch keeps
        // the original texture sample; AFBC padding must never enter filtering.
        source.replace(at,declaration.size(),
            "uniform highp samplerExternalOES "+name+";\n"
            "uniform vec4 "+name+"_visible;\n"
            "uniform vec2 "+name+"_storage;\n"
            "vec4 sample_"+name+"(vec2 uv){\n"
            "    if("+name+"_storage.x==0.0)return texture("+name+",uv);\n"
            "    vec2 p=clamp(uv*"+name+"_visible.xy,vec2(0.5),"+name+"_visible.xy-0.5);\n"
            "    return texture("+name+",(p+"+name+"_visible.zw)/"+name+"_storage);\n}"
        );
    }
    return source;
}
void GlesComputeBackend::bindDmaCrop(GLuint program,const DmaBufImage& master,const DmaBufImage& slave) {
    api_.glUseProgram(program);
    const auto bind=[&](const char* name,const DmaBufImage& image) {
        const std::string base=name;
        const bool afbc=image.format==DmaBufPixelFormat::afbc_yuv420_10bit;
        api_.glUniform4f(api_.glGetUniformLocation(program,(base+"_visible").c_str()),
            float(image.width),float(image.height),float(image.crop_left),float(image.crop_top));
        api_.glUniform2f(api_.glGetUniformLocation(program,(base+"_storage").c_str()),
            afbc?float(image.storage_width):0.f,afbc?float(image.storage_height):0.f);
    };
    bind("master_texture",master);bind("slave_texture",slave);
}

Status GlesComputeBackend::ensureExternalPrograms() {
    if (external_pano_rect_program_ && external_cylinder_program_) return Status::success();
    bool supported = false;
    GLint extensions = 0;
    api_.glGetIntegerv(GL_NUM_EXTENSIONS, &extensions);
    for (GLint i = 0; i < extensions; ++i) {
        const auto* name = api_.glGetStringi(GL_EXTENSIONS, GLuint(i));
        if (name && std::strcmp(reinterpret_cast<const char*>(name),
                                "GL_OES_EGL_image_external_essl3") == 0) supported = true;
    }
    if (!supported) return Status::error(ErrorCode::unsupported,
        "NV12/NV15 DMA input requires GL_OES_EGL_image_external_essl3");
    const auto build = [&](const char* vertex_source, const char* fragment_source,
                           const char* label) -> Result<GLuint> {
        std::string source = fragment_source;
        source.insert(source.find('\n') + 1, "#extension GL_OES_EGL_image_external_essl3 : require\n");
        auto external=externalRawSource(std::move(source));if(!external)return external.status();
        source=std::move(external).value();
        auto vertex = compileShader(GL_VERTEX_SHADER, vertex_source, label);
        if (!vertex) return vertex.status();
        auto fragment = compileShader(GL_FRAGMENT_SHADER, source.c_str(), label);
        if (!fragment) { api_.glDeleteShader(vertex.value()); return fragment.status(); }
        return linkProgram({vertex.value(), fragment.value()}, label);
    };
    auto pano = build(kPanoRectVertex, kPanoRectFragment, "external.pano_rect");
    if (!pano) return pano.status();
    auto cylinder = build(kCylinderVertex, kCpstCylinderFragment, "external.cylinder");
    if (!cylinder) { api_.glDeleteProgram(pano.value()); return cylinder.status(); }
    const auto sampler = [&](GLuint program, const char* name, GLint unit) {
        api_.glUniform1i(api_.glGetUniformLocation(program, name), unit);
    };
    api_.glUseProgram(pano.value());
    sampler(pano.value(), "master_texture", 0);
    sampler(pano.value(), "slave_texture", 1);
    sampler(pano.value(), "master_mask", 2);
    sampler(pano.value(), "slave_mask", 3);
    api_.glUseProgram(cylinder.value());
    const char* names[] = {"slave_texture", "master_texture", "seam_texture", "factor00_texture",
        "factor01_texture", "alpha_texture", "edge_factor00_texture", "edge_factor01_texture", "edge_alpha_texture"};
    for (GLint i = 0; i < 9; ++i) sampler(cylinder.value(), names[i], i);
    const auto location = [&](const char* name) { return api_.glGetUniformLocation(cylinder.value(), name); };
    auto& uniforms = external_cylinder_uniforms_;
    uniforms.stitch_width = location("stitch_width");
    uniforms.texture_scale = location("texture_scale");
    uniforms.ext_alpha_ratio = location("ext_alpha_ratio");
    uniforms.edge_ext_alpha_ratio = location("edge_ext_alpha_ratio");
    uniforms.factor_width = location("factor_width");
    uniforms.alpha_width = location("alpha_width");
    uniforms.edge_factor_width = location("edge_factor_width");
    uniforms.edge_alpha_width = location("edge_alpha_width");
    auto status = checkGl("External fisheye shader initialization");
    if (!status) {
        api_.glDeleteProgram(pano.value()); api_.glDeleteProgram(cylinder.value()); return status;
    }
    external_pano_rect_program_ = pano.value();
    external_cylinder_program_ = cylinder.value();
    return Status::success();
}

void GlesComputeBackend::destroy() {
    frame_epoch_.reset();
    pano_gpu_slots_={};seam_gpu_slots_={};overlap_gpu_slots_={};transfer_counters_={};
    warp_threshold_content_={};
    if (display_ != EGL_NO_DISPLAY && context_ != EGL_NO_CONTEXT) {
        api_.eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE,
                            context_);
        api_.glFinish();
        gpu_profile_.shutdown();
        auto destroyImage=reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(api_.eglGetProcAddress("eglDestroyImageKHR"));
        for(auto& entry:dma_slots_){
            const auto& cache=entry.second;
            if(dma_cache_profile_ && (cache.hits || cache.imports || cache.evictions))
                std::fprintf(stderr,"profile stage=dma_cache mode=%s policy=%s role=%s capacity=%zu hit=%llu import=%llu evict=%llu\n",
                    dma_allocation_cache_?"allocation":"frame",dma_cache_front_?"front":"lru",entry.first.c_str(),cache.slots.size(),
                    static_cast<unsigned long long>(cache.hits),
                    static_cast<unsigned long long>(cache.imports),
                    static_cast<unsigned long long>(cache.evictions));
            for(auto& slot:entry.second.slots){
                if(slot.texture)api_.glDeleteTextures(1,&slot.texture);
                if(destroyImage && slot.image!=EGL_NO_IMAGE_KHR)destroyImage(display_,slot.image);
            }
        }
        dma_slots_.clear();
        if(dma_cache_profile_ && dma_allocation_cache_)
            std::fprintf(stderr,"profile stage=dma_frame_leases capacity=%zu peak=%zu capacity_finish=%llu\n",
                dma_pending_capacity_,dma_pending_peak_,static_cast<unsigned long long>(dma_lease_finishes_));
        if(dma_global_program_)api_.glDeleteProgram(dma_global_program_);
        dma_global_program_=0;
        if(dma_rotation_grid_program_)api_.glDeleteProgram(dma_rotation_grid_program_);
        dma_rotation_grid_program_=0;
        if(dma_direct_vao_)api_.glDeleteVertexArrays(1,&dma_direct_vao_);dma_direct_vao_=0;
        if(dma_global_trig_program_)api_.glDeleteProgram(dma_global_trig_program_);
        dma_global_trig_program_=0;
        dma_global_trig_output_size_=-1;
        dma_global_uniforms_={};
        dma_global_trig_content_={};
        for (auto& entry : texture_slots_) {
            if (entry.second.id != 0U) {
                api_.glDeleteTextures(1, &entry.second.id);
            }
        }
        texture_slots_.clear();
        mask_content_slots_.clear();
        for (auto& entry : framebuffer_slots_) {
            if (entry.second != 0U) {
                api_.glDeleteFramebuffers(1, &entry.second);
            }
        }
        framebuffer_slots_.clear();
        const auto release_mesh = [&](MeshSlot& slot) {
            const GLuint buffers[] = {slot.positions, slot.master_uv,
                                      slot.slave_uv, slot.model_uv,
                                      slot.indices};
            for (const GLuint buffer : buffers) {
                if (buffer != 0U) {
                    GLuint value = buffer;
                    api_.glDeleteBuffers(1, &value);
                }
            }
            if (slot.vertex_array != 0U) {
                api_.glDeleteVertexArrays(1, &slot.vertex_array);
            }
            slot = MeshSlot{};
        };
        release_mesh(pano_rect_mesh_);
        release_mesh(cylinder_mesh_);
        if(p010_program_){api_.glDeleteProgram(p010_program_);p010_program_=0;}
        if(ai_warp_program_){api_.glDeleteProgram(ai_warp_program_);ai_warp_program_=0;}
        if(ai_warp_threshold_program_){api_.glDeleteProgram(ai_warp_threshold_program_);ai_warp_threshold_program_=0;}
        if(ai_warp_thresholds_){api_.glDeleteBuffers(1,&ai_warp_thresholds_);ai_warp_thresholds_=0;}
        if(ai_box_program_){api_.glDeleteProgram(ai_box_program_);ai_box_program_=0;}
        if(ai_resample_program_){api_.glDeleteProgram(ai_resample_program_);ai_resample_program_=0;}
        if(ai_native_resample_program_){api_.glDeleteProgram(ai_native_resample_program_);ai_native_resample_program_=0;}
        if(ai_pack_program_){api_.glDeleteProgram(ai_pack_program_);ai_pack_program_=0;}
        if(ai_pack_buffer_){api_.glDeleteBuffers(1,&ai_pack_buffer_);ai_pack_buffer_=0;}
        if(ai_model_dma_program_)api_.glDeleteProgram(ai_model_dma_program_);
        ai_model_dma_program_=0;ai_pack_bytes_=0;ai_pack_motion_size_=ai_pack_skip_model_=-1;
        if(ai_statistics_pack_program_)api_.glDeleteProgram(ai_statistics_pack_program_);
        if(ai_statistics_pack_buffer_)api_.glDeleteBuffers(1,&ai_statistics_pack_buffer_);
        ai_statistics_pack_program_=ai_statistics_pack_buffer_=0;
        ai_statistics_pack_bytes_=0;ai_statistics_pack_columns_=ai_statistics_pack_size_=-1;
        if(ai_edge_program_)api_.glDeleteProgram(ai_edge_program_);
        if(ai_edge_tables_)api_.glDeleteBuffers(1,&ai_edge_tables_);
        if(ai_edge_output_)api_.glDeleteBuffers(1,&ai_edge_output_);
        ai_edge_program_=ai_edge_tables_=ai_edge_output_=0;
        ai_edge_table_height_=ai_edge_output_bytes_=0;ai_edge_table_threshold_=0;
        ai_edge_bins_.clear();
        if(ai_ordinary_program_)api_.glDeleteProgram(ai_ordinary_program_);
        api_.glDeleteBuffers(3,ai_ordinary_buffers_);
        ai_ordinary_program_=0;for(auto& buffer:ai_ordinary_buffers_)buffer=0;
        ai_ordinary_table_height_=ai_ordinary_raw_bytes_=ai_ordinary_compact_bytes_=0;
        ai_ordinary_thresholds_={};ai_ordinary_words_.clear();ai_ordinary_normalization_valid_=false;
        if(p010_parameters_){api_.glDeleteBuffers(1,&p010_parameters_);p010_parameters_=0;}
        for(GLuint program:{ai_overlap_bounds_program_,ai_overlap_blend_program_})if(program)api_.glDeleteProgram(program);
        ai_overlap_bounds_program_=ai_overlap_blend_program_=0;
        for(GLuint buffer:{ai_overlap_bounds_buffer_,ai_overlap_params_buffer_,ai_overlap_blend_buffer_})if(buffer)api_.glDeleteBuffers(1,&buffer);
        ai_overlap_bounds_buffer_=ai_overlap_params_buffer_=ai_overlap_blend_buffer_=0;
        if (global_rotation_program_ != 0U) {
            api_.glDeleteProgram(global_rotation_program_);
            global_rotation_program_ = 0U;
        }
        if (pano_rect_program_ != 0U) {
            api_.glDeleteProgram(pano_rect_program_);
            pano_rect_program_ = 0U;
        }
        if (cylinder_program_ != 0U) {
            api_.glDeleteProgram(cylinder_program_);
            cylinder_program_ = 0U;
        }
        if (external_pano_rect_program_) api_.glDeleteProgram(external_pano_rect_program_);
        if (external_cylinder_program_) api_.glDeleteProgram(external_cylinder_program_);
        external_pano_rect_program_ = external_cylinder_program_ = 0;
        api_.eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE,
                            EGL_NO_CONTEXT);
        api_.eglDestroyContext(display_, context_);
        context_ = EGL_NO_CONTEXT;
    }
    // Keep frame dependencies through glFinish and context teardown, including
    // failed dispatches or a context lost before a normal completion boundary.
    dma_submissions_.clear();
    dma_pending_leases_.clear();
    if (display_ != EGL_NO_DISPLAY) {
        releaseEglDisplay(api_, display_);
        display_ = EGL_NO_DISPLAY;
    }
}

// ---------------------------------------------------------------------------
// 槽位缓存
// ---------------------------------------------------------------------------

Result<std::shared_ptr<GlesComputeBackend::GlesBgra8Storage>> GlesComputeBackend::frameStorage(const GpuBgra8Frame& frame) const {
    auto storage=std::dynamic_pointer_cast<GlesBgra8Storage>(GpuBgra8FrameAccess::storage(frame));
    if(!frame.valid() || !storage || storage->epoch.lock()!=frame_epoch_)
        return Status::error(ErrorCode::invalid_argument,"GPU BGRA8 frame is stale or belongs to another session");
    return storage;
}
GpuBgra8Frame GlesComputeBackend::makeFrame(GLuint texture,std::size_t w,std::size_t h,bool flipped,std::shared_ptr<void> lease,unsigned overlap_eye) {
    auto storage=std::make_shared<GlesBgra8Storage>();
    storage->epoch=frame_epoch_;storage->lease=std::move(lease);storage->texture=texture;storage->flipped=flipped;
    storage->overlap_eye=overlap_eye;
    return GpuBgra8FrameAccess::make(w,h,std::move(storage));
}
Result<Image> GlesComputeBackend::readBgra8Frame(const GpuBgra8Frame& frame) {
    auto storage=frameStorage(frame);if(!storage)return storage.status();
    auto status=makeCurrent();if(!status)return status;
    auto fbo=framebufferForSlot("resident.validation.readback");if(!fbo)return fbo.status();
    api_.glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT);
    api_.glBindFramebuffer(GL_FRAMEBUFFER,fbo.value());
    api_.glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,storage.value()->texture,0);
    if(api_.glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
        return Status::error(ErrorCode::io_error,"Resident frame readback framebuffer incomplete");
    auto result=readBackBgra8(fbo.value(),GL_COLOR_ATTACHMENT0,frame.width(),frame.height(),storage.value()->flipped);
    if(result)++transfer_counters_.explicit_bgra8_readback_count;
    return result;
}

Result<GLuint> GlesComputeBackend::textureForSlot(const char* slot,
                                                  GLenum internal_format,
                                                  std::size_t width,
                                                  std::size_t height,
                                                  bool linear_filter) {
    TextureSlot& cached = texture_slots_[slot];
    if (cached.id != 0U && cached.format == internal_format &&
        cached.width == width && cached.height == height) {
        return cached.id;
    }
    // A GL name may be recycled after reallocation. Invalidate the content
    // snapshot as well, even if the new texture eventually gets the same name.
    mask_content_slots_.erase(slot);
    if(std::strcmp(slot,"dma.global.trig")==0)dma_global_trig_content_={};
    if(std::strcmp(slot,"ai.warp.threshold.coefficients")==0)warp_threshold_content_={};
    if (cached.id != 0U) {
        api_.glDeleteTextures(1, &cached.id);
        cached = TextureSlot{};
    }
    GLuint texture = 0U;
    api_.glGenTextures(1, &texture);
    api_.glBindTexture(GL_TEXTURE_2D, texture);
    api_.glTexStorage2D(GL_TEXTURE_2D, 1, internal_format,
                        static_cast<GLsizei>(width),
                        static_cast<GLsizei>(height));
    const GLint filter = linear_filter ? GL_LINEAR : GL_NEAREST;
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    const Status status = checkGl(slot);
    if (!status) {
        api_.glDeleteTextures(1, &texture);
        return status;
    }
    cached = {texture, internal_format, width, height};
    return texture;
}

Result<GLuint> GlesComputeBackend::framebufferForSlot(const char* slot) {
    GLuint& cached = framebuffer_slots_[slot];
    if (cached == 0U) {
        api_.glGenFramebuffers(1, &cached);
        if (cached == 0U) {
            return Status::error(ErrorCode::io_error,
                                 std::string("无法创建 framebuffer ") + slot);
        }
    }
    return cached;
}

// ---------------------------------------------------------------------------
// 资源上传
// ---------------------------------------------------------------------------

Status GlesComputeBackend::uploadRgba16Float(const char* slot,
                                             ConstRgba16FloatImageView view,
                                             GLuint& texture) {
    auto cached = textureForSlot(slot, GL_RGBA16F, view.width, view.height,
                                 true);
    if (!cached) return cached.status();
    texture = cached.value();
    api_.glBindTexture(GL_TEXTURE_2D, texture);
    const std::size_t tight_row = view.width * 4U * sizeof(std::uint16_t);
    if (view.row_stride == tight_row) {
        api_.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                             static_cast<GLsizei>(view.width),
                             static_cast<GLsizei>(view.height),
                             GL_RGBA, GL_HALF_FLOAT, view.data);
    } else {
        // 行跨度不紧密时逐行上传，避免依赖 GL_UNPACK_ROW_LENGTH 的字节语义。
        for (std::size_t row = 0; row < view.height; ++row) {
            const auto* source = reinterpret_cast<const std::uint8_t*>(
                                     view.data) + row * view.row_stride;
            api_.glTexSubImage2D(GL_TEXTURE_2D, 0, 0,
                                 static_cast<GLint>(row),
                                 static_cast<GLsizei>(view.width), 1,
                                 GL_RGBA, GL_HALF_FLOAT, source);
        }
    }
    return checkGl("上传 RGBA16Float 纹理");
}

Status GlesComputeBackend::uploadBgra8(const char* slot,
                                       ConstImageView view,
                                       GLuint& texture) {
    auto cached = textureForSlot(slot, GL_RGBA8, view.width, view.height,
                                 true);
    if (!cached) return cached.status();
    texture = cached.value();
    // Metal 用 BGRA8Unorm 直接消费产品的物理字节序；GL ES 没有等价的可渲染
    // 内部格式，因此在上传时换成 RGBA8，采样结果的逻辑通道顺序保持一致。
    std::vector<std::uint8_t> rgba(view.width * view.height * 4U);
    for (std::size_t row = 0; row < view.height; ++row) {
        const std::uint8_t* source = view.data + row * view.row_stride;
        std::uint8_t* target = rgba.data() + row * view.width * 4U;
        for (std::size_t column = 0; column < view.width; ++column) {
            target[column * 4U + 0U] = source[column * 4U + 2U];
            target[column * 4U + 1U] = source[column * 4U + 1U];
            target[column * 4U + 2U] = source[column * 4U + 0U];
            target[column * 4U + 3U] = source[column * 4U + 3U];
        }
    }
    api_.glBindTexture(GL_TEXTURE_2D, texture);
    api_.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                         static_cast<GLsizei>(view.width),
                         static_cast<GLsizei>(view.height),
                         GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    return checkGl("上传 BGRA8 seam 纹理");
}

Status GlesComputeBackend::uploadSrgbMask(const char* slot,
                                          const DjiPanoRectSrgbMask& mask,
                                          GLuint& texture) {
    // **遵守 mask.srgb_sampling。** 这个后端此前一律用 GL_SRGB8_ALPHA8，
    // 于是采样时总会做一次 sRGB EOTF——而 Metal 与 CPU 两条路径都按这个标志选。
    // 1.2.11 的两个遮罩加载器把它置为 false，所以 Linux 上的 1.2.11 遮罩一直被
    // 当作 sRGB 编码采样。三条路径里只有这一条是例外。
    // 2026-09-12 改正（behavior-baseline 第 4 节第 4 条 / ROADMAP D-5）。
    // `textureForSlot` 在内部格式变化时重建纹理，所以按标志选是安全的。
    auto cached = textureForSlot(slot,
                                 mask.srgb_sampling ? GL_SRGB8_ALPHA8 : GL_RGBA8,
                                 mask.width, mask.height, true);
    if (!cached) return cached.status();
    texture = cached.value();
    auto& content = mask_content_slots_[slot];
    const auto owner=PanoMaskSnapshotScope::identityFor(mask);
    const bool same_shape=content.texture==texture && content.width==mask.width && content.height==mask.height;
    if(same_shape && owner && !content.immutable_owner.owner_before(owner) && !owner.owner_before(content.immutable_owner))
        return Status::success();
    // Any ordinary mutable call revokes the old fast identity, even if its
    // current bytes match. A later scoped call must then compare again.
    content.immutable_owner.reset();
    if(same_shape && content.encoded_red==mask.encoded_red){content.immutable_owner=owner;return Status::success();}
    // Callback owners may edit a public mask between frames; retain its bytes,
    // not its address. Invalidate before uploading so an error cannot bless
    // partially replaced texture contents as the old cached snapshot.
    content.texture = 0;
    // 产品 mask 只使用红通道，但仍以四通道到达：GL ES 核心没有单通道的 sRGB
    // 内部格式，而是否做 EOTF 由上面按 `srgb_sampling` 选的内部格式决定
    // ——与 Metal 的 BGRA8Unorm_sRGB / BGRA8Unorm 两个槽一致。
    std::vector<std::uint8_t> rgba(mask.width * mask.height * 4U);
    for (std::size_t index = 0; index < mask.encoded_red.size(); ++index) {
        const std::uint8_t value = mask.encoded_red[index];
        rgba[index * 4U + 0U] = value;
        rgba[index * 4U + 1U] = value;
        rgba[index * 4U + 2U] = value;
        rgba[index * 4U + 3U] = 255U;
    }
    api_.glBindTexture(GL_TEXTURE_2D, texture);
    api_.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                         static_cast<GLsizei>(mask.width),
                         static_cast<GLsizei>(mask.height),
                         GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    auto status = checkGl("上传 sRGB mask 纹理");
    if (!status) return status;
    content.encoded_red = mask.encoded_red;
    content.width = mask.width;
    content.height = mask.height;
    content.texture = texture;
    content.immutable_owner=owner;
    return Status::success();
}

Status GlesComputeBackend::uploadFloatRow(
    const char* slot,
    std::size_t width,
    const std::vector<const std::vector<float>*>& sources,
    GLuint& texture) {
    auto cached = textureForSlot(slot, GL_RGBA32F, width, 1U, false);
    if (!cached) return cached.status();
    texture = cached.value();
    // CPST 查表统一存成 RGBA32F 的 width x 1；着色器用 texelFetch 取值，因此
    // 不依赖 GL_OES_texture_float_linear。sources 为空时保留全零内容，对应
    // Metal 侧 ext_alpha_h==0 的占位纹理。
    std::vector<float> packed(width * 4U, 0.0F);
    for (std::size_t channel = 0; channel < sources.size() && channel < 4U;
         ++channel) {
        const std::vector<float>* source = sources[channel];
        if (source == nullptr) continue;
        const std::size_t count = std::min(width, source->size());
        for (std::size_t index = 0; index < count; ++index) {
            packed[index * 4U + channel] = (*source)[index];
        }
    }
    api_.glBindTexture(GL_TEXTURE_2D, texture);
    api_.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                         static_cast<GLsizei>(width), 1,
                         GL_RGBA, GL_FLOAT, packed.data());
    return checkGl("上传 CPST 查表纹理");
}

Status GlesComputeBackend::updateMeshSlot(MeshSlot& slot,
                                          const DjiEisDualCameraCpuMesh& mesh,
                                          bool with_model_uv) {
    const std::size_t uv_bytes =
        mesh.master.size() * sizeof(DjiPanoMeshTexCoord);
    const bool rebuild = slot.vertex_array == 0U ||
                         slot.grid_width != mesh.width ||
                         slot.grid_height != mesh.height ||
                         slot.with_model_uv != with_model_uv;
    if (rebuild) {
        auto geometry = buildDjiPanoRectCpuGrid(mesh.width, mesh.height);
        if (!geometry) return geometry.status();
        const DjiPanoCpuGrid& grid = geometry.value();
        if (grid.vertices.size() != mesh.master.size() ||
            grid.vertices.size() != mesh.slave.size()) {
            return Status::error(
                ErrorCode::invalid_argument,
                "PanoRect 网格顶点数与 mesh UV 数量不一致");
        }
        // Cylinder 的 model texcoord 不来自 DjiPanoCpuGrid（rect 网格不填该
        // 字段），而是按 column/(W-1)、row/(H-1) 现算，与 src/metal_gpu.cpp
        // 完全一致：两个整数分母先各自转 double 再相除。
        std::vector<DjiPanoMeshTexCoord> model_uv;
        if (with_model_uv) {
            model_uv.resize(mesh.width * mesh.height);
            for (std::size_t row = 0U; row < mesh.height; ++row) {
                for (std::size_t column = 0U; column < mesh.width;
                     ++column) {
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
        }

        if (slot.vertex_array != 0U) {
            const GLuint buffers[] = {slot.positions, slot.master_uv,
                                      slot.slave_uv, slot.model_uv,
                                      slot.indices};
            for (const GLuint buffer : buffers) {
                if (buffer != 0U) {
                    GLuint value = buffer;
                    api_.glDeleteBuffers(1, &value);
                }
            }
            api_.glDeleteVertexArrays(1, &slot.vertex_array);
            slot = MeshSlot{};
        }
        api_.glGenVertexArrays(1, &slot.vertex_array);
        api_.glBindVertexArray(slot.vertex_array);

        const auto create_attribute = [&](GLuint location, const void* data,
                                          std::size_t byte_size,
                                          GLint components) {
            GLuint buffer = 0U;
            api_.glGenBuffers(1, &buffer);
            api_.glBindBuffer(GL_ARRAY_BUFFER, buffer);
            api_.glBufferData(GL_ARRAY_BUFFER,
                              static_cast<GLsizeiptr>(byte_size), data,
                              GL_STATIC_DRAW);
            api_.glEnableVertexAttribArray(location);
            api_.glVertexAttribPointer(location, components, GL_FLOAT,
                                       GL_FALSE, 0, nullptr);
            return buffer;
        };
        slot.positions = create_attribute(
            0U, grid.vertices.data(),
            grid.vertices.size() * sizeof(DjiPanoMeshVertex), 4);
        // 两眼 UV 每帧变化：分配为 DYNAMIC_DRAW，内容在下方统一更新。
        slot.master_uv = create_attribute(1U, nullptr, uv_bytes, 2);
        slot.slave_uv = create_attribute(2U, nullptr, uv_bytes, 2);
        if (with_model_uv) {
            slot.model_uv = create_attribute(
                3U, model_uv.data(),
                model_uv.size() * sizeof(DjiPanoMeshTexCoord), 2);
        }
        api_.glGenBuffers(1, &slot.indices);
        api_.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, slot.indices);
        api_.glBufferData(
            GL_ELEMENT_ARRAY_BUFFER,
            static_cast<GLsizeiptr>(grid.indices.size() *
                                    sizeof(std::uint32_t)),
            grid.indices.data(), GL_STATIC_DRAW);
        slot.grid_width = mesh.width;
        slot.grid_height = mesh.height;
        slot.with_model_uv = with_model_uv;
        slot.index_count = static_cast<GLsizei>(grid.indices.size());
    } else {
        api_.glBindVertexArray(slot.vertex_array);
    }

    api_.glBindBuffer(GL_ARRAY_BUFFER, slot.master_uv);
    api_.glBufferSubData(GL_ARRAY_BUFFER, 0,
                         static_cast<GLsizeiptr>(uv_bytes),
                         mesh.master.data());
    api_.glBindBuffer(GL_ARRAY_BUFFER, slot.slave_uv);
    api_.glBufferSubData(GL_ARRAY_BUFFER, 0,
                         static_cast<GLsizeiptr>(uv_bytes),
                         mesh.slave.data());
    return checkGl("更新网格顶点缓冲");
}

// ---------------------------------------------------------------------------
// 读回
// ---------------------------------------------------------------------------

Result<Rgba16FloatImage> GlesComputeBackend::readBackRgba16Float(
    GLuint framebuffer,
    GLuint texture,
    std::size_t width,
    std::size_t height,
    bool flip_rows) {
    api_.glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    api_.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                GL_TEXTURE_2D, texture, 0);
    if (api_.glCheckFramebufferStatus(GL_FRAMEBUFFER) !=
        GL_FRAMEBUFFER_COMPLETE) {
        return Status::error(ErrorCode::io_error,
                             "RGBA16Float 读回帧缓冲不完整");
    }
    api_.glReadBuffer(GL_COLOR_ATTACHMENT0);
    api_.glPixelStorei(GL_PACK_ALIGNMENT, 1);

    auto allocated = Rgba16FloatImage::allocate(width, height);
    if (!allocated) return allocated.status();
    Rgba16FloatImage image = std::move(allocated).value();

    // 实现支持时按 GL_HALF_FLOAT 直接读回：GPU 内部已是 half，位型无损，
    // 相比 float32 读回节省一半传输并完全跳过 CPU 收窄循环。
    GLint implementation_format = 0;
    GLint implementation_type = 0;
    api_.glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_FORMAT,
                       &implementation_format);
    api_.glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_TYPE,
                       &implementation_type);
    if (implementation_format == GL_RGBA &&
        implementation_type == GL_HALF_FLOAT) {
        if (!flip_rows) {
            api_.glReadPixels(0, 0, static_cast<GLsizei>(width),
                              static_cast<GLsizei>(height), GL_RGBA,
                              GL_HALF_FLOAT, image.half_bits.data());
            const Status direct = checkGl("读回 RGBA16Float(half)");
            if (!direct) return direct;
            return image;
        }
        std::vector<std::uint16_t> rows(width * height * 4U);
        api_.glReadPixels(0, 0, static_cast<GLsizei>(width),
                          static_cast<GLsizei>(height), GL_RGBA,
                          GL_HALF_FLOAT, rows.data());
        const Status status = checkGl("读回 RGBA16Float(half)");
        if (!status) return status;
        const std::size_t row_elements = width * 4U;
        for (std::size_t row = 0; row < height; ++row) {
            std::memcpy(image.half_bits.data() + row * row_elements,
                        rows.data() + (height - 1U - row) * row_elements,
                        row_elements * sizeof(std::uint16_t));
        }
        return image;
    }

    // 回退：按 float32 读回后再用工程自有的 RNE 收窄回 binary16。
    std::vector<float> pixels(width * height * 4U);
    api_.glReadPixels(0, 0, static_cast<GLsizei>(width),
                      static_cast<GLsizei>(height), GL_RGBA, GL_FLOAT,
                      pixels.data());
    const Status status = checkGl("读回 RGBA16Float(float)");
    if (!status) return status;
    for (std::size_t row = 0; row < height; ++row) {
        const std::size_t source_row = flip_rows ? height - 1U - row : row;
        const float* source = pixels.data() + source_row * width * 4U;
        std::uint16_t* target = image.half_bits.data() + row * width * 4U;
        for (std::size_t index = 0; index < width * 4U; ++index) {
            target[index] = encodeIeee754Binary16(source[index]);
        }
    }
    return image;
}

Result<Image> GlesComputeBackend::readBackBgra8(GLuint framebuffer,
                                                GLenum attachment,
                                                std::size_t width,
                                                std::size_t height,bool flipped) {
    api_.glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    api_.glReadBuffer(attachment);
    std::vector<std::uint8_t> pixels(width * height * 4U);
    api_.glPixelStorei(GL_PACK_ALIGNMENT, 1);
    api_.glReadPixels(0, 0, static_cast<GLsizei>(width),
                      static_cast<GLsizei>(height), GL_RGBA,
                      GL_UNSIGNED_BYTE, pixels.data());
    const Status status = checkGl("读回 BGRA8 MRT");
    if (!status) return status;

    auto allocated = Image::allocate(width, height, PixelFormat::bgra8);
    if (!allocated) return allocated.status();
    Image image = std::move(allocated).value();
    // GL framebuffer 首行在底部，同时读回的是 RGBA 顺序；这里一并翻转行序
    // 并换回产品要求的 BGRA 物理字节序。
    for (std::size_t row = 0; row < height; ++row) {
        const std::uint8_t* source =
            pixels.data() + (flipped ? height - 1U - row : row) * width * 4U;
        std::uint8_t* target = image.pixels.data() + row * image.row_stride;
        for (std::size_t column = 0; column < width; ++column) {
            target[column * 4U + 0U] = source[column * 4U + 2U];
            target[column * 4U + 1U] = source[column * 4U + 1U];
            target[column * 4U + 2U] = source[column * 4U + 0U];
            target[column * 4U + 3U] = source[column * 4U + 3U];
        }
    }
    return image;
}

// ---------------------------------------------------------------------------
// stage 1：全局旋转（compute）
// ---------------------------------------------------------------------------

Result<Rgba16FloatImage> GlesComputeBackend::globalRotation(
    ConstRgba16FloatImageView input,
    const DjiEisGlobalRotation3& rotation,
    std::size_t output_width,
    std::size_t output_height) {
    const Status current = makeCurrent();
    if (!current) return current;

    GLuint source = 0U;
    Status uploaded = uploadRgba16Float("global_rotation.input", input,
                                        source);
    if (!uploaded) return uploaded;
    auto target = textureForSlot("global_rotation.output", GL_RGBA16F,
                                 output_width, output_height, false);
    if (!target) return target.status();

    api_.glUseProgram(global_rotation_program_);
    api_.glActiveTexture(GL_TEXTURE0);
    api_.glBindTexture(GL_TEXTURE_2D, source);
    const auto& m = rotation.values;
    api_.glUniform3f(global_rotation_uniforms_.row0, m[0], m[1], m[2]);
    api_.glUniform3f(global_rotation_uniforms_.row1, m[3], m[4], m[5]);
    api_.glUniform3f(global_rotation_uniforms_.row2, m[6], m[7], m[8]);
    api_.glUniform2ui(global_rotation_uniforms_.output_size,
                      static_cast<GLuint>(output_width),
                      static_cast<GLuint>(output_height));
    api_.glBindImageTexture(0, target.value(), 0, GL_FALSE, 0, GL_WRITE_ONLY,
                            GL_RGBA16F);
    const GLuint groups_x = static_cast<GLuint>((output_width + 7U) / 8U);
    const GLuint groups_y = static_cast<GLuint>((output_height + 7U) / 8U);
    api_.glDispatchCompute(groups_x, groups_y, 1U);
    // glReadPixels 自带同步；这里只需保证 imageStore 对后续 framebuffer
    // 读取可见，不再额外 glFinish。
    api_.glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT |
                         GL_FRAMEBUFFER_BARRIER_BIT);
    const Status dispatched = checkGl("全局旋转 compute dispatch");
    if (!dispatched) return dispatched;

    auto framebuffer = framebufferForSlot("global_rotation.readback");
    if (!framebuffer) return framebuffer.status();
    return readBackRgba16Float(framebuffer.value(), target.value(),
                               output_width, output_height, false);
}

// ---------------------------------------------------------------------------
// stage 2：CPST Cylinder（光栅化）
// ---------------------------------------------------------------------------

Result<Rgba16FloatImage> GlesComputeBackend::cpstCylinder(
    const DjiEisDualCameraCpuMesh& mesh,
    ConstRgba16FloatImageView slave,
    ConstRgba16FloatImageView master,
    ConstImageView seam,
    std::size_t output_width,
    std::size_t output_height,
    const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisCpuCylinderOptions& options,
    float texture_scale) {
    const Status current = makeCurrent();
    if (!current) return current;

    GLuint slave_texture = 0U;
    Status uploaded = uploadRgba16Float("cylinder.slave", slave,
                                        slave_texture);
    if (!uploaded) return uploaded;
    GLuint master_texture = 0U;
    uploaded = uploadRgba16Float("cylinder.master", master, master_texture);
    if (!uploaded) return uploaded;
    GLuint seam_texture = 0U;
    uploaded = uploadBgra8("cylinder.seam", seam, seam_texture);
    if (!uploaded) return uploaded;

    auto target=cylinderTextures(mesh,slave_texture,master_texture,seam_texture,
        output_width,output_height,cpst,options,texture_scale,float(slave.height));
    if(!target)return target.status();
    auto readback=framebufferForSlot("cylinder.readback");if(!readback)return readback.status();
    return readBackRgba16Float(readback.value(),target.value(),output_width,output_height,true);
}
Result<GLuint> GlesComputeBackend::cylinderTextures(
    const DjiEisDualCameraCpuMesh& mesh,GLuint slave_texture,GLuint master_texture,GLuint seam_texture,
    std::size_t output_width,std::size_t output_height,const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisCpuCylinderOptions& options,float texture_scale,float source_height,bool external,bool direct_mesh) {
    Status uploaded;
    const std::size_t alpha_width =
        std::max<std::size_t>(1U, static_cast<std::size_t>(cpst.ext_alpha_h));
    const std::size_t edge_alpha_width = std::max<std::size_t>(
        1U, static_cast<std::size_t>(cpst.edge_ext_alpha_h));
    const std::size_t edge_factor_width =
        cpst.edge_ext_alpha_h == 0 ? 1U : cpst.factor_width;
    const bool has_alpha = cpst.ext_alpha_h != 0;
    const bool has_edge = cpst.edge_ext_alpha_h != 0;

    GLuint factor00 = 0U;
    uploaded = uploadFloatRow("cylinder.factor00", cpst.factor_width,
                              {&cpst.y00, &cpst.cr00, &cpst.cb00}, factor00);
    if (!uploaded) return uploaded;
    GLuint factor01 = 0U;
    uploaded = uploadFloatRow("cylinder.factor01", cpst.factor_width,
                              {&cpst.y01, &cpst.cr01, &cpst.cb01}, factor01);
    if (!uploaded) return uploaded;
    GLuint alpha = 0U;
    uploaded = uploadFloatRow(
        "cylinder.alpha", alpha_width,
        has_alpha
            ? std::vector<const std::vector<float>*>{&cpst.alpha00,
                                                     &cpst.alpha01}
            : std::vector<const std::vector<float>*>{},
        alpha);
    if (!uploaded) return uploaded;
    GLuint edge_factor00 = 0U;
    uploaded = uploadFloatRow(
        "cylinder.edge_factor00", edge_factor_width,
        has_edge ? std::vector<const std::vector<float>*>{
                       &cpst.edge_y_00, &cpst.edge_cr_00, &cpst.edge_cb_00}
                 : std::vector<const std::vector<float>*>{},
        edge_factor00);
    if (!uploaded) return uploaded;
    GLuint edge_factor01 = 0U;
    uploaded = uploadFloatRow(
        "cylinder.edge_factor01", edge_factor_width,
        has_edge ? std::vector<const std::vector<float>*>{
                       &cpst.edge_y_01, &cpst.edge_cr_01, &cpst.edge_cb_01}
                 : std::vector<const std::vector<float>*>{},
        edge_factor01);
    if (!uploaded) return uploaded;
    GLuint edge_alpha = 0U;
    uploaded = uploadFloatRow(
        "cylinder.edge_alpha", edge_alpha_width,
        has_edge ? std::vector<const std::vector<float>*>{
                       &cpst.edge_alpha_00, &cpst.edge_alpha_01}
                 : std::vector<const std::vector<float>*>{},
        edge_alpha);
    if (!uploaded) return uploaded;

    if(direct_mesh){
        auto texture=textureForSlot("cylinder.mesh",GL_RGBA32F,mesh.width,mesh.height,false);
        if(!texture)return texture.status();
        std::vector<float> packed(mesh.master.size()*4);
        for(std::size_t i=0;i<mesh.master.size();++i){
            packed[i*4]=mesh.master[i].u;packed[i*4+1]=mesh.master[i].v;
            packed[i*4+2]=mesh.slave[i].u;packed[i*4+3]=mesh.slave[i].v;
        }
        api_.glBindTexture(GL_TEXTURE_2D,texture.value());
        api_.glPixelStorei(GL_UNPACK_ALIGNMENT,4);api_.glPixelStorei(GL_UNPACK_ROW_LENGTH,0);
        api_.glTexSubImage2D(GL_TEXTURE_2D,0,0,0,mesh.width,mesh.height,GL_RGBA,GL_FLOAT,packed.data());
        auto status=checkGl("Direct mesh upload");if(!status)return status;
        return texture.value();
    }

    auto target = textureForSlot("cylinder.output", GL_RGBA16F, output_width,
                                 output_height, false);
    if (!target) return target.status();

    Status mesh_status = updateMeshSlot(cylinder_mesh_, mesh, true);
    if (!mesh_status) return mesh_status;

    auto framebuffer = framebufferForSlot("cylinder.render");
    if (!framebuffer) return framebuffer.status();
    api_.glBindFramebuffer(GL_FRAMEBUFFER, framebuffer.value());
    api_.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                GL_TEXTURE_2D, target.value(), 0);
    const GLenum draw_buffer[] = {GL_COLOR_ATTACHMENT0};
    api_.glDrawBuffers(1, draw_buffer);
    if (api_.glCheckFramebufferStatus(GL_FRAMEBUFFER) !=
        GL_FRAMEBUFFER_COMPLETE) {
        return Status::error(ErrorCode::io_error,
                             "Cylinder RGBA16Float 渲染目标不完整");
    }

    api_.glDisable(GL_DEPTH_TEST);
    api_.glDisable(GL_BLEND);
    api_.glDisable(GL_CULL_FACE);
    api_.glViewport(0, 0, static_cast<GLsizei>(output_width),
                    static_cast<GLsizei>(output_height));
    api_.glClearColor(0.0F, 0.0F, 0.0F, 0.0F);
    api_.glClear(GL_COLOR_BUFFER_BIT);

    api_.glUseProgram(external ? external_cylinder_program_ : cylinder_program_);
    const auto bind = [&](GLuint texture, GLint unit, GLenum target = GL_TEXTURE_2D) {
        api_.glActiveTexture(GL_TEXTURE0 + static_cast<GLenum>(unit));
        api_.glBindTexture(target, texture);
    };
    const GLenum raw_target = external ? GL_TEXTURE_EXTERNAL_OES : GL_TEXTURE_2D;
    bind(slave_texture, 0, raw_target);
    bind(master_texture, 1, raw_target);
    bind(seam_texture, 2);
    // A resident blend target starts with nearest filtering for imageStore;
    // Cylinder must sample it exactly like the linearly filtered CPU upload.
    api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
    api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    bind(factor00, 3);
    bind(factor01, 4);
    bind(alpha, 5);
    bind(edge_factor00, 6);
    bind(edge_factor01, 7);
    bind(edge_alpha, 8);

    // ext_alpha_ratio 与 Metal 的 CpstCylinderParams 完全同义：alpha 高度
    // 相对两眼原图高度的比例，不是 seam 高度。
    const auto& uniforms = external ? external_cylinder_uniforms_ : cylinder_uniforms_;
    api_.glUniform1f(uniforms.stitch_width, options.stitch_width);
    api_.glUniform1f(uniforms.texture_scale, texture_scale);
    api_.glUniform1f(uniforms.ext_alpha_ratio,
                     static_cast<float>(cpst.ext_alpha_h) / source_height);
    api_.glUniform1f(
        uniforms.edge_ext_alpha_ratio,
        static_cast<float>(cpst.edge_ext_alpha_h) / source_height);
    api_.glUniform1i(uniforms.factor_width,
                     static_cast<GLint>(cpst.factor_width));
    api_.glUniform1i(uniforms.alpha_width,
                     static_cast<GLint>(alpha_width));
    api_.glUniform1i(uniforms.edge_factor_width,
                     static_cast<GLint>(edge_factor_width));
    api_.glUniform1i(uniforms.edge_alpha_width,
                     static_cast<GLint>(edge_alpha_width));

    {
        GlesTimerProfile::Scope timing(gpu_profile_,"cylinder");
        api_.glDrawElements(GL_TRIANGLE_STRIP, cylinder_mesh_.index_count,
                            GL_UNSIGNED_INT, nullptr);
    }
    const Status drawn = checkGl("Cylinder 绘制");
    if (!drawn) return drawn;

    return target.value();
}

// ---------------------------------------------------------------------------
// stage 3：PanoRect 行 MRT（光栅化）
// ---------------------------------------------------------------------------

Result<DjiPanoRectBgra8Pair> GlesComputeBackend::panoRectRows(
    const DjiEisDualCameraCpuMesh& mesh,
    const DjiPanoRectMaskPair& masks,
    std::size_t output_width,
    std::size_t output_height,
    std::size_t first_row,
    std::size_t row_count,
    ConstRgba16FloatImageView master,
    ConstRgba16FloatImageView slave) {
    const Status current = makeCurrent();
    if (!current) return current;

    GLuint master_texture = 0U;
    Status uploaded = uploadRgba16Float("pano_rect.master", master,
                                        master_texture);
    if (!uploaded) return uploaded;
    GLuint slave_texture = 0U;
    uploaded = uploadRgba16Float("pano_rect.slave", slave, slave_texture);
    if (!uploaded) return uploaded;
    return panoRectTextures(mesh,masks,output_width,output_height,first_row,row_count,master_texture,slave_texture);
}
Result<std::array<GLuint,2>> GlesComputeBackend::panoRectTextureTargets(
    const DjiEisDualCameraCpuMesh& mesh,const DjiPanoRectMaskPair& masks,
    std::size_t output_width,std::size_t output_height,std::size_t first_row,std::size_t row_count,
    GLuint master_texture,GLuint slave_texture,bool external,const std::string& prefix) {
    StageProfile profile;
    Status uploaded;
    GLuint master_mask = 0U;
    uploaded = uploadSrgbMask("pano_rect.master_mask", masks.camera_0_master,
                              master_mask);
    if (!uploaded) return uploaded;
    GLuint slave_mask = 0U;
    uploaded = uploadSrgbMask("pano_rect.slave_mask", masks.camera_1_slave,
                              slave_mask);
    if (!uploaded) return uploaded;
    profile.mark("pano_masks");

    auto upper_target = textureForSlot((prefix+".upper").c_str(), GL_RGBA8,
                                       output_width, row_count, false);
    if (!upper_target) return upper_target.status();
    auto lower_target = textureForSlot((prefix+".lower").c_str(), GL_RGBA8,
                                       output_width, row_count, false);
    if (!lower_target) return lower_target.status();

    Status mesh_status = updateMeshSlot(pano_rect_mesh_, mesh, false);
    if (!mesh_status) return mesh_status;
    profile.mark("pano_mesh_targets");

    auto framebuffer = framebufferForSlot("pano_rect.render");
    if (!framebuffer) return framebuffer.status();
    api_.glBindFramebuffer(GL_FRAMEBUFFER, framebuffer.value());
    api_.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                GL_TEXTURE_2D, upper_target.value(), 0);
    api_.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1,
                                GL_TEXTURE_2D, lower_target.value(), 0);
    const GLenum draw_buffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    api_.glDrawBuffers(2, draw_buffers);
    if (api_.glCheckFramebufferStatus(GL_FRAMEBUFFER) !=
        GL_FRAMEBUFFER_COMPLETE) {
        return Status::error(ErrorCode::io_error,
                             "PanoRect 双 MRT 渲染目标不完整");
    }

    api_.glDisable(GL_DEPTH_TEST);
    api_.glDisable(GL_BLEND);
    api_.glDisable(GL_CULL_FACE);
    // Metal 用 viewport 原点 (0, -first_row) 把全幅第 first_row 行落到
    // attachment 的第 0 行。GL 的 y 轴向上，等价原点因此是
    // -(output_height - first_row - row_count)；读回时再倒序行即可得到与
    // Metal 相同的自上而下结果。
    const GLint viewport_y = -static_cast<GLint>(
        output_height - first_row - row_count);
    api_.glViewport(0, viewport_y, static_cast<GLsizei>(output_width),
                    static_cast<GLsizei>(output_height));
    api_.glClearColor(0.0F, 0.0F, 0.0F, 0.0F);
    api_.glClear(GL_COLOR_BUFFER_BIT);

    api_.glUseProgram(external ? external_pano_rect_program_ : pano_rect_program_);
    const auto bind = [&](GLuint texture, GLint unit, GLenum target = GL_TEXTURE_2D) {
        api_.glActiveTexture(GL_TEXTURE0 + static_cast<GLenum>(unit));
        api_.glBindTexture(target, texture);
    };
    const GLenum raw_target = external ? GL_TEXTURE_EXTERNAL_OES : GL_TEXTURE_2D;
    bind(master_texture, 0, raw_target);
    bind(slave_texture, 1, raw_target);
    bind(master_mask, 2);
    bind(slave_mask, 3);
    profile.mark("pano_draw_setup");

    {
        GlesTimerProfile::Scope timing(gpu_profile_,"pano_rect");
        api_.glDrawElements(GL_TRIANGLE_STRIP, pano_rect_mesh_.index_count,
                            GL_UNSIGNED_INT, nullptr);
    }
    const Status drawn = checkGl("PanoRect 绘制");
    if (!drawn) return drawn;

    api_.glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT);
    profile.mark("pano_draw_submit");
    return std::array<GLuint,2>{upper_target.value(),lower_target.value()};
}
Result<DjiPanoRectBgra8Pair> GlesComputeBackend::panoRectTextures(
    const DjiEisDualCameraCpuMesh& mesh,const DjiPanoRectMaskPair& masks,
    std::size_t output_width,std::size_t output_height,std::size_t first_row,std::size_t row_count,
    GLuint master_texture,GLuint slave_texture,bool external) {
    auto textures=panoRectTextureTargets(mesh,masks,output_width,output_height,first_row,row_count,
        master_texture,slave_texture,external,"pano_rect");
    if(!textures)return textures.status();
    auto upper=readAiTexture(textures.value()[0],output_width,row_count,PixelFormat::bgra8);
    if(!upper)return upper.status();
    ++transfer_counters_.pano_bgra8_readback_count;
    auto lower=readAiTexture(textures.value()[1],output_width,row_count,PixelFormat::bgra8);
    if(!lower)return lower.status();
    ++transfer_counters_.pano_bgra8_readback_count;
    return DjiPanoRectBgra8Pair{std::move(upper).value(),std::move(lower).value()};
}

Status GlesComputeBackend::finishDmaWork(const char* operation) {
    api_.glFinish();
    const auto status=checkGl(operation);
    gpu_profile_.poll();
    if(status){dma_pending_leases_.clear();dma_submissions_.clear();}
    return status;
}
Status GlesComputeBackend::submitDmaWork(std::shared_ptr<DmaBufCompletion>& completion,
    const DmaBufImage& slave,const DmaBufImage& master,const DmaBufImage& output) {
    return submitDmaWork(completion,{&slave,&master,&output});
}
Status GlesComputeBackend::submitDmaWork(std::shared_ptr<DmaBufCompletion>& completion,
    std::initializer_list<const DmaBufImage*> frames) {
    const auto fallback=[&](const char* message){
        auto status=finishDmaWork("DMA fence failure completion");
        return status?Status::error(ErrorCode::io_error,message):status;
    };
    // Bound even callers that keep submitting without consuming completions.
    for(auto it=dma_submissions_.begin();it!=dma_submissions_.end();){
        if((*it)->ready()){
            auto status=(*it)->wait();if(!status)return status;
            it=dma_submissions_.erase(it);
        } else ++it;
    }
    if(dma_submissions_.size()>=3){
        auto status=dma_submissions_.front()->wait();if(!status)return status;
        dma_submissions_.erase(dma_submissions_.begin());
    }
    const char* extensions=api_.eglQueryString(display_,EGL_EXTENSIONS);
    auto create=reinterpret_cast<PFNEGLCREATESYNCKHRPROC>(api_.eglGetProcAddress("eglCreateSyncKHR"));
    auto destroy=reinterpret_cast<PFNEGLDESTROYSYNCKHRPROC>(api_.eglGetProcAddress("eglDestroySyncKHR"));
    auto duplicate=reinterpret_cast<PFNEGLDUPNATIVEFENCEFDANDROIDPROC>(api_.eglGetProcAddress("eglDupNativeFenceFDANDROID"));
    if(!extensions || !std::strstr(extensions,"EGL_ANDROID_native_fence_sync") || !create || !destroy || !duplicate)
        return fallback("Asynchronous DMA requires EGL_ANDROID_native_fence_sync");
    // Allocate ownership bookkeeping before exporting an fd. Pending leases
    // include the prefetched frame; this fence follows all their GPU commands.
    auto leases=dma_pending_leases_;
    for(auto* image:frames)leases.push_back(image->lease);
    dma_submissions_.reserve(3);
    const EGLint attributes[]={EGL_NONE};
    const auto sync=create(display_,EGL_SYNC_NATIVE_FENCE_ANDROID,attributes);
    if(sync==EGL_NO_SYNC_KHR)return fallback("Cannot create GPU native fence");
    api_.glFlush();
    const int fd=duplicate(display_,sync);
    destroy(display_,sync);
    if(fd<0)return fallback("Cannot export GPU native fence");
    if(::fcntl(fd,F_SETFD,FD_CLOEXEC)<0){::close(fd);return fallback("Cannot protect GPU fence fd from exec");}
    std::shared_ptr<NativeDmaCompletion> pending;
    try {pending=std::make_shared<NativeDmaCompletion>(fd,std::move(leases));}
    catch(...){::close(fd);auto status=finishDmaWork("DMA fence allocation failure");(void)status;throw;}
    auto status=checkGl("DMA native fence submission");if(!status)return status;
    dma_pending_leases_.clear();
    dma_submissions_.push_back(pending);
    completion=std::move(pending);
    return Status::success();
}
Status GlesComputeBackend::retainDmaFrames(std::initializer_list<const DmaBufImage*> frames) {
    if(!dma_allocation_cache_)return Status::success();
    const auto contains=[](const auto& leases,const std::shared_ptr<void>& lease) {
        return std::any_of(leases.begin(),leases.end(),[&](const auto& item) {
            return !item.owner_before(lease) && !lease.owner_before(item);
        });
    };
    std::size_t added=0;
    for(auto at=frames.begin();at!=frames.end();++at) {
        const auto& lease=(*at)->lease;
        if(contains(dma_pending_leases_,lease))continue;
        const bool already_added=std::any_of(frames.begin(),at,[&](const auto* frame) {
            return !frame->lease.owner_before(lease) && !lease.owner_before(frame->lease);
        });
        if(!already_added)++added;
    }
    if(dma_pending_leases_.size()+added>dma_pending_capacity_) {
        // Called after all imports, immediately before submission: an import
        // eviction cannot retire this submission's leases before its draw.
        auto status=finishDmaWork("DMA frame lease capacity completion");
        if(!status)return status;
        DmaCache::count(dma_lease_finishes_);
    }
    for(const auto* frame:frames)
        if(!contains(dma_pending_leases_,frame->lease))dma_pending_leases_.push_back(frame->lease);
    dma_pending_peak_=std::max(dma_pending_peak_,dma_pending_leases_.size());
    return Status::success();
}
Status GlesComputeBackend::validateDmaOutputAllocation(const DmaBufImage& output,
    const DmaBufImage& master,const DmaBufImage& slave) const {
    if(!dma_allocation_cache_)return Status::success();
    auto out=dmaAllocationIdentity(output.fd);if(!out)return out.status();
    for(const auto* input:{&master,&slave}) {
        auto identity=dmaAllocationIdentity(input->fd);if(!identity)return identity.status();
        if(sameDmaAllocation(out.value(),identity.value()))
            return Status::error(ErrorCode::invalid_argument,"DMA output aliases an input allocation (including duplicated fds)");
    }
    return Status::success();
}

Result<GLuint> GlesComputeBackend::importDma(const std::string& slot,const DmaBufImage& buffer,bool allocation_only) {
    // Native tensor pools must not let an EGL cache retain reservation owners.
    const bool cache_allocation=dma_allocation_cache_ || allocation_only;
    const GLenum target = buffer.format == DmaBufPixelFormat::rgba8 ? GL_TEXTURE_2D : GL_TEXTURE_EXTERNAL_OES;
    const bool afbc=buffer.format==DmaBufPixelFormat::afbc_yuv420_10bit;
    if (buffer.format != DmaBufPixelFormat::rgba8 && buffer.format != DmaBufPixelFormat::nv12 &&
        buffer.format != DmaBufPixelFormat::nv15 && !afbc)
        return Status::error(ErrorCode::unsupported,"GLES DMA import requires RGBA8, NV12, NV15 or sparse YU10 AFBC");
    if(afbc){
        const auto* extensions=api_.eglQueryString(display_,EGL_EXTENSIONS);
        if(!extensions || !std::strstr(extensions,"EGL_EXT_image_dma_buf_import_modifiers"))
            return Status::error(ErrorCode::unsupported,"AFBC requires EGL DMA-BUF modifier import");
    }
    struct stat identity{};
    if(cache_allocation) {
        auto inspected=dmaAllocationIdentity(buffer.fd);if(!inspected)return inspected.status();
        identity=inspected.value();
    }
    auto& cache=dma_slots_[slot];
    auto& slots=cache.slots;
    if(slots.empty())slots.resize(cache_allocation?dma_allocation_capacity_:3);
    for(auto candidate=slots.begin();candidate!=slots.end();++candidate)
        if(candidate->texture && candidate->target==target &&
           (cache_allocation
                ? candidate->allocation && sameDmaAllocation(candidate->allocation->identity,identity) &&
                  sameDmaLayout(candidate->buffer,buffer)
                : sameDmaBufImageIdentity(candidate->buffer,buffer))) {
            const GLuint texture=candidate->texture;
            if(dma_cache_profile_)DmaCache::count(cache.hits);
            if(!dma_cache_front_)std::rotate(slots.begin(),candidate,candidate+1);
            return texture;
        }
    auto empty=std::find_if(slots.begin(),slots.end(),[](const auto& image){return !image.texture;});
    auto selected=empty!=slots.end()?empty:(dma_cache_front_?slots.begin():slots.end()-1);
    auto& cached=*selected;
    auto createImage=reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(api_.eglGetProcAddress("eglCreateImageKHR"));
    auto destroyImage=reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(api_.eglGetProcAddress("eglDestroyImageKHR"));
    auto bindImage=reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(api_.eglGetProcAddress("glEGLImageTargetTexture2DOES"));
    if(!createImage || !destroyImage || !bindImage)return Status::error(ErrorCode::unsupported,"Missing EGL DMA-BUF image entry points");
    if(cached.texture){
        auto finished=finishDmaWork("DMA import cache eviction completion");if(!finished)return finished;
        api_.glDeleteTextures(1,&cached.texture);destroyImage(display_,cached.image);cached={};
        if(dma_cache_profile_)DmaCache::count(cache.evictions);
    }
    std::shared_ptr<DmaAllocation> allocation;
    int import_fd=buffer.fd;
    if(cache_allocation) {
        allocation=std::make_shared<DmaAllocation>();
        allocation->fd=::fcntl(buffer.fd,F_DUPFD_CLOEXEC,0);
        if(allocation->fd<0)return Status::error(ErrorCode::io_error,"DMA-BUF allocation fd duplication failed");
        auto retained=dmaAllocationIdentity(allocation->fd);if(!retained)return retained.status();
        if(!sameDmaAllocation(identity,retained.value()))
            return Status::error(ErrorCode::invalid_argument,"DMA-BUF fd changed while retaining its allocation");
        allocation->identity=retained.value();
        import_fd=allocation->fd;
    }
    // DRM_FORMAT_ABGR8888 describes R,G,B,A byte order on little-endian ARM.
    constexpr EGLint abgr8888='A'|('B'<<8)|('2'<<16)|('4'<<24);
    constexpr EGLint nv12='N'|('V'<<8)|('1'<<16)|('2'<<24);
    constexpr EGLint nv15='N'|('V'<<8)|('1'<<16)|('5'<<24);
    constexpr EGLint yu10='Y'|('U'<<8)|('1'<<16)|('0'<<24);
    const EGLint format = afbc ? yu10 : buffer.format == DmaBufPixelFormat::rgba8 ? abgr8888 :
        buffer.format == DmaBufPixelFormat::nv12 ? nv12 : nv15;
    std::vector<EGLint> attributes={EGL_WIDTH,EGLint(afbc?buffer.storage_width:buffer.width),
        EGL_HEIGHT,EGLint(afbc?buffer.storage_height:buffer.height),
        EGL_LINUX_DRM_FOURCC_EXT,format,EGL_DMA_BUF_PLANE0_FD_EXT,import_fd,
        EGL_DMA_BUF_PLANE0_OFFSET_EXT,0,EGL_DMA_BUF_PLANE0_PITCH_EXT,EGLint(afbc?buffer.stride_bytes*3/2:buffer.stride_bytes)};
    if(afbc){
        // ARM AFBC sparse, 16x16 superblocks, single YU10 plane; no UV plane.
        attributes.insert(attributes.end(),{EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,0x41,
            EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,0x08000000});
    } else if (target == GL_TEXTURE_EXTERNAL_OES) {
        const auto uv_offset = std::size_t(buffer.stride_bytes) * buffer.storage_height;
        if (uv_offset > std::size_t(std::numeric_limits<EGLint>::max()))
            return Status::error(ErrorCode::invalid_argument,"DMA chroma plane offset exceeds EGL range");
        // NV15 is compact 10-bit semiplanar data: both EGL pitches remain the
        // MPP byte stride (e.g. 4864 for width3840), never a pixel conversion.
        attributes.insert(attributes.end(), {EGL_DMA_BUF_PLANE1_FD_EXT,import_fd,
            EGL_DMA_BUF_PLANE1_OFFSET_EXT,EGLint(uv_offset),
            EGL_DMA_BUF_PLANE1_PITCH_EXT,EGLint(buffer.stride_bytes)});
    }
    if(target==GL_TEXTURE_EXTERNAL_OES){
        attributes.insert(attributes.end(),{
            EGL_YUV_COLOR_SPACE_HINT_EXT,EGL_ITU_REC709_EXT,
            EGL_SAMPLE_RANGE_HINT_EXT,EGL_YUV_NARROW_RANGE_EXT});
    }
    attributes.push_back(EGL_NONE);
    auto image=createImage(display_,EGL_NO_CONTEXT,EGL_LINUX_DMA_BUF_EXT,nullptr,attributes.data());
    if(image==EGL_NO_IMAGE_KHR)return Status::error(ErrorCode::unsupported,
        std::string("EGL could not import ")+(afbc?"YU10 sparse AFBC":buffer.format==DmaBufPixelFormat::rgba8?"RGBA8":
        buffer.format==DmaBufPixelFormat::nv12?"NV12":"NV15")+" DMA-BUF");
    GLuint texture=0;api_.glGenTextures(1,&texture);api_.glBindTexture(target,texture);
    bindImage(target,image);
    api_.glTexParameteri(target,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
    api_.glTexParameteri(target,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    api_.glTexParameteri(target,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
    api_.glTexParameteri(target,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
    auto status=checkGl("DMA-BUF EGL image binding");
    if(!status){api_.glDeleteTextures(1,&texture);destroyImage(display_,image);return status;}
    cached={texture,image,buffer,target,std::move(allocation)};
    if(cache_allocation) {
        cached.buffer.fd=import_fd;
        cached.buffer.lease.reset();
    }
    if(dma_cache_profile_)DmaCache::count(cache.imports);
    if(!dma_cache_front_)std::rotate(slots.begin(),selected,selected+1);
    return texture;
}

Result<DjiPanoRectBgra8Pair> GlesComputeBackend::panoRectDmaBufRows(
    const DjiEisDualCameraCpuMesh& mesh,const DjiPanoRectMaskPair& masks,
    std::size_t w,std::size_t h,std::size_t first,std::size_t rows,
    const DmaBufImage& master,const DmaBufImage& slave) {
    auto status=makeCurrent();if(!status)return status;
    const bool external=master.format!=DmaBufPixelFormat::rgba8;
    if(external){status=ensureExternalPrograms();if(!status)return status;}
    auto m=importDma("raw.master",master);if(!m)return m.status();
    auto s=importDma("raw.slave",slave);if(!s)return s.status();
    status=retainDmaFrames({&master,&slave});if(!status)return status;
    if(external)bindDmaCrop(external_pano_rect_program_,master,slave);
    return panoRectTextures(mesh,masks,w,h,first,rows,m.value(),s.value(),external);
}

Result<DjiPanoRectGpuBgra8Pair> GlesComputeBackend::panoRectDmaBufGpuRows(
    const DjiEisDualCameraCpuMesh& mesh,const DjiPanoRectMaskPair& masks,
    std::size_t w,std::size_t h,std::size_t first,std::size_t rows,
    const DmaBufImage& master,const DmaBufImage& slave) {
    std::size_t slot=0;
    while(slot<pano_gpu_slots_.size() && !pano_gpu_slots_[slot].lease.expired())++slot;
    if(slot==pano_gpu_slots_.size())
        return Status::error(ErrorCode::invalid_argument,"Resident PanoRect pool exhausted; release an earlier frame pair");
    auto status=makeCurrent();if(!status)return status;
    const bool external=master.format!=DmaBufPixelFormat::rgba8;
    if(external){status=ensureExternalPrograms();if(!status)return status;}
    auto m=importDma("raw.master",master);if(!m)return m.status();
    auto s=importDma("raw.slave",slave);if(!s)return s.status();
    status=retainDmaFrames({&master,&slave});if(!status)return status;
    if(external)bindDmaCrop(external_pano_rect_program_,master,slave);
    auto targets=panoRectTextureTargets(mesh,masks,w,h,first,rows,m.value(),s.value(),external,
        "resident.pano."+std::to_string(slot));
    if(!targets)return targets.status();
    auto lease=std::make_shared<int>(0);
    pano_gpu_slots_[slot].lease=lease;
    return DjiPanoRectGpuBgra8Pair{makeFrame(targets.value()[0],w,rows,true,lease),
        makeFrame(targets.value()[1],w,rows,true,std::move(lease))};
}

Result<GLuint> GlesComputeBackend::dmaGlobalTrig(std::size_t width,std::size_t height) {
    if(!dma_global_trig_program_){
        auto shader=compileShader(GL_COMPUTE_SHADER,kDmaGlobalTrigCompute,"dma.global.trig");
        if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},"dma.global.trig");
        if(!program)return program.status();
        const auto location=api_.glGetUniformLocation(program.value(),"output_size");
        auto status=checkGl("DMA global trig initialization");
        if(!status){api_.glDeleteProgram(program.value());return status;}
        dma_global_trig_program_=program.value();
        dma_global_trig_output_size_=location;
    }
    auto table=textureForSlot("dma.global.trig",GL_RGBA32F,std::max(width,height),2,false);
    if(!table)return table.status();
    // A same-sized texture alone is insufficient: e.g. 2048x1024 and
    // 2048x512 share the table's storage size but have different theta rows.
    // textureForSlot also invalidates this content snapshot on reallocation,
    // including when the GL allocator recycles the exact same texture name.
    if(dma_global_trig_content_.texture==table.value() &&
       dma_global_trig_content_.width==width && dma_global_trig_content_.height==height)
        return table.value();
    dma_global_trig_content_={};
    api_.glUseProgram(dma_global_trig_program_);
    api_.glUniform2ui(dma_global_trig_output_size_,static_cast<GLuint>(width),static_cast<GLuint>(height));
    api_.glBindImageTexture(0,table.value(),0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA32F);
    api_.glDispatchCompute(static_cast<GLuint>((std::max(width,height)+63)/64),1,1);
    api_.glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT);
    auto status=checkGl("DMA global trig generation");
    if(!status)return status;
    dma_global_trig_content_={table.value(),width,height};
    return table.value();
}

Status GlesComputeBackend::cylinderGlobalDmaBuf(
    const DjiEisDualCameraCpuMesh& mesh,const DmaBufImage& slave,const DmaBufImage& master,
    ConstImageView seam,std::size_t w,std::size_t h,const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisGlobalRotation3& rotation,const DjiEisCpuCylinderOptions& options,float scale,
    const DmaBufImage& output,std::shared_ptr<DmaBufCompletion>* completion) {
    auto status=makeCurrent();if(!status)return status;
    GLuint texture=0;status=uploadBgra8("cylinder.seam",seam,texture);if(!status)return status;
    ++transfer_counters_.cylinder_seam_bgra8_upload_count;
    return cylinderGlobalDmaBufTexture(mesh,slave,master,texture,w,h,cpst,rotation,options,scale,output,completion);
}
Status GlesComputeBackend::cylinderGlobalDmaBufGpu(
    const DjiEisDualCameraCpuMesh& mesh,const DmaBufImage& slave,const DmaBufImage& master,
    const GpuBgra8Frame& seam,std::size_t w,std::size_t h,const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisGlobalRotation3& rotation,const DjiEisCpuCylinderOptions& options,float scale,
    const DmaBufImage& output,std::shared_ptr<DmaBufCompletion>* completion) {
    auto storage=frameStorage(seam);if(!storage)return storage.status();
    if(storage.value()->flipped)
        return Status::error(ErrorCode::invalid_argument,"Cylinder requires a top-first resident blended seam");
    return cylinderGlobalDmaBufTexture(mesh,slave,master,storage.value()->texture,w,h,cpst,rotation,options,scale,output,completion);
}
Status GlesComputeBackend::cylinderGlobalDmaBufTexture(
    const DjiEisDualCameraCpuMesh& mesh,const DmaBufImage& slave,const DmaBufImage& master,
    GLuint seamTexture,std::size_t w,std::size_t h,const DjiPisFlowAiSepCpstPayload& cpst,
    const DjiEisGlobalRotation3& rotation,const DjiEisCpuCylinderOptions& options,float scale,
    const DmaBufImage& output,std::shared_ptr<DmaBufCompletion>* completion) {
    auto status=makeCurrent();if(!status)return status;
    const bool external=master.format!=DmaBufPixelFormat::rgba8;
    if(external){status=ensureExternalPrograms();if(!status)return status;}
    status=validateDmaOutputAllocation(output,master,slave);if(!status)return status;
    auto s=importDma("raw.slave",slave);if(!s)return s.status();
    auto m=importDma("raw.master",master);if(!m)return m.status();
    auto out=importDma("final",output);if(!out)return out.status();
    status=retainDmaFrames({&master,&slave,&output});if(!status)return status;
    if(external)bindDmaCrop(external_cylinder_program_,master,slave);
    auto cylinder=cylinderTextures(mesh,s.value(),m.value(),seamTexture,w,h,cpst,options,scale,float(slave.height),external,dma_direct_mesh_);
    if(!cylinder)return cylinder.status();
    if(dma_direct_mesh_ && dma_global_program_ && dma_global_external_!=external){
        api_.glDeleteProgram(dma_global_program_);dma_global_program_=0;dma_global_uniforms_={};
    }
    if(!dma_global_program_){
        std::string source=kGlobalRotationCompute;
        auto at=source.find("layout(rgba16f");source.replace(at,14,"layout(rgba8");
        const std::string sample="texture(src, source_uv)";
        at=source.find(sample);source.replace(at,sample.size(),"texture(src, vec2(source_uv.x, 1.0-source_uv.y))");
        if(dma_global_trig_enabled_){
            const std::string sampler="uniform highp sampler2D src;";
            at=source.find(sampler);
            source.insert(at+sampler.size(),"\nuniform highp sampler2D trig_table;");
            const auto begin=source.find("    float u =");
            const auto end=source.find("    vec3 rotated =",begin);
            if(begin==std::string::npos || end==std::string::npos)
                return Status::error(ErrorCode::io_error,"DMA global shader direction block is missing");
            source.replace(begin,end-begin,
                "    vec2 longitude_trig = texelFetch(trig_table, ivec2(gid.x, 0), 0).xy;\n"
                "    vec2 theta_trig = texelFetch(trig_table, ivec2(gid.y, 1), 0).xy;\n"
                "    vec3 direction = vec3(longitude_trig.y * theta_trig.x,\n"
                "                          longitude_trig.x * theta_trig.x,\n"
                "                          theta_trig.y);\n");
        }
        if(dma_direct_mesh_){
            auto fused=directMeshGlobalSource(std::move(source),external);if(!fused)return fused.status();
            source=std::move(fused).value();
            if(dma_rotation_grid_step_>0){
                auto grid=rotationGridGlobalSource(std::move(source));if(!grid)return grid.status();
                source=std::move(grid).value();
            }
        }
        auto shader=compileShader(dma_direct_mesh_?GL_FRAGMENT_SHADER:GL_COMPUTE_SHADER,source.c_str(),"dma.global");if(!shader)return shader.status();
        std::vector<GLuint> shaders{shader.value()};
        if(dma_direct_mesh_){
            auto vertex=compileShader(GL_VERTEX_SHADER,R"GLSL(#version 310 es
void main(){
    vec2 p=gl_VertexID==0?vec2(-1.,-1.):gl_VertexID==1?vec2(3.,-1.):vec2(-1.,3.);
    gl_Position=vec4(p,0.,1.);
}
)GLSL","dma.direct.vertex");
            if(!vertex){api_.glDeleteShader(shader.value());return vertex.status();}
            shaders.push_back(vertex.value());
        }
        auto program=linkProgram(shaders,"dma.global");if(!program)return program.status();
        api_.glUseProgram(program.value());
        const auto location=[&](const char* name){return api_.glGetUniformLocation(program.value(),name);};
        api_.glUniform1i(location("src"),dma_direct_mesh_?9:0);
        if(dma_global_trig_enabled_)api_.glUniform1i(location("trig_table"),dma_direct_mesh_?10:1);
        if(dma_direct_mesh_ && dma_rotation_grid_step_>0){
            api_.glUniform1i(location("rotation_grid"),11);
            api_.glUniform1f(location("rotation_grid_step"),float(dma_rotation_grid_step_));
        }
        GlobalRotationUniforms uniforms;
        uniforms.row0=location("row0");uniforms.row1=location("row1");uniforms.row2=location("row2");
        uniforms.output_size=location("output_size");
        status=checkGl("DMA global initialization");
        if(!status){api_.glDeleteProgram(program.value());return status;}
        dma_global_program_=program.value();dma_global_uniforms_=uniforms;dma_global_external_=external;
    }
    if(dma_global_trig_enabled_){
        auto table=dmaGlobalTrig(output.width,output.height);if(!table)return table.status();
        api_.glActiveTexture(GL_TEXTURE0+(dma_direct_mesh_?10:1));api_.glBindTexture(GL_TEXTURE_2D,table.value());
    }
    if(dma_direct_mesh_ && dma_rotation_grid_step_>0){
        // First allocation binds a texture. Keep it off the trig table unit,
        // which the exact fallback still needs on this very first frame.
        api_.glActiveTexture(GL_TEXTURE0+11);
        auto grid=dmaRotationGrid(rotation,output.width,output.height);if(!grid)return grid.status();
        api_.glActiveTexture(GL_TEXTURE0+11);api_.glBindTexture(GL_TEXTURE_2D,grid.value());
        api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
        api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    }
    api_.glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT);
    api_.glUseProgram(dma_global_program_);
    api_.glActiveTexture(GL_TEXTURE0+(dma_direct_mesh_?9:0));api_.glBindTexture(GL_TEXTURE_2D,cylinder.value());
    // Texture slots initially use nearest filtering for framebuffer writes.
    api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,dma_direct_mesh_?GL_NEAREST:GL_LINEAR);
    api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,dma_direct_mesh_?GL_NEAREST:GL_LINEAR);
    const auto& r=rotation.values;
    api_.glUniform3f(dma_global_uniforms_.row0,r[0],r[1],r[2]);
    api_.glUniform3f(dma_global_uniforms_.row1,r[3],r[4],r[5]);
    api_.glUniform3f(dma_global_uniforms_.row2,r[6],r[7],r[8]);
    api_.glUniform2ui(dma_global_uniforms_.output_size,output.width,output.height);
    if(dma_direct_mesh_){
        if(external)bindDmaCrop(dma_global_program_,master,slave);
        status=bindDirectMeshInputs(s.value(),m.value(),seamTexture,cpst,options,scale,float(slave.height),external);
        if(!status)return status;
    }
    if(dma_direct_mesh_){
        auto framebuffer=framebufferForSlot("dma.direct.output");if(!framebuffer)return framebuffer.status();
        api_.glBindFramebuffer(GL_FRAMEBUFFER,framebuffer.value());
        api_.glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,out.value(),0);
        const GLenum attachment=GL_COLOR_ATTACHMENT0;api_.glDrawBuffers(1,&attachment);
        if(api_.glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
            return Status::error(ErrorCode::io_error,"Direct mesh DMA framebuffer incomplete");
        if(!dma_direct_vao_)api_.glGenVertexArrays(1,&dma_direct_vao_);
        api_.glBindVertexArray(dma_direct_vao_);api_.glViewport(0,0,output.width,output.height);
        api_.glDisable(GL_DEPTH_TEST);api_.glDisable(GL_CULL_FACE);api_.glDisable(GL_BLEND);
        GlesTimerProfile::Scope timing(gpu_profile_,"direct_mesh_fragment");
        api_.glDrawArrays(GL_TRIANGLES,0,3);api_.glMemoryBarrier(GL_ALL_BARRIER_BITS);
    } else {
        api_.glBindImageTexture(0,out.value(),0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        GlesTimerProfile::Scope timing(gpu_profile_,"global_rotation");
        api_.glDispatchCompute((output.width+7)/8,(output.height+7)/8,1);
        api_.glMemoryBarrier(GL_ALL_BARRIER_BITS);
    }
    if(completion)return submitDmaWork(*completion,slave,master,output);
    return finishDmaWork("DMA-BUF final render completion");
}

Result<GLuint> GlesComputeBackend::uploadP010(const std::string& slot,ConstP010Bt709LimitedView input) {
    auto current=makeCurrent();if(!current)return current;
    if(!p010_program_){
        auto shader=compileShader(GL_COMPUTE_SHADER,kP010Compute,"p010.bt709");if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},"p010.bt709");if(!program)return program.status();p010_program_=program.value();
        api_.glUseProgram(p010_program_);
        api_.glUniform1i(api_.glGetUniformLocation(p010_program_,"y_texture"),0);
        api_.glUniform1i(api_.glGetUniformLocation(p010_program_,"uv_texture"),1);
        api_.glGenBuffers(1,&p010_parameters_);api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,p010_parameters_);
        const auto& parameters=p010Bt709LimitedShaderParameters();
        api_.glBufferData(GL_SHADER_STORAGE_BUFFER,sizeof(parameters),&parameters,GL_STATIC_DRAW);
    }
    auto y=textureForSlot((slot+".y").c_str(),GL_R16UI,input.width,input.height,false);if(!y)return y.status();
    auto uv=textureForSlot((slot+".uv").c_str(),GL_RG16UI,input.width/2,input.height/2,false);if(!uv)return uv.status();
    auto output=textureForSlot((slot+".rgb").c_str(),GL_RGBA16F,input.width,input.height,true);if(!output)return output.status();
    auto plane=[&](GLuint texture,ConstP010PlaneView view,std::size_t w,std::size_t h,unsigned bytes,GLenum format){
        const void* source=view.data;std::vector<std::uint8_t> packed;
        std::size_t stride=view.row_stride_bytes;
        if(stride%bytes){packed.resize(w*h*bytes);for(std::size_t row=0;row<h;++row)
            std::memcpy(packed.data()+row*w*bytes,reinterpret_cast<const std::uint8_t*>(view.data)+row*stride,w*bytes);
            source=packed.data();stride=w*bytes;}
        api_.glBindTexture(GL_TEXTURE_2D,texture);api_.glPixelStorei(GL_UNPACK_ALIGNMENT,1);
        api_.glPixelStorei(GL_UNPACK_ROW_LENGTH,static_cast<GLint>(stride/bytes));
        api_.glTexSubImage2D(GL_TEXTURE_2D,0,0,0,static_cast<GLsizei>(w),static_cast<GLsizei>(h),format,GL_UNSIGNED_SHORT,source);
        api_.glPixelStorei(GL_UNPACK_ROW_LENGTH,0);
    };
    plane(y.value(),input.y,input.width,input.height,2,GL_RED_INTEGER);
    plane(uv.value(),input.cbcr,input.width/2,input.height/2,4,GL_RG_INTEGER);
    auto uploaded=checkGl("P010 plane upload");if(!uploaded)return uploaded;
    api_.glUseProgram(p010_program_);api_.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,p010_parameters_);
    api_.glActiveTexture(GL_TEXTURE0);api_.glBindTexture(GL_TEXTURE_2D,y.value());
    api_.glActiveTexture(GL_TEXTURE1);api_.glBindTexture(GL_TEXTURE_2D,uv.value());
    api_.glBindImageTexture(0,output.value(),0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
    api_.glDispatchCompute(static_cast<GLuint>((input.width+15)/16),static_cast<GLuint>((input.height+15)/16),1);
    api_.glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT|GL_FRAMEBUFFER_BARRIER_BIT);
    auto rendered=checkGl("P010 conversion");if(!rendered)return rendered;return output.value();
}
Result<Rgba16FloatImage> GlesComputeBackend::convertP010(ConstP010Bt709LimitedView input) {
    auto texture=uploadP010("p010.reference",input);if(!texture)return texture.status();
    auto framebuffer=framebufferForSlot("p010.reference.readback");if(!framebuffer)return framebuffer.status();
    return readBackRgba16Float(framebuffer.value(),texture.value(),input.width,input.height,false);
}
Result<DjiPanoRectBgra8Pair> GlesComputeBackend::panoRectP010Rows(
    const DjiEisDualCameraCpuMesh& mesh,const DjiPanoRectMaskPair& masks,
    std::size_t w,std::size_t h,std::size_t first,std::size_t rows,
    ConstP010Bt709LimitedView master,ConstP010Bt709LimitedView slave) {
    auto a=uploadP010("pano_rect.p010.master",master);if(!a)return a.status();
    auto b=uploadP010("pano_rect.p010.slave",slave);if(!b)return b.status();
    return panoRectTextures(mesh,masks,w,h,first,rows,a.value(),b.value());
}

Result<std::string> GlesComputeBackend::parallelAlphaShaderSource(const char* original,bool threshold_scan) {
    std::string code=original;
    const std::string layout="layout(local_size_x=64) in;";
    const auto layout_at=code.find(layout);
    if(layout_at==std::string::npos)
        return Status::error(ErrorCode::io_error,"Parallel alpha shader layout anchor missing");
    code.replace(layout_at,layout.size(),
        "layout(local_size_x=8,local_size_y=8) in;\n"
        "shared int first_invalid[64];\nshared int last_invalid[64];");
    const auto begin=code.find("    int x=int(gl_GlobalInvocationID.x);");
    const auto end=code.find(threshold_scan?"    if(top-bottom<45)":"    rows[x]=last;",begin);
    if(begin==std::string::npos || end==std::string::npos)
        return Status::error(ErrorCode::io_error,"Parallel alpha shader scan anchor missing");
    const std::string physical_row=threshold_scan?"source_flipped!=0?size.y-1-y:y":"size.y-1-y";
    const std::string predicate=threshold_scan?"0.5":"0.99";
    std::string scan=R"GLSL(    int x=int(gl_GlobalInvocationID.x);ivec2 size=textureSize(upper_image,0);
    int lane=int(gl_LocalInvocationID.y),column=int(gl_LocalInvocationID.x);
    int index=lane*8+column;
    int begin_row=(size.y*lane)/8,end_row=(size.y*(lane+1))/8;
    int first_row=size.y,last_row=-1;
    // Invalid x lanes and empty y bands must still reach the shared barrier.
    if(x<size.x){
        for(int y=begin_row;y<end_row;++y){
            int row=PHYSICAL_ROW;
            if(texelFetch(upper_image,ivec2(x,row),0).a<PREDICATE){first_row=y;break;}
        }
        for(int y=end_row-1;y>=begin_row;--y){
            int row=PHYSICAL_ROW;
            if(texelFetch(lower_image,ivec2(x,row),0).a<PREDICATE){last_row=y;break;}
        }
    }
    first_invalid[index]=first_row;last_invalid[index]=last_row;
    barrier();
    if(lane!=0 || x>=size.x)return;
    int first_bad=size.y,last_bad=-1;
    for(int band=0;band<8;++band){
        first_bad=min(first_bad,first_invalid[band*8+column]);
        last_bad=max(last_bad,last_invalid[band*8+column]);
    }
)GLSL";
    for(const auto& entry:{std::pair<std::string,std::string>{"PHYSICAL_ROW",physical_row},
                          std::pair<std::string,std::string>{"PREDICATE",predicate}}) {
        for(auto at=scan.find(entry.first);at!=std::string::npos;at=scan.find(entry.first,at+entry.second.size()))
            scan.replace(at,entry.first.size(),entry.second);
    }
    // Sentinels preserve all-valid columns. The min/max operations involve
    // only integer row indices; downstream floating-point formulas are intact.
    if(threshold_scan)
        scan+="    int top=first_bad==size.y?size.y-1:max(first_bad-1,0);\n    int bottom=last_bad+1;\n";
    else
        scan+="    int last=first_bad==size.y?size.y-1:max(first_bad-1,0);\n    int first=last_bad+1;\n";
    code.replace(begin,end-begin,scan);
    return code;
}

Result<GLuint> GlesComputeBackend::dispatchAiWarpThresholds(const std::array<GLuint,2>& images,
    std::size_t w,std::size_t h,bool source_flipped) {
    if(!ai_warp_threshold_program_){
        const char* source=R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=64) in;
uniform highp sampler2D upper_image;
uniform highp sampler2D lower_image;
uniform highp sampler2D coefficients;
uniform int source_flipped;
uniform float epsilon_height;
layout(std430,binding=0) writeonly buffer Thresholds {float thresholds[];};
void main(){
    int x=int(gl_GlobalInvocationID.x);ivec2 size=textureSize(upper_image,0);
    if(x>=size.x)return;
    int bottom=0,top=size.y-1;
    // This is the unwarped alpha<128/255 threshold. Compensation's later
    // boundary scan intentionally uses 0.99 and is a separate operation.
    for(int y=size.y-1;y>=0;--y){
        int row=source_flipped!=0?size.y-1-y:y;
        if(texelFetch(lower_image,ivec2(x,row),0).a<0.5){bottom=y+1;break;}
    }
    for(int y=0;y<size.y;++y){
        int row=source_flipped!=0?size.y-1-y:y;
        if(texelFetch(upper_image,ivec2(x,row),0).a<0.5){top=max(y-1,0);break;}
    }
    if(top-bottom<45){thresholds[x]=0.0;return;}
    int sum=top+bottom;
    vec2 inverse=texelFetch(coefficients,ivec2(sum%size.y,sum/size.y),0).xy;
    precise float margin=(float(top-bottom)-45.0)*0.5;
    precise float numerator=epsilon_height*margin;
    precise float first=fma(margin,inverse.x,1.0e-6);
    precise float second=fma(numerator,inverse.y,1.0e-6);
    // Explicit comparisons preserve std::min's operand/NaN behavior when
    // gap==45 and bottom==0 (the second candidate is 0*infinity).
    float value=second<first?second:first;
    thresholds[x]=float(size.y)<value?float(size.y):value;
}
)GLSL";
        std::string parallel_source;
        if(gles_parallel_alpha_){
            auto generated=parallelAlphaShaderSource(source,true);if(!generated)return generated.status();
            parallel_source=std::move(generated).value();source=parallel_source.c_str();
        }
        auto shader=compileShader(GL_COMPUTE_SHADER,source,"ai.warp.thresholds");if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},"ai.warp.thresholds");if(!program)return program.status();
        ai_warp_threshold_program_=program.value();
    }
    auto coefficients=textureForSlot("ai.warp.threshold.coefficients",GL_RGBA32F,h,2,false);
    if(!coefficients)return coefficients.status();
    const float size=float(h)+1.0e-6f;
    if(warp_threshold_content_.texture!=coefficients.value() || warp_threshold_content_.height!=h){
        warp_threshold_content_={};
        std::vector<float> table(h*2*4,0.f);
        const float inverse_size=metalFastReciprocal(size);
        for(std::size_t sum=45;sum<h*2;++sum){
            // Only these sums can occur with top-bottom>=45. The two
            // reciprocal arguments depend on geometry and sum, not pixels.
            if(h<46 || sum>2*h-47)break;
            const float center=(float(sum)+45.f)*.5f;
            table[sum*4]=metalFastReciprocal(std::fma(-center,inverse_size,1.f));
            table[sum*4+1]=metalFastReciprocal((float(sum)-45.f)*.5f);
        }
        api_.glBindTexture(GL_TEXTURE_2D,coefficients.value());
        api_.glTexSubImage2D(GL_TEXTURE_2D,0,0,0,h,2,GL_RGBA,GL_FLOAT,table.data());
        auto status=checkGl("Warp threshold geometry coefficients");if(!status)return status;
        warp_threshold_content_={coefficients.value(),h};
    }
    if(!ai_warp_thresholds_)api_.glGenBuffers(1,&ai_warp_thresholds_);
    api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_warp_thresholds_);
    api_.glBufferData(GL_SHADER_STORAGE_BUFFER,w*sizeof(float),nullptr,GL_DYNAMIC_DRAW);
    api_.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,ai_warp_thresholds_);
    api_.glUseProgram(ai_warp_threshold_program_);
    for(unsigned eye=0;eye<2;++eye){api_.glActiveTexture(GL_TEXTURE0+eye);api_.glBindTexture(GL_TEXTURE_2D,images[eye]);}
    api_.glActiveTexture(GL_TEXTURE2);api_.glBindTexture(GL_TEXTURE_2D,coefficients.value());
    const auto location=[&](const char* name){return api_.glGetUniformLocation(ai_warp_threshold_program_,name);};
    api_.glUniform1i(location("upper_image"),0);api_.glUniform1i(location("lower_image"),1);
    api_.glUniform1i(location("coefficients"),2);api_.glUniform1i(location("source_flipped"),source_flipped);
    api_.glUniform1f(location("epsilon_height"),size);
    const std::size_t columns_per_group=gles_parallel_alpha_?8:64;
    {
        GlesTimerProfile::Scope timing(gpu_profile_,"warp_thresholds");
        api_.glDispatchCompute((w+columns_per_group-1)/columns_per_group,1,1);
        api_.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
    auto status=checkGl("GPU warp thresholds");if(!status)return status;
    return ai_warp_thresholds_;
}

Result<std::array<GLuint,2>> GlesComputeBackend::dispatchAiWarp(ConstImageView a,ConstImageView b,const FlowField& flow,
    const std::vector<float>& thresholds,std::size_t w,std::size_t h,float sx,float sy,bool manual_flow) {
    if(!a.validate() || !b.validate() || a.width!=b.width || a.height!=b.height || a.format!=b.format ||
       (a.format!=PixelFormat::rgba8 && a.format!=PixelFormat::bgra8) || !flow.validate() || !w || !h ||
       w>16384 || h>16384 || a.width>16384 || a.height>16384 || flow.width>16384 || flow.height>16384 ||
       thresholds.size()!=w || !std::isfinite(sx) || !std::isfinite(sy))
        return Status::error(ErrorCode::invalid_argument,"Invalid AI warp contract");
    for(float t:thresholds)if(!std::isfinite(t))return Status::error(ErrorCode::invalid_argument,"Nonfinite warp threshold");
    auto status=makeCurrent();if(!status)return status;
    if(!ai_warp_thresholds_)api_.glGenBuffers(1,&ai_warp_thresholds_);
    api_.glBindBuffer(GL_SHADER_STORAGE_BUFFER,ai_warp_thresholds_);
    api_.glBufferData(GL_SHADER_STORAGE_BUFFER,thresholds.size()*sizeof(float),thresholds.data(),GL_DYNAMIC_DRAW);
    std::array<GLuint,2> textures{};const ConstImageView inputs[]={a,b};
    for(unsigned eye=0;eye<2;++eye){
        status=uploadBgra8(("ai.warp.input."+std::to_string(eye)).c_str(),inputs[eye],textures[eye]);
        if(!status)return status;
    }
    return dispatchAiWarpTextures(textures,a.width,a.height,false,flow,ai_warp_thresholds_,w,h,sx,sy,manual_flow);
}
Result<std::array<GLuint,2>> GlesComputeBackend::dispatchAiWarpTextures(const std::array<GLuint,2>& inputs,
    std::size_t input_width,std::size_t input_height,bool source_flipped,const FlowField& flow,
    GLuint threshold_buffer,std::size_t w,std::size_t h,float sx,float sy,bool manual_flow,const std::string& output_prefix) {
    if(!inputs[0] || !inputs[1] || !threshold_buffer || !input_width || !input_height ||
       !flow.validate() || !w || !h || w>16384 || h>16384 || input_width>16384 || input_height>16384 ||
       flow.width>16384 || flow.height>16384 || !std::isfinite(sx) || !std::isfinite(sy))
        return Status::error(ErrorCode::invalid_argument,"Invalid resident AI warp contract");
    std::vector<float> rgba(flow.width*flow.height*4,0);
    for(std::size_t y=0;y<flow.height;++y)for(std::size_t x=0;x<flow.width;++x)for(unsigned c=0;c<2;++c){
        const auto v=flow.values[y*flow.row_stride+x*2+c];if(!std::isfinite(v))return Status::error(ErrorCode::invalid_argument,"Nonfinite warp flow");
        rgba[(y*flow.width+x)*4+c]=v;
    }
    auto status=makeCurrent();if(!status)return status;
    if(!ai_warp_program_){
        const char* source=R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
)GLSL"
#include "internal/metal_float_sampler_glsl.inc"
R"GLSL(
layout(local_size_x=16,local_size_y=16) in;
uniform highp sampler2D source_image;
uniform highp sampler2D flow_image;
uniform vec4 reciprocals;
uniform vec2 scales;
uniform int eye;
uniform int manual_flow;
uniform int source_flipped;
layout(std430,binding=0) readonly buffer Thresholds {float threshold[];};
layout(rgba8,binding=0) writeonly uniform highp image2D target_image;
vec4 sampleFixed(vec2 uv){
    ivec2 size=textureSize(source_image,0);
    precise vec2 position=uv*vec2(size)-0.5;
    ivec2 low=ivec2(floor(position));
    uvec2 f=uvec2(floor((position-vec2(low))*256.0+0.5));
    ivec2 hi=low+1;
    ivec2 a=clamp(low,ivec2(0),size-1),b=clamp(hi,ivec2(0),size-1);
    if(source_flipped!=0){a.y=size.y-1-a.y;b.y=size.y-1-b.y;}
    uvec4 tl=uvec4(round(texelFetch(source_image,a,0)*255.0));
    uvec4 tr=uvec4(round(texelFetch(source_image,ivec2(b.x,a.y),0)*255.0));
    uvec4 bl=uvec4(round(texelFetch(source_image,ivec2(a.x,b.y),0)*255.0));
    uvec4 br=uvec4(round(texelFetch(source_image,b,0)*255.0));
    uvec4 sum=(tl*(256u-f.x)+tr*f.x)*(256u-f.y)+(bl*(256u-f.x)+br*f.x)*f.y;
    // Sample result has four fractional bits in byte units, ties upward.
    vec4 numerator=vec4((sum+2048u)>>12u);
    precise vec4 estimate=numerator*(1.0/4080.0);
    precise vec4 remainder=fma(-estimate,vec4(4080.0),numerator);
    precise vec4 normalized=fma(remainder,vec4(1.0/4080.0),estimate);
    return normalized;
}
vec2 sampleFlow(vec2 uv){
    ivec2 size=textureSize(flow_image,0);
    precise vec2 position=fma(uv,vec2(size),vec2(-0.5));
    ivec2 low=ivec2(floor(position));precise vec2 f=position-vec2(low);
    ivec2 a=clamp(low,ivec2(0),size-1),b=clamp(low+1,ivec2(0),size-1);
    vec2 tl=texelFetch(flow_image,a,0).xy,tr=texelFetch(flow_image,ivec2(b.x,a.y),0).xy;
    vec2 bl=texelFetch(flow_image,ivec2(a.x,b.y),0).xy,br=texelFetch(flow_image,b,0).xy;
    uvec2 fraction=uvec2(floor(f*256.0+0.5));
    return vec2(sampleMetalFloatInteger(vec4(tl.x,tr.x,bl.x,br.x),fraction),
                sampleMetalFloatInteger(vec4(tl.y,tr.y,bl.y,br.y),fraction));
}
void main(){
    ivec2 at=ivec2(gl_GlobalInvocationID.xy),size=imageSize(target_image);
    if(any(greaterThanEqual(at,size)))return;
    precise vec2 uv=(vec2(at)+0.5)*reciprocals.xy;
    precise vec2 flow=(manual_flow!=0?sampleFlow(uv):texture(flow_image,uv).xy)*scales;
    vec2 input_size=vec2(textureSize(source_image,0));
    float t=threshold[at.x];
    precise float y=eye==0?(input_size.y+min(-flow.y,t))*uv.y:fma(input_size.y,uv.y,max(flow.y,-t)*(1.0-uv.y));
    vec4 value=vec4(0.0);
    if(!(y<0.0 || y>input_size.y)){
        precise float x=eye==0?fma(input_size.x,uv.x,-flow.x*uv.y):fma(input_size.x,uv.x,flow.x*(1.0-uv.y));
        x+=x>input_size.x?1.0-input_size.x:0.0;
        value=sampleFixed(vec2(x,clamp(y,0.0,input_size.y))*reciprocals.zw);
    }
    precise vec4 scaled=value*255.0;
    precise vec4 residual=fma(value,vec4(255.0),-scaled);
    vec4 base=floor(scaled),fraction=scaled-base;
    for(int c=0;c<4;++c)if(fraction[c]>0.5 || (fraction[c]==0.5 && (residual[c]>0.0 || (residual[c]==0.0 && mod(base[c],2.0)!=0.0))))base[c]+=1.0;
    imageStore(target_image,ivec2(at.x,size.y-1-at.y),base/255.0);
}
)GLSL";
        auto shader=compileShader(GL_COMPUTE_SHADER,source,"ai.warp");if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},"ai.warp");if(!program)return program.status();ai_warp_program_=program.value();
    }
    auto ft=textureForSlot("ai.warp.flow",GL_RGBA32F,flow.width,flow.height,true);if(!ft)return ft.status();
    api_.glBindTexture(GL_TEXTURE_2D,ft.value());api_.glTexSubImage2D(GL_TEXTURE_2D,0,0,0,flow.width,flow.height,GL_RGBA,GL_FLOAT,rgba.data());
    api_.glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,threshold_buffer);
    std::array<GLuint,2> output;
    for(unsigned eye=0;eye<2;++eye){
        const GLuint input=inputs[eye];
        auto target=textureForSlot((output_prefix+std::to_string(eye)).c_str(),GL_RGBA8,w,h,false);if(!target)return target.status();
        api_.glUseProgram(ai_warp_program_);
        api_.glActiveTexture(GL_TEXTURE0);api_.glBindTexture(GL_TEXTURE_2D,input);
        api_.glActiveTexture(GL_TEXTURE0+1);api_.glBindTexture(GL_TEXTURE_2D,ft.value());
        api_.glUniform1i(api_.glGetUniformLocation(ai_warp_program_,"source_image"),0);
        api_.glUniform1i(api_.glGetUniformLocation(ai_warp_program_,"flow_image"),1);
        api_.glUniform1i(api_.glGetUniformLocation(ai_warp_program_,"eye"),eye);
        api_.glUniform1i(api_.glGetUniformLocation(ai_warp_program_,"manual_flow"),manual_flow);
        api_.glUniform1i(api_.glGetUniformLocation(ai_warp_program_,"source_flipped"),source_flipped);
        api_.glUniform2f(api_.glGetUniformLocation(ai_warp_program_,"scales"),sx,sy);
        api_.glUniform4f(api_.glGetUniformLocation(ai_warp_program_,"reciprocals"),metalFastReciprocal(float(w)),metalFastReciprocal(float(h)),metalFastReciprocal(float(input_width)),metalFastReciprocal(float(input_height)));
        api_.glBindImageTexture(0,target.value(),0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
        {
            GlesTimerProfile::Scope timing(gpu_profile_,eye?"warp.lower":"warp.upper");
            api_.glDispatchCompute((w+15)/16,(h+15)/16,1);
            api_.glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_FRAMEBUFFER_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT);
        }
        output[eye]=target.value();
    }
    status=checkGl("AI warp dispatch");if(!status)return status;
    return output;
}

Result<std::array<Image,2>> GlesComputeBackend::aiWarp(ConstImageView a,ConstImageView b,const FlowField& flow,
    const std::vector<float>& thresholds,std::size_t w,std::size_t h,float sx,float sy,bool manual_flow) {
    auto textures=dispatchAiWarp(a,b,flow,thresholds,w,h,sx,sy,manual_flow);if(!textures)return textures.status();
    std::array<Image,2> result;
    for(unsigned eye=0;eye<2;++eye){auto read=readAiTexture(textures.value()[eye],w,h,a.format);
        if(!read)return read.status();result[eye]=std::move(read.value());}
    return result;
}

Result<FlowField> GlesComputeBackend::aiFinishFlow(const FlowField& flow) {
    auto status=flow.validate();if(!status)return status;
    const auto w=flow.width,h=flow.height;
    if(w<10 || h<3 || w>16384 || h>16384)return Status::error(ErrorCode::invalid_argument,"Invalid AI box dimensions");
    std::vector<float> rgba(w*h*4,0);
    for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x)for(unsigned c=0;c<2;++c){
        const auto value=flow.values[y*flow.row_stride+x*2+c];
        if(!std::isfinite(value))return Status::error(ErrorCode::invalid_argument,"Nonfinite AI box input");
        rgba[(y*w+x)*4+c]=value;
    }
    status=makeCurrent();if(!status)return status;
    if(!ai_box_program_){
        const char* source=R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=16) in;
layout(rgba32f,binding=0) readonly uniform highp image2D source_image;
layout(rgba32f,binding=1) writeonly uniform highp image2D target_image;
layout(rgba32f,binding=2) readonly uniform highp image2D box_image;
uniform int vertical;
int reflect101(int p,int n){return p<0?-p:(p>=n?2*n-2-p:p);}
// Correct the driver reciprocal estimate before final float32 rounding.
vec4 divideExact(vec4 value,float denominator){
    precise vec4 estimate=value/denominator;
    precise vec4 residual=fma(-estimate,vec4(denominator),value);
    precise vec4 result=fma(residual,vec4(1.0/denominator),estimate);
    return result;
}

void main(){
    ivec2 at=ivec2(gl_GlobalInvocationID.xy),size=imageSize(target_image);
    if(any(greaterThanEqual(at,size)))return;
    if(vertical==2){
        int width=imageSize(source_image).x;
        precise vec4 value=vec4(0.0);
        if(at.x>=5 && at.x<15){
            for(int x=5;x<15;++x)value+=imageLoad(source_image,ivec2(x<10?width-10+x:x-10,at.y));
            value=divideExact(value,10.0);
        }else value=imageLoad(source_image,ivec2(at.x<10?width-10+at.x:at.x-10,at.y));
        imageStore(target_image,at,value);return;
    }
    if(vertical==3){
        if(at.x>=10 && at.x<size.x-10){imageStore(target_image,at,imageLoad(box_image,at));return;}
        int x=at.x<10?at.x+10:at.x-(size.x-10);
        precise vec4 sum=vec4(0.0);
        for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx)
            sum+=imageLoad(source_image,ivec2(reflect101(x+dx,20),reflect101(at.y+dy,size.y)));
        precise vec4 value=divideExact(sum,25.0);
        imageStore(target_image,at,value);return;
    }
    float weight=uintBitsToFloat(vertical==0?0x3e4ccccdu:0x3e4cccccu);
    precise vec4 sum=vec4(0.0);
    for(int i=-2;i<=2;++i){
        ivec2 p=clamp(at+(vertical==0?ivec2(i,0):ivec2(0,i)),ivec2(0),size-1);
        sum=fma(imageLoad(source_image,p),vec4(weight),sum);
    }
    imageStore(target_image,at,sum);
}
)GLSL";
        auto shader=compileShader(GL_COMPUTE_SHADER,source,"ai.box");if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},"ai.box");if(!program)return program.status();
        ai_box_program_=program.value();
    }
    auto input=textureForSlot("ai.box.input",GL_RGBA32F,w,h,false);if(!input)return input.status();
    auto intermediate=textureForSlot("ai.box.horizontal",GL_RGBA32F,w,h,false);if(!intermediate)return intermediate.status();
    auto output=textureForSlot("ai.box.output",GL_RGBA32F,w,h,false);if(!output)return output.status();
    auto edge=textureForSlot("ai.box.edge",GL_RGBA32F,20,h,false);if(!edge)return edge.status();
    api_.glBindTexture(GL_TEXTURE_2D,input.value());
    api_.glTexSubImage2D(GL_TEXTURE_2D,0,0,0,w,h,GL_RGBA,GL_FLOAT,rgba.data());
    api_.glUseProgram(ai_box_program_);
    for(unsigned pass=0;pass<4;++pass){
        api_.glUniform1i(api_.glGetUniformLocation(ai_box_program_,"vertical"),pass);
        api_.glBindImageTexture(0,pass==0?input.value():(pass==1?intermediate.value():(pass==2?output.value():edge.value())),0,GL_FALSE,0,GL_READ_ONLY,GL_RGBA32F);
        api_.glBindImageTexture(1,pass==0?intermediate.value():(pass==1?output.value():(pass==2?edge.value():intermediate.value())),0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA32F);
        api_.glBindImageTexture(2,output.value(),0,GL_FALSE,0,GL_READ_ONLY,GL_RGBA32F);
        api_.glDispatchCompute(((pass==2?20:w)+15)/16,(h+15)/16,1);
        api_.glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_FRAMEBUFFER_BARRIER_BIT);
    }
    auto framebuffer=framebufferForSlot("ai.box.readback");if(!framebuffer)return framebuffer.status();
    api_.glBindFramebuffer(GL_FRAMEBUFFER,framebuffer.value());
    api_.glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,intermediate.value(),0);
    if(api_.glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
        return Status::error(ErrorCode::io_error,"AI box framebuffer incomplete");
    api_.glReadPixels(0,0,w,h,GL_RGBA,GL_FLOAT,rgba.data());
    status=checkGl("AI box dispatch/readback");if(!status)return status;
    FlowField result;result.width=w;result.height=h;result.row_stride=w*2;result.values.resize(w*h*2);
    for(std::size_t i=0;i<w*h;++i)for(unsigned c=0;c<2;++c){
        const auto value=rgba[i*4+c];
        if(!std::isfinite(value))return Status::error(ErrorCode::invalid_format,"Nonfinite AI box output");
        result.values[i*2+c]=value;
    }
    return result;
}

Result<GLuint> GlesComputeBackend::dispatchAiResample(GLuint texture,std::size_t w,std::size_t h,
    DjiAiImageResampling operation,const std::string& slot,bool flipped,bool native,float cropOffset,float cropScale) {
    auto& programId=native?ai_native_resample_program_:ai_resample_program_;
    if(!programId){
        const char* source=R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=16) in;
uniform highp sampler2D source_image;
uniform int gaussian;
uniform int source_flipped;
uniform vec2 crop_y;
layout(rgba8,binding=0) writeonly uniform highp image2D target_image;
const float weights[25]=float[25](
0.0144195556640625,0.0280914306640625,0.035064697265625,0.0280914306640625,0.0144195556640625,
0.0280914306640625,0.0546875,0.06829833984375,0.0546875,0.0280914306640625,
0.035064697265625,0.06829833984375,0.0853271484375,0.06829833984375,0.035064697265625,
0.0280914306640625,0.0546875,0.06829833984375,0.0546875,0.0280914306640625,
0.0144195556640625,0.0280914306640625,0.035064697265625,0.0280914306640625,0.0144195556640625);
vec4 sampleFixed(vec2 uv){
    if(crop_y.x!=0.0 || crop_y.y!=1.0){
        float radius=0.5/float(textureSize(source_image,0).y);
        uv.y=clamp(crop_y.x+uv.y*crop_y.y,crop_y.x+radius,crop_y.x+crop_y.y-radius);
    }
    if(source_flipped!=0)uv.y=1.0-uv.y;
#ifdef NATIVE_SAMPLING
    return texture(source_image,uv);
#else
    ivec2 size=textureSize(source_image,0);
    precise vec2 position=uv*vec2(size)-0.5;
    ivec2 low=ivec2(floor(position));
    uvec2 f=uvec2(floor((position-vec2(low))*256.0+0.5));
    ivec2 hi=low+1;
    ivec2 a=clamp(low,ivec2(0),size-1),b=clamp(hi,ivec2(0),size-1);
    uvec4 tl=uvec4(round(texelFetch(source_image,a,0)*255.0));
    uvec4 tr=uvec4(round(texelFetch(source_image,ivec2(b.x,a.y),0)*255.0));
    uvec4 bl=uvec4(round(texelFetch(source_image,ivec2(a.x,b.y),0)*255.0));
    uvec4 br=uvec4(round(texelFetch(source_image,b,0)*255.0));
    uvec4 sum=(tl*(256u-f.x)+tr*f.x)*(256u-f.y)+(bl*(256u-f.x)+br*f.x)*f.y;
    // Sample result has four fractional bits in byte units, ties upward.
    vec4 numerator=vec4((sum+2048u)>>12u);
    precise vec4 estimate=numerator*(1.0/4080.0);
    precise vec4 remainder=fma(-estimate,vec4(4080.0),numerator);
    precise vec4 normalized=fma(remainder,vec4(1.0/4080.0),estimate);
    return normalized;
#endif
}
void main(){
    ivec2 at=ivec2(gl_GlobalInvocationID.xy),size=imageSize(target_image);
    if(any(greaterThanEqual(at,size)))return;
    vec2 uv=(vec2(at)+0.5)/vec2(size);
    vec4 value=sampleFixed(uv);
    if(gaussian==0){value=vec4(unpackHalf2x16(packHalf2x16(value.xy)),unpackHalf2x16(packHalf2x16(value.zw)));}
    else {
        vec3 sum=vec3(0.0);vec2 input_size=vec2(textureSize(source_image,0));
        for(int y=-2;y<=2;++y)for(int x=-2;x<=2;++x){
            vec2 p=vec2(x,y)/input_size+uv;
            sum=fma(sampleFixed(p).rgb,vec3(weights[(y+2)*5+x+2]),sum);
        }
        value.rgb=sum;
    }
    // Resolve UNORM8 midpoint decisions before imageStore: multiplying in
    // float32 alone loses which side of a byte midpoint the source float lies.
    precise vec4 scaled=value*255.0;
    precise vec4 residual=fma(value,vec4(255.0),-scaled);
    vec4 base=floor(scaled),fraction=scaled-base;
    for(int c=0;c<4;++c){
        if(fraction[c]>0.5 || (fraction[c]==0.5 && (residual[c]>0.0 || (residual[c]==0.0 && mod(base[c],2.0)!=0.0))))base[c]+=1.0;
    }
    imageStore(target_image,ivec2(at.x,size.y-1-at.y),base/255.0);
}
)GLSL";
        std::string code=source;
        if(native)code.insert(code.find('\n')+1,"#define NATIVE_SAMPLING\n");
        auto shader=compileShader(GL_COMPUTE_SHADER,code.c_str(),"ai.resample");if(!shader)return shader.status();
        auto program=linkProgram({shader.value()},"ai.resample");if(!program)return program.status();
        programId=program.value();
    }
    auto target=textureForSlot(slot.c_str(),GL_RGBA8,w,h,false);if(!target)return target.status();
    api_.glUseProgram(programId);api_.glActiveTexture(GL_TEXTURE0);api_.glBindTexture(GL_TEXTURE_2D,texture);
    api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
    api_.glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    api_.glUniform1i(api_.glGetUniformLocation(programId,"source_image"),0);
    api_.glUniform1i(api_.glGetUniformLocation(programId,"source_flipped"),flipped);
    api_.glUniform2f(api_.glGetUniformLocation(programId,"crop_y"),cropOffset,cropScale);
    api_.glUniform1i(api_.glGetUniformLocation(programId,"gaussian"),operation==DjiAiImageResampling::gaussian_sigma_1_5);
    api_.glBindImageTexture(0,target.value(),0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA8);
    {
        GlesTimerProfile::Scope timing(gpu_profile_,slot.c_str());
        api_.glDispatchCompute(static_cast<GLuint>((w+15)/16),static_cast<GLuint>((h+15)/16),1);
        api_.glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_FRAMEBUFFER_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT);
    }
    auto status=checkGl("AI resampling dispatch");if(!status)return status;
    return target.value();
}
Result<Image> GlesComputeBackend::readAiTexture(GLuint texture,std::size_t w,std::size_t h,PixelFormat format){
    auto framebuffer=framebufferForSlot("ai.resample.readback");if(!framebuffer)return framebuffer.status();
    api_.glBindFramebuffer(GL_FRAMEBUFFER,framebuffer.value());
    api_.glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,texture,0);
    if(api_.glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
        return Status::error(ErrorCode::io_error,"AI resampling framebuffer incomplete");
    auto result=readBackBgra8(framebuffer.value(),GL_COLOR_ATTACHMENT0,w,h);if(!result)return result.status();
    result.value().format=format;return result;
}
Result<std::array<Image,2>> GlesComputeBackend::aiResample(ConstImageView first,ConstImageView second,
    std::size_t w,std::size_t h,DjiAiImageResampling operation) {
    if(!first.validate() || !second.validate() || first.width!=second.width || first.height!=second.height || first.format!=second.format ||
       (first.format!=PixelFormat::rgba8 && first.format!=PixelFormat::bgra8) || !w || !h || w>16384 || h>16384 || first.width>16384 || first.height>16384 ||
       (operation!=DjiAiImageResampling::linear_half && operation!=DjiAiImageResampling::gaussian_sigma_1_5))
        return Status::error(ErrorCode::invalid_argument,"Invalid AI resampling contract");
    auto status=makeCurrent();if(!status)return status;
    std::array<Image,2> output;const ConstImageView inputs[]={first,second};
    for(unsigned eye=0;eye<2;++eye){
        GLuint texture=0;status=uploadBgra8("ai.resample.input",inputs[eye],texture);if(!status)return status;
        auto target=dispatchAiResample(texture,w,h,operation,"ai.resample.output",false,false);if(!target)return target.status();
        auto result=readAiTexture(target.value(),w,h,first.format);if(!result)return result.status();
        output[eye]=std::move(result.value());
    }
    return output;
}
namespace {
bool validAiPreparation(ConstImageView a,ConstImageView b,std::size_t w,std::size_t h){
    return a.validate() && b.validate() && a.width==b.width && a.height==b.height && a.format==b.format &&
        (a.format==PixelFormat::bgra8 || a.format==PixelFormat::rgba8) &&
        a.width<=16384 && a.height<=16384 && w && h && w<=16384 && h<=16384;
}
}
Result<DjiAiPreparedImages> GlesComputeBackend::aiPrepare(ConstImageView a,ConstImageView b,std::size_t mw,std::size_t mh){
    if(!validAiPreparation(a,b,mw,mh))return Status::error(ErrorCode::invalid_argument,"Invalid fused AI preparation");
    auto status=makeCurrent();if(!status)return status;
    std::array<GLuint,2> textures{};const ConstImageView inputs[]={a,b};
    for(unsigned eye=0;eye<2;++eye){
        status=uploadBgra8(("ai.prepare."+std::to_string(eye)+".input").c_str(),inputs[eye],textures[eye]);
        if(!status)return status;
    }
    return aiPrepareTextures(textures,a.width,a.height,false,a.format,mw,mh);
}
Result<DjiAiPreparedImages> GlesComputeBackend::aiPrepareGpu(const DjiPanoRectGpuBgra8Pair& pair,std::size_t mw,std::size_t mh,const DjiAiModelDmaInput& input){
    auto a=frameStorage(pair.upper);if(!a)return a.status();
    auto b=frameStorage(pair.lower);if(!b)return b.status();
    if(pair.upper.width()!=pair.lower.width() || pair.upper.height()!=pair.lower.height() ||
       a.value()->flipped!=b.value()->flipped || !mw || !mh || mw>16384 || mh>16384)
        return Status::error(ErrorCode::invalid_argument,"Invalid resident AI preparation geometry");
    auto status=makeCurrent();if(!status)return status;
    return aiPrepareTextures({a.value()->texture,b.value()->texture},pair.upper.width(),pair.upper.height(),
        a.value()->flipped,PixelFormat::bgra8,mw,mh,input);
}
#include "internal/ai_model_dma_gles.inc"
#include "internal/ai_readback_gles.inc"
#include "internal/ai_edge_statistics_gles.inc"
#include "internal/ai_ordinary_statistics_gles.inc"
Result<DjiAiPreparedImages> GlesComputeBackend::aiPrepareTextures(const std::array<GLuint,2>& inputs,
    std::size_t width,std::size_t height,bool source_flipped,PixelFormat format,std::size_t mw,std::size_t mh,const DjiAiModelDmaInput& input){
    std::array<GLuint,2> model{},motion{},seam{};
    for(unsigned eye=0;eye<2;++eye){
        const std::string prefix="ai.prepare."+std::to_string(eye);
        GLuint texture=inputs[eye];
        auto w=width,h=height;bool flipped=source_flipped;
        if(h>96*4){unsigned level=0;do{
            w/=2;h/=2;
            auto value=dispatchAiResample(texture,w,h,DjiAiImageResampling::linear_half,prefix+".cascade."+std::to_string(level++),flipped,true);
            if(!value)return value.status();texture=value.value();flipped=true;
        }while(h>=96*4);}
        auto value=dispatchAiResample(texture,960,96,DjiAiImageResampling::gaussian_sigma_1_5,prefix+".model",flipped,true);
        if(!value)return value.status();model[eye]=value.value();
        value=dispatchAiResample(model[eye],480,48,DjiAiImageResampling::linear_half,prefix+".seam",true,true);
        if(!value)return value.status();seam[eye]=value.value();
        value=dispatchAiResample(model[eye],mw,mh,DjiAiImageResampling::gaussian_sigma_1_5,prefix+".motion",true,true);
        if(!value)return value.status();motion[eye]=value.value();
    }
    // Submit both eyes and every dependent stage before the first CPU wait.
    const std::uint32_t endian=1;
    // Packing writes little-endian BGRA words into one bounded small-image
    // buffer. Unusual motion shapes and other byte orders keep the old path.
    if(input.valid()){
        auto status=writeAiModelDma(model,input);if(!status)return status;
    }
    const auto& storage=AiModelDmaInputAccess::storage(input);
    struct Preparation {
        const std::shared_ptr<AiModelDmaInputStorage>& storage;bool ready=false;
        ~Preparation(){if(storage && !ready)storage->phase.store(AiModelDmaInputStorage::Phase::failed);}
    } preparation{storage};
    auto read=[&]() -> Result<DjiAiPreparedImages> {
        if(ai_pack_readback_enabled_ && *reinterpret_cast<const std::uint8_t*>(&endian)==1 && mw<=960 && mh<=96)
            return packAiPreparation(model,seam,motion,format,mw,mh,input.valid());
        DjiAiPreparedImages result;
        for(unsigned eye=0;eye<2;++eye){
            if(!input.valid()){
                auto value=readAiTexture(model[eye],960,96,format);if(!value)return value.status();result.model[eye]=std::move(value.value());
            }
            auto value=readAiTexture(seam[eye],480,48,format);if(!value)return value.status();result.seam[eye]=std::move(value.value());
            value=readAiTexture(motion[eye],mw,mh,format);if(!value)return value.status();result.motion[eye]=std::move(value.value());
        }
        return result;
    };
    auto result=read();if(!result)return result.status();
    result.value().native_model=input;
    if(storage)storage->phase.store(AiModelDmaInputStorage::Phase::ready);
    preparation.ready=true;
    return result;
}
Result<DjiCompensationPreparedImages> GlesComputeBackend::aiPrepareCompensation(ConstImageView a,ConstImageView b,std::size_t w,std::size_t h,bool includeCropped){
    if(!validAiPreparation(a,b,w,h))return Status::error(ErrorCode::invalid_argument,"Invalid fused compensation preparation");
    auto status=makeCurrent();if(!status)return status;
    std::array<GLuint,2> cropped{},blurred{};const ConstImageView inputs[]={a,b};
    for(unsigned eye=0;eye<2;++eye){
        const std::string prefix="ai.comp.prepare."+std::to_string(eye);
        GLuint texture=0;status=uploadBgra8((prefix+".input").c_str(),inputs[eye],texture);if(!status)return status;
        auto value=dispatchAiResample(texture,w,h,DjiAiImageResampling::linear_half,prefix+".crop",false,true);
        if(!value)return value.status();cropped[eye]=value.value();
        value=dispatchAiResample(cropped[eye],w,h,DjiAiImageResampling::gaussian_sigma_1_5,prefix+".blur",true,true);
        if(!value)return value.status();blurred[eye]=value.value();
    }
    DjiCompensationPreparedImages result;
    for(unsigned eye=0;eye<2;++eye){
        if(includeCropped){
            auto value=readAiTexture(cropped[eye],w,h,a.format);if(!value)return value.status();result.cropped[eye]=std::move(value.value());
        }
        auto value=readAiTexture(blurred[eye],w,h,a.format);if(!value)return value.status();result.statistics[eye]=std::move(value.value());
    }
    return result;
}

#include "internal/ai_overlap_gles.inc"
#include "internal/dma_direct_mesh_gles.inc"
#include "internal/dma_rotation_grid_gles.inc"

Result<std::unique_ptr<GpuComputeBackendImpl>> createGlesComputeBackend() {
    auto backend = std::make_unique<GlesComputeBackend>();
    Status created = backend->create();
    if (!created) return created;
    return std::unique_ptr<GpuComputeBackendImpl>(std::move(backend));
}

Result<GpuComputeDeviceInfo> probeGlesComputeDevice() {
    GlesComputeBackend backend;
    Status created = backend.createForProbe();
    if (!created) return created;
    return backend.deviceInfo();
}

}  // namespace internal
}  // namespace panostitchkit
