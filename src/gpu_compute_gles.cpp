#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "gpu_compute_backend.hpp"
#include "panostitchkit/eis_mesh.hpp"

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
    X(glUniform2ui)                                                          \
    X(glUniform1f)                                                           \
    X(glUniform2f)                                                           \
    X(glUniform3f)                                                           \
    X(glUniform4f)                                                           \
    X(glGenBuffers)                                                          \
    X(glDeleteBuffers)                                                       \
    X(glBindBuffer)                                                          \
    X(glBufferData)                                                          \
    X(glGenVertexArrays)                                                     \
    X(glDeleteVertexArrays)                                                  \
    X(glBindVertexArray)                                                     \
    X(glVertexAttribPointer)                                                 \
    X(glEnableVertexAttribArray)                                             \
    X(glDrawElements)                                                        \
    X(glActiveTexture)                                                       \
    X(glBindImageTexture)                                                    \
    X(glDispatchCompute)                                                     \
    X(glMemoryBarrier)                                                       \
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
    const float pi = 3.14159265358979323846;
    float two_pi = 2.0 * pi;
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
        wrapped = angle + 3.0 * pi;
    } else if (shifted > two_pi) {
        wrapped = angle - pi;
    }
    vec2 source_uv = vec2(wrapped / two_pi,
                          acos(clamp(rotated.z, -1.0, 1.0)) / pi);
    if (any(isinf(source_uv)) || any(isnan(source_uv)) ||
        any(lessThan(source_uv, vec2(0.0))) ||
        any(greaterThan(source_uv, vec2(1.0)))) {
        imageStore(dst, ivec2(gid), vec4(0.0, 0.0, 0.0, 1.0));
        return;
    }
    imageStore(dst, ivec2(gid), texture(src, source_uv));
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

// 所有渲染/采样资源都在一次 stage 内创建并释放。三个 stage 的输入尺寸每帧
// 都可能变化，跨帧缓存需要与 MetalGpuSession 一样引入槽位与租约模型；当前
// 后端定位在 CPU 边界，先保证语义正确，不做隐式的跨帧纹理复用。
class ScopedGlObjects {
public:
    explicit ScopedGlObjects(GlApi& api) : api_(api) {}

    ~ScopedGlObjects() {
        if (!textures_.empty()) {
            api_.glDeleteTextures(static_cast<GLsizei>(textures_.size()),
                                  textures_.data());
        }
        if (!buffers_.empty()) {
            api_.glDeleteBuffers(static_cast<GLsizei>(buffers_.size()),
                                 buffers_.data());
        }
        if (!vertex_arrays_.empty()) {
            api_.glDeleteVertexArrays(
                static_cast<GLsizei>(vertex_arrays_.size()),
                vertex_arrays_.data());
        }
        if (!framebuffers_.empty()) {
            api_.glDeleteFramebuffers(
                static_cast<GLsizei>(framebuffers_.size()),
                framebuffers_.data());
        }
    }

    ScopedGlObjects(const ScopedGlObjects&) = delete;
    ScopedGlObjects& operator=(const ScopedGlObjects&) = delete;

    void trackTexture(GLuint value) { textures_.push_back(value); }
    void trackBuffer(GLuint value) { buffers_.push_back(value); }
    void trackVertexArray(GLuint value) { vertex_arrays_.push_back(value); }
    void trackFramebuffer(GLuint value) { framebuffers_.push_back(value); }

private:
    GlApi& api_;
    std::vector<GLuint> textures_;
    std::vector<GLuint> buffers_;
    std::vector<GLuint> vertex_arrays_;
    std::vector<GLuint> framebuffers_;
};

struct MeshBuffers {
    GLuint vertex_array = 0U;
    GLsizei index_count = 0;
};

class GlesComputeBackend final : public GpuComputeBackendImpl {
public:
    ~GlesComputeBackend() override { destroy(); }

    Status create() {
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
    GlApi api_;
    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLContext context_ = EGL_NO_CONTEXT;
    GpuComputeDeviceInfo info_;
    GLuint global_rotation_program_ = 0U;
    GLuint pano_rect_program_ = 0U;
    GLuint cylinder_program_ = 0U;

    Status createContext();
    Status buildPrograms();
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

    // 上传 RGBA16Float：行 0 → texel y=0，与 Metal 的纹理行序一致。
    Result<GLuint> uploadRgba16Float(ConstRgba16FloatImageView view);
    // BGRA8 物理字节序在上传时换成 GL 的 RGBA8。
    Result<GLuint> uploadBgra8(ConstImageView view);
    // sRGB 单通道 mask，复刻 Metal 的 BGRA8Unorm_sRGB 采样 EOTF。
    Result<GLuint> uploadSrgbMask(const DjiPanoRectSrgbMask& mask);
    Result<GLuint> uploadFloatRow(
        std::size_t width,
        std::size_t channels,
        const std::vector<const std::vector<float>*>& sources);
    Result<GLuint> createRenderTarget(GLenum internal_format,
                                      std::size_t width,
                                      std::size_t height);

    // flip_rows=true 用于光栅化路径：GL 的 framebuffer 原点在左下，产品图像
    // 的第 0 行在最上，因此读回时按行倒序还原。compute 路径按 texel 行号直接
    // 写入，不需要翻转。
    Result<Rgba16FloatImage> readBackRgba16Float(ScopedGlObjects& scope,
                                                 GLuint texture,
                                                 std::size_t width,
                                                 std::size_t height,
                                                 bool flip_rows);
    Result<Image> readBackBgra8(GLuint framebuffer,
                                GLenum attachment,
                                std::size_t width,
                                std::size_t height);

    // 把 buildDjiPanoRectCpuGrid 的顶点位置与 mesh 的两眼 UV 装进 VAO。
    // with_model_uv=true 时额外绑定 Cylinder 需要的 model texcoord。
    Status uploadMeshBuffers(ScopedGlObjects& scope,
                             const DjiPanoCpuGrid& grid,
                             const DjiEisDualCameraCpuMesh& mesh,
                             bool with_model_uv,
                             MeshBuffers& out);
};

Status GlesComputeBackend::createContext() {
    // 依次尝试 surfaceless（Mesa）、EGL device（无 X 的 NVIDIA）与默认显示，
    // 让同一份实现覆盖容器、无头服务器与桌面会话。
    auto tryDisplay = [&](EGLDisplay candidate) {
        if (candidate == EGL_NO_DISPLAY) return false;
        EGLint major = 0;
        EGLint minor = 0;
        if (api_.eglInitialize(candidate, &major, &minor) != EGL_TRUE) {
            return false;
        }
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
    return Status::success();
}

void GlesComputeBackend::destroy() {
    if (display_ != EGL_NO_DISPLAY && context_ != EGL_NO_CONTEXT) {
        api_.eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE,
                            context_);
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
        api_.eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE,
                            EGL_NO_CONTEXT);
        api_.eglDestroyContext(display_, context_);
        context_ = EGL_NO_CONTEXT;
    }
    if (display_ != EGL_NO_DISPLAY) {
        api_.eglTerminate(display_);
        display_ = EGL_NO_DISPLAY;
    }
}

// ---------------------------------------------------------------------------
// 资源上传
// ---------------------------------------------------------------------------

Result<GLuint> GlesComputeBackend::uploadRgba16Float(
    ConstRgba16FloatImageView view) {
    GLuint texture = 0U;
    api_.glGenTextures(1, &texture);
    api_.glBindTexture(GL_TEXTURE_2D, texture);
    api_.glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA16F,
                        static_cast<GLsizei>(view.width),
                        static_cast<GLsizei>(view.height));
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
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    const Status status = checkGl("上传 RGBA16Float 纹理");
    if (!status) {
        api_.glDeleteTextures(1, &texture);
        return status;
    }
    return texture;
}

Result<GLuint> GlesComputeBackend::uploadBgra8(ConstImageView view) {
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
    GLuint texture = 0U;
    api_.glGenTextures(1, &texture);
    api_.glBindTexture(GL_TEXTURE_2D, texture);
    api_.glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8,
                        static_cast<GLsizei>(view.width),
                        static_cast<GLsizei>(view.height));
    api_.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                         static_cast<GLsizei>(view.width),
                         static_cast<GLsizei>(view.height),
                         GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    const Status status = checkGl("上传 BGRA8 seam 纹理");
    if (!status) {
        api_.glDeleteTextures(1, &texture);
        return status;
    }
    return texture;
}

Result<GLuint> GlesComputeBackend::uploadSrgbMask(
    const DjiPanoRectSrgbMask& mask) {
    // 产品 mask 只使用红通道，但必须按 sRGB EOTF 在采样阶段线性化，因此这里
    // 使用 SRGB8_ALPHA8 而不是普通 R8：与 Metal 的 BGRA8Unorm_sRGB 一致。
    std::vector<std::uint8_t> rgba(mask.width * mask.height * 4U);
    for (std::size_t index = 0; index < mask.encoded_red.size(); ++index) {
        const std::uint8_t value = mask.encoded_red[index];
        rgba[index * 4U + 0U] = value;
        rgba[index * 4U + 1U] = value;
        rgba[index * 4U + 2U] = value;
        rgba[index * 4U + 3U] = 255U;
    }
    GLuint texture = 0U;
    api_.glGenTextures(1, &texture);
    api_.glBindTexture(GL_TEXTURE_2D, texture);
    api_.glTexStorage2D(GL_TEXTURE_2D, 1, GL_SRGB8_ALPHA8,
                        static_cast<GLsizei>(mask.width),
                        static_cast<GLsizei>(mask.height));
    api_.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                         static_cast<GLsizei>(mask.width),
                         static_cast<GLsizei>(mask.height),
                         GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    const Status status = checkGl("上传 sRGB mask 纹理");
    if (!status) {
        api_.glDeleteTextures(1, &texture);
        return status;
    }
    return texture;
}

Result<GLuint> GlesComputeBackend::uploadFloatRow(
    std::size_t width,
    std::size_t channels,
    const std::vector<const std::vector<float>*>& sources) {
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
    (void)channels;
    GLuint texture = 0U;
    api_.glGenTextures(1, &texture);
    api_.glBindTexture(GL_TEXTURE_2D, texture);
    api_.glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F,
                        static_cast<GLsizei>(width), 1);
    api_.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                         static_cast<GLsizei>(width), 1,
                         GL_RGBA, GL_FLOAT, packed.data());
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    const Status status = checkGl("上传 CPST 查表纹理");
    if (!status) {
        api_.glDeleteTextures(1, &texture);
        return status;
    }
    return texture;
}

Result<GLuint> GlesComputeBackend::createRenderTarget(
    GLenum internal_format,
    std::size_t width,
    std::size_t height) {
    GLuint texture = 0U;
    api_.glGenTextures(1, &texture);
    api_.glBindTexture(GL_TEXTURE_2D, texture);
    api_.glTexStorage2D(GL_TEXTURE_2D, 1, internal_format,
                        static_cast<GLsizei>(width),
                        static_cast<GLsizei>(height));
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    api_.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    const Status status = checkGl("分配渲染目标");
    if (!status) {
        api_.glDeleteTextures(1, &texture);
        return status;
    }
    return texture;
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
    ScopedGlObjects scope(api_);

    auto source = uploadRgba16Float(input);
    if (!source) return source.status();
    scope.trackTexture(source.value());
    auto target = createRenderTarget(GL_RGBA16F, output_width, output_height);
    if (!target) return target.status();
    scope.trackTexture(target.value());

    api_.glUseProgram(global_rotation_program_);
    api_.glActiveTexture(GL_TEXTURE0);
    api_.glBindTexture(GL_TEXTURE_2D, source.value());
    api_.glUniform1i(
        api_.glGetUniformLocation(global_rotation_program_, "src"), 0);
    const auto& m = rotation.values;
    api_.glUniform3f(
        api_.glGetUniformLocation(global_rotation_program_, "row0"),
        m[0], m[1], m[2]);
    api_.glUniform3f(
        api_.glGetUniformLocation(global_rotation_program_, "row1"),
        m[3], m[4], m[5]);
    api_.glUniform3f(
        api_.glGetUniformLocation(global_rotation_program_, "row2"),
        m[6], m[7], m[8]);
    api_.glUniform2ui(
        api_.glGetUniformLocation(global_rotation_program_, "output_size"),
        static_cast<GLuint>(output_width),
        static_cast<GLuint>(output_height));
    api_.glBindImageTexture(0, target.value(), 0, GL_FALSE, 0, GL_WRITE_ONLY,
                            GL_RGBA16F);
    const GLuint groups_x = static_cast<GLuint>((output_width + 7U) / 8U);
    const GLuint groups_y = static_cast<GLuint>((output_height + 7U) / 8U);
    api_.glDispatchCompute(groups_x, groups_y, 1U);
    api_.glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT |
                         GL_FRAMEBUFFER_BARRIER_BIT);
    api_.glFinish();
    const Status dispatched = checkGl("全局旋转 compute dispatch");
    if (!dispatched) return dispatched;

    return readBackRgba16Float(scope, target.value(), output_width,
                               output_height, false);
}

// ---------------------------------------------------------------------------
// 读回
// ---------------------------------------------------------------------------

Result<Rgba16FloatImage> GlesComputeBackend::readBackRgba16Float(
    ScopedGlObjects& scope,
    GLuint texture,
    std::size_t width,
    std::size_t height,
    bool flip_rows) {
    GLuint framebuffer = 0U;
    api_.glGenFramebuffers(1, &framebuffer);
    scope.trackFramebuffer(framebuffer);
    api_.glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    api_.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                GL_TEXTURE_2D, texture, 0);
    if (api_.glCheckFramebufferStatus(GL_FRAMEBUFFER) !=
        GL_FRAMEBUFFER_COMPLETE) {
        return Status::error(ErrorCode::io_error,
                             "RGBA16Float 读回帧缓冲不完整");
    }
    api_.glReadBuffer(GL_COLOR_ATTACHMENT0);
    // 按 float32 读回后再用工程自有的 RNE 收窄回 binary16。GPU 内部已经是
    // half，因此 half→float→half 无损，同时避免依赖 GL_HALF_FLOAT 读回支持。
    std::vector<float> pixels(width * height * 4U);
    api_.glPixelStorei(GL_PACK_ALIGNMENT, 1);
    api_.glReadPixels(0, 0, static_cast<GLsizei>(width),
                      static_cast<GLsizei>(height), GL_RGBA, GL_FLOAT,
                      pixels.data());
    const Status status = checkGl("读回 RGBA16Float");
    if (!status) return status;

    auto allocated = Rgba16FloatImage::allocate(width, height);
    if (!allocated) return allocated.status();
    Rgba16FloatImage image = std::move(allocated).value();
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
                                                std::size_t height) {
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
            pixels.data() + (height - 1U - row) * width * 4U;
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
// 网格顶点缓冲
// ---------------------------------------------------------------------------

Status GlesComputeBackend::uploadMeshBuffers(
    ScopedGlObjects& scope,
    const DjiPanoCpuGrid& grid,
    const DjiEisDualCameraCpuMesh& mesh,
    bool with_model_uv,
    MeshBuffers& out) {
    if (grid.vertices.size() != mesh.master.size() ||
        grid.vertices.size() != mesh.slave.size()) {
        return Status::error(
            ErrorCode::invalid_argument,
            "PanoRect 网格顶点数与 mesh UV 数量不一致");
    }
    // Cylinder 的 model texcoord 不来自 DjiPanoCpuGrid（rect 网格不填该字段），
    // 而是按 column/(W-1)、row/(H-1) 现算，与 src/metal_gpu.cpp 完全一致：
    // 两个整数分母先各自转 double 再相除。
    std::vector<DjiPanoMeshTexCoord> model_uv;
    if (with_model_uv) {
        model_uv.resize(mesh.width * mesh.height);
        for (std::size_t row = 0U; row < mesh.height; ++row) {
            for (std::size_t column = 0U; column < mesh.width; ++column) {
                model_uv[row * mesh.width + column] = {
                    static_cast<float>(static_cast<double>(column) /
                                       static_cast<double>(mesh.width - 1U)),
                    static_cast<float>(static_cast<double>(row) /
                                       static_cast<double>(mesh.height - 1U)),
                };
            }
        }
    }
    GLuint vertex_array = 0U;
    api_.glGenVertexArrays(1, &vertex_array);
    scope.trackVertexArray(vertex_array);
    api_.glBindVertexArray(vertex_array);

    const auto bind_attribute = [&](GLuint location, const void* data,
                                    std::size_t byte_size,
                                    GLint components) {
        GLuint buffer = 0U;
        api_.glGenBuffers(1, &buffer);
        scope.trackBuffer(buffer);
        api_.glBindBuffer(GL_ARRAY_BUFFER, buffer);
        api_.glBufferData(GL_ARRAY_BUFFER,
                          static_cast<GLsizeiptr>(byte_size), data,
                          GL_STATIC_DRAW);
        api_.glEnableVertexAttribArray(location);
        api_.glVertexAttribPointer(location, components, GL_FLOAT, GL_FALSE,
                                   0, nullptr);
    };

    bind_attribute(0U, grid.vertices.data(),
                   grid.vertices.size() * sizeof(DjiPanoMeshVertex), 4);
    bind_attribute(1U, mesh.master.data(),
                   mesh.master.size() * sizeof(DjiPanoMeshTexCoord), 2);
    bind_attribute(2U, mesh.slave.data(),
                   mesh.slave.size() * sizeof(DjiPanoMeshTexCoord), 2);
    if (with_model_uv) {
        bind_attribute(3U, model_uv.data(),
                       model_uv.size() * sizeof(DjiPanoMeshTexCoord), 2);
    }

    GLuint index_buffer = 0U;
    api_.glGenBuffers(1, &index_buffer);
    scope.trackBuffer(index_buffer);
    api_.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffer);
    api_.glBufferData(
        GL_ELEMENT_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(grid.indices.size() * sizeof(std::uint32_t)),
        grid.indices.data(), GL_STATIC_DRAW);

    out.vertex_array = vertex_array;
    out.index_count = static_cast<GLsizei>(grid.indices.size());
    return checkGl("上传网格顶点缓冲");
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
    ScopedGlObjects scope(api_);

    auto geometry = buildDjiPanoRectCpuGrid(mesh.width, mesh.height);
    if (!geometry) return geometry.status();

    auto slave_texture = uploadRgba16Float(slave);
    if (!slave_texture) return slave_texture.status();
    scope.trackTexture(slave_texture.value());
    auto master_texture = uploadRgba16Float(master);
    if (!master_texture) return master_texture.status();
    scope.trackTexture(master_texture.value());
    auto seam_texture = uploadBgra8(seam);
    if (!seam_texture) return seam_texture.status();
    scope.trackTexture(seam_texture.value());

    const std::size_t alpha_width =
        std::max<std::size_t>(1U, static_cast<std::size_t>(cpst.ext_alpha_h));
    const std::size_t edge_alpha_width = std::max<std::size_t>(
        1U, static_cast<std::size_t>(cpst.edge_ext_alpha_h));
    const std::size_t edge_factor_width =
        cpst.edge_ext_alpha_h == 0 ? 1U : cpst.factor_width;
    const bool has_alpha = cpst.ext_alpha_h != 0;
    const bool has_edge = cpst.edge_ext_alpha_h != 0;

    auto factor00 = uploadFloatRow(
        cpst.factor_width, 4U, {&cpst.y00, &cpst.cr00, &cpst.cb00});
    if (!factor00) return factor00.status();
    scope.trackTexture(factor00.value());
    auto factor01 = uploadFloatRow(
        cpst.factor_width, 4U, {&cpst.y01, &cpst.cr01, &cpst.cb01});
    if (!factor01) return factor01.status();
    scope.trackTexture(factor01.value());
    auto alpha = uploadFloatRow(
        alpha_width, 2U,
        has_alpha
            ? std::vector<const std::vector<float>*>{&cpst.alpha00,
                                                     &cpst.alpha01}
            : std::vector<const std::vector<float>*>{});
    if (!alpha) return alpha.status();
    scope.trackTexture(alpha.value());
    auto edge_factor00 = uploadFloatRow(
        edge_factor_width, 4U,
        has_edge ? std::vector<const std::vector<float>*>{
                       &cpst.edge_y_00, &cpst.edge_cr_00, &cpst.edge_cb_00}
                 : std::vector<const std::vector<float>*>{});
    if (!edge_factor00) return edge_factor00.status();
    scope.trackTexture(edge_factor00.value());
    auto edge_factor01 = uploadFloatRow(
        edge_factor_width, 4U,
        has_edge ? std::vector<const std::vector<float>*>{
                       &cpst.edge_y_01, &cpst.edge_cr_01, &cpst.edge_cb_01}
                 : std::vector<const std::vector<float>*>{});
    if (!edge_factor01) return edge_factor01.status();
    scope.trackTexture(edge_factor01.value());
    auto edge_alpha = uploadFloatRow(
        edge_alpha_width, 2U,
        has_edge ? std::vector<const std::vector<float>*>{
                       &cpst.edge_alpha_00, &cpst.edge_alpha_01}
                 : std::vector<const std::vector<float>*>{});
    if (!edge_alpha) return edge_alpha.status();
    scope.trackTexture(edge_alpha.value());

    auto target = createRenderTarget(GL_RGBA16F, output_width, output_height);
    if (!target) return target.status();
    scope.trackTexture(target.value());

    MeshBuffers buffers;
    Status mesh_status = uploadMeshBuffers(
        scope, geometry.value(), mesh, true, buffers);
    if (!mesh_status) return mesh_status;

    GLuint framebuffer = 0U;
    api_.glGenFramebuffers(1, &framebuffer);
    scope.trackFramebuffer(framebuffer);
    api_.glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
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

    api_.glUseProgram(cylinder_program_);
    const auto bind = [&](const char* name, GLuint texture, GLint unit) {
        api_.glActiveTexture(GL_TEXTURE0 + static_cast<GLenum>(unit));
        api_.glBindTexture(GL_TEXTURE_2D, texture);
        api_.glUniform1i(
            api_.glGetUniformLocation(cylinder_program_, name), unit);
    };
    bind("slave_texture", slave_texture.value(), 0);
    bind("master_texture", master_texture.value(), 1);
    bind("seam_texture", seam_texture.value(), 2);
    bind("factor00_texture", factor00.value(), 3);
    bind("factor01_texture", factor01.value(), 4);
    bind("alpha_texture", alpha.value(), 5);
    bind("edge_factor00_texture", edge_factor00.value(), 6);
    bind("edge_factor01_texture", edge_factor01.value(), 7);
    bind("edge_alpha_texture", edge_alpha.value(), 8);

    const auto uniform_f = [&](const char* name, float value) {
        api_.glUniform1f(
            api_.glGetUniformLocation(cylinder_program_, name), value);
    };
    const auto uniform_i = [&](const char* name, GLint value) {
        api_.glUniform1i(
            api_.glGetUniformLocation(cylinder_program_, name), value);
    };
    // ext_alpha_ratio 与 Metal 的 CpstCylinderParams 完全同义：alpha 高度
    // 相对两眼原图高度的比例，不是 seam 高度。
    const float source_height = static_cast<float>(slave.height);
    uniform_f("stitch_width", options.stitch_width);
    uniform_f("texture_scale", texture_scale);
    uniform_f("ext_alpha_ratio",
              static_cast<float>(cpst.ext_alpha_h) / source_height);
    uniform_f("edge_ext_alpha_ratio",
              static_cast<float>(cpst.edge_ext_alpha_h) / source_height);
    uniform_i("factor_width", static_cast<GLint>(cpst.factor_width));
    uniform_i("alpha_width", static_cast<GLint>(alpha_width));
    uniform_i("edge_factor_width", static_cast<GLint>(edge_factor_width));
    uniform_i("edge_alpha_width", static_cast<GLint>(edge_alpha_width));

    api_.glBindVertexArray(buffers.vertex_array);
    api_.glDrawElements(GL_TRIANGLE_STRIP, buffers.index_count,
                        GL_UNSIGNED_INT, nullptr);
    api_.glFinish();
    const Status drawn = checkGl("Cylinder 绘制");
    if (!drawn) return drawn;

    return readBackRgba16Float(scope, target.value(), output_width,
                               output_height, true);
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
    ScopedGlObjects scope(api_);

    auto geometry = buildDjiPanoRectCpuGrid(mesh.width, mesh.height);
    if (!geometry) return geometry.status();

    auto master_texture = uploadRgba16Float(master);
    if (!master_texture) return master_texture.status();
    scope.trackTexture(master_texture.value());
    auto slave_texture = uploadRgba16Float(slave);
    if (!slave_texture) return slave_texture.status();
    scope.trackTexture(slave_texture.value());
    auto master_mask = uploadSrgbMask(masks.camera_0_master);
    if (!master_mask) return master_mask.status();
    scope.trackTexture(master_mask.value());
    auto slave_mask = uploadSrgbMask(masks.camera_1_slave);
    if (!slave_mask) return slave_mask.status();
    scope.trackTexture(slave_mask.value());

    auto upper_target = createRenderTarget(GL_RGBA8, output_width, row_count);
    if (!upper_target) return upper_target.status();
    scope.trackTexture(upper_target.value());
    auto lower_target = createRenderTarget(GL_RGBA8, output_width, row_count);
    if (!lower_target) return lower_target.status();
    scope.trackTexture(lower_target.value());

    MeshBuffers buffers;
    Status mesh_status = uploadMeshBuffers(
        scope, geometry.value(), mesh, false, buffers);
    if (!mesh_status) return mesh_status;

    GLuint framebuffer = 0U;
    api_.glGenFramebuffers(1, &framebuffer);
    scope.trackFramebuffer(framebuffer);
    api_.glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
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
    // -(output_height - first_row - row_count)；顶点着色器已翻转 y，读回时
    // 再倒序行即可得到与 Metal 相同的自上而下结果。
    const GLint viewport_y = -static_cast<GLint>(
        output_height - first_row - row_count);
    api_.glViewport(0, viewport_y, static_cast<GLsizei>(output_width),
                    static_cast<GLsizei>(output_height));
    api_.glClearColor(0.0F, 0.0F, 0.0F, 0.0F);
    api_.glClear(GL_COLOR_BUFFER_BIT);

    api_.glUseProgram(pano_rect_program_);
    const auto bind = [&](const char* name, GLuint texture, GLint unit) {
        api_.glActiveTexture(GL_TEXTURE0 + static_cast<GLenum>(unit));
        api_.glBindTexture(GL_TEXTURE_2D, texture);
        api_.glUniform1i(
            api_.glGetUniformLocation(pano_rect_program_, name), unit);
    };
    bind("master_texture", master_texture.value(), 0);
    bind("slave_texture", slave_texture.value(), 1);
    bind("master_mask", master_mask.value(), 2);
    bind("slave_mask", slave_mask.value(), 3);

    api_.glBindVertexArray(buffers.vertex_array);
    api_.glDrawElements(GL_TRIANGLE_STRIP, buffers.index_count,
                        GL_UNSIGNED_INT, nullptr);
    api_.glFinish();
    const Status drawn = checkGl("PanoRect 绘制");
    if (!drawn) return drawn;

    auto upper = readBackBgra8(framebuffer, GL_COLOR_ATTACHMENT0,
                               output_width, row_count);
    if (!upper) return upper.status();
    auto lower = readBackBgra8(framebuffer, GL_COLOR_ATTACHMENT1,
                               output_width, row_count);
    if (!lower) return lower.status();
    return DjiPanoRectBgra8Pair{std::move(upper).value(),
                                std::move(lower).value()};
}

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
