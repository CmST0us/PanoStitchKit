#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <unordered_map>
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
    X(glBufferSubData)                                                       \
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

// 所有 GL 对象都按命名槽位跨帧缓存：纹理在尺寸/格式不变时只做
// glTexSubImage2D 内容更新，framebuffer/VAO/顶点缓冲同理。真实驱动上纹理
// 分配与释放是慢路径，逐帧 8K 输入下的分配 churn 会盖过渲染本身。
// 槽位在 destroy() 统一回收；本后端实例只被 GpuComputeSession 串行使用，
// 不需要租约模型。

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
    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLContext context_ = EGL_NO_CONTEXT;
    GpuComputeDeviceInfo info_;
    GLuint global_rotation_program_ = 0U;
    GLuint pano_rect_program_ = 0U;
    GLuint cylinder_program_ = 0U;

    std::unordered_map<std::string, TextureSlot> texture_slots_;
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
    CylinderUniforms cylinder_uniforms_;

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
                                std::size_t height);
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

void GlesComputeBackend::destroy() {
    if (display_ != EGL_NO_DISPLAY && context_ != EGL_NO_CONTEXT) {
        api_.eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE,
                            context_);
        for (auto& entry : texture_slots_) {
            if (entry.second.id != 0U) {
                api_.glDeleteTextures(1, &entry.second.id);
            }
        }
        texture_slots_.clear();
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
// 槽位缓存
// ---------------------------------------------------------------------------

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
    auto cached = textureForSlot(slot, GL_SRGB8_ALPHA8, mask.width,
                                 mask.height, true);
    if (!cached) return cached.status();
    texture = cached.value();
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
    api_.glBindTexture(GL_TEXTURE_2D, texture);
    api_.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0,
                         static_cast<GLsizei>(mask.width),
                         static_cast<GLsizei>(mask.height),
                         GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    return checkGl("上传 sRGB mask 纹理");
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

    api_.glUseProgram(cylinder_program_);
    const auto bind = [&](GLuint texture, GLint unit) {
        api_.glActiveTexture(GL_TEXTURE0 + static_cast<GLenum>(unit));
        api_.glBindTexture(GL_TEXTURE_2D, texture);
    };
    bind(slave_texture, 0);
    bind(master_texture, 1);
    bind(seam_texture, 2);
    bind(factor00, 3);
    bind(factor01, 4);
    bind(alpha, 5);
    bind(edge_factor00, 6);
    bind(edge_factor01, 7);
    bind(edge_alpha, 8);

    // ext_alpha_ratio 与 Metal 的 CpstCylinderParams 完全同义：alpha 高度
    // 相对两眼原图高度的比例，不是 seam 高度。
    const float source_height = static_cast<float>(slave.height);
    api_.glUniform1f(cylinder_uniforms_.stitch_width, options.stitch_width);
    api_.glUniform1f(cylinder_uniforms_.texture_scale, texture_scale);
    api_.glUniform1f(cylinder_uniforms_.ext_alpha_ratio,
                     static_cast<float>(cpst.ext_alpha_h) / source_height);
    api_.glUniform1f(
        cylinder_uniforms_.edge_ext_alpha_ratio,
        static_cast<float>(cpst.edge_ext_alpha_h) / source_height);
    api_.glUniform1i(cylinder_uniforms_.factor_width,
                     static_cast<GLint>(cpst.factor_width));
    api_.glUniform1i(cylinder_uniforms_.alpha_width,
                     static_cast<GLint>(alpha_width));
    api_.glUniform1i(cylinder_uniforms_.edge_factor_width,
                     static_cast<GLint>(edge_factor_width));
    api_.glUniform1i(cylinder_uniforms_.edge_alpha_width,
                     static_cast<GLint>(edge_alpha_width));

    api_.glDrawElements(GL_TRIANGLE_STRIP, cylinder_mesh_.index_count,
                        GL_UNSIGNED_INT, nullptr);
    const Status drawn = checkGl("Cylinder 绘制");
    if (!drawn) return drawn;

    auto readback = framebufferForSlot("cylinder.readback");
    if (!readback) return readback.status();
    return readBackRgba16Float(readback.value(), target.value(),
                               output_width, output_height, true);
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
    GLuint master_mask = 0U;
    uploaded = uploadSrgbMask("pano_rect.master_mask", masks.camera_0_master,
                              master_mask);
    if (!uploaded) return uploaded;
    GLuint slave_mask = 0U;
    uploaded = uploadSrgbMask("pano_rect.slave_mask", masks.camera_1_slave,
                              slave_mask);
    if (!uploaded) return uploaded;

    auto upper_target = textureForSlot("pano_rect.upper", GL_RGBA8,
                                       output_width, row_count, false);
    if (!upper_target) return upper_target.status();
    auto lower_target = textureForSlot("pano_rect.lower", GL_RGBA8,
                                       output_width, row_count, false);
    if (!lower_target) return lower_target.status();

    Status mesh_status = updateMeshSlot(pano_rect_mesh_, mesh, false);
    if (!mesh_status) return mesh_status;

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

    api_.glUseProgram(pano_rect_program_);
    const auto bind = [&](GLuint texture, GLint unit) {
        api_.glActiveTexture(GL_TEXTURE0 + static_cast<GLenum>(unit));
        api_.glBindTexture(GL_TEXTURE_2D, texture);
    };
    bind(master_texture, 0);
    bind(slave_texture, 1);
    bind(master_mask, 2);
    bind(slave_mask, 3);

    api_.glDrawElements(GL_TRIANGLE_STRIP, pano_rect_mesh_.index_count,
                        GL_UNSIGNED_INT, nullptr);
    const Status drawn = checkGl("PanoRect 绘制");
    if (!drawn) return drawn;

    auto upper = readBackBgra8(framebuffer.value(), GL_COLOR_ATTACHMENT0,
                               output_width, row_count);
    if (!upper) return upper.status();
    auto lower = readBackBgra8(framebuffer.value(), GL_COLOR_ATTACHMENT1,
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
