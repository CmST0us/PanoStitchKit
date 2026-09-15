#include "pano/platforms/gles/gl_api.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#define PANO_GLES_HAS_DLOPEN 1
#endif

namespace pano::platforms::gles {
namespace {

#if defined(PANO_GLES_HAS_DLOPEN)
// 先试带版本号的 SONAME，再试开发包的软链。只装了运行期包的系统上没有
// 不带版本的那条链接，所以顺序不能反。
void* openFirst(const char* const* candidates) {
    for (const char* const* name = candidates; *name != nullptr; ++name) {
        if (void* handle = dlopen(*name, RTLD_NOW | RTLD_LOCAL)) return handle;
    }
    return nullptr;
}
#endif

}  // namespace

GlApi::~GlApi() { unload(); }

void GlApi::unload() noexcept {
#if defined(PANO_GLES_HAS_DLOPEN)
    // 先 GLES 后 EGL：GLES 的实现通常依赖 EGL，反过来关会让后者的析构
    // 在已卸载的代码里跑。
    if (gles_handle_ != nullptr) dlclose(gles_handle_);
    if (egl_handle_ != nullptr) dlclose(egl_handle_);
#endif
    gles_handle_ = nullptr;
    egl_handle_ = nullptr;
}

void* GlApi::procAddress(const char* name) const noexcept {
#if defined(PANO_GLES_HAS_DLOPEN)
    if (egl_handle_ == nullptr || name == nullptr) return nullptr;
    using GetProcAddress = void* (*)(const char*);
    auto get = reinterpret_cast<GetProcAddress>(
        dlsym(egl_handle_, "eglGetProcAddress"));
    return get != nullptr ? get(name) : nullptr;
#else
    (void)name;
    return nullptr;
#endif
}

Status GlApi::load() {
#if !defined(PANO_GLES_HAS_DLOPEN)
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 dlopen，OpenGL ES provider 不可用");
#else
    if (loaded()) return {};
    static const char* const kEglNames[] = {"libEGL.so.1", "libEGL.so", nullptr};
    static const char* const kGlesNames[] = {"libGLESv2.so.2", "libGLESv2.so",
                                             nullptr};
    egl_handle_ = openFirst(kEglNames);
    if (egl_handle_ == nullptr) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "无法加载 libEGL，OpenGL ES provider 不可用");
    }
    gles_handle_ = openFirst(kGlesNames);
    if (gles_handle_ == nullptr) {
        unload();
        return makeError(domain::platform, ErrorCode::unsupported,
                         "无法加载 libGLESv2，OpenGL ES provider 不可用");
    }

    // 解析失败就整体回滚：留下半张表会让调用方在很远的地方踩到 nullptr。
#define PANO_GLES_RESOLVE(handle, member, symbol)                        \
    do {                                                                 \
        void* address = dlsym(handle, symbol);                           \
        if (address == nullptr) {                                        \
            unload();                                                    \
            return makeError(domain::platform, ErrorCode::unsupported,   \
                             std::string("OpenGL ES provider 缺少符号 ") \
                                 + symbol);                              \
        }                                                                \
        member = reinterpret_cast<decltype(member)>(address);            \
    } while (false)
#define PANO_EGL(name) PANO_GLES_RESOLVE(egl_handle_, name, #name)
#define PANO_GL(name) PANO_GLES_RESOLVE(gles_handle_, name, #name)

    PANO_EGL(eglGetError);
    PANO_EGL(eglGetDisplay);
    PANO_EGL(eglInitialize);
    PANO_EGL(eglTerminate);
    PANO_EGL(eglBindAPI);
    PANO_EGL(eglChooseConfig);
    PANO_EGL(eglCreateContext);
    PANO_EGL(eglDestroyContext);
    PANO_EGL(eglMakeCurrent);
    PANO_EGL(eglQueryString);

    PANO_GL(glGetString);
    PANO_GL(glGetIntegerv);
    PANO_GL(glGetError);
    PANO_GL(glGenTextures);
    PANO_GL(glDeleteTextures);
    PANO_GL(glBindTexture);
    PANO_GL(glTexStorage2D);
    PANO_GL(glTexSubImage2D);
    PANO_GL(glTexParameteri);
    PANO_GL(glPixelStorei);
    PANO_GL(glGenFramebuffers);
    PANO_GL(glDeleteFramebuffers);
    PANO_GL(glBindFramebuffer);
    PANO_GL(glFramebufferTexture2D);
    PANO_GL(glCheckFramebufferStatus);
    PANO_GL(glReadPixels);
    PANO_GL(glReadBuffer);
    PANO_GL(glDrawBuffers);
    PANO_GL(glViewport);
    PANO_GL(glCreateShader);
    PANO_GL(glShaderSource);
    PANO_GL(glCompileShader);
    PANO_GL(glGetShaderiv);
    PANO_GL(glGetShaderInfoLog);
    PANO_GL(glDeleteShader);
    PANO_GL(glCreateProgram);
    PANO_GL(glAttachShader);
    PANO_GL(glLinkProgram);
    PANO_GL(glGetProgramiv);
    PANO_GL(glGetProgramInfoLog);
    PANO_GL(glDeleteProgram);
    PANO_GL(glUseProgram);
    PANO_GL(glGetUniformLocation);
    PANO_GL(glUniform1i);
    PANO_GL(glUniform1ui);
    PANO_GL(glUniform2ui);
    PANO_GL(glUniform1f);
    PANO_GL(glUniform2f);
    PANO_GL(glUniform3f);
    PANO_GL(glUniform4f);
    PANO_GL(glGenBuffers);
    PANO_GL(glDeleteBuffers);
    PANO_GL(glBindBuffer);
    PANO_GL(glBindBufferBase);
    PANO_GL(glBufferData);
    PANO_GL(glMapBufferRange);
    PANO_GL(glUnmapBuffer);
    PANO_GL(glBufferSubData);
    PANO_GL(glActiveTexture);
    PANO_GL(glBindImageTexture);
    PANO_GL(glDispatchCompute);
    PANO_GL(glMemoryBarrier);
    PANO_GL(glGenVertexArrays);
    PANO_GL(glDeleteVertexArrays);
    PANO_GL(glBindVertexArray);
    PANO_GL(glVertexAttribPointer);
    PANO_GL(glEnableVertexAttribArray);
    PANO_GL(glDrawArrays);
    PANO_GL(glDrawElements);
    PANO_GL(glDisable);
    PANO_GL(glClearColor);
    PANO_GL(glClear);
    PANO_GL(glFlush);
    PANO_GL(glFinish);

#undef PANO_GL
#undef PANO_EGL
#undef PANO_GLES_RESOLVE
    return {};
#endif
}

Status checkGlError(const GlApi& api, const char* stage) {
    if (api.glGetError == nullptr) return {};
    const GlEnum error = api.glGetError();
    if (error == kGlNoError) return {};
    // 排空错误队列，否则下一次调用会误报这一次的失败。
    while (api.glGetError() != kGlNoError) {
    }
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string code;
    for (int shift = 12; shift >= 0; shift -= 4) {
        code.push_back(kDigits[(error >> shift) & 0xFU]);
    }
    return makeError(domain::platform, ErrorCode::ioError,
                     std::string("OpenGL ES ") + stage + " 失败，glGetError=0x" +
                         code);
}

}  // namespace pano::platforms::gles
