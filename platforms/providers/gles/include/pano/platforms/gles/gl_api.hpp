#pragma once

// EGL / OpenGL ES 的运行期入口表。
//
// 全部符号都用 dlopen + dlsym 解析，provider 因此不会把 libEGL / libGLESv2
// 变成硬链接依赖：没有 GPU 栈的部署仍然能加载这个库，只是 load() 返回
// unsupported。这与 Metal provider 用 dlopen 打开框架是同一条规则。
//
// 函数指针类型在这里显式写出，不用 `decltype(&::eglGetDisplay)`——那会要求
// 真实头文件存在，provider 就不能在 macOS 上编译了。类型正确性由
// `src/gl_conformance.cpp` 在有头文件的平台上用 static_assert 锁住。

#include <string>

#include "pano/core/result.hpp"
#include "pano/platforms/gles/gl_types.hpp"

namespace pano::platforms::gles {

class GlApi {
public:
    GlApi() = default;
    ~GlApi();
    // 不可拷贝也不可移动。它是一张纯句柄表，逐个搬运函数指针会漏掉后加的
    // 条目，而漏掉的那条是 nullptr，崩溃点离搬运处很远。需要移动的是拥有它
    // 的上下文，那边用 pimpl 解决。
    GlApi(const GlApi&) = delete;
    GlApi& operator=(const GlApi&) = delete;
    GlApi(GlApi&&) = delete;
    GlApi& operator=(GlApi&&) = delete;

    // 打开 libEGL 与 libGLESv2 并解析全部入口。任何一个缺失都整体失败——
    // 半个入口表比没有入口表更危险：调用方无从知道哪些能用。
    Status load();
    void unload() noexcept;
    bool loaded() const noexcept { return egl_handle_ != nullptr; }

    // eglGetProcAddress，用来取平台扩展（surfaceless / device）。
    void* procAddress(const char* name) const noexcept;

    // --- EGL ---
    EglInt (*eglGetError)() = nullptr;
    EglDisplay (*eglGetDisplay)(EglNativeDisplay) = nullptr;
    EglBoolean (*eglInitialize)(EglDisplay, EglInt*, EglInt*) = nullptr;
    EglBoolean (*eglTerminate)(EglDisplay) = nullptr;
    EglBoolean (*eglBindAPI)(EglEnum) = nullptr;
    EglBoolean (*eglChooseConfig)(EglDisplay, const EglInt*, EglConfig*, EglInt,
                                  EglInt*) = nullptr;
    EglContext (*eglCreateContext)(EglDisplay, EglConfig, EglContext,
                                   const EglInt*) = nullptr;
    EglBoolean (*eglDestroyContext)(EglDisplay, EglContext) = nullptr;
    EglBoolean (*eglMakeCurrent)(EglDisplay, EglSurface, EglSurface,
                                 EglContext) = nullptr;
    const char* (*eglQueryString)(EglDisplay, EglInt) = nullptr;

    // --- GLES ---
    const GlUbyte* (*glGetString)(GlEnum) = nullptr;
    void (*glGetIntegerv)(GlEnum, GlInt*) = nullptr;
    GlEnum (*glGetError)() = nullptr;
    void (*glGenTextures)(GlSizei, GlUint*) = nullptr;
    void (*glDeleteTextures)(GlSizei, const GlUint*) = nullptr;
    void (*glBindTexture)(GlEnum, GlUint) = nullptr;
    void (*glTexStorage2D)(GlEnum, GlSizei, GlEnum, GlSizei, GlSizei) = nullptr;
    void (*glTexSubImage2D)(GlEnum, GlInt, GlInt, GlInt, GlSizei, GlSizei,
                            GlEnum, GlEnum, const void*) = nullptr;
    void (*glTexParameteri)(GlEnum, GlEnum, GlInt) = nullptr;
    void (*glPixelStorei)(GlEnum, GlInt) = nullptr;
    void (*glGenFramebuffers)(GlSizei, GlUint*) = nullptr;
    void (*glDeleteFramebuffers)(GlSizei, const GlUint*) = nullptr;
    void (*glBindFramebuffer)(GlEnum, GlUint) = nullptr;
    void (*glFramebufferTexture2D)(GlEnum, GlEnum, GlEnum, GlUint,
                                   GlInt) = nullptr;
    GlEnum (*glCheckFramebufferStatus)(GlEnum) = nullptr;
    void (*glReadPixels)(GlInt, GlInt, GlSizei, GlSizei, GlEnum, GlEnum,
                         void*) = nullptr;
    void (*glReadBuffer)(GlEnum) = nullptr;
    void (*glDrawBuffers)(GlSizei, const GlEnum*) = nullptr;
    void (*glViewport)(GlInt, GlInt, GlSizei, GlSizei) = nullptr;
    GlUint (*glCreateShader)(GlEnum) = nullptr;
    void (*glShaderSource)(GlUint, GlSizei, const GlChar* const*,
                           const GlInt*) = nullptr;
    void (*glCompileShader)(GlUint) = nullptr;
    void (*glGetShaderiv)(GlUint, GlEnum, GlInt*) = nullptr;
    void (*glGetShaderInfoLog)(GlUint, GlSizei, GlSizei*, GlChar*) = nullptr;
    void (*glDeleteShader)(GlUint) = nullptr;
    GlUint (*glCreateProgram)() = nullptr;
    void (*glAttachShader)(GlUint, GlUint) = nullptr;
    void (*glLinkProgram)(GlUint) = nullptr;
    void (*glGetProgramiv)(GlUint, GlEnum, GlInt*) = nullptr;
    void (*glGetProgramInfoLog)(GlUint, GlSizei, GlSizei*, GlChar*) = nullptr;
    void (*glDeleteProgram)(GlUint) = nullptr;
    void (*glUseProgram)(GlUint) = nullptr;
    GlInt (*glGetUniformLocation)(GlUint, const GlChar*) = nullptr;
    void (*glUniform1i)(GlInt, GlInt) = nullptr;
    void (*glUniform1ui)(GlInt, GlUint) = nullptr;
    void (*glUniform2ui)(GlInt, GlUint, GlUint) = nullptr;
    void (*glUniform1f)(GlInt, GlFloat) = nullptr;
    void (*glUniform2f)(GlInt, GlFloat, GlFloat) = nullptr;
    void (*glUniform3f)(GlInt, GlFloat, GlFloat, GlFloat) = nullptr;
    void (*glUniform4f)(GlInt, GlFloat, GlFloat, GlFloat, GlFloat) = nullptr;
    void (*glGenBuffers)(GlSizei, GlUint*) = nullptr;
    void (*glDeleteBuffers)(GlSizei, const GlUint*) = nullptr;
    void (*glBindBuffer)(GlEnum, GlUint) = nullptr;
    void* (*glMapBufferRange)(GlEnum, GlIntptr, GlSizeiptr, GlBitfield) = nullptr;
    GlBoolean (*glUnmapBuffer)(GlEnum) = nullptr;
    void (*glBindBufferBase)(GlEnum, GlUint, GlUint) = nullptr;
    void (*glBufferData)(GlEnum, GlSizeiptr, const void*, GlEnum) = nullptr;
    void (*glBufferSubData)(GlEnum, GlIntptr, GlSizeiptr, const void*) = nullptr;
    void (*glActiveTexture)(GlEnum) = nullptr;
    void (*glBindImageTexture)(GlUint, GlUint, GlInt, GlBoolean, GlInt, GlEnum,
                               GlEnum) = nullptr;
    void (*glDispatchCompute)(GlUint, GlUint, GlUint) = nullptr;
    void (*glMemoryBarrier)(GlBitfield) = nullptr;
    void (*glGenVertexArrays)(GlSizei, GlUint*) = nullptr;
    void (*glDeleteVertexArrays)(GlSizei, const GlUint*) = nullptr;
    void (*glBindVertexArray)(GlUint) = nullptr;
    void (*glVertexAttribPointer)(GlUint, GlInt, GlEnum, GlBoolean, GlSizei,
                                  const void*) = nullptr;
    void (*glEnableVertexAttribArray)(GlUint) = nullptr;
    void (*glDrawArrays)(GlEnum, GlInt, GlSizei) = nullptr;
    void (*glDrawElements)(GlEnum, GlSizei, GlEnum, const void*) = nullptr;
    void (*glDisable)(GlEnum) = nullptr;
    void (*glClearColor)(GlFloat, GlFloat, GlFloat, GlFloat) = nullptr;
    void (*glClear)(GlBitfield) = nullptr;
    void (*glFlush)() = nullptr;
    void (*glFinish)() = nullptr;

private:
    void* egl_handle_ = nullptr;
    void* gles_handle_ = nullptr;
};

// 取一次 GL 错误码并排空错误队列。不排空的话下一次调用会误报上一次的失败。
Status checkGlError(const GlApi& api, const char* stage);

}  // namespace pano::platforms::gles
