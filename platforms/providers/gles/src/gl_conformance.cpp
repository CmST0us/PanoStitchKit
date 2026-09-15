// 把 `gl_types.hpp` 里手写的类型与常量，对照真实的 Khronos 头文件锁死。
//
// 这个 TU 在没有头文件的平台上是空的；在板子上每次构建都会跑一遍。手写
// 声明的危险在于错了是**静默的 ABI 错误**——参数宽度差一位，调用照样链接、
// 照样运行、结果是垃圾。放在这里就变成编译失败。
//
// 只包含头文件取类型，不链接 libEGL / libGLESv2：符号仍然全部走 dlopen。

#include "pano/platforms/gles/gl_api.hpp"
#include "pano/platforms/gles/gl_types.hpp"

#if defined(__has_include)
#if __has_include(<EGL/egl.h>) && __has_include(<GLES3/gl31.h>)
#define PANO_GLES_HAS_KHRONOS_HEADERS 1
#endif
#endif

#if defined(PANO_GLES_HAS_KHRONOS_HEADERS)

// 顺序不是字母序，是依赖序：eglext.h 要 egl.h 先定义 EGL 类型，
// gl2ext.h 要 gl31.h 先定义 GL_APIENTRY。排成字母序会编译不过。
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>

#include <type_traits>

namespace pano::platforms::gles {
namespace {

#define PANO_GLES_SAME_TYPE(ours, theirs)                      \
    static_assert(std::is_same_v<ours, theirs>,                \
                  #ours " 与真实头文件的 " #theirs " 不是同一个类型")

PANO_GLES_SAME_TYPE(GlEnum, ::GLenum);
PANO_GLES_SAME_TYPE(GlBoolean, ::GLboolean);
PANO_GLES_SAME_TYPE(GlBitfield, ::GLbitfield);
PANO_GLES_SAME_TYPE(GlByte, ::GLbyte);
PANO_GLES_SAME_TYPE(GlUbyte, ::GLubyte);
PANO_GLES_SAME_TYPE(GlShort, ::GLshort);
PANO_GLES_SAME_TYPE(GlUshort, ::GLushort);
PANO_GLES_SAME_TYPE(GlInt, ::GLint);
PANO_GLES_SAME_TYPE(GlUint, ::GLuint);
PANO_GLES_SAME_TYPE(GlSizei, ::GLsizei);
PANO_GLES_SAME_TYPE(GlFloat, ::GLfloat);
PANO_GLES_SAME_TYPE(GlChar, ::GLchar);
PANO_GLES_SAME_TYPE(GlIntptr, ::GLintptr);
PANO_GLES_SAME_TYPE(GlSizeiptr, ::GLsizeiptr);

PANO_GLES_SAME_TYPE(EglDisplay, ::EGLDisplay);
PANO_GLES_SAME_TYPE(EglConfig, ::EGLConfig);
PANO_GLES_SAME_TYPE(EglContext, ::EGLContext);
PANO_GLES_SAME_TYPE(EglSurface, ::EGLSurface);
PANO_GLES_SAME_TYPE(EglInt, ::EGLint);
PANO_GLES_SAME_TYPE(EglBoolean, ::EGLBoolean);
PANO_GLES_SAME_TYPE(EglEnum, ::EGLenum);

// EGLNativeDisplayType 随窗口系统变（X11 是 Display*，Wayland 是
// wl_display*）。这里只要求它和 void* 一样宽、一样对齐——我们只传
// EGL_DEFAULT_DISPLAY 这一个取值。
static_assert(sizeof(EglNativeDisplay) == sizeof(::EGLNativeDisplayType) &&
                  alignof(EglNativeDisplay) == alignof(::EGLNativeDisplayType),
              "EglNativeDisplay 与真实的 EGLNativeDisplayType 宽度不同");
#undef PANO_GLES_SAME_TYPE

#define PANO_GLES_SAME_VALUE(ours, theirs)                                  \
    static_assert(static_cast<long long>(ours) ==                           \
                      static_cast<long long>(theirs),                       \
                  #ours " 与真实头文件的 " #theirs " 取值不同")

PANO_GLES_SAME_VALUE(kEglFalse, EGL_FALSE);
PANO_GLES_SAME_VALUE(kEglTrue, EGL_TRUE);
PANO_GLES_SAME_VALUE(kEglNone, EGL_NONE);
PANO_GLES_SAME_VALUE(kEglSurfaceType, EGL_SURFACE_TYPE);
PANO_GLES_SAME_VALUE(kEglPbufferBit, EGL_PBUFFER_BIT);
PANO_GLES_SAME_VALUE(kEglRenderableType, EGL_RENDERABLE_TYPE);
PANO_GLES_SAME_VALUE(kEglOpenGlEs3Bit, EGL_OPENGL_ES3_BIT);
PANO_GLES_SAME_VALUE(kEglContextMajorVersion, EGL_CONTEXT_MAJOR_VERSION);
PANO_GLES_SAME_VALUE(kEglContextMinorVersion, EGL_CONTEXT_MINOR_VERSION);
PANO_GLES_SAME_VALUE(kEglOpenGlEsApi, EGL_OPENGL_ES_API);
PANO_GLES_SAME_VALUE(kEglExtensions, EGL_EXTENSIONS);
PANO_GLES_SAME_VALUE(kEglSuccess, EGL_SUCCESS);
PANO_GLES_SAME_VALUE(kEglPlatformSurfacelessMesa, EGL_PLATFORM_SURFACELESS_MESA);
PANO_GLES_SAME_VALUE(kEglPlatformDeviceExt, EGL_PLATFORM_DEVICE_EXT);
PANO_GLES_SAME_VALUE(kEglLinuxDmaBufExt, EGL_LINUX_DMA_BUF_EXT);
PANO_GLES_SAME_VALUE(kEglWidth, EGL_WIDTH);
PANO_GLES_SAME_VALUE(kEglHeight, EGL_HEIGHT);
PANO_GLES_SAME_VALUE(kEglLinuxDrmFourccExt, EGL_LINUX_DRM_FOURCC_EXT);
PANO_GLES_SAME_VALUE(kEglDmaBufPlane0FdExt, EGL_DMA_BUF_PLANE0_FD_EXT);
PANO_GLES_SAME_VALUE(kEglDmaBufPlane0OffsetExt, EGL_DMA_BUF_PLANE0_OFFSET_EXT);
PANO_GLES_SAME_VALUE(kEglDmaBufPlane0PitchExt, EGL_DMA_BUF_PLANE0_PITCH_EXT);
PANO_GLES_SAME_VALUE(kEglDmaBufPlane1FdExt, EGL_DMA_BUF_PLANE1_FD_EXT);
PANO_GLES_SAME_VALUE(kEglDmaBufPlane1OffsetExt, EGL_DMA_BUF_PLANE1_OFFSET_EXT);
PANO_GLES_SAME_VALUE(kEglDmaBufPlane1PitchExt, EGL_DMA_BUF_PLANE1_PITCH_EXT);
PANO_GLES_SAME_VALUE(kEglDmaBufPlane0ModifierLoExt, EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT);
PANO_GLES_SAME_VALUE(kEglDmaBufPlane0ModifierHiExt, EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT);
PANO_GLES_SAME_VALUE(kEglYuvColorSpaceHintExt, EGL_YUV_COLOR_SPACE_HINT_EXT);
PANO_GLES_SAME_VALUE(kEglSampleRangeHintExt, EGL_SAMPLE_RANGE_HINT_EXT);
PANO_GLES_SAME_VALUE(kEglItuRec709Ext, EGL_ITU_REC709_EXT);
PANO_GLES_SAME_VALUE(kEglYuvNarrowRangeExt, EGL_YUV_NARROW_RANGE_EXT);
PANO_GLES_SAME_VALUE(kEglExtensionsQuery, EGL_EXTENSIONS);
PANO_GLES_SAME_VALUE(kGlTextureExternalOes, GL_TEXTURE_EXTERNAL_OES);

PANO_GLES_SAME_VALUE(kGlNoError, GL_NO_ERROR);
PANO_GLES_SAME_VALUE(kGlFalse, GL_FALSE);
PANO_GLES_SAME_VALUE(kGlTrue, GL_TRUE);
PANO_GLES_SAME_VALUE(kGlVendor, GL_VENDOR);
PANO_GLES_SAME_VALUE(kGlRenderer, GL_RENDERER);
PANO_GLES_SAME_VALUE(kGlVersion, GL_VERSION);
PANO_GLES_SAME_VALUE(kGlExtensions, GL_EXTENSIONS);
PANO_GLES_SAME_VALUE(kGlMaxTextureSize, GL_MAX_TEXTURE_SIZE);
PANO_GLES_SAME_VALUE(kGlMaxComputeWorkGroupInvocations,
                     GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS);
PANO_GLES_SAME_VALUE(kGlComputeShader, GL_COMPUTE_SHADER);
PANO_GLES_SAME_VALUE(kGlVertexShader, GL_VERTEX_SHADER);
PANO_GLES_SAME_VALUE(kGlFragmentShader, GL_FRAGMENT_SHADER);
PANO_GLES_SAME_VALUE(kGlCompileStatus, GL_COMPILE_STATUS);
PANO_GLES_SAME_VALUE(kGlLinkStatus, GL_LINK_STATUS);
PANO_GLES_SAME_VALUE(kGlInfoLogLength, GL_INFO_LOG_LENGTH);
PANO_GLES_SAME_VALUE(kGlTexture2d, GL_TEXTURE_2D);
PANO_GLES_SAME_VALUE(kGlFramebuffer, GL_FRAMEBUFFER);
PANO_GLES_SAME_VALUE(kGlFramebufferComplete, GL_FRAMEBUFFER_COMPLETE);
PANO_GLES_SAME_VALUE(kGlColorAttachment0, GL_COLOR_ATTACHMENT0);
PANO_GLES_SAME_VALUE(kGlArrayBuffer, GL_ARRAY_BUFFER);
PANO_GLES_SAME_VALUE(kGlElementArrayBuffer, GL_ELEMENT_ARRAY_BUFFER);
PANO_GLES_SAME_VALUE(kGlColorAttachment1, GL_COLOR_ATTACHMENT1);
PANO_GLES_SAME_VALUE(kGlColorBufferBit, GL_COLOR_BUFFER_BIT);
PANO_GLES_SAME_VALUE(kGlDepthTest, GL_DEPTH_TEST);
PANO_GLES_SAME_VALUE(kGlBlend, GL_BLEND);
PANO_GLES_SAME_VALUE(kGlCullFace, GL_CULL_FACE);
PANO_GLES_SAME_VALUE(kGlTriangleStrip, GL_TRIANGLE_STRIP);
PANO_GLES_SAME_VALUE(kGlTriangles, GL_TRIANGLES);
PANO_GLES_SAME_VALUE(kGlUnsignedInt, GL_UNSIGNED_INT);
PANO_GLES_SAME_VALUE(kGlShaderStorageBuffer, GL_SHADER_STORAGE_BUFFER);
PANO_GLES_SAME_VALUE(kGlStaticDraw, GL_STATIC_DRAW);
PANO_GLES_SAME_VALUE(kGlDynamicDraw, GL_DYNAMIC_DRAW);
PANO_GLES_SAME_VALUE(kGlTextureMinFilter, GL_TEXTURE_MIN_FILTER);
PANO_GLES_SAME_VALUE(kGlTextureMagFilter, GL_TEXTURE_MAG_FILTER);
PANO_GLES_SAME_VALUE(kGlTextureWrapS, GL_TEXTURE_WRAP_S);
PANO_GLES_SAME_VALUE(kGlTextureWrapT, GL_TEXTURE_WRAP_T);
PANO_GLES_SAME_VALUE(kGlNearest, GL_NEAREST);
PANO_GLES_SAME_VALUE(kGlLinear, GL_LINEAR);
PANO_GLES_SAME_VALUE(kGlClampToEdge, GL_CLAMP_TO_EDGE);
PANO_GLES_SAME_VALUE(kGlUnpackAlignment, GL_UNPACK_ALIGNMENT);
PANO_GLES_SAME_VALUE(kGlUnpackRowLength, GL_UNPACK_ROW_LENGTH);
PANO_GLES_SAME_VALUE(kGlShaderImageAccessBarrierBit, GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
PANO_GLES_SAME_VALUE(kGlTextureFetchBarrierBit, GL_TEXTURE_FETCH_BARRIER_BIT);
PANO_GLES_SAME_VALUE(kGlShaderStorageBarrierBit, GL_SHADER_STORAGE_BARRIER_BIT);
PANO_GLES_SAME_VALUE(kGlTextureUpdateBarrierBit, GL_TEXTURE_UPDATE_BARRIER_BIT);
PANO_GLES_SAME_VALUE(kGlFramebufferBarrierBit, GL_FRAMEBUFFER_BARRIER_BIT);
PANO_GLES_SAME_VALUE(kGlRed, GL_RED);
PANO_GLES_SAME_VALUE(kGlRg, GL_RG);
PANO_GLES_SAME_VALUE(kGlRgba, GL_RGBA);
PANO_GLES_SAME_VALUE(kGlRedInteger, GL_RED_INTEGER);
PANO_GLES_SAME_VALUE(kGlRgInteger, GL_RG_INTEGER);
PANO_GLES_SAME_VALUE(kGlUnsignedByte, GL_UNSIGNED_BYTE);
PANO_GLES_SAME_VALUE(kGlUnsignedShort, GL_UNSIGNED_SHORT);
PANO_GLES_SAME_VALUE(kGlFloat, GL_FLOAT);
PANO_GLES_SAME_VALUE(kGlHalfFloat, GL_HALF_FLOAT);
PANO_GLES_SAME_VALUE(kGlSrgb8Alpha8, GL_SRGB8_ALPHA8);
PANO_GLES_SAME_VALUE(kGlImplementationColorReadFormat, GL_IMPLEMENTATION_COLOR_READ_FORMAT);
PANO_GLES_SAME_VALUE(kGlImplementationColorReadType, GL_IMPLEMENTATION_COLOR_READ_TYPE);
PANO_GLES_SAME_VALUE(kGlTexture0, GL_TEXTURE0);
PANO_GLES_SAME_VALUE(kGlReadOnly, GL_READ_ONLY);
PANO_GLES_SAME_VALUE(kGlWriteOnly, GL_WRITE_ONLY);
PANO_GLES_SAME_VALUE(kGlReadWrite, GL_READ_WRITE);
PANO_GLES_SAME_VALUE(kGlPackAlignment, GL_PACK_ALIGNMENT);
PANO_GLES_SAME_VALUE(kGlR8, GL_R8);
PANO_GLES_SAME_VALUE(kGlR16ui, GL_R16UI);
PANO_GLES_SAME_VALUE(kGlRg16ui, GL_RG16UI);
PANO_GLES_SAME_VALUE(kGlRgba8, GL_RGBA8);
PANO_GLES_SAME_VALUE(kGlRgba16f, GL_RGBA16F);
PANO_GLES_SAME_VALUE(kGlRgba32f, GL_RGBA32F);
#undef PANO_GLES_SAME_VALUE

// 函数签名锁。类型对了但参数顺序/宽度错了，调用一样链接、一样运行、
// 结果是垃圾——这是手写声明最容易出的错，所以每一条都对照真实原型。
#define PANO_GLES_SAME_SIGNATURE(member)                                  \
    static_assert(std::is_same_v<decltype(GlApi::member),                 \
                                 decltype(&::member)>,                    \
                  "GlApi::" #member " 与真实原型的签名不同")

PANO_GLES_SAME_SIGNATURE(eglGetError);
PANO_GLES_SAME_SIGNATURE(eglGetDisplay);
PANO_GLES_SAME_SIGNATURE(eglInitialize);
PANO_GLES_SAME_SIGNATURE(eglTerminate);
PANO_GLES_SAME_SIGNATURE(eglBindAPI);
PANO_GLES_SAME_SIGNATURE(eglChooseConfig);
PANO_GLES_SAME_SIGNATURE(eglCreateContext);
PANO_GLES_SAME_SIGNATURE(eglDestroyContext);
PANO_GLES_SAME_SIGNATURE(eglMakeCurrent);
PANO_GLES_SAME_SIGNATURE(eglQueryString);
PANO_GLES_SAME_SIGNATURE(glGetString);
PANO_GLES_SAME_SIGNATURE(glGetIntegerv);
PANO_GLES_SAME_SIGNATURE(glGetError);
PANO_GLES_SAME_SIGNATURE(glGenTextures);
PANO_GLES_SAME_SIGNATURE(glDeleteTextures);
PANO_GLES_SAME_SIGNATURE(glBindTexture);
PANO_GLES_SAME_SIGNATURE(glTexStorage2D);
PANO_GLES_SAME_SIGNATURE(glTexSubImage2D);
PANO_GLES_SAME_SIGNATURE(glTexParameteri);
PANO_GLES_SAME_SIGNATURE(glPixelStorei);
PANO_GLES_SAME_SIGNATURE(glGenFramebuffers);
PANO_GLES_SAME_SIGNATURE(glDeleteFramebuffers);
PANO_GLES_SAME_SIGNATURE(glBindFramebuffer);
PANO_GLES_SAME_SIGNATURE(glFramebufferTexture2D);
PANO_GLES_SAME_SIGNATURE(glCheckFramebufferStatus);
PANO_GLES_SAME_SIGNATURE(glReadPixels);
PANO_GLES_SAME_SIGNATURE(glReadBuffer);
PANO_GLES_SAME_SIGNATURE(glDrawBuffers);
PANO_GLES_SAME_SIGNATURE(glViewport);
PANO_GLES_SAME_SIGNATURE(glCreateShader);
PANO_GLES_SAME_SIGNATURE(glShaderSource);
PANO_GLES_SAME_SIGNATURE(glCompileShader);
PANO_GLES_SAME_SIGNATURE(glGetShaderiv);
PANO_GLES_SAME_SIGNATURE(glGetShaderInfoLog);
PANO_GLES_SAME_SIGNATURE(glDeleteShader);
PANO_GLES_SAME_SIGNATURE(glCreateProgram);
PANO_GLES_SAME_SIGNATURE(glAttachShader);
PANO_GLES_SAME_SIGNATURE(glLinkProgram);
PANO_GLES_SAME_SIGNATURE(glGetProgramiv);
PANO_GLES_SAME_SIGNATURE(glGetProgramInfoLog);
PANO_GLES_SAME_SIGNATURE(glDeleteProgram);
PANO_GLES_SAME_SIGNATURE(glUseProgram);
PANO_GLES_SAME_SIGNATURE(glGetUniformLocation);
PANO_GLES_SAME_SIGNATURE(glUniform1i);
PANO_GLES_SAME_SIGNATURE(glUniform1ui);
PANO_GLES_SAME_SIGNATURE(glUniform2ui);
PANO_GLES_SAME_SIGNATURE(glUniform1f);
PANO_GLES_SAME_SIGNATURE(glUniform2f);
PANO_GLES_SAME_SIGNATURE(glUniform3f);
PANO_GLES_SAME_SIGNATURE(glUniform4f);
PANO_GLES_SAME_SIGNATURE(glGenBuffers);
PANO_GLES_SAME_SIGNATURE(glDeleteBuffers);
PANO_GLES_SAME_SIGNATURE(glBindBuffer);
PANO_GLES_SAME_SIGNATURE(glBindBufferBase);
PANO_GLES_SAME_SIGNATURE(glBufferData);
PANO_GLES_SAME_SIGNATURE(glMapBufferRange);
PANO_GLES_SAME_SIGNATURE(glUnmapBuffer);
PANO_GLES_SAME_SIGNATURE(glBufferSubData);
PANO_GLES_SAME_SIGNATURE(glActiveTexture);
PANO_GLES_SAME_SIGNATURE(glBindImageTexture);
PANO_GLES_SAME_SIGNATURE(glDispatchCompute);
PANO_GLES_SAME_SIGNATURE(glMemoryBarrier);
PANO_GLES_SAME_SIGNATURE(glGenVertexArrays);
PANO_GLES_SAME_SIGNATURE(glDeleteVertexArrays);
PANO_GLES_SAME_SIGNATURE(glBindVertexArray);
PANO_GLES_SAME_SIGNATURE(glVertexAttribPointer);
PANO_GLES_SAME_SIGNATURE(glEnableVertexAttribArray);
PANO_GLES_SAME_SIGNATURE(glDrawArrays);
PANO_GLES_SAME_SIGNATURE(glDrawElements);
PANO_GLES_SAME_SIGNATURE(glDisable);
PANO_GLES_SAME_SIGNATURE(glClearColor);
PANO_GLES_SAME_SIGNATURE(glClear);
PANO_GLES_SAME_SIGNATURE(glFlush);
PANO_GLES_SAME_SIGNATURE(glFinish);
#undef PANO_GLES_SAME_SIGNATURE

}  // namespace
}  // namespace pano::platforms::gles

#endif  // PANO_GLES_HAS_KHRONOS_HEADERS
