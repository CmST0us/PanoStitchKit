#pragma once

// EGL 与 OpenGL ES 的类型与常量，**不包含任何 Khronos 头文件**。
//
// 为什么要自己声明一遍：这个 provider 必须在所有平台上都能编译，包括根本
// 没有 EGL/GLES 头的 macOS。只有这样，"这台机器上没有 GLES" 才是一个可以
// 返回的结果，而不是配置期就找不到头文件——与 Metal provider 的规则一致。
//
// 手写类型的风险是它可能与真实头文件不一致，而且错了之后是**静默的 ABI
// 错误**，不是编译失败。所以 `src/gl_conformance.cpp` 在真实头文件存在时
// 会把每一条都用 static_assert 锁住：类型不匹配、常量取值不同，都在编译期
// 就炸。板子上每次构建都会跑这道检查。

#include <cstddef>
#include <cstdint>

namespace pano::platforms::gles {

// --- OpenGL ES ------------------------------------------------------------
using GlEnum = unsigned int;
using GlBoolean = unsigned char;
using GlBitfield = unsigned int;
using GlByte = signed char;
using GlUbyte = unsigned char;
using GlShort = short;
using GlUshort = unsigned short;
using GlInt = int;
using GlUint = unsigned int;
using GlSizei = int;
using GlFloat = float;
using GlChar = char;
using GlIntptr = std::intptr_t;
using GlSizeiptr = std::ptrdiff_t;

// --- EGL ------------------------------------------------------------------
// EGLNativeDisplayType 在不同窗口系统下不是同一个类型（X11 是 Display*，
// Wayland 是 wl_display*，GBM 是 gbm_device*）。这里只用 EGL_DEFAULT_DISPLAY
// 这一个取值，所以 void* 足够，也不必跟着窗口系统变。
using EglDisplay = void*;
using EglConfig = void*;
using EglContext = void*;
using EglSurface = void*;
using EglNativeDisplay = void*;
using EglInt = std::int32_t;
using EglBoolean = unsigned int;
using EglEnum = unsigned int;

inline constexpr EglBoolean kEglFalse = 0;
inline constexpr EglBoolean kEglTrue = 1;
inline constexpr EglInt kEglNone = 0x3038;
inline constexpr EglInt kEglSurfaceType = 0x3033;
inline constexpr EglInt kEglPbufferBit = 0x0001;
inline constexpr EglInt kEglRenderableType = 0x3040;
inline constexpr EglInt kEglOpenGlEs3Bit = 0x00000040;
inline constexpr EglInt kEglContextMajorVersion = 0x3098;
inline constexpr EglInt kEglContextMinorVersion = 0x30FB;
inline constexpr EglEnum kEglOpenGlEsApi = 0x30A0;
inline constexpr EglInt kEglExtensions = 0x3055;
inline constexpr EglInt kEglSuccess = 0x3000;
// 两个平台扩展：无 X 的 Mesa 走 surfaceless，无 X 的 NVIDIA 走 device。
inline constexpr EglEnum kEglPlatformSurfacelessMesa = 0x31DD;
inline constexpr EglEnum kEglPlatformDeviceExt = 0x313F;

inline constexpr GlEnum kGlNoError = 0;
inline constexpr GlBoolean kGlFalse = 0;
inline constexpr GlBoolean kGlTrue = 1;
inline constexpr GlEnum kGlVendor = 0x1F00;
inline constexpr GlEnum kGlRenderer = 0x1F01;
inline constexpr GlEnum kGlVersion = 0x1F02;
inline constexpr GlEnum kGlExtensions = 0x1F03;
inline constexpr GlEnum kGlMaxTextureSize = 0x0D33;
inline constexpr GlEnum kGlMaxComputeWorkGroupInvocations = 0x90EB;
inline constexpr GlEnum kGlComputeShader = 0x91B9;
inline constexpr GlEnum kGlVertexShader = 0x8B31;
inline constexpr GlEnum kGlFragmentShader = 0x8B30;
inline constexpr GlEnum kGlCompileStatus = 0x8B81;
inline constexpr GlEnum kGlLinkStatus = 0x8B82;
inline constexpr GlEnum kGlInfoLogLength = 0x8B84;
inline constexpr GlEnum kGlTexture2d = 0x0DE1;
inline constexpr GlEnum kGlFramebuffer = 0x8D40;
inline constexpr GlEnum kGlFramebufferComplete = 0x8CD5;
inline constexpr GlEnum kGlColorAttachment0 = 0x8CE0;
inline constexpr GlEnum kGlColorAttachment1 = 0x8CE1;
inline constexpr GlBitfield kGlColorBufferBit = 0x00004000;
inline constexpr GlEnum kGlDepthTest = 0x0B71;
inline constexpr GlEnum kGlBlend = 0x0BE2;
inline constexpr GlEnum kGlCullFace = 0x0B44;
inline constexpr GlEnum kGlTriangleStrip = 0x0005;
inline constexpr GlEnum kGlTriangles = 0x0004;
inline constexpr GlEnum kGlUnsignedInt = 0x1405;
inline constexpr GlEnum kGlArrayBuffer = 0x8892;
inline constexpr GlEnum kGlElementArrayBuffer = 0x8893;
inline constexpr GlEnum kGlShaderStorageBuffer = 0x90D2;
inline constexpr GlEnum kGlStaticDraw = 0x88E4;
inline constexpr GlEnum kGlDynamicDraw = 0x88E8;
inline constexpr GlEnum kGlTextureMinFilter = 0x2801;
inline constexpr GlEnum kGlTextureMagFilter = 0x2800;
inline constexpr GlEnum kGlTextureWrapS = 0x2802;
inline constexpr GlEnum kGlTextureWrapT = 0x2803;
inline constexpr GlInt kGlNearest = 0x2600;
inline constexpr GlInt kGlLinear = 0x2601;
inline constexpr GlInt kGlClampToEdge = 0x812F;
inline constexpr GlEnum kGlUnpackAlignment = 0x0CF5;
// 以**像素**为单位，不是字节。行跨度换算出错就会静默读错内存。
inline constexpr GlEnum kGlUnpackRowLength = 0x0CF2;
inline constexpr GlEnum kGlPackAlignment = 0x0D05;

// 纹理内部格式。只列出这个 provider 实际使用的几种。
inline constexpr GlEnum kGlR8 = 0x8229;
inline constexpr GlEnum kGlR16ui = 0x8234;
inline constexpr GlEnum kGlRg16ui = 0x823A;
inline constexpr GlEnum kGlRgba8 = 0x8058;
inline constexpr GlEnum kGlRgba16f = 0x881A;
inline constexpr GlEnum kGlRgba32f = 0x8814;
// CPST 的逐列补偿表里有两通道的那几张（装 master/slave 两路）。**必须与
// RGBA32F 分开列**：按四通道分配一张两通道的表，宽度对得上而每行多读一倍，
// 采样出来的是相邻列的值，不报错。
inline constexpr GlEnum kGlRg32f = 0x8230;

// 像素传输格式与类型。
inline constexpr GlEnum kGlRed = 0x1903;
inline constexpr GlEnum kGlRg = 0x8227;
inline constexpr GlEnum kGlRgba = 0x1908;
inline constexpr GlEnum kGlRedInteger = 0x8D94;
inline constexpr GlEnum kGlRgInteger = 0x8228;
inline constexpr GlEnum kGlUnsignedByte = 0x1401;
inline constexpr GlEnum kGlUnsignedShort = 0x1403;
inline constexpr GlEnum kGlFloat = 0x1406;
inline constexpr GlEnum kGlHalfFloat = 0x140B;
inline constexpr GlEnum kGlSrgb8Alpha8 = 0x8C43;
inline constexpr GlEnum kGlImplementationColorReadFormat = 0x8B9B;
inline constexpr GlEnum kGlImplementationColorReadType = 0x8B9A;

inline constexpr GlEnum kGlTexture0 = 0x84C0;
inline constexpr GlEnum kGlReadOnly = 0x88B8;
inline constexpr GlEnum kGlWriteOnly = 0x88B9;
inline constexpr GlEnum kGlReadWrite = 0x88BA;
inline constexpr GlBitfield kGlTextureUpdateBarrierBit = 0x00000100;
inline constexpr GlBitfield kGlFramebufferBarrierBit = 0x00000400;
inline constexpr GlBitfield kGlMapReadBit = 0x0001;
inline constexpr GlBitfield kGlBufferUpdateBarrierBit = 0x00000200;
inline constexpr GlBitfield kGlShaderStorageBarrierBit = 0x00002000;
inline constexpr GlBitfield kGlShaderImageAccessBarrierBit = 0x00000020;
inline constexpr GlBitfield kGlTextureFetchBarrierBit = 0x00000008;

// --- EGL 的 DMA-BUF 导入扩展 ---
//
// 这些常量来自 `EGL_EXT_image_dma_buf_import` 与
// `EGL_EXT_image_dma_buf_import_modifiers`。**扩展不保证存在**，所以入口要经
// `eglGetProcAddress` 取，取不到就是"这台机器不支持"，不是错误。
using EglImage = void*;
using EglClientBuffer = void*;

inline constexpr EglEnum kEglLinuxDmaBufExt = 0x3270;
inline constexpr EglInt kEglWidth = 0x3057;
inline constexpr EglInt kEglHeight = 0x3056;
inline constexpr EglInt kEglLinuxDrmFourccExt = 0x3271;
inline constexpr EglInt kEglDmaBufPlane0FdExt = 0x3272;
inline constexpr EglInt kEglDmaBufPlane0OffsetExt = 0x3273;
inline constexpr EglInt kEglDmaBufPlane0PitchExt = 0x3274;
inline constexpr EglInt kEglDmaBufPlane1FdExt = 0x3275;
inline constexpr EglInt kEglDmaBufPlane1OffsetExt = 0x3276;
inline constexpr EglInt kEglDmaBufPlane1PitchExt = 0x3277;
inline constexpr EglInt kEglDmaBufPlane0ModifierLoExt = 0x3443;
inline constexpr EglInt kEglDmaBufPlane0ModifierHiExt = 0x3444;
inline constexpr EglInt kEglYuvColorSpaceHintExt = 0x327B;
inline constexpr EglInt kEglSampleRangeHintExt = 0x327C;
inline constexpr EglInt kEglItuRec709Ext = 0x3280;
inline constexpr EglInt kEglYuvNarrowRangeExt = 0x3283;
inline constexpr EglInt kEglExtensionsQuery = 0x3055;

// 外部纹理目标。YUV 与压缩格式必须绑到它，不是 GL_TEXTURE_2D。
inline constexpr GlEnum kGlTextureExternalOes = 0x8D65;

}  // namespace pano::platforms::gles
