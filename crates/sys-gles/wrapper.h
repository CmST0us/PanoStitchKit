/* SPDX-License-Identifier: LicenseRef-Proprietary */

/*
 * EGL 与 OpenGL ES 3.1 的绑定入口。
 *
 * EGL_NO_PLATFORM_SPECIFIC_TYPES 让 EGLNativeDisplayType 在所有平台上都是 void*：
 * provider 只传 EGL_DEFAULT_DISPLAY 与 GBM 设备指针，不依赖任何窗口系统头文件。
 *
 * 顺序是依赖序，不是字母序：eglext.h 需要 egl.h 先定义 EGL 类型，gl2ext.h 需要
 * gl31.h 先定义 GL 类型与 GL_APIENTRY。
 */
#define EGL_NO_PLATFORM_SPECIFIC_TYPES 1
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
