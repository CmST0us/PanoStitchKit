#pragma once

// 把一段用 `sampler2D` 采两眼的片元着色器改写成用 `samplerExternalOES` 采的版本。
//
// DMA-BUF 导入进来的 YUV 与 AFBC 面必须绑到 `GL_TEXTURE_EXTERNAL_OES`，而 GLSL
// 里外部纹理是另一种采样器类型——同一段着色器不能同时服务两者。
//
// ## 为什么是**改写**，不是另写一份
//
// 两个变体必须逐行对应：改了基础着色器而忘了改外部变体，结果是 DMA-BUF 路径与
// host 路径给出不同的画面，**而且不报错**。改写保证它们不会漂开——基础着色器变了，
// 外部变体自动跟着变。代价是改写依赖源码里的两个锚点，所以两个锚点都显式校验，
// 找不到就失败，不静默跳过。
//
// ## 裁剪与存储尺寸
//
// EGL 图像覆盖的是**整块存储**，`cropLeft` / `cropTop` 没有告诉驱动（导入时没有
// 这两个属性）。所以采样方必须自己换算。两种布局的换算不同：
//
//   线性（NV12 / NV15）  EGL 图像就是可见尺寸，uv 原样用。
//   AFBC                 EGL 图像是存储尺寸，要先在**可见坐标系**里把 uv 钳到
//                        像素中心，再加裁剪原点、除以存储尺寸。
//
// 钳位必须发生在可见坐标系里而不是之后——否则 AFBC 的补齐区会进入线性滤波，
// 边缘一圈像素被补齐内容污染，而那不报错。
//
// 改写还会在 `#version` 之后插入
// `#extension GL_OES_EGL_image_external_essl3 : require`——源码里已经有就不重复插。
//
// 改写后每个采样器多两个 uniform：
//
//   `<name>_visible`  vec4(可见宽, 可见高, cropLeft, cropTop)
//   `<name>_storage`  vec2(存储宽, 存储高)；**线性布局填 (0, 0)**，它同时是
//                     "走线性分支"的标记。

#include <string>

#include "pano/core/result.hpp"
#include "pano/interop/dmabuf/image.hpp"
#include "pano/platforms/gles/gl_api.hpp"

namespace pano::platforms::gles {

// 被改写的两个采样器名。顺序固定，改写按这个顺序逐个处理。
inline constexpr const char* kMasterSamplerName = "master_texture";
inline constexpr const char* kSlaveSamplerName = "slave_texture";

// 把 `source` 改写成外部纹理版本。
//
// 对每个采样器名，源码里必须同时存在：
//   · 声明 `uniform highp sampler2D <name>;`
//   · 至少一处 `texture(<name>, ` 调用
// 少任何一个都返回 invalidFormat——那说明基础着色器改动之后锚点失配了，静默跳过
// 会让外部变体少改一处，画面错而不报错。
Result<std::string> externalSamplingSource(std::string source);

// 这台机器是否支持外部纹理的 ESSL3 采样。
//
// **必须在改写之前问**：缺这个扩展时改写出来的着色器编译不过，错误信息是一句
// 语法错误，与"这台机器不支持"毫无关联。先问清楚才能给出可用的诊断。
bool externalSamplingSupported(const GlApi& api);

// 给改写后的 program 绑上裁剪与存储尺寸。
//
// `name` 必须是上面两个采样器名之一。线性布局写 (0, 0) 的存储尺寸——着色器按它
// 选分支。
Status bindExternalSampling(const GlApi& api, GlUint program, const char* name,
                            const interop::dmabuf::Image& image);

}  // namespace pano::platforms::gles
