#pragma once

// 补偿统计量前置的 **GLES 实现**：裁剪 + 缩到 DSP 网格 + 一次 5×5 高斯。
//
// ## 它为什么必须存在
//
// 那次模糊是**平台事实**。Apple 那条产品用 MPS（四抽头线性采样近似十一抽头核，
// 中间落在 RGBA16Float 上），RK3588 那条用 GLSL 的 5×5 显式核。两者是不同的
// 滤波器，不是同一个滤波器的不同舍入——真素材上 40% 的字节不同、最大步数 94
// （`sdk.gles_host_divergence`）。而这张模糊图是**逐列增益求解的输入**，增益按列
// 平滑，所以差异在成片上是整幅的低频偏色：板子上与旧实现的残差（亮度 ~36 dB、
// `mse_y 16.7`）主要就是它，而它降采样 4× 只掉 1.6 倍——低频的指纹。
//
// ## 为什么是一个口的实现，而不是一个开关
//
// 哪一份是产品，由**这台机器上的 GPU** 决定，而那件事 `Machine::probe()` 已经
// 回答了。写成参数块里的布尔就等于让调用方声明"我在对哪个旧实现"，那个值在计划里
// 没有来源。
//
// ## 行序按旧实现那条来，不按 D-8
//
// 旧实现的 warp 输出纹理是**倒置**的，裁剪那一步因此传 `sourceFlipped=true`，
// 而裁剪的纵向窗口 `cropOffset/cropScale` 由 ROI 定、**不是整数倍缩放**——所以
// 翻与不翻在这里**不是逐位等价**的（见 `ai_resample.hpp` 里那段推导）。这一条
// 因此按旧实现的约定：上传时逐行倒着写、`sourceFlipped=true`，读回时再翻回来。
//
// 输入是主机上的两张已 warp 的图（合成那一步在主机上，它手里就是这一对），所以
// 这条实现自己上传、自己读回。**那是一次真实的代价**（一帧两张 7680×768 上行、
// 两张 480×48 下行），写在这里而不是藏起来：它是为了数值一致付的，不是顺手做的。

#include <memory>

#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/resource_cache.hpp"
#include "pano/recipes/studio1211/ai_compensation.hpp"

namespace pano::recipes::studio1211 {

// `context` 必须活得比返回的对象久。
std::shared_ptr<AiCompensationStatistics> makeGlesCompensationStatistics(
    platforms::gles::GlesContext& context);

}  // namespace pano::recipes::studio1211
