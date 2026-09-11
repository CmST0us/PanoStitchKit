#pragma once

// GPU 完成信号：原生 fence。
//
// ## 它修的是一句谎话
//
// GLES 的 kernel 结尾是 `glMemoryBarrier`，而适配层在它之后发布了一个**立即
// 就绪**的 Completion。对"同一个 GL 上下文里接着读"的消费者，屏障是够的。对
// 别人不够：
//
//   * CPU 映射一块 DMA-BUF 背后的纹理；
//   * RGA 去读同一块 DMA-BUF；
//   * NPU 通过 `rknn_set_io_mem` 绑同一个 fd。
//
// 这三个都不在那个 GL 上下文里，屏障对它们什么也不保证。发布一个"已就绪"的
// Completion 会让它们读到还没画完的像素——**而那不会报错**，只会让某几帧的
// 某一块出现上一帧的内容。
//
// ## 为什么是 fd，不是一条线程
//
// 内核推进 fence，我们只能 poll。给每个 fence 配一条线程去 poll 然后 signal
// 一个普通的 `CompletionSource`，一帧几个 fence 就是几条线程。所以这一份直接
// 重写 `CompletionSource` 的 `state()` / `wait()`——`completion.hpp` 的抬头写了
// 它为什么是可派生的。
//
// ## 拿不到 fence 时**不假装**
//
// `EGL_ANDROID_native_fence_sync` 不是必备扩展。拿不到它时 `publishFence()`
// 退到 `glFinish` 再给一个立即就绪的 Completion——那是真的（glFinish 是阻塞
// 完成），只是把等待搬到了 CPU 上。退了要能看出来，所以有 `fenceSupported()`。

#include <memory>

#include "pano/contracts/completion.hpp"
#include "pano/platforms/gles/gl_types.hpp"

namespace pano::platforms::gles {

class GlApi;

// 这个上下文能不能做原生 fence。**在 load() 之后问**：它要 eglGetProcAddress。
bool fenceSupported(const GlApi& api, EglDisplay display) noexcept;

// 插一个 fence 并把它包成 Completion。
//
// 拿不到原生 fence 时退到 `glFinish` 并返回立即就绪的 Completion——见抬头，
// 那不是假装，是把等待搬到 CPU 上。
Result<Completion> publishFence(const GlApi& api, EglDisplay display);

}  // namespace pano::platforms::gles
