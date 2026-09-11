#pragma once

// Metal 纹理与 host 内存之间的读回。
//
// 上传走 `MetalResourceCache::uploadTexture`；这里补的是**读回**——在此之前每个
// kernel 的便利入口各自 `getBytes:` 一次，于是想把两个 kernel 串起来（前一个的
// 输出直接喂后一个）就只能走便利入口，被迫读回再传上去。旧实现为此专门写了一条
// "fused" 路径，把两个 stage 编进同一个 command buffer——那条路径存在的唯一理由
// 就是绕开这个缺口。
//
// 有了这个入口，串接就是 `encodeA(...) → encodeB(..., a) → readBack(b)`，中间的
// 纹理始终留在 GPU 上，不需要第三条代码路径。
//
// 注意：`getBytes:` 只对 **shared** 存储的纹理有效。缓存里的纹理默认是 shared；
// 池里的原生帧是 private，要经 staging buffer（见 `native_frame.hpp`）。

#include <cstddef>
#include <cstdint>
#include <span>

#include "pano/core/result.hpp"
#include "pano/platforms/metal/context.hpp"

namespace pano::platforms::metal {

// 按 RGBA16Float 把纹理读回调用方给的缓冲。
//
// 不返回拥有内存的图像类型：流水线里这些纹理本该留在 GPU 上，读回只在对照与
// 调试时发生，内存从哪来由调用方决定。
Status readBackRgba16Float(MetalContext& context, void* texture,
                           std::size_t width, std::size_t height,
                           std::span<std::uint16_t> destination,
                           std::size_t destinationRowStrideBytes);

}  // namespace pano::platforms::metal
