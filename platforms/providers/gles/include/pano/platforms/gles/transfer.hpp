#pragma once

// host 内存与 GL 纹理之间的搬运。
//
// 这一层从 kernel 里分出来是有原因的：旧实现每个 operation 都自己 upload、
// dispatch、readback 一条龙，于是十几个 operation 各写一遍同样的上传代码，
// 而且每个 operation 都被迫接受 CPU 图像参数——即使调用方手里已经是一张
// GPU 纹理，也得先读回再传上去。分开之后 kernel 只认纹理，搬运只搬运。

#include <cstddef>

#include <span>

#include "pano/contracts/image16.hpp"
#include "pano/contracts/warp_mesh.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/gles/resource_cache.hpp"

namespace pano::platforms::gles {

// 把 RGBA16Float 视图上传到缓存里的纹理槽，返回纹理名。
Result<GlUint> uploadRgba16Float(const GlApi& api, GlesResourceCache& cache,
                                 const std::string& slot,
                                 const Rgba16FloatSpan& source);

// 用 framebuffer 把纹理读回 host。flipRows 用于光栅化产生的纹理——GL 的
// framebuffer 首行在**底部**，compute 写出的纹理首行在顶部，两者不能共用
// 一个读回路径。
Result<Rgba16FloatBuffer> readBackRgba16Float(const GlApi& api,
                                              GlUint framebuffer, GlUint texture,
                                              std::size_t width,
                                              std::size_t height, bool flipRows);

// 上传物理 BGRA8 图像。
//
// Metal 用 BGRA8Unorm 直接消费产品的物理字节序；GL ES 没有等价的**可渲染**
// 内部格式，所以这里在上传时换成 RGBA8，采样结果的逻辑通道顺序保持一致。
// 换序发生在 CPU 上，因为 GL 的 GL_BGRA 只在扩展里，不能指望它存在。
Result<GlUint> uploadBgra8(const GlApi& api, GlesResourceCache& cache,
                           const std::string& slot,
                           std::span<const std::uint8_t> source,
                           std::size_t width, std::size_t height,
                           std::size_t rowStride);

// 把纹理按 BGRA8 读回调用方给的缓冲。
//
// 不返回拥有内存的图像类型：流水线里这些纹理本该留在 GPU 上，读回只在对照与
// 调试时发生，由调用方决定内存从哪来。
//
// flipRows：GL 的 framebuffer 首行在**底部**。光栅化产生的纹理要翻转才能得到
// 自上而下的结果；compute 写出的不要。
Status readBackBgra8(const GlApi& api, GlUint framebuffer, GlUint texture,
                     std::size_t width, std::size_t height, bool flipRows,
                     std::span<std::uint8_t> destination,
                     std::size_t destinationRowStride);

}  // namespace pano::platforms::gles
