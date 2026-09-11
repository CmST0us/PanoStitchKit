#pragma once

// host 内存与 GL 纹理之间的搬运。
//
// 这一层从 kernel 里分出来是有原因的：旧实现每个 operation 都自己 upload、
// dispatch、readback 一条龙，于是十几个 operation 各写一遍同样的上传代码，
// 而且每个 operation 都被迫接受 CPU 图像参数——即使调用方手里已经是一张
// GPU 纹理，也得先读回再传上去。分开之后 kernel 只认纹理，搬运只搬运。

#include <cstddef>

#include "pano/contracts/image16.hpp"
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

}  // namespace pano::platforms::gles
