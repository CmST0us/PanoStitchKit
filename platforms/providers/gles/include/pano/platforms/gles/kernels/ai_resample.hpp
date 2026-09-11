#pragma once

// AI 输入的重采样：把一张 RGBA8 缩放到模型需要的尺寸，可选 5×5 高斯。
//
// 这个 kernel 的每一步都在**对齐一个具体的定点约定**，不是"缩放一下"：
//
//   · 非 native 采样路径用整数累加复刻 Apple GPU 的双线性：权重量化到 1/256，
//     四个 texel 按 uint 相加后 `(sum + 2048) >> 12`，即"以字节为单位保留四位
//     小数、逢中向上"。用 float 插值会在半个量化级上与 GPU 分叉。
//   · 写回前显式解析 UNORM8 的中点：只靠 float32 乘 255 会丢掉源值落在字节
//     中点哪一侧的信息，于是同一张图在两台机器上可能差一个码值。
//   · `imageStore` 写的是 `size.y - 1 - at.y`——输出是**上下翻转**的。这不是
//     笔误：模型输入的行序与光栅方向相反。
//
// native 路径改用驱动的 `texture()` 采样，结果与上面那条**不同**，只用于与
// 原生实现对照，不用于产品。

#include <cstddef>
#include <span>
#include <string>

#include "pano/core/result.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/resource_cache.hpp"

namespace pano::platforms::gles::kernels {

enum class ResampleFilter : std::uint8_t {
    // 双线性缩放。
    linearHalf,
    // 双线性缩放后再做 5×5 高斯（σ=1.5）。
    gaussianSigma15,
};

enum class ResampleSampling : std::uint8_t {
    // 整数累加复刻 Apple GPU 的双线性。产品路径。
    fixedPoint,
    // 驱动的 texture() 采样。仅用于与原生实现对照。
    native,
};

struct ResampleOptions {
    ResampleFilter filter = ResampleFilter::linearHalf;
    ResampleSampling sampling = ResampleSampling::fixedPoint;
    // 源图是否上下翻转。
    bool sourceFlipped = false;
    // 纵向裁剪：采样 uv.y 映射到 [offset, offset + scale]。默认 0/1 表示不裁。
    float cropOffset = 0.0F;
    float cropScale = 1.0F;

    Status validate() const;
};

// 这个 kernel 的着色器源码。两种采样方式产出的源码**不同**——native 那份在
// 第一行之后多一个 `#define NATIVE_SAMPLING`。暴露它是为了让"开关确实生效"
// 这件事可以被直接检查：两条路径在某些 GPU 上结果本来就相同（定点实现复刻的
// 正是那类硬件的双线性舍入），靠比较输出验证不了机制。
std::string resampleShaderSource(ResampleSampling sampling);

// 重采样到缓存里的 RGBA8 纹理，返回它。
Result<GlUint> encodeAiResample(GlesContext& context, GlesResourceCache& cache,
                                GlUint sourceTexture, std::size_t width,
                                std::size_t height, const ResampleOptions& options,
                                const std::string& slot);

// 便利入口：上传、重采样、读回。每张缓冲需要 height 行、每行至少 width*4 字节。
Status aiResample(GlesContext& context, GlesResourceCache& cache,
                  std::span<const std::uint8_t> source, std::size_t sourceWidth,
                  std::size_t sourceHeight, std::size_t sourceRowStride,
                  std::size_t width, std::size_t height,
                  const ResampleOptions& options,
                  std::span<std::uint8_t> destination,
                  std::size_t destinationRowStride);

}  // namespace pano::platforms::gles::kernels
