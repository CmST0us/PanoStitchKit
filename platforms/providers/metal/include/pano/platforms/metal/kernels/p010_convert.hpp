#pragma once

// P010 ↔ RGBA16Float（Metal compute 路径）。
//
// 数值契约与 GLES 侧同一份——`pano/contracts/bt709.hpp` 的 `Bt709LimitedParameters`
// 既喂这里的 MSL，也喂那边的 GLSL。两条路径**各自**与自己那侧的旧实现逐位对照，
// 不互相比：采样、光栅化与舍入的实现不同，要求跨后端逐位相同没有依据。
//
// ## 求值顺序：写死，但它有多承重是量过的
//
// fastMath 在编译选项里关掉，但那只挡住编译器的重排，挡不住"换一种写法"。着色器
// 里显式写出与 CPU oracle 相同的 FMA 嵌套与 2×2 pairwise 平均顺序
// （`((c00 + c01) + (c10 + c11)) * 0.25`），与旧实现逐字一致。
//
// **但要说清这条有多难被测到。** 把它换成顺序累加
// （`(((c00 + c01) + c10) + c11)`）之后量过一遍：两种结合的 **float 结果有 16.04%
// 不同**，可是量化到 10 bit 码值之后只剩 **0.00015%**（四百万个块里 6 个）。
// 对照用的 512×512 夹具有 131,072 个色度块，期望差异数是 **0.2 个**——所以那次
// 变异一处都没失败，是算术上就该如此，不是覆盖漏洞。要稳定观察到它需要约一千万
// 个块，那不是单元测试该扛的量。
//
// 保留显式顺序仍然是对的：它与 CPU oracle 和旧着色器逐字一致，而且不花任何代价。
// 只是别把它当成"对照钉住了"的东西。
//
// ## 存储格式
//
// P010 的有效位在 uint16 的**高** 10 位。Y 平面按 R16Unorm 采、CbCr 平面按
// RG16Unorm 采，读回来是 `word / 65535`，着色器先重建 16 位 word 再右移丢掉低
// 6 位。`+0.5` 只补偿 UNORM→float 的表示误差，不改变整数位型。

#include <cstddef>
#include <cstdint>
#include <span>

#include "pano/contracts/bt709.hpp"
#include "pano/contracts/image16.hpp"
#include "pano/contracts/p010.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/resource_cache.hpp"

namespace pano::platforms::metal::kernels {

// 这个 kernel 自带的着色器源码，逐字取自旧实现。
const char* p010ShaderSource() noexcept;

inline constexpr const char* kP010Decode = "psk_p010_decode";
inline constexpr const char* kP010Encode = "psk_p010_encode";

// 建好两条 compute 管线。重复调用是幂等的。
Status prepareP010(MetalContext& context);

// P010 → RGBA16Float。上传两个平面、dispatch、读回。
//
// 便利入口：等价性对照与单步调试用它。流水线使用 decodeP010Into，
// 将 RGBA 输出保留在 Metal 域，交给 PanoRect 与 Cylinder。
Result<Rgba16FloatBuffer> decodeP010(MetalContext& context,
                                     MetalResourceCache& cache,
                                     const ConstP010Image& input);

// P010 planes → RGBA16Float texture; the caller owns and validates textures.
Status decodeP010Into(MetalContext& context, void* rgba, void* luma,
                      void* chroma, std::size_t width, std::size_t height);

// halfSize selects 2:1 input reduction with 2x2 box filtering.
// Encode several independent surfaces. With no command buffer, submit and wait
// once; otherwise only encode. The caller must retain resources until completion.
struct P010DecodeTarget {
    void *rgba;
    void *luma;
    void *chroma;
};
Status decodeP010Batch(MetalContext &context, std::span<const P010DecodeTarget> targets,
                       std::size_t width, std::size_t height, void* commandBuffer = nullptr, bool halfSize = false);

// RGBA16Float → P010。
Result<P010Buffer> encodeP010(MetalContext& context, MetalResourceCache& cache,
                              const Rgba16FloatSpan& input);

// 纹理进纹理出的那一形式。**流水线用这条。**
//
// 上面那个便利入口会把输入从 host 传上去、再把结果读回来；而产品的链上前一步
// （全局旋转）的输出已经是一张 Metal 纹理，下一步（编码）要的是 P010 的两个平面
// ——两端都在设备上，走便利入口等于白走两趟 PCIe。
//
// 三张纹理由调用方给：`source` 是 RGBA16Float，`luma` 是 R16Unorm 的 W×H，
// `chroma` 是 RG16Unorm 的 (W/2)×(H/2)。尺寸与格式不核对——这一层拿到的是
// `void*`，格式只有池知道；核对由发起方（`Studio1211MetalCompute`）按描述符做。
Status encodeP010Into(MetalContext &context, void *luma, void *chroma, void *source,
                      std::size_t width, std::size_t height, void *commandBuffer = nullptr);

}  // namespace pano::platforms::metal::kernels
