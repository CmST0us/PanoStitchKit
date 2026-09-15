#pragma once

// PanoRect（Metal 渲染路径）：把两路输入按网格光栅化成上下两张 BGRA8Unorm
// （双 attachment MRT）。
//
// 输入契约与 GLES 侧同一份（`pano/contracts/warp_mesh.hpp`）——网格与遮罩由
// 配方产生、由 provider 消费。两条路径的**输出不保证彼此逐位相同**：Metal 的
// viewport 原点是 `(0, -firstRow)`，GL 的 y 轴向上因而要换算，采样器与光栅化
// 规则也各自不同。各自只与自己那侧的旧实现对照。
//
// upper 对应 camera 1 / slave，lower 对应 camera 0 / master。**顺序不能颠倒**，
// 下游融合按这个约定取眼别。
//
// 只渲染请求的行，但 viewport 仍用完整的 outputHeight——这样局部第 0 行严格
// 对应全幅的 firstRow。

#include <cstddef>
#include <span>
#include <string>

#include "pano/contracts/image16.hpp"
#include "pano/contracts/warp_mesh.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/resource_cache.hpp"

namespace pano::platforms::metal::kernels {

// 这个 kernel 自带的着色器源码。调用方把它交给
// `MetalContext::initialize()`，或者与其他 kernel 的源码拼在一起编译。
const char* panoRectShaderSource() noexcept;

inline constexpr const char* kPanoRectVertex = "panostitchkit_pano_rect_vertex";
inline constexpr const char* kPanoRectFragment =
    "panostitchkit_pano_rect_fragment";

struct PanoRectGeometry {
    std::size_t outputWidth = 0;
    std::size_t outputHeight = 0;
    std::size_t firstRow = 0;
    std::size_t rowCount = 0;

    Status validate() const;
};

// upper = camera 1 / slave，lower = camera 0 / master。
struct PanoRectTargets {
    void* upper = nullptr;
    void* lower = nullptr;
};

// 建好渲染管线。重复调用是幂等的。
Status preparePanoRect(MetalContext& context);

// PanoRect 一次派发要绑定的全部原生资源。
//
// 它存在的理由是 `ComputeProviding`：那条路径上每一样东西都已经是设备对象
// ——网格在 `MTLBuffer` 里、遮罩在 `MTLTexture` 里、输出是调用方给的写租约所
// 对应的纹理。让它再走一遍"host 字节 → 上传 → 缓存槽位"就是每帧白跑一次上传，
// 而且渲染完还要再从缓存槽位拷进调用方的目标。
struct PanoRectResources {
    // 顶点位置（float4）、两眼 UV（float2）、triangle strip 索引（uint32）。
    void* positions = nullptr;
    void* masterUv = nullptr;
    void* slaveUv = nullptr;
    void* indices = nullptr;
    std::size_t indexCount = 0;
    // 两眼原图与两张遮罩。
    void* masterTexture = nullptr;
    void* slaveTexture = nullptr;
    void* masterMask = nullptr;
    void* slaveMask = nullptr;
    // 渲染目标。upper = camera 1 / slave，lower = camera 0 / master。
    void* upper = nullptr;
    void* lower = nullptr;

    Status validate() const;
};

// 把已经在设备上的资源直接渲染到指定目标。
//
// `encodePanoRect` 是它的便利包装：从缓存取/上传出同一组资源再调这里。
// 两条路走的是**同一段编码逻辑**，所以不会分叉。
// 提供 commandBuffer 时只编码；调用方负责提交、等待及保活全部资源。
Status encodePanoRectInto(MetalContext& context,
                          const PanoRectResources& resources,
                          const PanoRectGeometry& geometry, void* commandBuffer = nullptr);

// 光栅化到缓存里的两张 BGRA8Unorm 纹理，返回它们。调用方负责读回。
Result<PanoRectTargets> encodePanoRect(MetalContext& context,
                                       MetalResourceCache& cache,
                                       const WarpMeshView& mesh,
                                       const WarpMaskPair& masks,
                                       const PanoRectGeometry& geometry,
                                       void* masterTexture, void* slaveTexture,
                                       const std::string& slotPrefix = "pano_rect");

// 便利入口：上传两眼、光栅化、把两张结果读回调用方的缓冲。每张缓冲需要
// rowCount 行、每行至少 outputWidth*4 字节。
Status panoRect(MetalContext& context, MetalResourceCache& cache,
                const WarpMeshView& mesh, const WarpMaskPair& masks,
                const PanoRectGeometry& geometry, const Rgba16FloatSpan& master,
                const Rgba16FloatSpan& slave, std::span<std::uint8_t> upper,
                std::span<std::uint8_t> lower, std::size_t rowStride);

}  // namespace pano::platforms::metal::kernels
