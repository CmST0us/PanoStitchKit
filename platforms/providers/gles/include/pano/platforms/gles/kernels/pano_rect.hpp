#pragma once

// PanoRect：把两路输入按网格光栅化成上下两张 BGRA8（MRT 双目标）。
//
// 这是 GLES 侧第一个**用网格**的 kernel，输入契约因此落在
// `pano/contracts/warp_mesh.hpp`：网格与遮罩由配方产生、由 provider 消费，
// 两边都不认识对方。旧实现在这里直接调用配方的 `buildDjiPanoRectCpuGrid`，
// 等于让平台层知道了配方的网格约定；那条依赖被切断了——网格拓扑现在随视图
// 传进来。
//
// 输出是 upper/lower 两张纹理：upper 对应 camera 1 / slave，lower 对应
// camera 0 / master。**顺序不能颠倒**，下游的融合按这个约定取眼别。
//
// 只渲染请求的行，但 viewport 仍用完整的 output_height——这样局部第 0 行
// 严格对应全幅的 firstRow。GL 的 y 轴向上，所以等价原点是
// `-(outputHeight - firstRow - rowCount)`，与 Metal 的 `(0, -firstRow)` 对应。

#include <array>
#include <cstddef>

#include <span>

#include "pano/contracts/image16.hpp"
#include "pano/interop/dmabuf/image.hpp"
#include "pano/contracts/warp_mesh.hpp"
#include "pano/core/result.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/mesh_slot.hpp"
#include "pano/platforms/gles/resource_cache.hpp"

namespace pano::platforms::gles::kernels {

struct PanoRectGeometry {
    std::size_t outputWidth = 0;
    std::size_t outputHeight = 0;
    // 要渲染的行区间，相对全幅。
    std::size_t firstRow = 0;
    std::size_t rowCount = 0;

    Status validate() const;
};

// upper = camera 1 / slave，lower = camera 0 / master。
struct PanoRectTargets {
    GlUint upper = 0;
    GlUint lower = 0;
};

// 光栅化到缓存里的两张 BGRA8 纹理，返回它们。调用方负责读回或继续在 GPU 上用。
// slotPrefix 让同一次渲染里的多路（普通 / DMA-BUF）各用一套槽。
// 两眼的输入纹理，以及它们是不是 DMA-BUF 导入的外部纹理。
//
// 把这四项打包成一个结构而不是加两个平行参数，是因为它们**必须一致**：
// `external` 为真时两个描述都要给，为假时都不能给。拆成独立参数时"只给一半"
// 会编译通过，而后果是采样到错误的坐标系且不报错。
struct PanoRectInputs {
    GlUint master = 0;
    GlUint slave = 0;
    // 为真时两眼绑到 GL_TEXTURE_EXTERNAL_OES，并用改写出来的着色器。
    bool external = false;
    // 仅 external：裁剪原点与存储尺寸的来源。生存期覆盖这次调用即可。
    const interop::dmabuf::Image* masterImage = nullptr;
    const interop::dmabuf::Image* slaveImage = nullptr;
};

// PanoRect 一次派发要绑定的全部 GL 对象。
//
// 它存在的理由是 `ComputeProviding`：那条路径上每一样东西都已经是 GL 对象——
// 两眼与遮罩是纹理、网格 UV 在缓冲里、输出是调用方给的写租约对应的纹理。让它
// 再走一遍"主机字节 → 上传 → 缓存槽位"就是每帧白跑一次上传，渲染完还要再从
// 缓存槽位拷进调用方的目标。
struct PanoRectBindings {
    GlUint masterTexture = 0;
    GlUint slaveTexture = 0;
    GlUint masterMask = 0;
    GlUint slaveMask = 0;
    // 渲染目标。upper = camera 1 / slave，lower = camera 0 / master。
    GlUint upper = 0;
    GlUint lower = 0;
    // 双 MRT 用的 framebuffer。**由调用方持有并复用**——每次派发都
    // gen/delete 一个 FBO 是纯粹的浪费，而谁来复用它取决于调用方的缓存策略，
    // 不该由这个函数替它决定。
    GlUint framebuffer = 0;
    // 两眼是不是 DMA-BUF 导入的外部纹理，以及裁剪信息。语义同
    // `PanoRectInputs`：`external` 为真时两个描述都要给，为假时都不能给。
    bool external = false;
    const interop::dmabuf::Image* masterImage = nullptr;
    const interop::dmabuf::Image* slaveImage = nullptr;

    Status validate() const;
};

// 把已经在设备上的资源直接渲染到指定目标。
//
// 网格由调用方的 `meshSlot` 负责（`bindDeviceUv` 或 `upload` 都行），本函数只
// 读它的 `indexCount()`。`encodePanoRect` 是它的便利包装：从缓存取/上传出同一
// 组对象再调这里——两条路走同一段编码逻辑，所以不会分叉。
Status encodePanoRectInto(GlesContext& context, GlesMeshSlot& meshSlot,
                          const PanoRectBindings& bindings,
                          const PanoRectGeometry& geometry);

Result<PanoRectTargets> encodePanoRect(GlesContext& context,
                                       GlesResourceCache& cache,
                                       GlesMeshSlot& meshSlot,
                                       const WarpMeshView& mesh,
                                       const WarpMaskPair& masks,
                                       const PanoRectGeometry& geometry,
                                       const PanoRectInputs& inputs,
                                       const std::string& slotPrefix = "pano_rect");

// 便利入口：上传两眼 RGBA16Float、光栅化、把两张结果读回调用方的缓冲。
// 每张缓冲需要 rowCount 行、每行至少 outputWidth*4 字节。
Status panoRect(GlesContext& context, GlesResourceCache& cache,
                GlesMeshSlot& meshSlot, const WarpMeshView& mesh,
                const WarpMaskPair& masks, const PanoRectGeometry& geometry,
                const Rgba16FloatSpan& master, const Rgba16FloatSpan& slave,
                std::span<std::uint8_t> upper, std::span<std::uint8_t> lower,
                std::size_t rowStride);

}  // namespace pano::platforms::gles::kernels
