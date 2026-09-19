#pragma once

// `studio1211.pano_rect` 与 `studio1211.cylinder_cpst` 的 **GLES 实现**。
//
// 柱面那一个是后补的，而它的缺失是一个具体的洞：板子上的默认图最后一步只有
// host 实现，于是**整条链在最后一步掉回 CPU**——8K 的一张 RGBA16Float 全景在
// CPU 上光栅，而 GLES 的柱面着色器早就写好了（`kernels/cylinder.cpp`），只是
// 没有人把它接到 `ComputeProviding` 上。
//
// 契约为了能被三个后端都表达，改过两次：
//
//   1. 逐像素 remap 表 → 网格 + 遮罩（GPU 走顶点属性，展开成逐像素表正是
//      它要避免的事，8K 时约 0.8 GiB）；
//   2. R8 遮罩 + 参数块里的 sRGB 标志 → 4 通道遮罩 + 描述符里的 transfer
//      （GL ES 核心没有单通道 sRGB 格式）。
//
// 两次都是**写第二/第三个后端**才暴露的。
//
// ## 与旧的 `encodePanoRect` 在遮罩采样上有一处已知差异
//
// 旧入口里有个 `forceSrgb`：无视 `srgbEncoded`，一律按 sRGB 采样。那是旧 GLES
// 后端的行为（`src/gpu_compute_gles.cpp` 里 `srgb_sampling` 一次都没出现），
// 被记在 behavior-baseline 第 4 节、按 D-5 冻结。
//
// **这条路径不复制那个缺陷**：遮罩纹理的内部格式由描述符的 transfer 决定，
// 所以它采样得是对的。两条路因此在非 sRGB 遮罩上会给出不同结果——这是**有意
// 的**：复制一个已知错误会让后面的修复更难，而端到端逐字节对拍现在钉的还是旧
// 入口，不受影响。CLI 切过来的那一刻就是 D-5 的修复点。
//
// ## 交出去的面是**行序倒置**的（D-8）
//
// GL 的 framebuffer 首行在底部，所以光栅化写出的纹理是自下而上的。便利入口
// （`kernels::panoRect()` / `kernels::cylinder()`）在读回时翻转，而这条路交出去
// 的是**纹理本身**——`GlesResourceAccess::copyToHost` 逐行照读，不翻。
//
// 于是同一个 `ImageSurface` 在这里是自下而上的，而在 host / Metal / 上传出来的
// GLES 纹理上是自上而下的，`ImageDescriptor` 里又没有表达行序的字段。这件事按
// D-8 单独立项（统一的做法是让光栅化就写成自上而下），眼下由
// `recipe.studio1211.gles_cylinder` 钉住实际行为。**接手这里输出的消费者必须知道
// 这一条。**
//
// ## 输入可以在 GLES 域，**也可以是 DMA-BUF 的两眼**
//
// 后者是板子上真正的输入路径：MPP 解出来的帧就在 DMA-BUF 里，协商方对
// `dmabuf → gles` 给出的是 `nativeShare`（板子实测，Mali-G610 有
// `EGL_EXT_image_dma_buf_import`）。也就是说那条**零拷贝边是真的**，但此前这个
// adapter 只收 `kGlesDomain`，于是协商出来的那条边在 `ComputeProviding` 这条路上
// 根本用不上——解码出来的帧必须先经主机内存搬一遍，而那正是整条设计要避免的事。
//
// 平台层早就备好了：`PanoRectBindings::external` + `DmaBufImportCache` +
// 改写出来的外部采样着色器，并且由 `tests/test_migration_gles_dmabuf_pano_rect.cpp`
// 用 MPP 解出来的真实 AFBC / NV15 帧与旧实现逐位对照过。缺的只是这一层的接线。
//
// **两眼必须同时是 DMA-BUF 或同时是 GLES**：`PanoRectBindings` 的抬头写着
// external 为真时两个描述都要给。混着来会编译通过而采样到错误的坐标系，且不报错。
//
// 遮罩、网格与输出仍然必须在 GLES 域上：这个 adapter 不做跨域搬运，它只是能
// **直接采**一块已经协商好可以原生共享的 DMA-BUF。

#include <cstddef>
#include <array>
#include <memory>
#include <string>

#include "pano/contracts/media.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/platforms/gles/context.hpp"
#include "pano/platforms/gles/dmabuf_import.hpp"
#include "pano/platforms/gles/kernels/ai_resample.hpp"
#include "pano/platforms/gles/mesh_slot.hpp"
#include "pano/platforms/gles/resource_cache.hpp"
#include "pano/platforms/gles/resource_pool.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"

namespace pano::recipes::studio1211 {

class Studio1211GlesCompute : public ComputeProviding {
public:
    Studio1211GlesCompute(
        platforms::gles::GlesContext& context,
        std::shared_ptr<platforms::gles::GlesResourcePool> pool)
        : Studio1211GlesCompute(context, std::move(pool), nullptr) {}

    // 带 DMA-BUF 池的那一版：两眼可以直接是解码器的缓冲。
    //
    // 收的是 `ImageSource` 而**不是**某个具体的池：它只需要"把租约的描述符换成
    // 原生 `Image`"（fd、跨度、存储尺寸、裁剪原点）。写成 `DmaBufResourcePool` 的
    // 那一刻，**解码器的帧就进不去了**——那些缓冲不是我们分配的，它们由
    // `AdoptedDmaBufTable` 登记。
    //
    // 不给它等于声明"这条 adapter 不收 DMA-BUF"，那时 DMA-BUF 的输入会被如实拒绝
    // 而不是悄悄走一条主机搬运。
    Studio1211GlesCompute(
        platforms::gles::GlesContext& context,
        std::shared_ptr<platforms::gles::GlesResourcePool> pool,
        std::shared_ptr<interop::dmabuf::ImageSource> dmaBufSource,
        std::uint32_t fisheyeSize = 0)
        : context_(&context),
          pool_(std::move(pool)),
          dmaBufSource_(std::move(dmaBufSource)),
          cache_(context.api()),
          meshSlot_(context.api()),
          imports_(context), fisheyeSize_(fisheyeSize) {}

    bool supports(const ComputeRequest& request) const override;
    Result<std::vector<ResourceLease>> submit(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs) override;

    std::size_t dispatchCount() const noexcept { return dispatches_; }
    // VAO 与槽自有缓冲重建了几次。
    std::uint64_t topologyGeneration() const noexcept {
        return meshSlot_.generation();
    }
    // **CPU 侧**的网格拓扑生成了几次。
    //
    // 与上面那个是两回事：`buildPanoRectCpuGrid` 每次都跑而 VAO 不重建，
    // `topologyGeneration()` 完全看不出来——8K 网格的顶点与索引每帧算一遍是
    // 实打实的 CPU 开销，只是没体现在 GL 对象上。
    std::size_t topologyBuildCount() const noexcept { return topologyBuilds_; }

    // 真的做过几次 EGL 导入，以及命中缓存几次。
    //
    // **它是"零拷贝真的发生了"的唯一证据。** 只断言"跑出了图"的话，一条悄悄经过
    // 主机内存的路径同样跑得出图。缓存命中数则钉住另一件事：同一块分配连续几帧
    // 不该重复导入——导入很贵。
    std::size_t dmaBufImportCount() const noexcept {
        return imports_.importCount();
    }
    std::size_t dmaBufImportHitCount() const noexcept {
        return imports_.hitCount();
    }

private:
    // 两个 kernel 各自的派发。公共的那一段（域校验、数量校验、拓扑）在
    // `submit` 里，只做一遍。
    Result<std::vector<ResourceLease>> submitPanoRect(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitAiPrepare(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitAiMotion(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<WritableLease> outputs);
    // 级联的二分降采样的结果：最后一级的纹理，以及它是否上下倒置。
    // **倒置这一位必须跟着传下去**：中间那几张按旧实现的约定倒置存，下一次调用
    // 用 `sourceFlipped` 抵消；丢掉它会让最后那次高斯采反，而画面只是上下颠倒。
    struct CascadeResult {
        platforms::gles::GlUint texture = 0;
        bool flipped = false;
    };
    Result<CascadeResult> encodeAiCascade(platforms::gles::GlUint source,
                                        std::size_t width, std::size_t height,
                                        const std::string& prefix);
    Status encodeResampleInto(platforms::gles::GlUint target,
                             platforms::gles::GlUint source, bool sourceFlipped,
                             std::size_t width, std::size_t height,
                             platforms::gles::kernels::ResampleFilter filter);
    Result<ResourceLease> publishTexture(WritableLease lease);
    Result<std::vector<ResourceLease>> submitGlobalRotation(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitCylinderCpst(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    // 拓扑只由网格尺寸决定，尺寸没变就不重新生成。
    Status ensureTopology(std::uint32_t meshWidth, std::uint32_t meshHeight);
    Result<platforms::gles::GlesMeshSlot::MeshTopology> topology(
        std::uint32_t meshWidth, std::uint32_t meshHeight);

    Result<std::array<platforms::gles::GlUint, 2>> resizeEyes(
        platforms::gles::GlUint master, platforms::gles::GlUint slave,
        const interop::dmabuf::Image* masterImage,
        const interop::dmabuf::Image* slaveImage, const std::string& slot);
    platforms::gles::GlesContext* context_;
    std::shared_ptr<platforms::gles::GlesResourcePool> pool_;
    // 可以为空：为空就是"这条 adapter 不收 DMA-BUF"。
    std::shared_ptr<interop::dmabuf::ImageSource> dmaBufSource_;
    platforms::gles::GlesResourceCache cache_;
    platforms::gles::GlesMeshSlot meshSlot_;
    platforms::gles::DmaBufImportCache imports_;
    std::uint32_t fisheyeSize_ = 0;
    std::vector<PanoMeshVertex> positions_;
    std::vector<std::uint32_t> indices_;
    std::uint32_t topologyWidth_ = 0;
    std::uint32_t topologyHeight_ = 0;
    std::size_t topologyBuilds_ = 0;
    std::size_t dispatches_ = 0;
};

}  // namespace pano::recipes::studio1211
