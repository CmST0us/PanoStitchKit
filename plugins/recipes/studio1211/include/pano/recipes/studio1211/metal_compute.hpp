#pragma once

// `studio1211.pano_rect` 与 `studio1211.cylinder_cpst` 的 **Metal 实现**。
//
// 它与 `Studio1211HostCompute` 实现的是**同一个 kernel 契约**——这句话是这个
// 文件存在的全部意义。第一个实现证明协议能跑通；第二个实现、而且是在另一个
// 资源域上的第二个实现，才证明协议是协议，不是第一个实现的形状。
//
// 契约本身因此改过一次：它原先收一张输出尺寸的逐像素 remap 表，那是只有 host
// 能实现的形状（8K 时约 0.8 GiB）。现在是网格 + 遮罩，两边都能表达。
//
// ## 所有输入都必须已经在 Metal 域上
//
// 这个 adapter **不做**跨域搬运。两眼、遮罩、网格、输出全都要是 Metal 域的
// 资源；不是的话如实拒绝。跨域要由 `ResourceInterop` 协商出一条边、由计划插入
// 显式的 Transfer 节点——在 kernel 里"顺手上传一下"就等于绕过预算与诊断，而
// 那正是 `interop.hpp` 整篇在反对的事。
//
// ## 它认两个 kernel，而 cylinder 只有 CPST 那一个变体
//
// 产品的柱面 fragment **总是**应用逐列颜色补偿（`cylinder.hpp` 的抬头列了它的
// 七张查表纹理），所以 colorAdjust=0 那条分支在 Metal 上没有对应实现——
// `studio1211.cylinder` 这个 kernel 在这里接不了，只有
// `studio1211.cylinder_cpst` 能。这不是"还没做"，是那条着色器就是这样。
//
// ## 顶点位置与索引不随请求传
//
// 它们完全由 `meshWidth × meshHeight` 决定（`buildPanoRectCpuGrid`），所以
// 让它们占两个缓冲输入位是多余的——**能推导出来的东西不进契约**。adapter 自己
// 按网格尺寸生成并缓存，尺寸不变就不重新上传。

#include <cstddef>
#include <memory>
#include <string>

#include "pano/contracts/media.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/command_batch.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include "pano/platforms/metal/resource_pool.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"

namespace pano::recipes::studio1211 {

class Studio1211MetalCompute : public ComputeProviding {
public:
    // context 必须已经用 `panoRectShaderSource()` 初始化过，并且在本对象的
    // 整个生命期内有效。
  Studio1211MetalCompute(platforms::metal::MetalContext &context,
                         std::shared_ptr<platforms::metal::MetalResourcePool> pool,
                         bool batchCommands = true)
      : context_(&context), pool_(std::move(pool)), cache_(context.runtime(), context.device()) {
      batchCommands_ = batchCommands;
  }
  ~Studio1211MetalCompute() override;
  bool requiresPerSessionInstance() const noexcept override { return true; }

  std::size_t fusedSubmissionCount() const noexcept { return fusedSubmissions_; }
  bool supports(const ComputeRequest &request) const override;
  Result<std::vector<ResourceLease>> submit(const ComputeRequest &request,
                                            std::span<const ImageSurface> images,
                                            std::span<const BufferSurface> buffers,
                                            std::span<const std::byte> parameters,
                                            std::span<WritableLease> outputs) override;

  std::size_t dispatchCount() const noexcept { return dispatches_; }
  // 网格拓扑重新上传了几次。尺寸不变时它不该增长——每帧重传一次 8K 网格的
  // 顶点与索引是白付的带宽。
  std::size_t topologyUploadCount() const noexcept { return uploads_; }

  // 柱面用的 model UV 重新上传了几次。它与拓扑同理：完全由网格尺寸决定。
  std::size_t modelUvUploadCount() const noexcept { return modelUvUploads_; }

private:
    Status ensureTopology(std::uint32_t meshWidth, std::uint32_t meshHeight);
    // 柱面的顶点着色器多要一路 model UV（attribute 3），PanoRect 不要。
    // 它同样由 `meshWidth × meshHeight` 决定，所以同样按尺寸缓存。
    Status ensureModelUv(std::uint32_t meshWidth, std::uint32_t meshHeight);

    Result<std::vector<ResourceLease>> submitPanoRect(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitGlobalRotation(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitP010Decode(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitP010Encode(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);
    Result<std::vector<ResourceLease>> submitCylinderCpst(
        const ComputeRequest& request, std::span<const ImageSurface> images,
        std::span<const BufferSurface> buffers,
        std::span<const std::byte> parameters,
        std::span<WritableLease> outputs);

    std::shared_ptr<platforms::metal::MetalCommandBatch> pendingBatch_;
    bool batchCommands_ = true;
    std::size_t fusedSubmissions_ = 0;
    platforms::metal::MetalContext* context_;
    std::shared_ptr<platforms::metal::MetalResourcePool> pool_;
    platforms::metal::MetalResourceCache cache_;
    std::uint32_t topologyWidth_ = 0;
    std::uint32_t topologyHeight_ = 0;
    std::size_t indexCount_ = 0;
    std::size_t positionsBytes_ = 0;
    std::size_t indicesBytes_ = 0;
    std::uint32_t modelUvWidth_ = 0;
    std::uint32_t modelUvHeight_ = 0;
    std::size_t modelUvBytes_ = 0;
    std::size_t dispatches_ = 0;
    std::size_t uploads_ = 0;
    std::size_t modelUvUploads_ = 0;
};

}  // namespace pano::recipes::studio1211
