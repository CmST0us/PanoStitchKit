#pragma once

// RGA 的 `ImageProcessing` 适配：固定功能 2D，在 DMA-BUF 域上。
//
// `ImageProcessing` 的抬头写着「全景投影、任意光流 warp 和融合不属于固定功能
// 2D 硬件，实现方应当如实拒绝」——RGA 正是那句话描述的硬件。它能做的是
// convert 与 copy；resize 它也能做，但**这一版只接 convert 与 copy**：
// `convertDmaBuf` 是一次同步的格式转换/缩放，而把缩放接出来需要先确定
// RGA 的缩放滤波与 portable 路径是否逐位一致，那是另一件事。
//
// ## 为什么在 DMA-BUF 域上
//
// RGA 吃的是 DMA-BUF，不是主机指针。这个 adapter 因此只接受 DMA-BUF 域的面，
// 跨域要由 `ResourceInterop` 协商并由计划插入显式的 Transfer 节点。
//
// ## 一处硬性拒绝：源与目的不能是同一块
//
// RGA 对同一块缓冲原地转换的行为未定义。`convertDmaBuf` 已经拒绝了，这里在
// **发起之前**再拒一次——原地转换的后果是输出一半新一半旧，而那不会报错。

#include <cstddef>
#include <memory>

#include "pano/contracts/media.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"

namespace pano::platforms::rockchip {

class RgaImageProcessing : public ImageProcessing {
public:
    explicit RgaImageProcessing(
        std::shared_ptr<interop::dmabuf::DmaBufResourcePool> pool)
        : pool_(std::move(pool)) {}

    bool supports(const ImageOperationRequest& request) const override;
    Result<ResourceLease> submit(const ImageOperationRequest& request,
                                 const ImageSurface& source,
                                 WritableLease destination) override;

    std::size_t operationCount() const noexcept { return operations_; }

private:
    std::shared_ptr<interop::dmabuf::DmaBufResourcePool> pool_;
    std::size_t operations_ = 0;
};

}  // namespace pano::platforms::rockchip
