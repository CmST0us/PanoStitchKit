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

// RGA 在这次转换上**实际**会用哪个 YCbCr 矩阵。
//
// 不是"请求里写的那个"——这两者在 YUV→RGB 方向上不一致，见 ROADMAP 的 D-6：
// 色彩空间字段属于目的通道，而这条路径逐字保留 legacy 的写法（写在源通道上），
// 于是被静默忽略，转换回落到 BT.601。
//
// 把它写成一个纯函数而不是藏在 `supports()` 里，有两个理由：
//
//   * 它**不需要硬件**就能被测。`supports()` 第一件事是问这台机器上有没有 RGA，
//     所以嵌在里面的判断只能在板子上验；而这条规则是请求的纯函数。
//   * D-6 的决定落地时（把字段挪到目的通道），要改的是**这一个**函数加
//     `rga_im2d.cpp` 里那两行，而不是散在各处的条件。
ColorSpec::Matrix rgaActualMatrix(const ImageOperationRequest& request) noexcept;

// 请求声明的矩阵与 RGA 实际会用的那个是否相符。
//
// `unspecified` 视为相符：调用方没有对矩阵提出要求。**声明了别的就必须被拒绝**
// ——此前这条路会接受一份写着 bt709 的 YUV→RGB 请求然后交出 BT.601 的像素，
// 而下游拿着那份描述去做后续颜色运算，错得毫无征兆。
bool rgaMatrixAgrees(const ImageOperationRequest& request) noexcept;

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
