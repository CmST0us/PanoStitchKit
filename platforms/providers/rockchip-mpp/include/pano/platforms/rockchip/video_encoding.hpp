#pragma once

// MPP 编码器的 `VideoEncoding` 适配：Linux 侧的**输出口**。
//
// 在它之前，`capabilities::videoEncoding` 只有 Apple 一个实现。于是板子上的
// `PanoramaSession` 即使解得了码、拼得出画，`openEncoder()` 也开不出编码器——
// 新链在 Linux 上没有产品路径的出口。这是 P5 的必要条件之一。
//
// 与解码侧对称的三件事，都是**这条协议关心而编码器本身不关心**的：
//
//   * 背压是**信号**而不是错误：队列满返回 `wouldBlock`，调用方等 credit；
//   * `acceptedInputFormat()` 要如实说出它收什么，计划编译据此决定要不要插转换
//     节点，而不是假定"位深一样就能直接喂"；
//   * 时间随帧走。`TimedPicture` 带着呈现时间与时长，编码器不按提交顺序编号
//     ——那在丢帧或变帧率时立刻就错。
//
// ## 它是同步的，而且如实这么说
//
// `HevcEncoder::encode*` 提交即返回一个 access unit（MPP 的 FIXQP 路径没有 B 帧
// 重排），所以 `submit()` 里就编好、`receive()` 只是把它交出去。**不假装异步**：
// 假装意味着要么真的起线程，要么返回一个永远 notReady 的结果让调用方死等。

#include <cstddef>
#include <deque>
#include <memory>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/interop/dmabuf/adopted.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/platforms/rockchip/hevc_encoder.hpp"

namespace pano::platforms::rockchip {

class MppVideoEncoding : public VideoEncoding {
public:
    // `source` 只在输入落在 DMA-BUF 域时需要（把描述符换成原生 `Image`）；
    // 主机输入那一路传空。给错时 `submit` 如实拒绝，而不是悄悄换一条路。
    static Result<std::unique_ptr<MppVideoEncoding>> create(
        const HevcEncoderConfig& config, ImageDescriptor input,
        std::shared_ptr<ResourceAccess> hostAccess,
        std::shared_ptr<interop::dmabuf::ImageSource> source = nullptr);

    Result<SubmitOutcome> submit(TimedPicture frame) override;
    Result<ReceiveOutcome> receive(EncodedSample* output) override;
    Status drain() override;
    Result<ImageDescriptor> acceptedInputFormat() const override;

    std::size_t pendingCount() const noexcept { return ready_.size(); }

private:
    MppVideoEncoding(std::unique_ptr<HevcEncoder> encoder, ImageDescriptor input,
                     std::shared_ptr<ResourceAccess> hostAccess,
                     std::shared_ptr<interop::dmabuf::ImageSource> source)
        : encoder_(std::move(encoder)),
          input_(std::move(input)),
          hostAccess_(std::move(hostAccess)),
          source_(std::move(source)) {}

    Result<EncodedAccessUnit> encodeOne(const TimedPicture& frame, bool last);

    // 输入是不是 P010。**从接受的描述里算一次**，不在每帧重新判断——两处各判
    // 一遍就有两份可以分叉的事实，而分叉的那一刻色度平面会整段错位。
    bool tenBit_ = false;
    std::unique_ptr<HevcEncoder> encoder_;
    ImageDescriptor input_;
    std::shared_ptr<ResourceAccess> hostAccess_;
    std::shared_ptr<interop::dmabuf::ImageSource> source_;
    std::deque<EncodedSample> ready_;
    bool finished_ = false;
};

// 按 `capabilities::videoEncoding` 注册的那个工厂。
//
// 注册的是**工厂**，不是 `VideoEncoding`：编码器每一路一个，它持有这一路的分辨率、
// 码率控制状态与参数集，两路共用会把它们混在一起而不报错。
class MppVideoEncoderFactory : public VideoEncoderFactory {
public:
    MppVideoEncoderFactory(
        std::shared_ptr<ResourceAccess> hostAccess,
        std::shared_ptr<interop::dmabuf::ImageSource> source = nullptr)
        : hostAccess_(std::move(hostAccess)), source_(std::move(source)) {}

    bool supports(const VideoEncoderRequest& request) const override;
    Result<std::unique_ptr<VideoEncoding>> open(
        const VideoEncoderRequest& request) override;

private:
    std::shared_ptr<ResourceAccess> hostAccess_;
    std::shared_ptr<interop::dmabuf::ImageSource> source_;
};

}  // namespace pano::platforms::rockchip
