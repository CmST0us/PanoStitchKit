#pragma once

// 解码输出的队列与 `VideoDecoding` 的协议语义。
//
// **这里没有任何一家硬件。** 队列深度、背压、formatChanged 的时机、flush 之后
// 要重新宣告格式——这些是协议的事，与哪个硬件解的码无关。MPP 与 VideoToolbox
// 要的是同一份：各写一份的结果是同一套时序语义长出两种实现，然后慢慢分叉，
// 而分叉的地方正好是最难测的那些（谁先谁后、第几帧才报格式变化）。
//
// 这也让它**可测**：没有任何硬件的机器上 `HevcDecoder::create` 直接失败，
// 队列逻辑一行都跑不到。把它拿出来之后，协议语义在任何机器上都跑。

#include <cstddef>
#include <deque>
#include <memory>
#include <vector>

#include "pano/contracts/media.hpp"
#include "pano/contracts/p010.hpp"
#include "pano/core/time.hpp"
#include "pano/interop/dmabuf/adopted.hpp"
#include "pano/platforms/host/resource_pool.hpp"

namespace pano::platforms::video {

// 一帧解码输出：主机 P010、原生 DMA-BUF 或已经持有资源租约的 ImageSurface。
//
// 两个载荷在同一个类型里，而不是两个队列——因为队列里那套东西（深度、背压、
// formatChanged 的时机、flush 之后重新宣告格式）**与载荷无关**。各写一份的结果
// 是同一套时序语义长出两种实现，然后慢慢分叉，而分叉处正好是最难测的那些
// （谁先谁后、第几帧才报格式变化）。
//
// 也**不**模板化：模板会让"这一帧是主机的还是总线上的"从类型上消失，而那件事
// 恰恰要看得见——两者的所有权、可映射性、以及能不能被 GPU 直接采都不同。
// 三个载荷恰有其一有效，队列在收下时检查载荷类型和域。
//
// DMA-BUF 不是某一家硬件的概念：它属于**总线**（见 `dmabuf/resource_pool.hpp`
// 的抬头），V4L2 与 VAAPI 出来的帧是同一形状。所以它在这一层，不在 Rockchip 那层。
struct QueuedDecodedFrame {
    MediaTime presentationTime;
    MediaTime duration;
    std::shared_ptr<P010Buffer> host;
    std::shared_ptr<interop::dmabuf::Image> native;
    ImageSurface surface;
};

// 旧名字。调用方不必改。
using HostDecodedFrame = QueuedDecodedFrame;

// P010 的图像描述。**颜色学显式写出来**，不让下游去猜。
ImageDescriptor p010Descriptor(std::uint32_t width, std::uint32_t height);

class DecodedFrameQueue {
public:
    explicit DecodedFrameQueue(ResourceDomainID domain) : surfaceDomain_(domain) {}
    // pool 必须活到本对象之后。只收主机帧的队列。
    explicit DecodedFrameQueue(
        std::shared_ptr<platforms::host::HostResourcePool> pool)
        : pool_(std::move(pool)) {}

    // 收原生 DMA-BUF 帧的队列。
    //
    // `adoptions` 是把解码器的缓冲登记成租约的那张表——**必须给**：没有它，
    // 一帧原生输出就没法落在 DMA-BUF 域上，而"悄悄搬到主机域"会让计划里记的域
    // 与实际不符，跨域的边随之算错。
    explicit DecodedFrameQueue(
        std::shared_ptr<interop::dmabuf::AdoptedDmaBufTable> adoptions)
        : adoptions_(std::move(adoptions)) {}

    // 队列是否已满。满了要返回 wouldBlock——那是背压信号，不是错误。
    bool full() const noexcept;
    // 收下一批刚解出来的帧。载荷与这个队列的类型不符时**丢掉并记下来**——
    // 见 `rejectedCount()`。
    void push(std::vector<QueuedDecodedFrame> frames);

    // 因为载荷类型不符而被丢掉的帧数。
    //
    // 它不该是非零：非零意味着解码器的输出配置与队列的构造方式不是一套，而那
    // 只会表现为"某些帧没出来"。
    std::size_t rejectedCount() const noexcept { return rejected_; }

    Result<ReceiveOutcome> receive(DecodedPicture* output);
    // 排空结束：之后队列空了就是 endOfStream。
    void markFinished() noexcept { finished_ = true; }
    // seek：丢掉队列并重新开始宣告格式。
    void reset() noexcept;

    Result<ImageDescriptor> currentFormat() const;
    std::size_t pendingCount() const noexcept { return ready_.size(); }
    bool finished() const noexcept { return finished_; }

private:
    Result<ImageSurface> publish(const QueuedDecodedFrame& frame);
    Result<ImageSurface> publishHost(const QueuedDecodedFrame& frame);
    Result<ImageSurface> publishNative(const QueuedDecodedFrame& frame);
    // 这一帧的逻辑描述。两种载荷各自算，`receive` 与 `publish` 用的是同一个
    // 来源——两处各算一遍会在格式变化的那一帧上分叉。
    Result<ImageDescriptor> descriptorOf(const QueuedDecodedFrame& frame) const;

    // 恰有其一非空：队列只收一种载荷。
    std::shared_ptr<platforms::host::HostResourcePool> pool_;
    std::shared_ptr<interop::dmabuf::AdoptedDmaBufTable> adoptions_;
    std::deque<QueuedDecodedFrame> ready_;
    ImageDescriptor format_;
    // 上一次宣告过的格式。与 `format_` 不同时下一次 receive 报 formatChanged。
    ImageDescriptor announced_;
    bool finished_ = false;
    std::size_t rejected_ = 0;
    ResourceDomainID surfaceDomain_;
};

}  // namespace pano::platforms::video
