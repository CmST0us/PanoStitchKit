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
#include "pano/platforms/host/resource_pool.hpp"

namespace pano::platforms::video {

// 一帧落在主机内存里的解码输出。
//
// 两家解码器各自的 `DecodedFrame` 都是这三个字段（Rockchip 的那个还多一个原生
// DMA-BUF 分支，走 hostP010 时为空）。**共用这个类型而不是模板化队列**：模板
// 会让"这个队列只处理主机 P010"这件事从类型上消失，而那正是它现在的边界。
struct HostDecodedFrame {
    MediaTime presentationTime;
    MediaTime duration;
    std::shared_ptr<P010Buffer> host;
};

// P010 的图像描述。**颜色学显式写出来**，不让下游去猜。
ImageDescriptor p010Descriptor(std::uint32_t width, std::uint32_t height);

class DecodedFrameQueue {
public:
    // pool 必须活到本对象之后。
    explicit DecodedFrameQueue(
        std::shared_ptr<platforms::host::HostResourcePool> pool)
        : pool_(std::move(pool)) {}

    // 队列是否已满。满了要返回 wouldBlock——那是背压信号，不是错误。
    bool full() const noexcept;
    // 收下一批刚解出来的帧。
    void push(std::vector<HostDecodedFrame> frames);

    Result<ReceiveOutcome> receive(DecodedPicture* output);
    // 排空结束：之后队列空了就是 endOfStream。
    void markFinished() noexcept { finished_ = true; }
    // seek：丢掉队列并重新开始宣告格式。
    void reset() noexcept;

    Result<ImageDescriptor> currentFormat() const;
    std::size_t pendingCount() const noexcept { return ready_.size(); }
    bool finished() const noexcept { return finished_; }

private:
    Result<ImageSurface> publish(const HostDecodedFrame& frame);

    std::shared_ptr<platforms::host::HostResourcePool> pool_;
    std::deque<HostDecodedFrame> ready_;
    ImageDescriptor format_;
    // 上一次宣告过的格式。与 `format_` 不同时下一次 receive 报 formatChanged。
    ImageDescriptor announced_;
    bool finished_ = false;
};

}  // namespace pano::platforms::video
