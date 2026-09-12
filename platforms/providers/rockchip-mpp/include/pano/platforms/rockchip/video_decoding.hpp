#pragma once

// MPP 解码器的 `VideoDecoding` 适配：Rockchip 侧第一块接到执行协议上的后端胶水。
//
// `HevcDecoder` 本身是一个"提交 access unit、取回 DecodedFrame"的具体解码器；
// `VideoDecoding` 是执行协议里的一种能力。两者形状不同，差别都在**这条协议
// 关心而解码器不关心**的事上：
//
//   * 输出要带**租约**——谁持有那块内存、什么时候能读、复用后旧持有者是否失效。
//     `DecodedFrame` 给的是一个 `shared_ptr`，没有这些。
//   * 背压要是**信号**而不是错误：队列满返回 `wouldBlock`，调用方等 credit。
//   * 格式变化要能说出来（`formatChanged`），而不是让调用方拿新尺寸去喂旧池。
//
// ## 两种输出：主机 P010，以及**原生 DMA-BUF**
//
// 原生那条此前是拒绝的，理由写在这里：「出的是 DMA-BUF，那需要一个 DMA-BUF 资源域
// ——与 GLES 域的导入是同一件事的两端。先不摆空壳」。**那个前提现在满足了**：
// DMA-BUF 资源域有了，`AdoptedDmaBufTable` 能把解码器的缓冲登记成租约，
// `Studio1211GlesCompute` 也能直接采一块 DMA-BUF 的两眼。
//
// 于是板子上的链才是端到端零拷贝：MPP 解码 → DMA-BUF(AFBC/NV15) → GLES PanoRect。
// 走 hostP010 的那条路一帧要搬一次 8K P010（60 MiB），而它**唯一的用处**是没有
// GPU 可用时的功能基线。
//
// 原生输出的帧**不经过任何拷贝**：收养做的是登记，那块内存由 MPP 自己的 lease
// 管着生命期。AFBC 那一路还带上 `NativeLayoutToken`——协商方一直在读它，此前只是
// 没有生产者。

#include <cstddef>
#include <deque>
#include <memory>
#include <vector>

#include "pano/contracts/media.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/video/decoded_frame_queue.hpp"
#include "pano/platforms/rockchip/hevc_decoder.hpp"

namespace pano::platforms::rockchip {

// 解码输出的队列现在住在 `platforms/video`：它与哪家硬件解的码无关，
// VideoToolbox 的适配要的是同一份。保留这个别名，调用方不必改。
using platforms::video::HostDecodedFrame;
using DecodedFrameQueue = platforms::video::DecodedFrameQueue;

class MppVideoDecoding : public VideoDecoding {
public:
    // hostP010：解出来的帧落在**主机域**。池必须活到本对象之后。
    static Result<std::unique_ptr<MppVideoDecoding>> create(
        const HevcDecoderConfig& config,
        std::shared_ptr<platforms::host::HostResourcePool> pool);

    // nativeNv15 / nativeAfbc：解出来的帧落在 **DMA-BUF 域**，一个字节都不拷。
    // 收养表必须活到本对象之后。
    static Result<std::unique_ptr<MppVideoDecoding>> create(
        const HevcDecoderConfig& config,
        std::shared_ptr<interop::dmabuf::AdoptedDmaBufTable> adoptions);

    Result<SubmitOutcome> submit(EncodedSample sample) override;
    Result<ReceiveOutcome> receive(DecodedPicture* output) override;
    Status drain() override;
    Status flush() override;
    Result<ImageDescriptor> currentFormat() const override;

    // 在途未取走的帧数。背压的依据。
    std::size_t pendingCount() const noexcept { return queue_.pendingCount(); }

private:
    MppVideoDecoding(std::unique_ptr<HevcDecoder> decoder,
                     std::shared_ptr<platforms::host::HostResourcePool> pool)
        : decoder_(std::move(decoder)), queue_(std::move(pool)) {}
    MppVideoDecoding(std::unique_ptr<HevcDecoder> decoder,
                     std::shared_ptr<interop::dmabuf::AdoptedDmaBufTable> adoptions)
        : decoder_(std::move(decoder)), queue_(std::move(adoptions)) {}

    std::unique_ptr<HevcDecoder> decoder_;
    DecodedFrameQueue queue_;
    bool draining_ = false;
};

// 按 `capabilities::videoDecoding` 注册的那个工厂。
//
// 它把**不透明的**配置字节（HEVC 是 hvcC）翻译成 `HevcDecoderConfig`——那层
// 翻译正是 `VideoDecoderRequest` 把配置留成字节的理由：Contracts 不该认识
// 每一种编解码，而容器插件与 provider 之间本来就有这个约定。
class MppVideoDecoderFactory : public VideoDecoderFactory {
public:
    // 只出 hostP010 的工厂。池必须活到工厂开出的所有解码器之后——它们各自持有它。
    explicit MppVideoDecoderFactory(
        std::shared_ptr<platforms::host::HostResourcePool> pool)
        : pool_(std::move(pool)) {}

    // 两个域都能出的工厂。**由请求里的 `outputDomain` 选**，不由这里替它选：
    // 计划编译已经按域挑过候选，工厂再自作主张会让计划里记的域与实际不符。
    //
    // 给了收养表就意味着"这台机器上 DMA-BUF 那条路可用"；只给池时请求 DMA-BUF
    // 会被如实拒绝。
    MppVideoDecoderFactory(
        std::shared_ptr<platforms::host::HostResourcePool> pool,
        std::shared_ptr<interop::dmabuf::AdoptedDmaBufTable> adoptions)
        : pool_(std::move(pool)), adoptions_(std::move(adoptions)) {}

    bool supports(const VideoDecoderRequest& request) const override;
    Result<std::unique_ptr<VideoDecoding>> open(
        const VideoDecoderRequest& request) override;

private:
    std::shared_ptr<platforms::host::HostResourcePool> pool_;
    std::shared_ptr<interop::dmabuf::AdoptedDmaBufTable> adoptions_;
};

}  // namespace pano::platforms::rockchip
