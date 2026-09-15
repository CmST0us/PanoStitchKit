#pragma once

// VideoToolbox 的 `VideoDecoding` / `VideoEncoding` 适配。
//
// 具体的 `HevcDecoder` / `HevcEncoder` 是"提交 access unit、取回帧"的解码器与
// "提交帧、取回样本"的编码器；执行协议关心的是另外三件事，它们不关心：
//
//   * 输出要带**租约**——谁持有那块内存、什么时候能读、复用后旧持有者是否失效；
//   * 背压要是**信号**而不是错误：队列满返回 `wouldBlock`；
//   * 每一路是**独立**的，所以注册的是工厂，不是解码器/编码器本身。
//
// 解码那一侧的队列语义与 Rockchip 那边是同一份（`platforms/video`）：
// 谁解的码与"第几帧才报格式变化"无关，写两遍只会慢慢分叉。
//
// ## 编码这一侧多一件事：同步帧上的 hvcC
//
// VideoToolbox 只在同步帧上给得出完整的配置记录，而封装方必须拿到它才能写出
// 可独立解码的片段。所以它随样本走（`EncodedSample::decoderConfiguration`），
// 而不是让封装方事后去问编码器要——多段、多分辨率的流上那样会取到另一段的
// 配置，并且不报错。

#include <cstddef>
#include <functional>
#include <deque>
#include <memory>
#include <vector>

#include "pano/contracts/interop.hpp"
#include "pano/contracts/media.hpp"
#include "pano/platforms/apple/hevc_decoder.hpp"
#include "pano/platforms/apple/hevc_encoder.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/video/decoded_frame_queue.hpp"

namespace pano::platforms::apple {
using NativeImageImporter = std::function<Result<ImageSurface>(const DecodedFrame&)>;
// Aliasing owner: get() is a CVPixelBuffer; owner also pins its input image lease.
using NativeImageExporter = std::function<Result<std::shared_ptr<void>>(const ImageSurface&)>;


class AppleVideoDecoding : public VideoDecoding {
public:
    // 解出来的帧落在**主机域**。池必须活到本对象之后。
    static Result<std::unique_ptr<AppleVideoDecoding>> create(
        const HevcDecoderConfig& config,
        std::shared_ptr<platforms::host::HostResourcePool> pool);

    static Result<std::unique_ptr<AppleVideoDecoding>> createNative(
        const HevcDecoderConfig&, ResourceDomainID, NativeImageImporter);
    Result<SubmitOutcome> submit(EncodedSample sample) override;
    Result<ReceiveOutcome> receive(DecodedPicture* output) override;
    Status drain() override;
    Status flush() override;
    Result<ImageDescriptor> currentFormat() const override;

    std::size_t pendingCount() const noexcept { return queue_.pendingCount(); }

private:
    AppleVideoDecoding(std::unique_ptr<HevcDecoder> decoder,
                       std::shared_ptr<platforms::host::HostResourcePool> pool)
        : decoder_(std::move(decoder)), queue_(std::move(pool)) {}

    AppleVideoDecoding(std::unique_ptr<HevcDecoder> decoder, ResourceDomainID domain,
                       NativeImageImporter importer)
        : decoder_(std::move(decoder)), queue_(domain), importer_(std::move(importer)) {}
    Status enqueue(std::vector<DecodedFrame>);
    NativeImageImporter importer_;
    std::unique_ptr<HevcDecoder> decoder_;
    platforms::video::DecodedFrameQueue queue_;
    bool draining_ = false;
};

class AppleVideoDecoderFactory : public VideoDecoderFactory {
public:
    AppleVideoDecoderFactory(ResourceDomainID domain, NativeImageImporter importer)
        : domain_(domain), importer_(std::move(importer)) {}
    explicit AppleVideoDecoderFactory(
        std::shared_ptr<platforms::host::HostResourcePool> pool)
        : pool_(std::move(pool)) {}

    bool supports(const VideoDecoderRequest& request) const override;
    Result<std::unique_ptr<VideoDecoding>> open(
        const VideoDecoderRequest& request) override;

private:
    std::shared_ptr<platforms::host::HostResourcePool> pool_;
    ResourceDomainID domain_ = domains::host;
    NativeImageImporter importer_;
};

class AppleVideoEncoding : public VideoEncoding {
public:
    ~AppleVideoEncoding() override;
    // `access` 用来读输入帧。编码器要的是主机内存里的两个平面，而"这一帧在
    // 哪个域、能不能直接映射"是访问器回答的问题，不是编码器的。
    static Result<std::unique_ptr<AppleVideoEncoding>> create(
        const HevcEncoderConfig& config, std::shared_ptr<ResourceAccess> access,
        ResourceDomainID domain, NativeImageExporter exporter = {});

    // Native inputs are submitted in order by one bounded worker. Accepted
    // inputs retain their native owner; worker errors surface on submit,
    // receive, or drain. drain waits for pending submissions before flushing VT.
    Result<SubmitOutcome> submit(TimedPicture frame) override;
    Result<ReceiveOutcome> receive(EncodedSample* output) override;
    Status drain() override;
    Result<ImageDescriptor> acceptedInputFormat() const override;

    std::size_t pendingCount() const noexcept { return ready_.size(); }

private:
    AppleVideoEncoding(std::unique_ptr<HevcEncoder> encoder,
                       std::shared_ptr<ResourceAccess> access,
                       ResourceDomainID domain, ImageDescriptor input, NativeImageExporter exporter);

    std::unique_ptr<HevcEncoder> encoder_;
    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
    ImageDescriptor input_;
    NativeImageExporter exporter_;
    std::deque<containers::hevc::Sample> ready_;
    // Accepted native frames whose encoded samples have not been consumed yet.
    // Includes asynchronous VT work, not only the local completed-sample queue.
    std::size_t nativePending_ = 0;
    bool draining_ = false;
    struct NativeSubmission;
    // Destroy/join the worker before encoder_ or its supporting resources.
    std::unique_ptr<NativeSubmission> submission_;
};

// Apple-specific tuning is configured at provider registration, not placed in
// the platform-neutral video request. Both default and speed policies use RealTime.
struct AppleEncoderPolicy {
    bool prioritizeSpeedOverQuality = false;
    bool realTime = true;
    std::optional<double> quality;
};

class AppleVideoEncoderFactory : public VideoEncoderFactory {
public:
    AppleVideoEncoderFactory(ResourceDomainID domain, NativeImageExporter exporter, AppleEncoderPolicy policy = {})
        : domain_(domain), exporter_(std::move(exporter)), policy_(policy) {}
    AppleVideoEncoderFactory(std::shared_ptr<ResourceAccess> access,
                             ResourceDomainID domain, AppleEncoderPolicy policy = {})
        : access_(std::move(access)), domain_(domain), policy_(policy) {}

    bool supports(const VideoEncoderRequest& request) const override;
    Result<std::unique_ptr<VideoEncoding>> open(
        const VideoEncoderRequest& request) override;

private:
    std::shared_ptr<ResourceAccess> access_;
    ResourceDomainID domain_;
    NativeImageExporter exporter_;
    AppleEncoderPolicy policy_;
};

}  // namespace pano::platforms::apple
