#include "pano/platforms/rockchip/video_encoding.hpp"

#include <utility>

namespace pano::platforms::rockchip {
namespace {

// 包含已编码未取走的样本，防止消费者停止时无界增长。
constexpr std::size_t kMaxPending = 3;

bool isNv12(const ImageDescriptor& descriptor) noexcept {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.channels == ChannelOrder::yuv420SemiPlanar &&
        descriptor.bitsPerSample == 8;
}

// P010：`bitsPerSample` 是**有效位**（10），不是容器位宽——见
// `ImageDescriptor::bitsPerSample` 的抬头。
bool isP010(const ImageDescriptor& descriptor) noexcept {
    return descriptor.sample == SampleType::unorm16 &&
        descriptor.channels == ChannelOrder::yuv420SemiPlanar &&
        descriptor.bitsPerSample == 10;
}

bool isRgba8(const ImageDescriptor& descriptor) noexcept {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.channels == ChannelOrder::rgba &&
        descriptor.bitsPerSample == 8;
}

// 请求翻译成编码器配置。**不认识的组合如实拒绝**，不去猜。
Result<HevcEncoderConfig> configFor(const VideoEncoderRequest& request) {
    if (request.codec != "hevc") {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这个 provider 只编 HEVC：" + request.codec);
    }
    if (!request.input.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "编码请求缺少合法的输入描述");
    }
    HevcEncoderConfig config;
    config.width = request.input.width;
    config.height = request.input.height;
    if (request.frameRateNumerator != 0U && request.frameRateDenominator != 0U) {
        config.frameRateNumerator = request.frameRateNumerator;
        config.frameRateDenominator = request.frameRateDenominator;
    }
    // 请求里 0 表示"由实现决定"，这一层给它一个确定值——`validateEncoderConfig`
    // 不接受 0，因为导出的可复现性依赖一个明确的 GOP。
    if (request.keyframeInterval != 0U) {
        config.keyframeInterval = request.keyframeInterval;
    }

    const bool dmaBuf = request.inputDomain == interop::dmabuf::kDmaBufDomain;
    const bool host = !request.inputDomain.valid() ||
        request.inputDomain == domains::host;
    if (isNv12(request.input)) {
        if (host) {
            config.input = EncoderInput::hostNv12;
        } else if (dmaBuf) {
            config.input = EncoderInput::nativeNv12;
        } else {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "NV12 输入只接主机域或 DMA-BUF 域")
                .with("domain", std::string{request.inputDomain.name()});
        }
    } else if (isP010(request.input)) {
        // 产品的 ordinary Main10 链就是这一档。DMA-BUF 里的 10 bit 另算：那要
        // 一个 `nativeP010` 与对应的对齐约定，没人验过之前不声明支持。
        if (!host) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "P010 输入目前只接主机域")
                .with("domain", std::string{request.inputDomain.name()});
        }
        config.input = EncoderInput::hostP010;
    } else if (isRgba8(request.input)) {
        // RGBA 只走 DMA-BUF：硬件自己做 RGB→YUV，而主机那一路没有对应的实现
        // ——**不要**替调用方先转一遍，那会让一次隐式转换藏在编码器里。
        if (!dmaBuf) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "RGBA8 输入只接 DMA-BUF 域");
        }
        config.input = EncoderInput::nativeRgba8;
    } else {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这个编码器只接 NV12、P010 或 RGBA8 的输入")
            .with("descriptor", request.input.describe());
    }
    if (Status valid = validateEncoderConfig(config); !valid) {
        return std::move(valid).error();
    }
    return config;
}

}  // namespace

Result<std::unique_ptr<MppVideoEncoding>> MppVideoEncoding::create(
    const HevcEncoderConfig& config, ImageDescriptor input,
    std::shared_ptr<ResourceAccess> hostAccess,
    std::shared_ptr<interop::dmabuf::ImageSource> source) {
    const bool hostInput = config.input == EncoderInput::hostNv12 ||
        config.input == EncoderInput::hostP010;
    if (hostInput && hostAccess == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "主机输入需要一个 ResourceAccess 来映射那一帧");
    }
    if (!hostInput && source == nullptr) {
        // 没有 ImageSource 就无从把描述符换成原生 `Image`。如实拒绝，而不是退回
        // 一条经主机的路——那会让一次零拷贝导出悄悄慢一倍。
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "DMA-BUF 输入需要一个 ImageSource");
    }
    auto encoder = HevcEncoder::create(config);
    if (!encoder) return std::move(encoder).error();
    const bool tenBit = config.input == EncoderInput::hostP010;
    std::unique_ptr<MppVideoEncoding> made{new MppVideoEncoding{
        std::move(encoder).value(), std::move(input), std::move(hostAccess),
        std::move(source)}};
    made->tenBit_ = tenBit;
    made->worker_ = std::thread([self = made.get()] { self->work(); });
    return made;
}

Result<ImageDescriptor> MppVideoEncoding::acceptedInputFormat() const {
    return input_;
}

Result<EncodedAccessUnit> MppVideoEncoding::encodeOne(const TimedPicture& frame,
                                                      bool last) {
    if (!frame.image.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "提交的帧没有有效的面");
    }
    // 持有句柄不等于可以读。
    if (Status ready = frame.image.ready().wait(); !ready) {
        return std::move(ready).error();
    }
    if (source_ != nullptr) {
        if (frame.image.domain() != interop::dmabuf::kDmaBufDomain) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "这个编码器配的是 DMA-BUF 输入")
                .with("domain", std::string{frame.image.domain().name()});
        }
        auto image = source_->imageFor(frame.image.lease().descriptor());
        if (!image) return std::move(image).error();
        return encoder_->encodeDmaBuf(image.value(), frame.presentationTime,
                                      frame.duration, last);
    }
    if (frame.image.domain() != domains::host) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "这个编码器配的是主机输入")
            .with("domain", std::string{frame.image.domain().name()});
    }
    auto view = hostAccess_->mapRead(frame.image);
    if (!view) return std::move(view).error();
    // NV12 是**两个平面**。只取第 0 个平面再按宽高推色度的位置，会在带 padding
    // 的池上错位——`MappedImageView` 把平面分开列出来正是为了这一点。
    auto luma = view.value()->plane(0U);
    if (!luma) return std::move(luma).error();
    auto chroma = view.value()->plane(1U);
    if (!chroma) return std::move(chroma).error();
    if (tenBit_) {
        // P010 的两个平面也是 uint16，行跨度按字节声明。**不要**把它塞进
        // `HostNv12Frame`：那一份的指针是 uint8、行跨度按样本算，混用会让色度
        // 平面整段错位而不报错。
        HostP010EncodeFrame host;
        host.width = frame.image.descriptor().width;
        host.height = frame.image.descriptor().height;
        host.luma = reinterpret_cast<const std::uint16_t*>(luma.value().data);
        host.chroma = reinterpret_cast<const std::uint16_t*>(chroma.value().data);
        host.lumaRowStrideBytes = luma.value().rowStride;
        host.chromaRowStrideBytes = chroma.value().rowStride;
        return encoder_->encodeHostP010(host, frame.presentationTime,
                                        frame.duration, last);
    }
    HostNv12Frame host;
    host.width = frame.image.descriptor().width;
    host.height = frame.image.descriptor().height;
    host.luma = luma.value().data;
    host.chroma = chroma.value().data;
    host.lumaRowStride = luma.value().rowStride;
    host.chromaRowStride = chroma.value().rowStride;
    return encoder_->encodeHost(host, frame.presentationTime, frame.duration,
                                last);
}

MppVideoEncoding::~MppVideoEncoding() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        queued_.clear();
    }
    changed_.notify_all();
    if (worker_.joinable()) worker_.join();
}

std::size_t MppVideoEncoding::pendingCount() const noexcept {
    std::lock_guard lock(mutex_);
    return outstanding_;
}

void MppVideoEncoding::work() {
    std::unique_lock lock(mutex_);
    for (;;) {
        changed_.wait(lock, [this] { return stopping_ || !queued_.empty(); });
        if (stopping_) return;
        TimedPicture frame = std::move(queued_.front());
        queued_.pop_front();
        active_ = true;
        lock.unlock();
        auto unit = encodeOne(frame, false);
        // 设备已完成才能释放输入 lease。
        frame = {};
        lock.lock();
        active_ = false;
        if (!unit) {
            failure_ = std::move(unit).error();
            queued_.clear();
            changed_.notify_all();
            return;
        }
        EncodedSample sample;
        sample.data = std::move(unit.value().data);
        sample.presentationTime = unit.value().presentationTime;
        // FIXQP 无 B 帧，保持原来的 DTS/PTS 与参数集。
        sample.decodeTime = unit.value().presentationTime;
        sample.duration = unit.value().duration;
        sample.keyframe = unit.value().keyframe;
        sample.decoderConfiguration = unit.value().configuration;
        ready_.push_back(std::move(sample));
        changed_.notify_all();
    }
}

Result<SubmitOutcome> MppVideoEncoding::submit(TimedPicture frame) {
    std::lock_guard lock(mutex_);
    if (failure_) return *failure_;
    if (finished_) return makeError(domain::platform, ErrorCode::notReady,
                                   "已经排空，不再接收新帧");
    if (!frame.image.valid()) return makeError(domain::platform, ErrorCode::invalidArgument,
                                              "提交的帧没有有效的面");
    if (outstanding_ >= kMaxPending) return SubmitOutcome::wouldBlock;
    queued_.push_back(std::move(frame));
    ++outstanding_;
    changed_.notify_all();
    return SubmitOutcome::accepted;
}

Result<ReceiveOutcome> MppVideoEncoding::receive(EncodedSample* output) {
    if (!output) return makeError(domain::platform, ErrorCode::invalidArgument,
                                  "receive 需要一个可写的目标");
    std::unique_lock lock(mutex_);
    // 满队列时等待一个 credit，避免 session 的有限排空重试预算被忙轮询耗尽。
    if (outstanding_ >= kMaxPending)
        changed_.wait(lock, [this] { return failure_ || !ready_.empty(); });
    if (failure_) return *failure_;
    if (ready_.empty())
        return finished_ ? ReceiveOutcome::endOfStream : ReceiveOutcome::notReady;
    *output = std::move(ready_.front());
    ready_.pop_front();
    --outstanding_;
    return ReceiveOutcome::produced;
}

Status MppVideoEncoding::drain() {
    std::unique_lock lock(mutex_);
    finished_ = true;
    changed_.wait(lock, [this] { return failure_ || (queued_.empty() && !active_); });
    if (failure_) return *failure_;
    return success();
}

bool MppVideoEncoderFactory::supports(
    const VideoEncoderRequest& request) const {
    auto config = configFor(request);
    if (!config) return false;
    // **与 `open()` 一致。** 只看配置能不能解析的话，一个缺 ImageSource 的工厂会
    // 对 DMA-BUF 的请求说"能"，然后第一帧才失败——那正是 `supports()` 要避免的。
    if (config.value().input == EncoderInput::hostP010) {
        // **10 bit 能不能编是量出来的**，见 `mppMain10EncoderAvailable`：
        // RK3588 上配了 Main10 也只交回 Main 8 bit，而在这里说"能"、到
        // `openEncoder` 再失败，正是这个协议禁止的答法。
        return hostAccess_ != nullptr && mppMain10EncoderAvailable();
    }
    if (config.value().input == EncoderInput::hostNv12) {
        return hostAccess_ != nullptr && mppEncoderAvailable();
    }
    return source_ != nullptr && mppEncoderAvailable();
}

Result<std::unique_ptr<VideoEncoding>> MppVideoEncoderFactory::open(
    const VideoEncoderRequest& request) {
    auto config = configFor(request);
    if (!config) return std::move(config).error();
    // **主机输入那一路不要把 `source_` 递进去。** 工厂上同时挂着 hostAccess 与
    // DMA-BUF 池是常态（板子上就是），而 `encodeOne` 是按"手里有没有 source"分
    // 路的——递进去之后一帧主机面会被当成 DMA-BUF 面，报出来是"这个编码器配的是
    // DMA-BUF 输入"，而配置里写的明明是 `hostNv12`。板子上第一次跑真素材就撞在
    // 这里。
    const bool hostInput = config.value().input == EncoderInput::hostNv12 ||
        config.value().input == EncoderInput::hostP010;
    auto encoder = MppVideoEncoding::create(
        config.value(), request.input, hostAccess_,
        hostInput ? nullptr : source_);
    if (!encoder) return std::move(encoder).error();
    return std::unique_ptr<VideoEncoding>{std::move(encoder).value().release()};
}

}  // namespace pano::platforms::rockchip
