#include "pano/platforms/rockchip/video_decoding.hpp"

#include <cstring>
#include <string>
#include <utility>

#include "pano/containers/hevc/configuration.hpp"
#include "pano/platforms/host/resource_access.hpp"

namespace pano::platforms::rockchip {
namespace {

// 队列上限。满了返回 wouldBlock——那是背压信号，不是错误。
//
// 无界队列会把内存压力挪个地方并让死锁更难定位（`device_services.hpp` 的抬头
// 就写着这一条）。取 8 是因为 MPP 的重排序窗口远小于它，而再大也只是多攒几帧
// 未被消费的 8K P010，每帧 60 MiB。
constexpr std::size_t kMaxPending = 8;

ImageDescriptor p010Descriptor(std::uint32_t width, std::uint32_t height) {
    ImageDescriptor descriptor;
    descriptor.width = width;
    descriptor.height = height;
    descriptor.sample = SampleType::unorm16;
    descriptor.channels = ChannelOrder::yuv420SemiPlanar;
    descriptor.bitsPerSample = 10;
    descriptor.hasAlpha = false;
    descriptor.validRegion = Rect{0, 0, width, height};
    // P010 是 BT.2020 / PQ 的 limited range —— **显式写出来**。
    // 让它保持 unspecified 会让下游的转换各自猜，而猜错不会报错。
    descriptor.color.primaries = ColorSpec::Primaries::bt2020;
    descriptor.color.transfer = ColorSpec::Transfer::pq;
    descriptor.color.matrix = ColorSpec::Matrix::bt2020Ncl;
    descriptor.color.range = ColorSpec::Range::limited;
    return descriptor;
}

}  // namespace

Result<std::unique_ptr<MppVideoDecoding>> MppVideoDecoding::create(
    const HevcDecoderConfig& config,
    std::shared_ptr<platforms::host::HostResourcePool> pool) {
    if (pool == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "解码器需要一个资源池来安置输出帧");
    }
    // 这一版只接 hostP010。原生 DMA-BUF 输出要一个 DMA-BUF 资源域，还没有——
    // **如实拒绝**，不要摆一个声明了却没实现的路径。
    if (config.output != DecoderOutput::hostP010) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这一版的 VideoDecoding 适配只接 hostP010 输出；"
                         "原生 DMA-BUF 输出需要一个 DMA-BUF 资源域");
    }
    auto decoder = HevcDecoder::create(config);
    if (!decoder) return std::move(decoder).error();
    return std::unique_ptr<MppVideoDecoding>{
        new MppVideoDecoding{std::move(decoder).value(), std::move(pool)}};
}

bool DecodedFrameQueue::full() const noexcept {
    return ready_.size() >= kMaxPending;
}

void DecodedFrameQueue::push(std::vector<DecodedFrame> frames) {
    for (DecodedFrame& frame : frames) {
        ready_.push_back(std::move(frame));
    }
}

void DecodedFrameQueue::reset() noexcept {
    // seek：丢掉队列。**已经交出去的面不受影响**——它们由租约管着，
    // 这里丢的只是本对象还攥着的那些。
    ready_.clear();
    finished_ = false;
    // 新的 epoch：下一次 receive 要重新宣告格式。不重置的话 seek 到另一段
    // 分辨率不同的流时，第一帧会被当成"格式没变"直接交出去。
    announced_ = ImageDescriptor{};
}

Result<ImageDescriptor> DecodedFrameQueue::currentFormat() const {
    if (!format_.valid()) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "还没有解出任何一帧，格式未知");
    }
    return format_;
}

Result<ImageSurface> DecodedFrameQueue::publish(const DecodedFrame& frame) {
    if (frame.host == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "hostP010 配置却拿到一帧没有主机存储的输出");
    }
    const ImageDescriptor descriptor =
        p010Descriptor(frame.host->width, frame.host->height);
    auto lease = pool_->acquireImage(descriptor);
    if (!lease) return std::move(lease).error();

    platforms::host::HostResourceAccess access{pool_};
    auto view = access.mapOutput(lease.value(), descriptor);
    if (!view) return std::move(view).error();
    auto luma = view.value()->plane(0U);
    if (!luma) return std::move(luma).error();
    auto chroma = view.value()->plane(1U);
    if (!chroma) return std::move(chroma).error();

    // **逐行拷。**
    //
    // 说清楚：在**当前**的主机池下，这与一次整块 memcpy 语义完全相同——池的
    // 行跨度总是紧密排列，`P010Buffer` 也是。把它换成整块 memcpy 的变异因此
    // 是一个**等价变异**，没有任何输入能区分两者，不是测试漏了。
    //
    // 仍然写成逐行，是因为两者相等是那个池的实现细节而不是契约：
    // `MappedImageView::Plane` 把 rowStride 与 width 分开列出来，正是因为它们
    // 可以不等。哪天池为了对齐加了 padding，整块 memcpy 会整幅错位而不报错。
    const std::size_t lumaRowBytes =
        static_cast<std::size_t>(descriptor.width) * sizeof(std::uint16_t);
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::memcpy(luma.value().data + row * luma.value().rowStride,
                    frame.host->luma.data() +
                        static_cast<std::size_t>(row) * descriptor.width,
                    lumaRowBytes);
    }
    for (std::uint32_t row = 0; row < chroma.value().height; ++row) {
        std::memcpy(chroma.value().data + row * chroma.value().rowStride,
                    frame.host->chroma.data() +
                        static_cast<std::size_t>(row) * descriptor.width,
                    lumaRowBytes);
    }
    view.value().reset();

    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor, std::move(published).value()};
}

Result<ReceiveOutcome> DecodedFrameQueue::receive(DecodedPicture* output) {
    if (output == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "receive 需要一个可写的目标");
    }
    if (ready_.empty()) {
        // 排空完且队列空了才是 endOfStream。没排空就只是"暂时没有"。
        return finished_ ? ReceiveOutcome::endOfStream
                         : ReceiveOutcome::notReady;
    }

    const DecodedFrame& frame = ready_.front();
    if (frame.host == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "hostP010 配置却拿到一帧没有主机存储的输出");
    }
    format_ = p010Descriptor(frame.host->width, frame.host->height);
    // 格式变了要先说一声，**这一帧留在队列里**：调用方重新准备好下游之后
    // 再来取。直接把新尺寸交出去就等于让它塞进旧池。
    if (!(format_ == announced_)) {
        announced_ = format_;
        return ReceiveOutcome::formatChanged;
    }

    auto surface = publish(frame);
    if (!surface) return std::move(surface).error();
    output->image = std::move(surface).value();
    // **时间随帧走。** 解码器手里有它，交出去时丢了的话下游就配不起对。
    output->presentationTime = frame.presentationTime;
    output->duration = frame.duration;
    ready_.pop_front();
    return ReceiveOutcome::produced;
}

Result<SubmitOutcome> MppVideoDecoding::submit(EncodedSample sample) {
    if (draining_) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "已经开始排空，不再接收新样本");
    }
    // **先看队列再解码。** 反过来的话这一次解出来的帧仍然要进队列，
    // wouldBlock 就成了谎话——调用方以为没被接收，其实已经解了。
    if (queue_.full()) return SubmitOutcome::wouldBlock;

    std::vector<DecodedFrame> completed;
    if (Status ok = decoder_->decode(sample.data, sample.presentationTime,
                                     sample.duration, sample.keyframe,
                                     completed);
        !ok) {
        return std::move(ok).error();
    }
    queue_.push(std::move(completed));
    return SubmitOutcome::accepted;
}

Result<ReceiveOutcome> MppVideoDecoding::receive(DecodedPicture* output) {
    return queue_.receive(output);
}

Status MppVideoDecoding::drain() {
    if (queue_.finished()) return success();
    draining_ = true;
    std::vector<DecodedFrame> completed;
    if (Status ok = decoder_->finish(completed); !ok) return ok;
    queue_.push(std::move(completed));
    queue_.markFinished();
    return success();
}

Status MppVideoDecoding::flush() {
    queue_.reset();
    draining_ = false;
    return success();
}

Result<ImageDescriptor> MppVideoDecoding::currentFormat() const {
    return queue_.currentFormat();
}

namespace {

// 把请求翻译成解码器配置。**不认识的 codec 如实拒绝**，不去猜。
Result<HevcDecoderConfig> configFor(const VideoDecoderRequest& request) {
    if (request.codec != "hevc") {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这个 provider 只解 HEVC：" + request.codec);
    }
    // 这一版只出 hostP010，所以只接受主机域。原生 DMA-BUF 输出要一个
    // DMA-BUF 资源域，还没有——**不要**因为调用方要别的域就悄悄给主机域，
    // 那会让计划里记的域与实际不符，跨域的边随之算错。
    if (request.outputDomain.valid() && request.outputDomain != domains::host) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这一版只把帧解到主机域")
            .with("requested", std::string{request.outputDomain.name()});
    }
    auto record = containers::hevc::parseConfigurationRecord(
        request.configuration);
    if (!record) return std::move(record).error();
    auto sets = containers::hevc::extractParameterSets(record.value());
    if (!sets) return std::move(sets).error();

    HevcDecoderConfig config;
    config.parameterSets = std::move(sets).value();
    config.output = DecoderOutput::hostP010;
    // 参数集能解析不等于能解码：4:2:0 Main10 之外的东西要在这里就被拒绝，
    // 而不是等到第一帧。这层校验是纯函数，没有 MPP 的机器上也给同样的答案。
    if (Status ok = validateDecoderConfig(config); !ok) {
        return std::move(ok).error();
    }
    return config;
}

}  // namespace

bool MppVideoDecoderFactory::supports(
    const VideoDecoderRequest& request) const {
    return configFor(request).hasValue();
}

Result<std::unique_ptr<VideoDecoding>> MppVideoDecoderFactory::open(
    const VideoDecoderRequest& request) {
    auto config = configFor(request);
    if (!config) return std::move(config).error();
    auto decoder = MppVideoDecoding::create(config.value(), pool_);
    if (!decoder) return std::move(decoder).error();
    return std::unique_ptr<VideoDecoding>{std::move(decoder).value().release()};
}

}  // namespace pano::platforms::rockchip
