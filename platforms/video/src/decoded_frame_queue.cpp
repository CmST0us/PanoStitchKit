#include "pano/platforms/video/decoded_frame_queue.hpp"

#include <cstring>
#include <utility>

#include "pano/platforms/host/resource_access.hpp"

namespace pano::platforms::video {
namespace {

// 队列上限。满了返回 wouldBlock——那是背压信号，不是错误。
//
// 无界队列会把内存压力挪个地方并让死锁更难定位（`device_services.hpp` 的抬头
// 就写着这一条）。取 8 是因为硬件解码器的重排序窗口远小于它，而再大也只是多攒
// 几帧未被消费的 8K P010，每帧 60 MiB。
constexpr std::size_t kMaxPending = 8;

}  // namespace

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

bool DecodedFrameQueue::full() const noexcept {
    return ready_.size() >= kMaxPending;
}

void DecodedFrameQueue::push(std::vector<QueuedDecodedFrame> frames) {
    for (QueuedDecodedFrame& frame : frames) {
        // **载荷必须与这个队列的类型对上，而且恰有其一。** 不对上就丢掉并记一笔：
        // 收下它的话后面每一步都要为"这一帧其实是另一种"留一条分支，而真正的
        // 原因（解码器的输出配置与队列的构造方式不是一套）会被埋掉。
        if (surfaceDomain_.valid()) {
            if (!frame.surface.valid() || frame.surface.domain() != surfaceDomain_ || frame.host || frame.native) {
                ++rejected_;
            } else { ready_.push_back(std::move(frame)); }
            continue;
        }
        const bool wantsHost = pool_ != nullptr;
        const bool hasHost = frame.host != nullptr;
        const bool hasNative = frame.native != nullptr;
        if (hasHost == hasNative || hasHost != wantsHost || frame.surface.valid()) {
            ++rejected_;
            continue;
        }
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

Result<ImageDescriptor> DecodedFrameQueue::descriptorOf(
    const QueuedDecodedFrame& frame) const {
    if (frame.surface.valid()) return frame.surface.descriptor();
    if (frame.host != nullptr) {
        return p010Descriptor(frame.host->width, frame.host->height);
    }
    if (frame.native != nullptr) {
        // 原生帧的描述由那块缓冲说，不由这里推：格式、位深、可见尺寸都在
        // `Image` 里，`describeImage` 是唯一的翻译处。
        return interop::dmabuf::describeImage(*frame.native);
    }
    return makeError(domain::platform, ErrorCode::internalError,
                     "队列里有一帧两种载荷都为空");
}

Result<ImageSurface> DecodedFrameQueue::publish(
    const QueuedDecodedFrame& frame) {
    if (frame.surface.valid()) return frame.surface;
    if (frame.native != nullptr) return publishNative(frame);
    return publishHost(frame);
}

Result<ImageSurface> DecodedFrameQueue::publishNative(
    const QueuedDecodedFrame& frame) {
    if (adoptions_ == nullptr) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "原生输出却没有收养表，这一帧无法落在 DMA-BUF 域上");
    }
    auto descriptor = descriptorOf(frame);
    if (!descriptor) return std::move(descriptor).error();
    // **不拷一个字节。** 收养做的是登记：给这块外来缓冲一个 AllocationID 与
    // generation，让租约那套规则管住它；`Image::lease` 负责让它活着。
    auto lease = adoptions_->adopt(*frame.native);
    if (!lease) return std::move(lease).error();
    // 解码器交出帧时那块内存已经可读——MPP 的 `mpp_frame` 出队即完成。所以这里
    // 的"立即就绪"是**真的**；改成异步取帧的那天必须换成真正的完成信号。
    auto published = std::move(lease).value().publish(Completion{});
    if (!published) return std::move(published).error();
    return ImageSurface{descriptor.value(), std::move(published).value()};
}

Result<ImageSurface> DecodedFrameQueue::publishHost(
    const QueuedDecodedFrame& frame) {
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

    const QueuedDecodedFrame& frame = ready_.front();
    auto described = descriptorOf(frame);
    if (!described) return std::move(described).error();
    format_ = std::move(described).value();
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

}  // namespace pano::platforms::video
