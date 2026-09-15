#include "pano/platforms/apple/video_codec.hpp"

#include <cstring>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <system_error>
#include <string>
#include <utility>

#include "pano/containers/hevc/configuration.hpp"

namespace pano::platforms::apple {
namespace {

// 编码输出的队列上限。理由与解码侧相同：无界队列只是把内存压力挪个地方。
// 编码样本比解码帧小得多，所以这里给得宽一些。
constexpr std::size_t kMaxPendingSamples = 16;

// 把请求翻译成解码器配置。**不认识的 codec 如实拒绝**，不去猜。
Result<HevcDecoderConfig> decoderConfigFor(const VideoDecoderRequest& request, ResourceDomainID domain) {
    if (request.codec != "hevc") {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这个 provider 只解 HEVC：" + request.codec);
    }
    // The factory domain must agree with the frozen execution plan.
    if (request.outputDomain.valid() && request.outputDomain != domain) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "解码请求的输出域与工厂不匹配")
            .with("requested", std::string{request.outputDomain.name()});
    }
    auto record =
        containers::hevc::parseConfigurationRecord(request.configuration);
    if (!record) return std::move(record).error();
    auto sets = containers::hevc::extractParameterSets(record.value());
    if (!sets) return std::move(sets).error();

    HevcDecoderConfig config;
    config.parameterSets = std::move(sets).value();
    // 附件不完整时用它补齐。**必须显式给**——默认 BT.709 会把"调用方没想清楚"
    // 变成一个看起来正常的结果。产品链上这一路是 BT.2020 / PQ 的 P010。
    config.color.primaries = ColorSpec::Primaries::bt2020;
    config.color.transfer = ColorSpec::Transfer::pq;
    config.color.matrix = ColorSpec::Matrix::bt2020Ncl;
    config.color.range = ColorSpec::Range::limited;
    config.requireHardware = true;
    config.retainNative = domain != domains::host;
    // 参数集能解析不等于能解码：4:2:0 Main10 之外的东西要在这里就被拒绝，
    // 而不是等到第一帧。这层校验是纯函数，非 Apple 机器上也给同样的答案。
    if (Status ok = validateDecoderConfig(config); !ok) {
        return std::move(ok).error();
    }
    return config;
}

// 编码器要的是 P010：yuv420SemiPlanar、unorm16 容器里的 10 bit。
bool isHostP010(const ImageDescriptor& descriptor) {
    return descriptor.channels == ChannelOrder::yuv420SemiPlanar &&
        descriptor.sample == SampleType::unorm16 &&
        descriptor.bitsPerSample == 10 && descriptor.width % 2U == 0U &&
        descriptor.height % 2U == 0U && descriptor.width > 0U &&
        descriptor.height > 0U;
}

Result<HevcEncoderConfig> encoderConfigFor(const VideoEncoderRequest& request, const AppleEncoderPolicy& policy) {
    if (request.codec != "hevc") {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这个 provider 只编 HEVC：" + request.codec);
    }
    if (!isHostP010(request.input)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这个 provider 只接 10 bit 4:2:0 半平面输入");
    }
    HevcEncoderConfig config;
    config.width = request.input.width;
    config.height = request.input.height;
    config.averageBitrate = request.averageBitrate;
    if (request.keyframeInterval != 0U) {
        config.keyframeInterval = request.keyframeInterval;
    }
    if (request.frameRateNumerator != 0U &&
        request.frameRateDenominator != 0U) {
        config.frameRateNumerator = request.frameRateNumerator;
        config.frameRateDenominator = request.frameRateDenominator;
    }
    config.color = request.input.color;
    config.requireHardware = request.requireHardware;
    config.realTime = policy.realTime;
    config.prioritizeSpeedOverQuality = policy.prioritizeSpeedOverQuality;
    config.quality = policy.quality;
    // 配置是否可用是**纯函数**，不碰 VideoToolbox——所以 supports() 在任何机器
    // 上都给同样的答案，而不是"这台机器上能开起来吗"。
    if (Status ok = validateEncoderConfig(config); !ok) {
        return std::move(ok).error();
    }
    return config;
}

// 解码器交出来的帧转成队列要的形状。
std::vector<platforms::video::HostDecodedFrame> toHostFrames(
    std::vector<DecodedFrame> frames) {
    std::vector<platforms::video::HostDecodedFrame> out;
    out.reserve(frames.size());
    for (DecodedFrame& frame : frames) {
        out.push_back(platforms::video::HostDecodedFrame{
            frame.presentationTime, frame.duration, std::move(frame.host)});
    }
    return out;
}

}  // namespace

Result<std::unique_ptr<AppleVideoDecoding>> AppleVideoDecoding::create(
    const HevcDecoderConfig& config,
    std::shared_ptr<platforms::host::HostResourcePool> pool) {
    if (pool == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "解码器需要一个资源池来安置输出帧");
    }
    if (config.retainNative) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "Native decode requires createNative and an image importer");
    }
    auto decoder = HevcDecoder::create(config);
    if (!decoder) return std::move(decoder).error();
    return std::unique_ptr<AppleVideoDecoding>{
        new AppleVideoDecoding{std::move(decoder).value(), std::move(pool)}};
}

Result<std::unique_ptr<AppleVideoDecoding>> AppleVideoDecoding::createNative(
    const HevcDecoderConfig& config, ResourceDomainID domain, NativeImageImporter importer) {
    if (!domain.valid() || domain == domains::host || !importer || !config.retainNative) {
        return makeError(domain::platform, ErrorCode::invalidArgument, "Native decode requires an importer and domain");
    }
    auto decoder = HevcDecoder::create(config);
    if (!decoder) return std::move(decoder).error();
    return std::unique_ptr<AppleVideoDecoding>{new AppleVideoDecoding{
        std::move(decoder).value(), domain, std::move(importer)}};
}

Status AppleVideoDecoding::enqueue(std::vector<DecodedFrame> frames) {
    if (!importer_) { queue_.push(toHostFrames(std::move(frames))); return success(); }
    std::vector<platforms::video::QueuedDecodedFrame> converted;
    for (const auto& frame : frames) {
        auto image = importer_(frame);
        if (!image) return std::move(image).error();
        platforms::video::QueuedDecodedFrame item;
        item.presentationTime = frame.presentationTime;
        item.duration = frame.duration;
        item.surface = std::move(image).value();
        converted.push_back(std::move(item));
    }
    const auto rejectedBefore = queue_.rejectedCount();
    queue_.push(std::move(converted));
    if (queue_.rejectedCount() != rejectedBefore) return makeError(domain::platform, ErrorCode::incompatibleSurface, "Native decoder queue rejected an image");
    return success();
}

Result<SubmitOutcome> AppleVideoDecoding::submit(EncodedSample sample) {
    if (draining_) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "已经开始排空，不再接收新样本");
    }
    // **先看队列再解码。** 反过来的话这一次解出来的帧仍然要进队列，
    // wouldBlock 就成了谎话——调用方以为没被接收，其实已经解了。
    if (queue_.full()) return SubmitOutcome::wouldBlock;

    std::vector<DecodedFrame> completed;
    if (Status ok =
            decoder_->decode(sample.data, sample.presentationTime,
                             sample.decodeTime, sample.duration, completed);
        !ok) {
        return std::move(ok).error();
    }
    if (Status ok = enqueue(std::move(completed)); !ok) return std::move(ok).error();
    return SubmitOutcome::accepted;
}

Result<ReceiveOutcome> AppleVideoDecoding::receive(DecodedPicture* output) {
    return queue_.receive(output);
}

Status AppleVideoDecoding::drain() {
    if (queue_.finished()) return success();
    draining_ = true;
    std::vector<DecodedFrame> completed;
    if (Status ok = decoder_->finish(completed); !ok) return ok;
    if (Status ok = enqueue(std::move(completed)); !ok) return std::move(ok).error();
    queue_.markFinished();
    return success();
}

Status AppleVideoDecoding::flush() {
    queue_.reset();
    draining_ = false;
    return success();
}

Result<ImageDescriptor> AppleVideoDecoding::currentFormat() const {
    return queue_.currentFormat();
}

bool AppleVideoDecoderFactory::supports(
    const VideoDecoderRequest& request) const {
    return decoderConfigFor(request, domain_).hasValue();
}

Result<std::unique_ptr<VideoDecoding>> AppleVideoDecoderFactory::open(
    const VideoDecoderRequest& request) {
    auto config = decoderConfigFor(request, domain_);
    if (!config) return std::move(config).error();
    auto decoder = importer_ ? AppleVideoDecoding::createNative(config.value(), domain_, importer_)
                             : AppleVideoDecoding::create(config.value(), pool_);
    if (!decoder) return std::move(decoder).error();
    return std::unique_ptr<VideoDecoding>{std::move(decoder).value().release()};
}

Result<std::unique_ptr<AppleVideoEncoding>> AppleVideoEncoding::create(
    const HevcEncoderConfig& config, std::shared_ptr<ResourceAccess> access,
    ResourceDomainID domain, NativeImageExporter exporter) {
    if ((access == nullptr && !exporter) || !domain.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "编码器需要一个资源域和它的访问器来读输入帧");
    }
    auto encoder = HevcEncoder::create(config);
    if (!encoder) return std::move(encoder).error();

    ImageDescriptor input;
    input.width = config.width;
    input.height = config.height;
    input.sample = SampleType::unorm16;
    input.channels = ChannelOrder::yuv420SemiPlanar;
    input.bitsPerSample = 10;
    input.validRegion = Rect{0, 0, config.width, config.height};
    input.color = config.color;
    try {
        return std::unique_ptr<AppleVideoEncoding>{
            new AppleVideoEncoding{std::move(encoder).value(), std::move(access),
                                   domain, input, std::move(exporter)}};
    } catch (const std::system_error& error) {
        return makeError(domain::platform, ErrorCode::internalError,
                         "Cannot start native encoder submission worker: " + std::string(error.what()));
    }
}

// The worker exclusively submits native frames. The caller may drain VT only
// after collect() reports idle, so drained sample batches retain their order.
struct AppleVideoEncoding::NativeSubmission {
    struct Job { std::shared_ptr<void> frame; MediaTime pts, duration; };
    HevcEncoder& encoder;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Job> jobs;
    std::vector<containers::hevc::Sample> completed;
    std::optional<Error> error;
    bool active = false, stopping = false;
    std::thread worker;

    explicit NativeSubmission(HevcEncoder& value) : encoder(value), worker([this] { run(); }) {}
    ~NativeSubmission() {
        { std::lock_guard lock(mutex); stopping = true; jobs.clear(); }
        changed.notify_all();
        worker.join();
    }
    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return stopping || !jobs.empty(); });
                if (stopping) return;
                job = std::move(jobs.front()); jobs.pop_front(); active = true;
            }
            std::vector<containers::hevc::Sample> output;
            auto status = encoder.encodeNative(std::move(job.frame), job.pts, job.duration, output);
            {
                std::lock_guard lock(mutex);
                for (auto& sample : output) completed.push_back(std::move(sample));
                if (!status) { error = std::move(status).error(); jobs.clear(); }
                active = false;
            }
            changed.notify_all();
        }
    }
    Status push(Job job) {
        std::lock_guard lock(mutex);
        if (error) return *error;
        // submit() reserves from the shared 16-frame nativePending_ window;
        // queued, active, VT-in-flight and unconsumed outputs share that bound.
        jobs.push_back(std::move(job));
        changed.notify_one();
        return success();
    }
    Result<bool> collect(std::deque<containers::hevc::Sample>& out, bool wait = false) {
        std::unique_lock lock(mutex);
        if (wait) changed.wait(lock, [&] { return !active && jobs.empty(); });
        if (error) return *error;
        for (auto& sample : completed) out.push_back(std::move(sample));
        completed.clear();
        return !active && jobs.empty();
    }
};

AppleVideoEncoding::AppleVideoEncoding(std::unique_ptr<HevcEncoder> encoder,
    std::shared_ptr<ResourceAccess> access, ResourceDomainID domain,
    ImageDescriptor input, NativeImageExporter exporter)
    : encoder_(std::move(encoder)), access_(std::move(access)), domain_(domain),
      input_(input), exporter_(std::move(exporter)) {
    if (exporter_) submission_ = std::make_unique<NativeSubmission>(*encoder_);
}
AppleVideoEncoding::~AppleVideoEncoding() = default;

Result<ImageDescriptor> AppleVideoEncoding::acceptedInputFormat() const {
    return input_;
}

Result<SubmitOutcome> AppleVideoEncoding::submit(TimedPicture picture) {
    if (submission_) {
        auto collected = submission_->collect(ready_);
        if (!collected) return std::move(collected).error();
    }
    if (draining_) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "已经开始排空，不再接收新帧");
    }
    // **先看队列再编码**，理由与解码侧逐字相同。
    if (ready_.size() >= kMaxPendingSamples ||
        (exporter_ && nativePending_ >= kMaxPendingSamples)) return SubmitOutcome::wouldBlock;

    const ImageSurface& frame = picture.image;
    if (!frame.valid() || frame.domain() != domain_) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "输入帧无效或不在本编码器的资源域上");
    }
    // 尺寸与格式必须与开这一路时声明的一致。编码器改不了分辨率——中途换一个
    // 尺寸不会报错，只会让这一段的码流与 hvcC 对不上。
    if (frame.descriptor().width != input_.width ||
        frame.descriptor().height != input_.height ||
        !isHostP010(frame.descriptor())) {
        return makeError(domain::platform, ErrorCode::incompatibleSurface,
                         "输入帧的尺寸或格式与这一路编码器声明的不一致");
    }
    // 持有句柄不等于可以读。
    if (Status ready = frame.ready().wait(); !ready) {
        return std::move(ready).error();
    }

    std::vector<containers::hevc::Sample> completed;
    if (exporter_) {
        auto native = exporter_(frame);
        if (!native) return std::move(native).error();
        if (!picture.presentationTime.valid() || !picture.duration.valid() || picture.duration.value() <= 0)
            return makeError(domain::platform, ErrorCode::invalidArgument, "Invalid native encoding time");
        if (auto status = submission_->push({std::move(native).value(), picture.presentationTime,
                                            picture.duration}); !status) return std::move(status).error();
    } else {
        auto view = access_->mapRead(frame);
        if (!view) return std::move(view).error();
        if (view.value()->planeCount() < 2U) {
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "P010 要两个平面");
        }
        auto luma = view.value()->plane(0U);
        if (!luma) return std::move(luma).error();
        auto chroma = view.value()->plane(1U);
        if (!chroma) return std::move(chroma).error();

        // `ConstPlaneView::data` 的范围必须覆盖到最后一行的行尾，`validate()` 据此
        // 在碰内存之前就拦下越界。**用行跨度算，不用宽度**：两者可以不等。
        ConstP010Image image;
        image.width = input_.width;
        image.height = input_.height;
        image.luma.rowStrideBytes = luma.value().rowStride;
        image.luma.data = std::span<const std::uint16_t>{
            reinterpret_cast<const std::uint16_t*>(luma.value().data),
            luma.value().rowStride / sizeof(std::uint16_t) * input_.height};
        image.chroma.rowStrideBytes = chroma.value().rowStride;
        image.chroma.data = std::span<const std::uint16_t>{
            reinterpret_cast<const std::uint16_t*>(chroma.value().data),
            chroma.value().rowStride / sizeof(std::uint16_t) * (input_.height / 2U)};
        if (Status ok = image.validate(); !ok) return std::move(ok).error();

        if (Status ok = encoder_->encode(image, picture.presentationTime,
                                         picture.duration, completed);
            !ok) {
            return std::move(ok).error();
        }
    }
    for (containers::hevc::Sample& sample : completed) {
        ready_.push_back(std::move(sample));
    }
    if (exporter_) ++nativePending_;
    return SubmitOutcome::accepted;
}

Result<ReceiveOutcome> AppleVideoEncoding::receive(EncodedSample* output) {
    if (output == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "receive 需要一个可写的目标");
    }
    bool submissionIdle = true;
    if (submission_) {
        auto collected = submission_->collect(ready_);
        if (!collected) return std::move(collected).error();
        submissionIdle = collected.value();
    }
    if (exporter_ && submissionIdle && ready_.empty() && !draining_) {
        // Native callbacks can complete while stitching the next frame. Poll
        // them even when submit is backpressured, otherwise credit never returns.
        std::vector<containers::hevc::Sample> completed;
        if (auto status = encoder_->drain(completed); !status) return std::move(status).error();
        for (auto& sample : completed) ready_.push_back(std::move(sample));
    }
    if (ready_.empty()) {
        // 排空完且队列空了才是 endOfStream。没排空就只是"暂时没有"。
        return draining_ ? ReceiveOutcome::endOfStream
                         : ReceiveOutcome::notReady;
    }
    containers::hevc::Sample sample = std::move(ready_.front());
    ready_.pop_front();
    if (exporter_ && nativePending_ != 0U) --nativePending_;
    output->data = std::move(sample.data);
    output->presentationTime = sample.presentationTime;
    output->decodeTime = sample.decodeTime;
    output->duration = sample.duration;
    output->keyframe = sample.keyframe;
    // **hvcC 随样本走。** 只有同步帧上有，所以这里照搬 optional 而不是
    // "没有就给个空 vector"——后者是坏数据，不是"没有"。
    output->decoderConfiguration = std::move(sample.decoderConfigurationRecord);
    return ReceiveOutcome::produced;
}

Status AppleVideoEncoding::drain() {
    if (submission_) {
        auto collected = submission_->collect(ready_, true);
        if (!collected) return std::move(collected).error();
    }
    if (draining_) return success();
    draining_ = true;
    std::vector<containers::hevc::Sample> completed;
    if (Status ok = encoder_->finish(completed); !ok) return ok;
    for (containers::hevc::Sample& sample : completed) {
        ready_.push_back(std::move(sample));
    }
    return success();
}

bool AppleVideoEncoderFactory::supports(
    const VideoEncoderRequest& request) const {
    if (request.inputDomain.valid() && request.inputDomain != domain_) {
        return false;
    }
    return encoderConfigFor(request, policy_).hasValue();
}

Result<std::unique_ptr<VideoEncoding>> AppleVideoEncoderFactory::open(
    const VideoEncoderRequest& request) {
    if (request.inputDomain.valid() && request.inputDomain != domain_) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "这个编码器只从自己的资源域读帧")
            .with("requested", std::string{request.inputDomain.name()});
    }
    auto config = encoderConfigFor(request, policy_);
    if (!config) return std::move(config).error();
    auto encoder = AppleVideoEncoding::create(config.value(), access_, domain_, exporter_);
    if (!encoder) return std::move(encoder).error();
    return std::unique_ptr<VideoEncoding>{std::move(encoder).value().release()};
}

}  // namespace pano::platforms::apple
