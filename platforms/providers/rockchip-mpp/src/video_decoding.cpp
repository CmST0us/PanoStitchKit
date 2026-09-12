#include "pano/platforms/rockchip/video_decoding.hpp"

#include <cstring>
#include <string>
#include <utility>

#include "pano/containers/hevc/configuration.hpp"
#include "pano/interop/dmabuf/resource_pool.hpp"
#include "pano/platforms/host/resource_access.hpp"

namespace pano::platforms::rockchip {
namespace {

// 解码器交出来的帧转成队列要的形状。
//
// **两种载荷都原样搬过去**，不在这里挑：队列自己会检查"载荷与它的类型对不对"，
// 而那条检查是可见的（`rejectedCount()`）。在这里悄悄丢掉一种，配置与队列不是
// 一套时就只表现为"某些帧没出来"。
std::vector<platforms::video::QueuedDecodedFrame> toQueuedFrames(
    std::vector<DecodedFrame> frames) {
    std::vector<platforms::video::QueuedDecodedFrame> out;
    out.reserve(frames.size());
    for (DecodedFrame& frame : frames) {
        out.push_back(platforms::video::QueuedDecodedFrame{
            frame.presentationTime, frame.duration, std::move(frame.host),
            std::move(frame.native)});
    }
    return out;
}

}  // namespace

Result<std::unique_ptr<MppVideoDecoding>> MppVideoDecoding::create(
    const HevcDecoderConfig& config,
    std::shared_ptr<platforms::host::HostResourcePool> pool) {
    if (pool == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "解码器需要一个资源池来安置输出帧");
    }
    // 这个重载配的是主机池，所以只接 hostP010。要原生 DMA-BUF 输出就用另一个
    // 重载——**不要**因为调用方给错了池就悄悄换一种输出：那会让计划里记的域与
    // 实际不符，跨域的边随之算错。
    if (config.output != DecoderOutput::hostP010) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "配了主机池却要原生 DMA-BUF 输出；"
                         "那一路要传 AdoptedDmaBufTable");
    }
    auto decoder = HevcDecoder::create(config);
    if (!decoder) return std::move(decoder).error();
    return std::unique_ptr<MppVideoDecoding>{
        new MppVideoDecoding{std::move(decoder).value(), std::move(pool)}};
}

Result<std::unique_ptr<MppVideoDecoding>> MppVideoDecoding::create(
    const HevcDecoderConfig& config,
    std::shared_ptr<interop::dmabuf::AdoptedDmaBufTable> adoptions) {
    if (adoptions == nullptr) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "原生输出需要一张收养表来把解码器的缓冲登记成租约");
    }
    if (config.output == DecoderOutput::hostP010) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "配了收养表却要 hostP010 输出；那一路要传主机池");
    }
    auto decoder = HevcDecoder::create(config);
    if (!decoder) return std::move(decoder).error();
    return std::unique_ptr<MppVideoDecoding>{
        new MppVideoDecoding{std::move(decoder).value(), std::move(adoptions)}};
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
    queue_.push(toQueuedFrames(std::move(completed)));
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
    queue_.push(toQueuedFrames(std::move(completed)));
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
    // 输出域**由请求说**。没指定时给主机域：那是功能基线，任何机器上都能跑。
    //
    // **不要**因为调用方要别的域就悄悄给主机域——那会让计划里记的域与实际不符，
    // 跨域的边随之算错。
    DecoderOutput output = DecoderOutput::hostP010;
    if (request.outputDomain.valid() &&
        request.outputDomain != domains::host) {
        if (request.outputDomain != interop::dmabuf::kDmaBufDomain) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "只把帧解到主机域或 DMA-BUF 域")
                .with("requested", std::string{request.outputDomain.name()});
        }
        // **AFBC 而不是 NV15。** 两者都是 DMA-BUF，但 AFBC 是 MPP 在 10 bit 上
        // 的原生输出，少一次解压；NV15 要 MPP 自己转一遍。选 NV15 的理由只会是
        // "这块 GPU 没有 modifier 扩展"，而那是导入方的事实，不是这里能判断的
        // ——真需要时由请求带一个显式的偏好过来，而不是在这里猜。
        output = DecoderOutput::nativeAfbc;
    }
    auto record = containers::hevc::parseConfigurationRecord(
        request.configuration);
    if (!record) return std::move(record).error();
    auto sets = containers::hevc::extractParameterSets(record.value());
    if (!sets) return std::move(sets).error();

    HevcDecoderConfig config;
    config.parameterSets = std::move(sets).value();
    config.output = output;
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
    auto config = configFor(request);
    if (!config) return false;
    // **`supports()` 必须与 `open()` 一致。** 只看配置能不能解析的话，这个工厂会
    // 对一个它开不出来的请求说"能"——那正是 `supports()` 存在要避免的事（计划编译
    // 据此选中它，然后第一帧失败）。
    if (config.value().output != DecoderOutput::hostP010) {
        return adoptions_ != nullptr;
    }
    return pool_ != nullptr;
}

Result<std::unique_ptr<VideoDecoding>> MppVideoDecoderFactory::open(
    const VideoDecoderRequest& request) {
    auto config = configFor(request);
    if (!config) return std::move(config).error();
    if (config.value().output != DecoderOutput::hostP010) {
        if (adoptions_ == nullptr) {
            // 这台机器上没配 DMA-BUF 那条路。如实拒绝，不要退回主机域。
            return makeError(domain::platform, ErrorCode::unsupported,
                             "这个工厂没有收养表，出不了 DMA-BUF 域的帧");
        }
        auto decoder = MppVideoDecoding::create(config.value(), adoptions_);
        if (!decoder) return std::move(decoder).error();
        return std::unique_ptr<VideoDecoding>{
            std::move(decoder).value().release()};
    }
    auto decoder = MppVideoDecoding::create(config.value(), pool_);
    if (!decoder) return std::move(decoder).error();
    return std::unique_ptr<VideoDecoding>{std::move(decoder).value().release()};
}

}  // namespace pano::platforms::rockchip
