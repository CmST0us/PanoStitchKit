#include "pano/platforms/rockchip/video_decoding.hpp"

#include <cstring>
#include <string>
#include <utility>

#include "pano/containers/hevc/configuration.hpp"
#include "pano/platforms/host/resource_access.hpp"

namespace pano::platforms::rockchip {
namespace {

// 解码器交出来的帧转成队列要的形状。hostP010 配置下 `native` 恒为空，
// 这一步只是把三个字段搬过去。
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
    queue_.push(toHostFrames(std::move(completed)));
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
    queue_.push(toHostFrames(std::move(completed)));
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
