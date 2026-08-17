#include "panostitchkit/hw_video_codec.hpp"

#include "hw_video_codec_validation.hpp"

namespace panostitchkit {
namespace {

Status unavailable() {
    return Status::error(
        ErrorCode::unsupported,
        "本次构建没有启用 FFmpeg 硬件编解码后端（缺少 libavcodec）");
}

}  // namespace

Result<std::vector<HwVideoCodecCapabilities>> queryHwVideoCodecBackends() {
    // 没有可用后端不是错误：调用方据此决定回退路径。
    return std::vector<HwVideoCodecCapabilities>{};
}

struct HwHevcEncoder::Impl {};
HwHevcEncoder::HwHevcEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
HwHevcEncoder::~HwHevcEncoder() = default;
HwHevcEncoder::HwHevcEncoder(HwHevcEncoder&&) noexcept = default;
HwHevcEncoder& HwHevcEncoder::operator=(HwHevcEncoder&&) noexcept = default;

Result<std::unique_ptr<HwHevcEncoder>> HwHevcEncoder::create(
    const HwHevcEncoderConfig& config) {
    const Status validated = internal::validateHwHevcEncoderConfig(config);
    if (!validated) return validated;
    return unavailable();
}

bool HwHevcEncoder::hardwareAccelerated() const noexcept { return false; }

HwVideoCodecBackend HwHevcEncoder::backend() const noexcept {
    return HwVideoCodecBackend::automatic;
}

std::string HwHevcEncoder::codecName() const { return {}; }

Status HwHevcEncoder::encode(const P010FrameView&,
                             std::vector<EncodedVideoSample>*) {
    return unavailable();
}

Status HwHevcEncoder::drain(std::vector<EncodedVideoSample>*) {
    return unavailable();
}

Status HwHevcEncoder::finish(std::vector<EncodedVideoSample>*) {
    return unavailable();
}

struct HwHevcDecoder::Impl {};
HwHevcDecoder::HwHevcDecoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
HwHevcDecoder::~HwHevcDecoder() = default;
HwHevcDecoder::HwHevcDecoder(HwHevcDecoder&&) noexcept = default;
HwHevcDecoder& HwHevcDecoder::operator=(HwHevcDecoder&&) noexcept = default;

Result<std::unique_ptr<HwHevcDecoder>> HwHevcDecoder::create(
    const HwHevcDecoderConfig& config) {
    const Status validated = internal::validateHwHevcDecoderConfig(config);
    if (!validated) return validated;
    return unavailable();
}

bool HwHevcDecoder::hardwareAccelerated() const noexcept { return false; }

HwVideoCodecBackend HwHevcDecoder::backend() const noexcept {
    return HwVideoCodecBackend::automatic;
}

std::string HwHevcDecoder::codecName() const { return {}; }

Status HwHevcDecoder::decode(const EncodedVideoSample&,
                             std::vector<P010Frame>*) {
    return unavailable();
}

Status HwHevcDecoder::drain(std::vector<P010Frame>*) { return unavailable(); }

Status HwHevcDecoder::finish(std::vector<P010Frame>*) { return unavailable(); }

}  // namespace panostitchkit
