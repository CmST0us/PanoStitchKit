#include "pano/platforms/apple/hevc_decoder.hpp"

// 非 Apple 平台的那一份。仍做与设备无关的配置校验，再报告不可用。

namespace pano::platforms::apple {

bool videoToolboxAvailable() noexcept { return false; }

struct HevcDecoder::State {};

HevcDecoder::HevcDecoder(std::unique_ptr<State> state) : state_(std::move(state)) {}
HevcDecoder::~HevcDecoder() = default;

bool HevcDecoder::hardwareAccelerated() const noexcept { return false; }

Result<std::unique_ptr<HevcDecoder>> HevcDecoder::create(
    const HevcDecoderConfig& config) {
    if (Status valid = validateDecoderConfig(config); !valid) {
        return std::move(valid).error();
    }
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 VideoToolbox");
}

Status HevcDecoder::decode(std::span<const std::uint8_t>, MediaTime, MediaTime,
                           MediaTime, std::vector<DecodedFrame>&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 VideoToolbox");
}

Status HevcDecoder::drain(std::vector<DecodedFrame>&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 VideoToolbox");
}

Status HevcDecoder::finish(std::vector<DecodedFrame>&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 VideoToolbox");
}

}  // namespace pano::platforms::apple
