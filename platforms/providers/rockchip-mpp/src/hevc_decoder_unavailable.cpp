#include "pano/platforms/rockchip/hevc_decoder.hpp"

// 构建时没有 librockchip_mpp 的那一份。
//
// 它仍然做**与设备无关**的配置校验，再报告不可用：一份参数集是不是 4:2:0
// Main10，答案不该因为换了台机器而不同。

namespace pano::platforms::rockchip {

bool mppAvailable() noexcept { return false; }

struct HevcDecoder::State {};

HevcDecoder::HevcDecoder(std::unique_ptr<State> state) : state_(std::move(state)) {}
HevcDecoder::~HevcDecoder() = default;

Result<std::unique_ptr<HevcDecoder>> HevcDecoder::create(
    const HevcDecoderConfig& config) {
    if (Status valid = validateDecoderConfig(config); !valid) {
        return std::move(valid).error();
    }
    return makeError(domain::platform, ErrorCode::unsupported, "构建时没有 MPP");
}

Status HevcDecoder::decode(std::span<const std::uint8_t>, MediaTime, MediaTime,
                           bool, std::vector<DecodedFrame>&) {
    return makeError(domain::platform, ErrorCode::unsupported, "构建时没有 MPP");
}

Status HevcDecoder::drain(std::vector<DecodedFrame>&) {
    return makeError(domain::platform, ErrorCode::unsupported, "构建时没有 MPP");
}

Status HevcDecoder::finish(std::vector<DecodedFrame>&) {
    return makeError(domain::platform, ErrorCode::unsupported, "构建时没有 MPP");
}

}  // namespace pano::platforms::rockchip
