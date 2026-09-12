#include "pano/platforms/rockchip/hevc_encoder.hpp"

// 构建时没有 librockchip_mpp 的那一份。
//
// 它仍然做**与设备无关**的配置校验，再报告不可用：一组尺寸/帧率/GOP 合不合法，
// 答案不该因为换了台机器而不同。

namespace pano::platforms::rockchip {

bool mppEncoderAvailable() noexcept { return false; }
bool mppMain10EncoderAvailable() noexcept { return false; }

struct HevcEncoder::State {};

HevcEncoder::HevcEncoder(std::unique_ptr<State> state)
    : state_(std::move(state)) {}
HevcEncoder::~HevcEncoder() = default;

Result<std::unique_ptr<HevcEncoder>> HevcEncoder::create(
    const HevcEncoderConfig& config) {
    if (Status valid = validateEncoderConfig(config); !valid) {
        return std::move(valid).error();
    }
    return makeError(domain::platform, ErrorCode::unsupported, "构建时没有 MPP");
}

Result<EncodedAccessUnit> HevcEncoder::encodeHost(const HostNv12Frame&,
                                                  MediaTime, MediaTime, bool) {
    return makeError(domain::platform, ErrorCode::unsupported, "构建时没有 MPP");
}

Result<EncodedAccessUnit> HevcEncoder::encodeHostP010(const HostP010EncodeFrame&,
                                                      MediaTime, MediaTime,
                                                      bool) {
    return makeError(domain::platform, ErrorCode::unsupported, "构建时没有 MPP");
}

Result<EncodedAccessUnit> HevcEncoder::encodeDmaBuf(
    const interop::dmabuf::Image&, MediaTime, MediaTime, bool) {
    return makeError(domain::platform, ErrorCode::unsupported, "构建时没有 MPP");
}

Result<EncodedAccessUnit> HevcEncoder::encodeInternal(
    const HostNv12Frame*, const HostP010EncodeFrame*, const interop::dmabuf::Image*,
    MediaTime, MediaTime, bool) {
    return makeError(domain::platform, ErrorCode::unsupported, "构建时没有 MPP");
}

bool HevcEncoder::finished() const noexcept { return true; }
std::uint32_t HevcEncoder::requiredRowStride() const noexcept { return 0U; }
std::uint32_t HevcEncoder::requiredStorageHeight() const noexcept { return 0U; }

}  // namespace pano::platforms::rockchip
