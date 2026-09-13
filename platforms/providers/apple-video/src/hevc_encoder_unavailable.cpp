#include "pano/platforms/apple/hevc_encoder.hpp"

namespace pano::platforms::apple {

bool videoToolboxEncoderAvailable() noexcept { return false; }

struct HevcEncoder::State {};

HevcEncoder::HevcEncoder(std::unique_ptr<State> state) : state_(std::move(state)) {}
HevcEncoder::~HevcEncoder() = default;
bool HevcEncoder::hardwareAccelerated() const noexcept { return false; }

Result<std::unique_ptr<HevcEncoder>> HevcEncoder::create(
    const HevcEncoderConfig& config) {
    if (Status valid = validateEncoderConfig(config); !valid) {
        return std::move(valid).error();
    }
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 VideoToolbox");
}

Status HevcEncoder::encode(const ConstP010Image&, MediaTime, MediaTime,
                           std::vector<containers::hevc::Sample>&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 VideoToolbox");
}

Status HevcEncoder::encodeNative(std::shared_ptr<void>, MediaTime, MediaTime,
                                std::vector<containers::hevc::Sample>&) {
    return makeError(domain::platform, ErrorCode::unsupported, "VideoToolbox unavailable");
}

Status HevcEncoder::drain(std::vector<containers::hevc::Sample>&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 VideoToolbox");
}

Status HevcEncoder::finish(std::vector<containers::hevc::Sample>&) {
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这个平台没有 VideoToolbox");
}

}  // namespace pano::platforms::apple
