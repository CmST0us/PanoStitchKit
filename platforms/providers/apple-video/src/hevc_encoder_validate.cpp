#include "pano/platforms/apple/hevc_encoder.hpp"

#include <cmath>

namespace pano::platforms::apple {

Status validateEncoderConfig(const HevcEncoderConfig& config) {
    if (config.width == 0U || config.height == 0U || (config.width & 1U) != 0U ||
        (config.height & 1U) != 0U || config.width > 0x7FFFFFFFU ||
        config.height > 0x7FFFFFFFU) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "编码宽高必须是非零偶数且落在 int32 范围内");
    }
    if (config.averageBitrate == 0U || config.keyframeInterval == 0U ||
        config.frameRateNumerator == 0U || config.frameRateDenominator == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "码率、关键帧间隔与帧率分子分母都必须大于零");
    }
    if (config.quality.has_value() &&
        (!std::isfinite(*config.quality) || *config.quality < 0.0 ||
         *config.quality > 1.0)) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "编码质量必须落在 0..1");
    }
    return success();
}

}  // namespace pano::platforms::apple
