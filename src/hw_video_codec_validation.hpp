#ifndef PANOSTITCHKIT_SRC_HW_VIDEO_CODEC_VALIDATION_HPP
#define PANOSTITCHKIT_SRC_HW_VIDEO_CODEC_VALIDATION_HPP

#include "panostitchkit/hw_video_codec.hpp"

// 编解码配置的合法性只取决于 HEVC Main10 与 hvcC 的约定，与本次构建是否带上
// FFmpeg 无关。真实实现与 stub 共用同一组判定，非法参数在任何构建里都得到
// 同一个 invalid_argument，而不是被"后端不可用"的 unsupported 吞掉。

namespace panostitchkit {
namespace internal {

inline Status validateHwHevcEncoderConfig(const HwHevcEncoderConfig& config) {
    if (config.width == 0U || config.height == 0U ||
        (config.width % 2U) != 0U || (config.height % 2U) != 0U) {
        return Status::error(ErrorCode::invalid_argument,
                             "HEVC Main10 编码尺寸必须非零且为偶数");
    }
    if (config.frame_rate_numerator == 0U ||
        config.frame_rate_denominator == 0U) {
        return Status::error(ErrorCode::invalid_argument,
                             "编码帧率的分子分母都必须非零");
    }
    if (config.backend != HwVideoCodecBackend::automatic &&
        config.backend != HwVideoCodecBackend::vaapi &&
        config.backend != HwVideoCodecBackend::cuda &&
        config.backend != HwVideoCodecBackend::software) {
        return Status::error(ErrorCode::invalid_argument,
                             "硬件编解码后端枚举无效");
    }
    if (config.require_hardware &&
        config.backend == HwVideoCodecBackend::software) {
        return Status::error(
            ErrorCode::invalid_argument,
            "require_hardware=true 时不能显式选择 software 后端");
    }
    return Status::success();
}

inline Status validateHwHevcDecoderConfig(const HwHevcDecoderConfig& config) {
    if (config.parameter_sets.nal_length_size != 4U) {
        return Status::error(ErrorCode::invalid_argument,
                             "解码器只接受 4 字节 NAL 长度前缀的参数集");
    }
    if (config.backend != HwVideoCodecBackend::automatic &&
        config.backend != HwVideoCodecBackend::vaapi &&
        config.backend != HwVideoCodecBackend::cuda &&
        config.backend != HwVideoCodecBackend::software) {
        return Status::error(ErrorCode::invalid_argument,
                             "硬件编解码后端枚举无效");
    }
    if (config.require_hardware &&
        config.backend == HwVideoCodecBackend::software) {
        return Status::error(
            ErrorCode::invalid_argument,
            "require_hardware=true 时不能显式选择 software 后端");
    }
    return Status::success();
}

}  // namespace internal
}  // namespace panostitchkit

#endif  // PANOSTITCHKIT_SRC_HW_VIDEO_CODEC_VALIDATION_HPP
