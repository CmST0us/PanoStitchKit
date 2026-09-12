#include "pano/platforms/rockchip/hevc_encoder.hpp"

namespace pano::platforms::rockchip {

Status validateEncoderConfig(const HevcEncoderConfig& config) {
    // 这一段**不碰 MPP**：在没有 librockchip_mpp 的机器上也给同样的答案。
    // 逐条上界与遗留实现逐字相同——放宽任何一条都会把一个 MPP 会拒绝的配置
    // 放进去，而那时失败发生在第一帧而不是构造时。
    if (config.width < 2U || config.height < 2U || config.width > 8192U ||
        config.height > 8192U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "MPP 编码器的尺寸必须在 2..8192 之间");
    }
    // **必须是偶数。** 4:2:0 的色度平面是半宽半高，奇数尺寸没有唯一的取整方式，
    // 而各处取整不一致的后果是最后一行/列错位——不报错。
    if (config.width % 2U != 0U || config.height % 2U != 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "MPP 编码器的尺寸必须是偶数（4:2:0）");
    }
    if (config.frameRateNumerator == 0U || config.frameRateDenominator == 0U ||
        config.frameRateNumerator > 1000000U ||
        config.frameRateDenominator > 1000000U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "MPP 编码器的帧率必须非零且在上界内");
    }
    if (config.keyframeInterval == 0U || config.keyframeInterval > 1000000U) {
        // 0 不是"由实现决定"：这一层要的是一个确定的 GOP，因为导出的可复现性
        // 依赖它。要"由实现决定"的那层在 `MppVideoEncoderFactory` 里补默认值。
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "MPP 编码器需要一个明确的同步帧间隔");
    }
    if (config.quantizer > 51U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "HEVC 的 QP 上限是 51");
    }
    return success();
}

}  // namespace pano::platforms::rockchip
