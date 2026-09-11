#include "pano/platforms/rockchip/hevc_decoder.hpp"

namespace pano::platforms::rockchip {

Status validateDecoderConfig(const HevcDecoderConfig& config) {
    const auto& sets = config.parameterSets;
    // nalLengthSize 必须是 4：MPP 收的是长度前缀的 access unit，前缀宽度错了
    // 会被当成 NAL 内容读，解出来是一堆错误帧而不是一个明确的失败。
    if (sets.nalLengthSize != 4U || sets.vps.empty() || sets.sps.empty() ||
        sets.pps.empty()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "MPP 解码器需要完整且 4 字节长度前缀的参数集");
    }
    auto fields = containers::hevc::parseSpsConfigurationFields(sets.sps);
    if (!fields) return std::move(fields).error();
    if (fields.value().chromaFormatIdc != 1U ||
        fields.value().bitDepthLumaMinus8 != 2U ||
        fields.value().bitDepthChromaMinus8 != 2U) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "MPP 解码器只支持 4:2:0 Main10");
    }
    return success();
}

}  // namespace pano::platforms::rockchip
