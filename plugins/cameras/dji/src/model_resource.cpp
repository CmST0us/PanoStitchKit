#include "pano/cameras/dji/model_resource.hpp"

#include <array>

namespace pano::cameras::dji {

Result<std::vector<std::uint8_t>> decodeDInferResource(
    std::span<const std::uint8_t> encoded) {
    if (encoded.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "dInfer 资源不能为空");
    }
    constexpr std::array<std::uint8_t, 16> key = {
        0x63, 0x24, 0x32, 0x42, 0x21, 0x36, 0x44, 0x3f,
        0x56, 0x4a, 0x70, 0x36, 0x48, 0x61, 0x63, 0x75};
    std::vector<std::uint8_t> result(encoded.size());
    // 原生实现用 NEON 的 sub.16b，标量尾巴也一样——两者都是模 256 相减。
    for (std::size_t at = 0; at < encoded.size(); ++at) {
        result[at] =
            static_cast<std::uint8_t>(encoded[at] - key[at % key.size()]);
    }
    return result;
}

}  // namespace pano::cameras::dji
