#include "panostitchkit/dji_model_resource.hpp"

#include <array>

namespace panostitchkit {

Result<std::vector<std::uint8_t>> decodeDjiDInferModelResource(
    const std::uint8_t* encoded, std::size_t size) {
    if (!encoded || size == 0) {
        return Status::error(ErrorCode::invalid_argument,
                             "dInfer model resource must not be empty");
    }
    constexpr std::array<std::uint8_t, 16> key = {{
        0x63, 0x24, 0x32, 0x42, 0x21, 0x36, 0x44, 0x3f,
        0x56, 0x4a, 0x70, 0x36, 0x48, 0x61, 0x63, 0x75}};
    std::vector<std::uint8_t> result(size);
    // Native NEON sub.16b and the scalar tail both subtract modulo 256.
    for (std::size_t i = 0; i < size; ++i) {
        result[i] = static_cast<std::uint8_t>(encoded[i] - key[i % key.size()]);
    }
    return result;
}

}  // namespace panostitchkit
