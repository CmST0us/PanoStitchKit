#pragma once

#include <bit>
#include <cstdint>

namespace pano::recipes::studio1211::detail {

// Fast exact binary32 -> binary16 -> binary32 for normal half magnitudes.
// Keep the result in binary32 representation: drop 13 mantissa bits with an
// RNE bias. Integer operations do not depend on FPCR or hardware half support.
// Subnormals, tiny values, large values and NaNs retain the portable fallback.
inline bool roundNormalExposureHalf(float value, float& result) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto magnitude = bits & 0x7fffffffU;
    if (magnitude < 0x38800000U || magnitude >= 0x47800000U)
        return false;
    auto rounded = (magnitude + 0xfffU + ((magnitude >> 13U) & 1U)) & ~0x1fffU;
    // The top half-bin rounds to infinity, not binary32's finite 65536.
    if (rounded >= 0x47800000U)
        rounded = 0x7f800000U;
    result = std::bit_cast<float>((bits & 0x80000000U) | rounded);
    return true;
}

} // namespace pano::recipes::studio1211::detail
