#pragma once

#include <bit>
#include <cstdint>

namespace pano::recipes::studio1211::detail {
// Round a nonnegative motion RGB sum to binary16, then widen back to float.
// Precondition: value == 0 or 2^-14 <= value <= 3. RGBA8 normalized-half
// differences are either zero or greater than 2^-14; summing up to three
// absolute differences stays in this interval. Thus neither half subnormals
// nor exceptional values are possible here. Keep the general converter elsewhere.
inline float roundMotionSum(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    // Discard 13 float mantissa bits with ties to even, including exponent carry.
    const auto rounded = (bits + 0xfffu + ((bits >> 13u) & 1u)) & ~0x1fffu;
    return std::bit_cast<float>(rounded);
}
} // namespace pano::recipes::studio1211::detail
