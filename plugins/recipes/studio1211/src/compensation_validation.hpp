#pragma once

#include <cmath>
#include <cstddef>
#include <span>

namespace pano::recipes::studio1211::detail {

// Accumulate predicates without a per-element exit so the compiler can use SIMD.
// Bounds are finite at callers. Ordered comparisons also reject NaN and infinity.
inline bool validLightValues(std::span<const float> values, float maximum) {
    std::size_t invalid = 0;
    for (float value : values)
        invalid += unsigned(!(value >= 0.0f && value <= maximum));
    return invalid == 0;
}

// RGBA gain columns: RGB in [0,4], gray finite but allowed to be signed.
inline bool validGainColumns(std::span<const float> values) {
    std::size_t invalid = 0;
    const std::size_t pixels = values.size() / 4;
    for (std::size_t x = 0; x < pixels; ++x) {
        const float* p = values.data() + x * 4;
        invalid += unsigned(!(p[0] >= 0.0f && p[0] <= 4.0f));
        invalid += unsigned(!(p[1] >= 0.0f && p[1] <= 4.0f));
        invalid += unsigned(!(p[2] >= 0.0f && p[2] <= 4.0f));
        invalid += unsigned(!std::isfinite(p[3]));
    }
    for (std::size_t i = pixels * 4; i < values.size(); ++i)
        invalid += unsigned(!(values[i] >= 0.0f && values[i] <= 4.0f));
    return invalid == 0;
}
} // namespace pano::recipes::studio1211::detail
