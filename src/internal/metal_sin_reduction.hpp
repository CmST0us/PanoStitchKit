#pragma once
#include <cmath>
#include <limits>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
namespace panostitchkit::internal {
// Observed G13 reduction for the bounded global-rotation angle domain. This
// computes only the input/first stage of the SFU, NOT a replacement sin/cos.
inline float metalSinPhase(float angle,bool cosine=false) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if(!std::isfinite(angle)||std::abs(angle)>8.0f)return std::numeric_limits<float>::quiet_NaN();
    const auto ftz=[](float v){return std::abs(v)<0x1p-126f?std::copysign(0.0f,v):v;};
    float cycles=ftz(ftz(angle)*0x1.45f306p-3f);
    if(cosine)cycles=ftz(cycles+0.25f);
    return ftz(ftz(cycles-std::floor(cycles))*4.0f);
}
inline float metalSinFirstStage(float phase) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if(!std::isfinite(phase)||phase<0.0f||phase>4.0f)return std::numeric_limits<float>::quiet_NaN();
    if(phase==0.0f)return 0.0f;
    if(phase<=1.0f)return phase;
    if(phase<=3.0f)return 2.0f-phase;
    return phase-4.0f;
}
} // namespace panostitchkit::internal
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
