#pragma once
#include <cmath>
#include <limits>

// Scalar half-angle sine compatibility with the observed macOS arm64 system
// libm. This is arithmetic source, not a runtime call into an Apple/DJI library.
// Restricted to |x| <= 2: enough for atan2-derived EIS heading half angles.
// Requires the SDK's normal round-to-nearest floating-point environment.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
namespace panostitchkit::internal {
inline double eisHeadingHalfAngleSin(double input) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (!std::isfinite(input) || std::abs(input)>2.0)
        return std::numeric_limits<double>::quiet_NaN();
    if (input==0.0) return input;
    const double x=std::abs(input);
    double high=0.0,low=x;
    bool cosine=false;
    if (x>0x1.921fb54442d18p-1) {
        const double quadrant=std::nearbyint(x*0x1.45f306dc9c883p-1);
        const double head=quadrant*0x1.921fb54440000p+0;
        const double middle=quadrant*0x1.68c234c4c0000p-39;
        const double tail=quadrant*0x1.98a2e03707345p-77;
        const double difference=x-head;
        high=difference-middle;
        const double residual=difference-high;
        low=(residual-middle)-tail;
        cosine=quadrant==1.0;
    }
    double result;
    if (cosine) {
        const double cross=high*low;
        const double square=std::fma(high,high,cross+cross);
        double p=std::fma(square,-0x1.8fa49a0861a9bp-37,0x1.1ee9d7b4e3f05p-29);
        p=std::fma(square,p,-0x1.27e4f7eac4bc6p-22);
        p=std::fma(square,p,0x1.a01a019c844f5p-16);
        p=std::fma(square,p,-0x1.6c16c16c14f91p-10);
        p=std::fma(square,p,0x1.555555555554bp-5);
        p=std::fma(square,p,-0.5);
        result=std::fma(square,p,1.0);
    } else {
        const double reduced=high+low;
        const double square=reduced*reduced;
        double p=std::fma(square,0x1.5d8fd1fd19ccdp-33,-0x1.ae5e5a9291f5dp-26);
        p=std::fma(square,p,0x1.71de3567d48a1p-19);
        p=std::fma(square,p,-0x1.a01a019bfdf03p-13);
        p=std::fma(square,p,0x1.111111110f7d0p-7);
        p=std::fma(square,p,-0x1.5555555555548p-3);
        const double correction=square*p;
        result=std::fma(reduced,correction,low)+high;
    }
    return std::copysign(result,input);
}
} // namespace panostitchkit::internal
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
