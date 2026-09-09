#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
namespace panostitchkit::internal {
// Finite-axis EIS atan2 compatibility, preserving scalar system-libm ordering.
// NaN/infinite axes are invalid EIS inputs; no platform-libm fallback is used.
inline double eisHeadingAtan2(double y,double x) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if(!std::isfinite(x)||!std::isfinite(y))return std::numeric_limits<double>::quiet_NaN();
    auto exponent=[](double v){std::uint64_t raw;std::memcpy(&raw,&v,8);return unsigned((raw>>52)&2047);};
    double sign=std::signbit(y)?-1.0:1.0;
    double low=std::copysign(0.0,y),high=low,n=std::abs(y),den=x;
    if(std::signbit(x)) {
        high=std::fma(sign,0x1.921fb54440000p+1,low);
        low=std::fma(sign,0x1.68c234c4c6629p-38,low);
        sign=-sign;den=std::abs(x);
    }
    if(den==n) {
        if(n!=0.0){high=std::fma(sign,0x1.921fb54440000p-1,high);low=std::fma(sign,0x1.68c234c4c6629p-40,low);}
        return low+high;
    }
    if(den<n) {
        high=std::fma(sign,0x1.921fb54440000p+0,high);
        low=std::fma(sign,0x1.68c234c4c6629p-39,low);
        sign=-sign;const double old=den;den=n;n=old;
    }
    double denLow=0.0;
    const unsigned e=exponent(den);
    bool reduce=true;
    if(e<=511){den*=0x1p+256;n*=0x1p+256;}
    else if(e>=1535){
        if(exponent(n)<1531)reduce=false;
        else {den*=0x1p-256;n*=0x1p-256;}
    }
    if(reduce) {
        constexpr double factors[]={0.5,0.25,0.125};
        constexpr double heads[]={0x1.dac6705600000p-2,0x1.f5b75f92c0000p-3,0x1.fd5ba9aac0000p-4};
        constexpr double tails[]={0x1.bb4f68adfc88cp-38,0x1.01bac55b71e7cp-40,0x1.7b6e32c89798ap-43};
        for(unsigned i=0;i<3;++i)if(n>=den*factors[i]) {
            const double sum=std::fma(n,factors[i],den);
            const double difference=den-sum;
            const double error=std::fma(n,factors[i],difference);
            n=std::fma(den,-factors[i],n);
            denLow+=error;
            high=std::fma(sign,heads[i],high);low=std::fma(sign,tails[i],low);
            den=sum;
        }
    }
    const unsigned gap=exponent(den)-exponent(n);
    if(gap>30) {
        if(gap>=61 && high!=0.0)return low+high;
        double small=(sign*n)/den;
        small*=0x1p+128;
        const double corrected=std::fma(small,-0x1p-64,small);
        const double tail=std::fma(corrected,0x1p-128,low);
        if(small!=0.0)low=tail;
        return low+high;
    }
    n=sign*n;
    const double ratio=n/den,square=ratio*ratio;
    double residual=std::fma(-ratio,den,n);
    residual=std::fma(-denLow,ratio,residual)/den;
    double correction=square*(-0x1.555555555548fp-2);
    const double factor=correction+1.0;
    const double roundoff=1.0-factor;
    correction=(correction+roundoff)+(-0x1.027f9f7e28f03p-59);
    const double head=ratio*factor;
    const double productError=std::fma(ratio,factor,-head);
    correction=std::fma(ratio,correction,productError);
    residual=std::fma(residual,factor,correction);
    double tail=ratio*0x1.2c93f48b79173p-4;
    const double p0=std::fma(square,square+(-0x1.0bd56e27c9fd4p+1),0x1.af261ae1512b6p+0)*square;
    const double p1=std::fma(square,square+0x1.b594d97787601p-1,0x1.9e459e5bf3b17p+0)*square;
    tail=(tail*p1)*p0;
    const double sum=high+head;
    const double sumError=head+(high-sum);
    low+=tail;
    residual=low+residual;
    return sum+(sumError+residual);
}
} // namespace panostitchkit::internal
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
