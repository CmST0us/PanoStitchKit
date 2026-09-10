#pragma once

// EIS 航向角所需的标量三角函数，逐位复刻已观测到的 macOS arm64 系统 libm。
//
// 这些是**算术源码**，不是对 Apple 或 DJI 库的运行期调用：整条增稳链的
// 输出依赖它们的最低位，换用平台 libm 会让不同 OS 版本产生不同的成片。
//
// 迁移时逐字保留了原有的多项式系数、fma 顺序与分支结构。这里没有"可以顺手
// 整理"的余地：重排任何一步都会改变结果，而这些函数存在的全部理由就是
// 结果逐位可复现。改进精度属于新的配方版本。
//
// 要求 SDK 的常规 round-to-nearest 浮点环境。

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif

namespace pano::recipes::studio1211 {

// 半角正弦。限定 |x| <= 2：atan2 导出的 EIS 航向半角落在该范围内，
// 超出范围返回 NaN 而不是外推——外推会给出看似合理但错误的姿态。
inline double headingHalfAngleSin(double input) noexcept {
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

// 有限轴的 atan2，保留标量系统 libm 的运算顺序。
// NaN 或无穷轴是非法的 EIS 输入，不回退到平台 libm。
inline double headingAtan2(double y,double x) noexcept {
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

}  // namespace pano::recipes::studio1211

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
