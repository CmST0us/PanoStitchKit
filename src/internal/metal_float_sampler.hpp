#pragma once
// Integer reference for measured normal-float Metal bilinear filtering.
// Internal: nonfinite/subnormal inputs and nonnormal nonzero outputs remain
// outside the verified domain and are rejected, rather than approximated.
#include <array>
#include <cstdint>
#include <cstring>
#include <algorithm>

namespace panostitchkit::internal {
inline int samplerHighestBit(std::uint64_t value) {
    int bit=-1;while(value){value>>=1;++bit;}return bit;
}
inline bool sampleMetalFloatInteger(const std::array<float,4>& values,
                                   unsigned fx,unsigned fy,float& output) {
    if(fx>256 || fy>256)return false;
    const std::array<unsigned,4> weights={
        (256-fx)*(256-fy),fx*(256-fy),(256-fx)*fy,fx*fy};
    std::array<std::uint32_t,4> bits{};
    std::array<int,4> exponents{};
    int shared=-1024;
    for(unsigned i=0;i<4;++i){
        std::memcpy(&bits[i],&values[i],4);
        const unsigned encoded=(bits[i]>>23)&255;
        if(encoded==255 || (encoded==0 && (bits[i]&0x7fffff)))return false;
        exponents[i]=int(encoded)-127;
        if((bits[i]&0x7fffffff) && weights[i])
            shared=std::max(shared,exponents[i]+samplerHighestBit(weights[i])-15);
    }
    if(shared==-1024){output=0;return true;}
    std::int64_t accumulator=0;
    for(unsigned i=0;i<4;++i){
        if(!(bits[i]&0x7fffffff) || !weights[i])continue;
        std::uint64_t product=std::uint64_t((bits[i]&0x7fffff)|0x800000)*weights[i];
        const int shift=exponents[i]-shared;
        // The shared exponent bounds every aligned magnitude below 2^41.
        if(shift>=0)product<<=shift;
        else product=(-shift>=64)?0:product>>(-shift);
        accumulator+=(bits[i]>>31)?-std::int64_t(product):std::int64_t(product);
    }
    if(!accumulator){output=0;return true;}
    const bool negative=accumulator<0;
    const std::uint64_t magnitude=negative?std::uint64_t(-accumulator):std::uint64_t(accumulator);
    const int highest=samplerHighestBit(magnitude);
    int exponent=highest+shared-39;
    std::uint64_t significand;
    if(highest<=23)significand=magnitude<<(23-highest);
    else {
        const unsigned shift=unsigned(highest-23);
        significand=(magnitude>>shift)+((magnitude>>(shift-1))&1);
    }
    if(significand==0x1000000){significand>>=1;++exponent;}
    if(exponent < -126 || exponent > 127)return false;
    const std::uint32_t result=(negative?0x80000000u:0u)|
        (std::uint32_t(exponent+127)<<23)|(std::uint32_t(significand)&0x7fffff);
    std::memcpy(&output,&result,4);return true;
}
} // namespace panostitchkit::internal
