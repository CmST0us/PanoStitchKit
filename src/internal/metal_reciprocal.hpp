#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <zlib.h>
namespace panostitchkit::internal {
// Emulate measured M1 Max Metal fast reciprocal for normal inputs whose
// reciprocal remains normal. Exponent scaling was tested for 2..252.
// The correction covers every float32 mantissa; no model data is involved.
inline float metalFastReciprocal(float input) {
    std::uint32_t bits;std::memcpy(&bits,&input,4);
    const auto sign=bits&0x80000000u,mantissa=bits&0x7fffffu;
    const int exponent=int((bits>>23)&255);
    std::uint32_t result;
    if((bits&0x7fffffffu)==0)result=sign|0x7f800000u;
    else if(exponent<2 || exponent>252)return std::numeric_limits<float>::quiet_NaN();
    else {
        static const auto corrections=[] {
            static constexpr unsigned char compressed[]={
// 修正表已迁到 host provider；这里引用同一份资产而不是复制一份 2 MiB。
// 旧实现在 P5 退出时，这行连同本文件一起删除。
#include "../../platforms/providers/host/src/metal_reciprocal_corrections.inc"
            };
            std::array<unsigned char,1u<<21> output{};
            uLongf size=output.size();
            if(uncompress(output.data(),&size,compressed,sizeof(compressed))!=Z_OK || size!=output.size())
                throw std::runtime_error("Invalid embedded Metal reciprocal corrections");
            return output;
        }();
        const std::uint64_t denominator=(1u<<23)+mantissa;
        auto quotient=(UINT64_C(1)<<47)/denominator;
        const auto remainder=(UINT64_C(1)<<47)%denominator;
        if(remainder*2>denominator || (remainder*2==denominator && (quotient&1)))++quotient;
        const int correction=int((corrections[mantissa/4]>>((mantissa%4)*2))&3)-1;
        result=std::uint32_t(std::int64_t(0x3e800000u+quotient)+correction+std::int64_t(127-exponent)*0x800000)|sign;
    }
    float value;std::memcpy(&value,&result,4);return value;
}
}
