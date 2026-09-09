#pragma once
#include <cstddef>
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
namespace panostitchkit::internal {
// Caller validates an even width and a source span of ceil(width*10/8) bytes.
inline void unpackMpp10BitRowScalar(const std::uint8_t* src,std::uint16_t* dst,std::size_t w) {
                std::size_t x=0;
                // Four tightly packed 10-bit components occupy exactly five bytes.
                for(;x+4<=w;x+=4,src+=5){
                    dst[x]=std::uint16_t((unsigned(src[0]) | ((unsigned(src[1])&3)<<8))<<6);
                    dst[x+1]=std::uint16_t(((unsigned(src[1])>>2) | ((unsigned(src[2])&15)<<6))<<6);
                    dst[x+2]=std::uint16_t(((unsigned(src[2])>>4) | ((unsigned(src[3])&63)<<4))<<6);
                    dst[x+3]=std::uint16_t(((unsigned(src[3])>>6) | (unsigned(src[4])<<2))<<6);
                }
                if(x<w){dst[x]=std::uint16_t((unsigned(src[0]) | ((unsigned(src[1])&3)<<8))<<6);
                    dst[x+1]=std::uint16_t(((unsigned(src[1])>>2) | ((unsigned(src[2])&15)<<6))<<6);}
}
inline void unpackMpp10BitRow(const std::uint8_t* src,std::uint16_t* dst,std::size_t w) {
#if defined(__aarch64__)
    // Sixteen components use exactly 20 source bytes. The overlapping 8-byte
    // second load stays inside that span, including the final block of a row.
    const uint8x16_t low_indices = {0,1,2,3,5,6,7,8,10,11,12,13,15,20,21,22};
    const uint8x16_t high_indices = {1,2,3,4,6,7,8,9,11,12,13,14,20,21,22,23};
    const int16x8_t shifts = {6,4,2,0,6,4,2,0};
    const auto mask = vdupq_n_u16(0xffc0);
    while(w>=16){
        uint8x16x2_t bytes;
        bytes.val[0]=vld1q_u8(src);
        bytes.val[1]=vcombine_u8(vld1_u8(src+12),vdup_n_u8(0));
        const auto low=vqtbl2q_u8(bytes,low_indices);
        const auto high=vqtbl2q_u8(bytes,high_indices);
        const auto first=vorrq_u16(vmovl_u8(vget_low_u8(low)),vshll_n_u8(vget_low_u8(high),8));
        const auto second=vorrq_u16(vmovl_u8(vget_high_u8(low)),vshll_n_u8(vget_high_u8(high),8));
        vst1q_u16(dst,vandq_u16(vshlq_u16(first,shifts),mask));
        vst1q_u16(dst+8,vandq_u16(vshlq_u16(second,shifts),mask));
        src+=20;dst+=16;w-=16;
    }
#endif
    unpackMpp10BitRowScalar(src,dst,w);
}
}
