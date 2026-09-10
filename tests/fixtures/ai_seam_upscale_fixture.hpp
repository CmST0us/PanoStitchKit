#pragma once
#include <vector>
#include <cstdint>
namespace ai_seam_upscale_fixture {
inline constexpr unsigned widths[]={1,17,120,601,960,1920,7680,8192};
inline constexpr unsigned heights[]={1,7,48,61,96,192,768,819};
inline std::vector<std::int32_t> seam(unsigned trial) {
    if (trial==0) return {};
    if (trial==1) return std::vector<std::int32_t>(119,23);
    std::vector<std::int32_t> result(120);
    std::uint32_t state=0x12345678;
    for(unsigned i=0;i<120;++i){
        state=1664525*state+1013904223;
        result[i]=trial==2?0:trial==3?47:trial==4?23:trial==5?i%48:trial==6?(i%2?47:0):(state>>16)%48;
    }
    return result;
}
inline std::uint64_t hash(const std::vector<std::int32_t>& values){
    std::uint64_t h=14695981039346656037ULL;
    const auto* bytes=reinterpret_cast<const std::uint8_t*>(values.data());
    for(std::size_t i=0;i<values.size()*4;++i)h=(h^bytes[i])*1099511628211ULL;
    return h;
}
}
