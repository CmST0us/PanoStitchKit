#pragma once
#include "high_precision_tensor_fixture.hpp"
#include "panostitchkit/high_precision_prepare.hpp"
namespace hp_area_fixture {
inline constexpr std::size_t shapes[][4]={{2,2,1,1},{4,4,2,2},{3,3,2,2},{17,19,7,5},{31,32,8,8},{32,24,8,6},{257,33,96,12},{1920,192,768,96},{3000,300,768,96},{3840,384,768,96}};
inline hp_tensor_fixture::Input input(std::size_t w,std::size_t h,bool bgra,unsigned trial) {
 auto result=hp_tensor_fixture::input(w,h,bgra);std::uint32_t rng=0x81793151;
 if(trial)for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x)for(unsigned c=0;c<4;++c){rng=rng*1664525u+1013904223u;result.bytes[y*result.stride+x*4+c]=trial==1?std::uint8_t(rng>>24):std::uint8_t(((x+y+c)&1)*255);}
 return result;
}
inline std::uint64_t hash(const std::vector<std::uint8_t>& bytes){std::uint64_t h=14695981039346656037ULL;for(auto b:bytes)h=(h^b)*1099511628211ULL;return h;}
}
