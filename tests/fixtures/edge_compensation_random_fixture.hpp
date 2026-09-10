#pragma once
#include "panostitchkit/edge_compensation.hpp"
#include <cstring>
namespace edge_compensation_random_fixture {
inline constexpr unsigned shapes[][2]={{1,1},{31,9},{32,10},{65,11},{257,47},{960,384},{1920,768},{8192,512},{16384,33}};
inline std::uint64_t hash(const std::vector<float>& values){
 std::uint64_t h=UINT64_C(14695981039346656037);
 for(float f:values){std::uint32_t u;std::memcpy(&u,&f,4);for(unsigned b=0;b<4;++b){h^=(u>>(8*b))&255;h*=UINT64_C(1099511628211);}}return h;
}
inline std::vector<float> source(unsigned width,unsigned height){
 std::vector<float> out(std::size_t(width)*height);
 for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x)
  out[std::size_t(y)*width+x]=panostitchkit::djiEdgeCompensationRandomTexel(x,y);
 return out;
}
}
