#pragma once
#include "panostitchkit/high_precision_tensor.hpp"
#include <cmath>
#include <cstring>
#include <limits>
namespace hp_output_fixture {
inline constexpr std::size_t shapes[][2]={{8,1},{16,1},{24,1},{256,1},{262144,1},{768,96},{3840,384}};
inline std::vector<float> input(std::size_t count,unsigned trial) {
 std::vector<float> result(count*3);std::uint32_t rng=0x45219813;
 for(std::size_t i=0;i<result.size();++i){
  if(trial==0)result[i]=float(int(i%1024)-384)/255.f;
  else if(trial==1){float v=float(int(i%512)-128)/127.5f-1.f;result[i]=i%3==0?v:std::nextafter(v,i%3==1?INFINITY:-INFINITY);}
  else {rng=rng*1664525u+1013904223u;std::uint32_t bits=rng;switch(i%32){case 0:bits=0x7fc00000;break;case 1:bits=0x7f800000;break;case 2:bits=0xff800000;break;case 3:bits=0x80000000;break;case 4:bits=0x7f7fffff;break;case 5:bits=0xff7fffff;break;}std::memcpy(&result[i],&bits,4);}
 }
 return result;
}
inline std::uint64_t hash(const std::vector<std::uint8_t>& bytes){std::uint64_t h=14695981039346656037ULL;for(auto b:bytes)h=(h^b)*1099511628211ULL;return h;}
}
