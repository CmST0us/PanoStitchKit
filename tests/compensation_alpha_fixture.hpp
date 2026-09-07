#pragma once
#include "panostitchkit/compensation_alpha.hpp"
#include <cstring>
namespace compensation_alpha_fixture {
inline constexpr unsigned heights[]={1,2,7,46,96,276,768,2160,8192};
inline panostitchkit::DjiCompensationAlphaOptions options(unsigned shape,unsigned trial){
 panostitchkit::DjiCompensationAlphaOptions o;o.height=heights[shape];
 switch(trial){
 case 0:break;
 case 1:o.extent_scale=1.52f;break;
 case 2:o.shape=0.8f;o.exponent_end=0.02857142873108387f;break;
 case 3:o.shape=0.8f;o.extent_scale=0.75f;break;
 case 4:o.extent_scale=2.0001f;break;
 case 5:o.shape=1.0f;o.exponent_start=0;o.exponent_end=0;break;
 case 6:o.shape=0.01f;o.exponent_start=7;o.exponent_end=0.2f;break;
 case 7:o.extent_scale=1.00001f;o.exponent_start=0.2f;o.exponent_end=2.7f;break;
 }
 // Keep the downscaled fixture nonempty even at the one-row boundary.
 if(trial==3&&o.height==1)o.extent_scale=1;
 return o;
}
inline std::uint64_t hash(const std::vector<float>&v){std::uint64_t h=14695981039346656037ULL;for(float f:v){std::uint32_t b;std::memcpy(&b,&f,4);for(unsigned i=0;i<4;++i)h=(h^((b>>(i*8))&255))*1099511628211ULL;}return h;}
}

namespace compensation_alpha_fixture {
inline panostitchkit::DjiCompensationAlphaOptions layoutOptions(unsigned shape,unsigned trial){
 panostitchkit::DjiCompensationAlphaOptions o;o.height=heights[shape];
 const float scales[]={1.0f,1.52f,2.0001f,1.00001f};o.extent_scale=scales[trial];return o;
}
}
