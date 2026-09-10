#pragma once
#include "ai_warp_fixture.hpp"
namespace compensation_histogram_fixture {
inline panostitchkit::Image input(unsigned w,unsigned h,unsigned eye,unsigned trial,panostitchkit::PixelFormat pf){
 if(trial==4)return ai_warp_fixture::compensationImage(w,h,eye,2,pf);
 return ai_warp_fixture::thresholdImage(w,h,trial==5?0:eye,trial==5?0:trial,pf);
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationHistogram&r){
 std::uint64_t h=14695981039346656037ULL;
 auto bytes=[&](const void*p,std::size_t n){auto b=static_cast<const unsigned char*>(p);for(std::size_t i=0;i<n;++i)h=(h^b[i])*1099511628211ULL;};
 bytes(r.comparison.pixels.data(),r.comparison.pixels.size());
 for(auto*v:{&r.valid_left,&r.valid_right,&r.matches,&r.histogram})bytes(v->data(),v->size()*4);
 bytes(r.gray.data(),r.gray.size()*4);return h;
}
}

namespace compensation_histogram_fixture {
inline constexpr unsigned summaryWidths[]={1,63,64,65,127,128,129,257,960};
inline constexpr unsigned summaryHeights[]={1,17,46,96,49,48,385,46,768};
inline std::uint64_t summaryHash(const panostitchkit::DjiCompensationHistogramSummary&r){
 std::uint64_t h=14695981039346656037ULL;
 auto bytes=[&](const void*p,std::size_t n){auto b=static_cast<const unsigned char*>(p);for(std::size_t i=0;i<n;++i)h=(h^b[i])*1099511628211ULL;};
 for(unsigned eye=0;eye<2;++eye){bytes(r.gray[eye].data(),r.gray[eye].size()*4);bytes(r.reversed_gray[eye].data(),r.reversed_gray[eye].size()*4);bytes(r.histogram[eye].data(),r.histogram[eye].size()*4);}return h;
}
}
