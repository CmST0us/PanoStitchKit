#pragma once
#include "compensation_histogram_fixture.hpp"
namespace compensation_prepare_fixture {
inline constexpr unsigned widths[]={1,17,257,960,1920,3840};
inline constexpr unsigned heights[]={1,31,96,129,128,257};
inline constexpr unsigned outputWidths[]={7,1,127,257,1920,1920};
inline constexpr unsigned outputHeights[]={9,1,193,64,128,129};
inline panostitchkit::Image input(unsigned w,unsigned h,unsigned eye,unsigned trial,panostitchkit::PixelFormat pf){
 if(h==1)return ai_temporal_fixture::image(w,h,eye,trial,pf);
 return compensation_histogram_fixture::input(w,h,eye,trial,pf);
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationPreparedImages& r){
 std::uint64_t h=14695981039346656037ULL;
 for(const auto* pair:{&r.cropped,&r.statistics})for(const auto& im:*pair)for(auto b:im.pixels)h=(h^b)*1099511628211ULL;
 return h;
}
}
