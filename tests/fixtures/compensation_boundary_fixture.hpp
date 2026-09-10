#pragma once
#include "compensation_areas_fixture.hpp"
#include "compensation_histogram_fixture.hpp"
#include <cmath>
namespace compensation_boundary_fixture {
inline constexpr unsigned widths[]={1,24,25,63,64,65,129,257,960,8192};
struct Input {panostitchkit::DjiCompensationHistogramSummary summary;panostitchkit::DjiCompensationHistogram partial;std::vector<std::int32_t> centers;unsigned height=96,block_width;float alpha;};
inline Input input(unsigned shape,unsigned trial){
 Input in;auto w=widths[shape],n=std::min(64u,w);in.block_width=w/n;in.alpha=trial==3?0.8f:trial==6?1.0f:trial==7?0.1f:0.0f;
 in.centers.resize(n);for(unsigned i=0;i<n;++i)in.centers[i]=(i*in.block_width+in.block_width/2)%w;
 in.partial.valid_left.resize(w);in.partial.valid_right.resize(w);in.partial.matches.resize(w);
 for(unsigned x=0;x<w;++x){in.partial.valid_left[x]=96-(x*7)%31;in.partial.valid_right[x]=96-(x*11)%31;in.partial.matches[x]=(x*19+trial*13)%97;}
 for(unsigned eye=0;eye<2;++eye){auto& v=in.summary.gray[eye];v.resize(w);in.summary.histogram[eye].assign(1536,0);
  for(unsigned x=0;x<w;++x){float value=37.0f;
   if(trial==1)value=x%2?255.0f:0.0f;
   if(trial==2)value=float((x+eye)%17)*7.0f;
   if(trial==3||trial==6)value=float((x*137+eye*251+trial*73)%4096)*(255.0f/4095.0f);
   if(trial==4)value=x%2?0.7f:0.0f;
   if(trial==5)value=x%2?std::nextafter(0.7f,1.0f):0.0f;
   if(trial==7)value=x%31==0?200.0f:3.0f;
   v[x]=value;
  }
  in.summary.reversed_gray[eye].assign(v.rbegin(),v.rend());
 }
 return in;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationBoundary&r){
 std::uint64_t h=compensation_histogram_fixture::summaryHash(r.filtered);
 auto mix=[&](std::uint64_t v){for(unsigned i=0;i<8;++i)h=(h^((v>>(i*8))&255))*1099511628211ULL;};
 for(auto peak:r.peaks)mix(std::uint32_t(peak));mix(compensation_blocks_fixture::hash(r.blocks));mix(compensation_areas_fixture::hash(r.areas));return h;
}
}
