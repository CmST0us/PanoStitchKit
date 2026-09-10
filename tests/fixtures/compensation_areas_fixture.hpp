#pragma once
#include "compensation_blocks_fixture.hpp"
namespace compensation_areas_fixture {
inline constexpr unsigned heights[]={1,17,46,96,49,385,768,276};
struct Input {unsigned height;std::vector<std::int32_t> left,right,matches,ends;};
inline Input input(unsigned shape,unsigned trial){
 unsigned w=compensation_blocks_fixture::widths[shape],n=compensation_blocks_fixture::counts[shape],bw=compensation_blocks_fixture::blockWidths[shape];int h=heights[shape];
 Input out{unsigned(h),std::vector<std::int32_t>(w),std::vector<std::int32_t>(w),std::vector<std::int32_t>(w),std::vector<std::int32_t>(n)};
 for(unsigned i=0;i<n;++i)out.ends[i]=i+1<n?(i+1)*bw:w;
 for(unsigned x=0;x<w;++x){
  int a=h,b=h,m=h;
  if(trial==1)a=b=m=0;
  if(trial==2||trial==3){a=b=h*85/100;int overlap=std::max(a+b-h,0);m=overlap*(trial==2?70:40)/100;}
  if(trial>=4){a=(x*17+trial*7)%(h+1);b=(x*29+trial*31)%(h+1);m=trial==4?std::max(a+b-h,0):(x*43+trial*13)%(h+1);}
  out.left[x]=a;out.right[x]=b;out.matches[x]=m;
 }
 return out;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationAreas&v){std::uint64_t h=14695981039346656037ULL;auto bytes=[&](const void*p,std::size_t n){auto b=static_cast<const unsigned char*>(p);for(std::size_t i=0;i<n;++i)h=(h^b[i])*1099511628211ULL;};for(auto*p:{&v.overlap_valid,&v.usable,&v.initial_flags})bytes(p->data(),p->size()*4);for(auto*p:{&v.mismatch,&v.coverage})bytes(p->data(),p->size()*4);return h;}
}
