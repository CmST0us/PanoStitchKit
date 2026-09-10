#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include <algorithm>
namespace compensation_blocks_fixture {
inline constexpr unsigned widths[]={1,63,64,65,129,257,960,8192};
inline constexpr unsigned blockWidths[]={1,1,1,1,2,4,15,128};
inline constexpr unsigned counts[]={1,63,64,64,64,64,64,64};
inline std::vector<std::int32_t> centers(unsigned shape){std::vector<std::int32_t> v(counts[shape]);for(unsigned i=0;i<v.size();++i)v[i]=(i*31+7)%widths[shape];return v;}
inline std::vector<std::int32_t> peaks(unsigned shape,unsigned trial){
 int w=widths[shape];std::vector<std::int32_t> p;
 if(trial==1)p={w/2};
 if(trial==2)p={0,w-1};
 if(trial==3)for(int x=0;x<w;x+=2)p.push_back(x);
 if(trial==4)for(unsigned i=0;i<counts[shape]*2;++i)p.push_back((i*blockWidths[shape]+blockWidths[shape]/2)%w);
 if(trial==5)p={w/4,w/4,w/2,3*w/4};
 std::sort(p.begin(),p.end());return p;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationBlocks&b){std::uint64_t h=14695981039346656037ULL;for(auto*v:{&b.ends,&b.centers,&b.peak_groups,&b.column_blocks})for(auto x:*v)for(unsigned i=0;i<4;++i)h=(h^((std::uint32_t(x)>>(i*8))&255))*1099511628211ULL;return h;}
}
