#pragma once
#include "edge_compensation_fixture.hpp"
namespace edge_compensation_blocks_fixture {
struct Input {panostitchkit::DjiEdgeCompensationBlocks blocks;panostitchkit::DjiEdgeCompensationSpatialStatistics stats;float y,chroma;};
inline Input input(unsigned trial){
 Input r{};r.blocks=edge_compensation_fixture::input(6,trial%64).blocks;r.y=trial%7==0?0.0f:trial%7==1?1.0f:.8f;r.chroma=trial%9==0?0.0f:trial%9==1?1.0f:.35f;
 std::uint32_t seed=trial*971+97;auto random=[&](){seed=seed*1664525u+1013904223u;return seed;};
 for(unsigned i=0;i<64;++i){r.stats.groups.push_back(trial%4==0?0:trial%4==1?int(i%2):int((i*i+trial)%7));
  r.blocks.overlap_valid[i]=trial%3==0?1:trial%3==1?0:int(random()%2);
  r.blocks.classes[i]=trial%5==0?1:int(random()%5);
  for(unsigned c=0;c<6;++c){float v=float(int(random()%2049)-1024)/512.0f;
   switch(trial%8){case 0:v*=.1f;break;case 1:v=1+v*.01f;break;case 2:v=i%13?0.1f:2.0f;break;
    case 3:v=c%2?1.1f:.9f;break;case 4:v=0;break;case 5:v=std::copysign(0.0f,float(int(i%2)-1));break;default:break;}
   r.blocks.gains[c][i]=v;
  }
 }
 for(unsigned eye=0;eye<2;++eye){auto& h=r.stats.histogram[eye];h.resize(1024);
  for(unsigned i=0;i<64;++i){float total=0;for(unsigned j=0;j<16;++j){float v=float(random()%1000);
   switch(trial%6){case 0:v=0;break;case 1:v=1;break;case 2:v=j==(i+eye)%16?1:0;break;case 3:v=j==eye?1:0;break;default:break;}
   h[i*16+j]=v;total+=v;}
   if(total)for(unsigned j=0;j<16;++j)h[i*16+j]/=total;
  }
 }
 return r;
}
inline std::vector<std::uint32_t> words(const std::array<std::vector<float>,6>& v){std::vector<std::uint32_t> out;for(const auto& a:v)for(float f:a){std::uint32_t u;std::memcpy(&u,&f,4);out.push_back(u);}return out;}
inline std::uint64_t hash(const std::array<std::vector<float>,6>& v){std::uint64_t h=14695981039346656037ULL;for(auto u:words(v))for(unsigned j=0;j<4;++j)h=(h^((u>>(j*8))&255))*1099511628211ULL;return h;}
}
