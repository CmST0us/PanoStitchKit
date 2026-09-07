#pragma once
#include "edge_compensation_regions_fixture.hpp"
namespace edge_compensation_solver_fixture {
struct Input {edge_compensation_regions_fixture::Input regions;panostitchkit::DjiEdgeCompensationBlocks previous;panostitchkit::DjiEdgeCompensationGrayStatistics gray;std::vector<float> mismatch;panostitchkit::DjiEdgeCompensationSolverOptions options;};
inline Input input(unsigned trial){Input a;a.regions=edge_compensation_regions_fixture::input(trial);a.previous.ends=a.regions.ends;a.previous.overlap_valid=a.regions.overlap;a.previous.classes=a.regions.classes;
 a.gray.peak_mass.resize(64);a.gray.similarity.resize(64);a.mismatch.resize(64);a.options.disable_brightness_boost=trial%2;a.options.difference_threshold=float(trial%7)*2;a.options.interior_threshold=float(trial%11)*2;
 for(unsigned c=0;c<6;++c){a.previous.gains[c].resize(64);for(unsigned b=0;b<64;++b)a.previous.gains[c][b]=float(int((b*3+c*7+trial)%31)-15)*.01f;}
 for(unsigned b=0;b<64;++b){a.gray.peak_mass[b]=trial%4==0?1:float((trial+b)%101)/100;a.gray.similarity[b]=trial%5==0?1:float((trial*3+b)%101)/100;a.mismatch[b]=float((trial+b)%11)/100;}
 if(trial>=128){unsigned w=a.regions.ends.back();constexpr float p[]={.05f,.15f,.2f,.4f,.6f,.8f,.85f,.95f};
  for(unsigned b=0;b<64;++b){a.previous.classes[b]=b==0||b==63?0:1;a.previous.overlap_valid[b]=(b+trial)%2;a.gray.peak_mass[b]=float(70+(trial+b)%31)/100;a.gray.similarity[b]=float(70+(trial*3+b)%31)/100;a.mismatch[b]=float((trial+b)%7)/100;}
  for(unsigned eye=0;eye<2;++eye)for(unsigned r=0;r<8;++r)for(unsigned x=0;x<w;++x){unsigned b=std::min(63u,x/std::max(1u,w/64));float base=20+float((trial+b*7)%190),l=float(int((trial+b)%55)-12),rr=float(int((trial*3+b)%55)-12);
   float delta=-(1-p[r])*l+p[r]*rr;if(trial%9==0)delta=float(int((r+trial+b)%21)-10);float n=float(a.regions.height);if(trial%13==0&&r==(b+trial)%8)n=0;
   a.regions.infos[eye][(24+r)*1920+x]=n;
   for(unsigned c=0;c<3;++c){float mean=c==0?base:128;float change=c==0?delta:delta*(c==1?.7f:-.6f);if(eye)mean+=change;mean=std::max(0.f,std::min(255.f,mean));a.regions.infos[eye][(c*8+r)*1920+x]=mean/255.0f*n;}
  }
 }
 if(trial>=1024){if(trial%2)std::swap(a.regions.infos[0],a.regions.infos[1]);if(trial%8==0){for(auto& plane:a.regions.infos)for(int x=0;x<a.regions.ends.back();++x)plane[(24+6)*1920+x]=0;for(auto& p:a.gray.peak_mass)p=.8f;for(auto& p:a.gray.similarity)p=.99f;a.options.difference_threshold=10;a.options.interior_threshold=0;}}
 return a;}
inline std::vector<std::uint32_t> words(const panostitchkit::DjiEdgeCompensationSolved& r){auto w=edge_compensation_regions_fixture::words(r.regions);for(const auto& v:r.blocks.gains)for(float x:v){std::uint32_t u;std::memcpy(&u,&x,4);w.push_back(u);}for(auto x:r.blocks.classes)w.push_back(x);return w;}
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationSolved& r){std::uint64_t h=14695981039346656037ULL;for(auto x:words(r))for(unsigned j=0;j<4;++j)h=(h^((x>>(8*j))&255))*1099511628211ULL;return h;}
}
