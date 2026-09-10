#pragma once
#include "compensation_gain_columns_fixture.hpp"
namespace compensation_gain_column_smoothing_fixture {
struct Input {
 panostitchkit::DjiCompensationColumnGains columns;
 panostitchkit::DjiCompensationBlocks blocks;
 panostitchkit::DjiCompensationAreas areas;
 std::vector<std::int32_t> classes;
 std::size_t dsp_width;
 float extent;
};
inline Input input(unsigned shape,unsigned trial){
 auto base=compensation_gain_columns_fixture::input(shape,trial);Input in;in.blocks=base.blocks;in.classes=base.gains.classes;in.dsp_width=base.gray[0].size();
 in.extent=trial%4==0?0.5f:trial%4==1?1.0f:trial%4==2?1.00000012f:2.5f;
 auto n=in.classes.size();in.blocks.peak_groups.resize(n);in.areas.overlap_valid.resize(n);in.areas.coverage.resize(n);
 const std::vector<float> coverages{0,0.009999999f,0.01f,0.010000001f,0.25f,1};
 for(std::size_t i=0;i<n;++i){in.blocks.peak_groups[i]=trial%3?int(i/3):0;in.areas.overlap_valid[i]=trial%3==2?int(i%2):1;in.areas.coverage[i]=trial%3?coverages.at((trial+i)%6):1;if(trial%3==0)in.classes[i]=1;}
 for(unsigned kind=0;kind<2;++kind){if(kind&&!base.include_dsp)continue;auto& buffers=kind?in.columns.dsp:in.columns.render;auto w=kind?in.dsp_width:base.render_width;
  for(unsigned eye=0;eye<2;++eye){buffers[eye].resize(w*4);for(std::size_t x=0;x<w;++x){for(unsigned c=0;c<3;++c)buffers[eye][x*4+c]=base.gains.values[eye*3+c][x%n];buffers[eye][x*4+3]=base.gray[eye][x%in.dsp_width]/255;}
   buffers[eye+2]=buffers[eye];if(trial%5==0)for(float& f:buffers[eye+2])f*=0.75f;
  }
 }
 return in;
}
inline std::vector<std::uint32_t> words(const panostitchkit::DjiCompensationSmoothedColumns& out){auto r=compensation_gain_columns_fixture::words(out.columns);auto add=[&](const auto& vs){for(const auto& v:vs)for(float f:v){std::uint32_t u;std::memcpy(&u,&f,4);r.push_back(u);}};add(out.gains);add(out.gray);return r;}
inline std::uint64_t hash(const panostitchkit::DjiCompensationSmoothedColumns& out){std::uint64_t h=1469598103934665603ULL;for(auto u:words(out))for(unsigned b=0;b<4;++b){h^=(u>>(8*b))&255;h*=1099511628211ULL;}return h;}
}
