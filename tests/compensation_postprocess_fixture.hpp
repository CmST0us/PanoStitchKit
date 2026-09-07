#pragma once
#include "compensation_gain_column_smoothing_fixture.hpp"
namespace compensation_postprocess_fixture {
struct Input {
 panostitchkit::DjiCompensationBlockGains gains;
 panostitchkit::DjiCompensationGrayStatistics gray;
 panostitchkit::DjiCompensationBlocks blocks;
 panostitchkit::DjiCompensationAreas areas;
 panostitchkit::DjiCompensationHistory history;
 std::array<std::vector<float>,2> column_gray;
 panostitchkit::DjiCompensationTemporalOptions temporal;
 std::size_t render_width;
 bool include_dsp;
 float extent;
};
inline Input input(unsigned shape,unsigned trial){
 auto base=compensation_gain_interpolation_fixture::input(shape+3,trial);Input in;
 in.gains=base.gains;in.gray=base.gray;in.blocks=base.blocks;in.areas=base.areas;
 auto n=in.gains.classes.size();in.blocks.ends.resize(n);in.blocks.peak_groups.resize(n);in.areas.coverage.resize(n);in.gray.peak_mass.resize(n);
 in.history.gains=in.gains;in.history.normalized_histogram=in.gray.normalized_histogram;
 const std::vector<unsigned> widths{1,base.width/2,base.width,base.width+17,base.width*2,base.width*3,4096,8192};in.render_width=widths.at(trial%8);in.include_dsp=trial%3!=0;in.extent=trial%2?2:1;in.temporal.first_frame=trial%4==0;
 for(std::size_t i=0;i<n;++i){in.blocks.ends[i]=int((i+1)*base.width/n);in.blocks.peak_groups[i]=trial%3?int(i/3):0;in.areas.coverage[i]=trial%5==0&&i%2?0:0.75f;if(trial%2&&in.areas.initial_flags[i])in.areas.initial_flags[i]=int((i+trial)%4+1);in.gray.peak_mass[i]=trial%3?float((i+trial)%11)/10:0.8f;
  for(unsigned c=0;c<6;++c)in.history.gains.values[c][i]=0.7f+float((i*17+c*13+trial*3)%601)/1000;
 }
 for(unsigned eye=0;eye<2;++eye){auto& h=in.history.normalized_histogram[eye];if(trial%3==1)std::rotate(h.begin(),h.begin()+24,h.end());
  in.column_gray[eye].resize(base.width);for(unsigned x=0;x<base.width;++x)in.column_gray[eye][x]=float((x*313+eye*53+trial*31)%25501)/100;
 }
 return in;
}
inline std::vector<std::uint32_t> words(const panostitchkit::DjiCompensationPostprocessedGains& out){auto r=compensation_gain_column_smoothing_fixture::words(out.columns);auto add=[&](const auto& v){for(auto f:v){std::uint32_t u;std::memcpy(&u,&f,4);r.push_back(u);}};for(const auto& v:out.gains.values)add(v);add(out.gains.classes);for(const auto& v:out.means)add(v);return r;}
inline std::uint64_t hash(const panostitchkit::DjiCompensationPostprocessedGains& out){std::uint64_t h=1469598103934665603ULL;for(auto u:words(out))for(unsigned b=0;b<4;++b){h^=(u>>(8*b))&255;h*=1099511628211ULL;}return h;}
}
