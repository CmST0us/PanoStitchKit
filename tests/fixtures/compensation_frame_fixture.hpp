#pragma once
#include "compensation_gain_solver_fixture.hpp"
#include "compensation_postprocess_fixture.hpp"
#include "compensation_history_fixture.hpp"
namespace compensation_frame_fixture {
struct Input {
 panostitchkit::DjiCompensationColorStatistics color;
 panostitchkit::DjiCompensationGrayStatistics gray;
 panostitchkit::DjiCompensationBlocks blocks;
 panostitchkit::DjiCompensationAreas areas;
 panostitchkit::DjiCompensationHistory history;
 panostitchkit::DjiCompensationHistogramSummary summary;
 std::size_t render_width;
 bool include_dsp,first_frame;
 float extent;
};
inline Input input(unsigned shape,unsigned trial){
 auto base=compensation_gain_solver_fixture::input(shape+3,trial);Input in;
 in.color=base.color;in.gray=base.gray;in.blocks=base.blocks;in.areas=base.areas;in.history.gains=base.previous;
 auto n=in.blocks.ends.size(),width=in.color.counts.size()/4;in.history.gains.classes.assign(n,1);in.history.similarity.assign(n,0.5f);
 in.blocks.centers.resize(n);in.blocks.peak_groups.resize(n);in.areas.initial_flags.resize(n);
 const std::vector<unsigned> renders{1,unsigned(width/2),unsigned(width),unsigned(width+17),unsigned(width*2),4096};in.render_width=renders.at(trial%6);in.include_dsp=trial%3!=0;in.first_frame=trial%4==0;in.extent=trial%2?2:1;
 for(std::size_t i=0;i<n;++i){in.blocks.centers[i]=int(i? (in.blocks.ends[i-1]+in.blocks.ends[i])/2:in.blocks.ends[i]/2);in.blocks.peak_groups[i]=int(i/3);in.areas.initial_flags[i]=int((i+trial)%5);}
 for(unsigned eye=0;eye<2;++eye){
  in.gray.normalized_histogram[eye].assign(n*24,0);in.history.normalized_histogram[eye].assign(n*24,0);in.history.means[eye].resize(n);in.summary.histogram[eye].resize(64*24);in.summary.gray[eye].resize(width);
  for(std::size_t i=0;i<n;++i){in.history.means[eye][i]=float((i*17+trial*7+eye*31)%1001)/1000;
   for(unsigned b=0;b<24;++b){in.gray.normalized_histogram[eye][i*24+b]=trial%3?float(b==(i+trial+eye*5)%24):1.0f/24;in.history.normalized_histogram[eye][i*24+b]=trial%3?float(b==(i+trial+eye*5+trial%2)%24):1.0f/24;}
  }
  for(std::size_t x=0;x<width;++x)in.summary.gray[eye][x]=float((x*313+eye*53+trial*31)%25501)/100;
  for(std::size_t i=0;i<64*24;++i)in.summary.histogram[eye][i]=int((i*13+trial*7)%1001);
 }
 return in;
}
inline std::vector<std::uint32_t> words(const panostitchkit::DjiCompensationSolvedFrame& out){auto r=compensation_postprocess_fixture::words(out.output);
 auto add=[&](const auto& v){for(auto f:v){std::uint32_t u;std::memcpy(&u,&f,4);r.push_back(u);}};
 for(const auto& v:out.factors.values)add(v);add(out.factors.classes);
 compensation_history_fixture::Input history;history.history=out.history;history.gray=out.gray;history.summary=out.summary;auto h=compensation_history_fixture::words(history);r.insert(r.end(),h.begin(),h.end());return r;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationSolvedFrame& out){std::uint64_t h=1469598103934665603ULL;for(auto u:words(out))for(unsigned b=0;b<4;++b){h^=(u>>(8*b))&255;h*=1099511628211ULL;}return h;}
}
