#pragma once
#include "compensation_gain_temporal_fixture.hpp"
namespace compensation_history_fixture {
struct Input {
 panostitchkit::DjiCompensationBlockGains gains;
 panostitchkit::DjiCompensationGrayStatistics gray;
 panostitchkit::DjiCompensationHistogramSummary summary;
 panostitchkit::DjiCompensationAreas areas;
 panostitchkit::DjiCompensationHistory history;
 bool first_frame=false;
};
inline Input input(unsigned shape,unsigned trial){
 auto temporal=compensation_gain_temporal_fixture::input(shape,trial);Input in;
 in.areas=temporal.areas;in.gains=temporal.gains;in.gray=temporal.gray;in.history.gains=temporal.previous;in.history.normalized_histogram=temporal.previous_histogram;in.first_frame=trial%3==0;
 auto n=in.gains.classes.size();in.gray.similarity.resize(n);in.history.similarity.resize(n);
 for(unsigned eye=0;eye<2;++eye){in.gray.means[eye].resize(n);in.history.means[eye].resize(n);in.summary.histogram[eye].resize(64*24);
  for(std::size_t i=0;i<64*24;++i)in.summary.histogram[eye][i]=int((i*17+trial*11+eye*7)%12345+1);
  for(std::size_t i=0;i<n;++i){in.gray.means[eye][i]=float((i*47+trial*13+eye*101)%1001)/1000;in.history.means[eye][i]=float((i*61+trial*29+eye*37)%1001)/1000;}
 }
 for(std::size_t i=0;i<n;++i){in.gray.similarity[i]=float((i*31+trial*17)%1001)/1000;in.history.similarity[i]=float((i*19+trial*7)%1001)/1000;}
 return in;
}
inline std::vector<std::uint32_t> words(const Input& in){
 std::vector<std::uint32_t> out;auto add=[&](const auto& v){for(auto x:v){std::uint32_t word;static_assert(sizeof(x)==4);std::memcpy(&word,&x,4);out.push_back(word);}};
 for(const auto& v:in.history.gains.values)add(v);add(in.history.gains.classes);add(in.history.similarity);
 for(unsigned eye=0;eye<2;++eye){add(in.history.means[eye]);add(in.history.normalized_histogram[eye]);add(in.gray.normalized_histogram[eye]);add(in.summary.histogram[eye]);}
 return out;
}
inline std::uint64_t hash(const Input& in){std::uint64_t h=1469598103934665603ULL;for(auto word:words(in))for(unsigned byte=0;byte<4;++byte){h^=(word>>(8*byte))&255;h*=1099511628211ULL;}return h;}
}
