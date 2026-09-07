#pragma once
#include "edge_compensation_blocks_fixture.hpp"
namespace edge_compensation_history_fixture {
struct Input {
 panostitchkit::DjiEdgeCompensationBlocks blocks;
 panostitchkit::DjiEdgeCompensationSpatialStatistics stats;
 panostitchkit::DjiEdgeCompensationScratch scratch;
 panostitchkit::DjiEdgeCompensationHistory history;
 bool first;
};
inline Input input(unsigned trial,unsigned frame){
 auto base=edge_compensation_blocks_fixture::input(trial*6+frame),old=edge_compensation_blocks_fixture::input(trial*6+frame+17);
 Input r{base.blocks,base.stats,{},{},frame%2==0};constexpr unsigned widths[]={1,65,257,960,1920,3840};
 for(unsigned eye=0;eye<2;++eye){r.history.histogram[eye]=old.stats.histogram[eye];r.history.y_gains[eye]=old.blocks.gains[eye];
  r.scratch.histogram[eye].resize(1024+(trial%3)*37);for(unsigned j=0;j<r.scratch.histogram[eye].size();++j)r.scratch.histogram[eye][j]=j*997+eye*31+frame+1;}
 for(unsigned j=0;j<64;++j){r.scratch.similarity.push_back(float((j*7+trial+frame)%101)/100.0f);r.history.similarity.push_back(-99);r.history.classes.push_back(4);}
 for(unsigned c=0;c<3;++c){auto& v=r.scratch.columns[c];v.resize(widths[trial%6]);for(unsigned j=0;j<v.size();++j)v[j]=j*59+c+1;}
 return r;
}
inline std::vector<std::uint32_t> words(const Input& r){std::vector<std::uint32_t> out;
 auto add=[&](const auto& v){for(auto f:v){static_assert(sizeof(f)==4);std::uint32_t w;std::memcpy(&w,&f,4);out.push_back(w);}};
 for(const auto& v:r.blocks.gains)add(v);add(r.blocks.ends);add(r.blocks.classes);add(r.blocks.overlap_valid);
 for(const auto& v:r.stats.histogram)add(v);add(r.stats.groups);
 add(r.scratch.similarity);for(const auto& v:r.scratch.histogram)add(v);for(const auto& v:r.scratch.columns)add(v);
 for(const auto& v:r.history.y_gains)add(v);for(const auto& v:r.history.histogram)add(v);add(r.history.similarity);add(r.history.classes);out.push_back(r.first);return out;
}
inline std::uint64_t hash(const Input& r){std::uint64_t h=14695981039346656037ULL;for(auto w:words(r))for(unsigned j=0;j<4;++j)h=(h^((w>>(j*8))&255))*1099511628211ULL;return h;}
}
