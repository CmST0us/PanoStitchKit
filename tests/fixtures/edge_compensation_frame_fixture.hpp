#pragma once
#include "edge_compensation_solver_fixture.hpp"
#include "edge_compensation_gray_fixture.hpp"
#include "edge_compensation_areas_fixture.hpp"
namespace edge_compensation_frame_fixture {
struct Input {panostitchkit::DjiEdgeCompensationFrameInput frame;panostitchkit::DjiEdgeCompensationFrameOptions options;};
inline Input input(unsigned sequence,unsigned frame){unsigned trial=128+sequence+frame*4;auto seed=edge_compensation_solver_fixture::input(trial);Input a;a.frame.light_infos=std::move(seed.regions.infos);a.frame.histogram=edge_compensation_gray_fixture::input(trial);unsigned w=seed.regions.ends.back(),h=seed.regions.height;
 a.options.height=h;a.options.block_width=seed.regions.bw;a.options.render_width=sequence%2?3840:257;a.options.curve_alpha=sequence%3==0?0:sequence%3==1?.35f:.98f;a.options.extent=sequence%5?2:1;a.options.preceding_overlap=sequence%2;a.options.solver=seed.options;
 for(unsigned c=0;c<3;++c)a.frame.columns[c].resize(w);for(unsigned x=0;x<w;++x){a.frame.columns[0][x]=h;a.frame.columns[1][x]=h;a.frame.columns[2][x]=(trial%3==0&&x%7==0)?0:h;}
 for(unsigned eye=0;eye<2;++eye){auto& v=a.frame.curves[eye*2];v.resize(w);for(unsigned x=0;x<w;++x)v[x]=sequence%4==0?40:float((x*3+trial+eye*11)%255);a.frame.curves[eye*2+1]=std::vector<float>(v.rbegin(),v.rend());}return a;}
inline panostitchkit::DjiEdgeCompensationFrameState initial(unsigned sequence){auto a=input(sequence,0);unsigned w=a.frame.columns[0].size();panostitchkit::DjiEdgeCompensationFrameState s;s.centers.resize(64);for(unsigned i=0;i<64;++i)s.centers[i]=(i*w/64+(i+1)*w/64)/2;for(auto& g:s.gains)g.assign(64,0);for(auto& h:s.history.histogram)h.assign(1024,0);for(auto& g:s.history.y_gains)g.assign(64,0);s.history.classes.assign(64,4);s.history.similarity.assign(64,0);return s;}
inline std::vector<std::uint32_t> words(const panostitchkit::DjiEdgeCompensationFrame& r){std::vector<std::uint32_t> w;auto add=[&](const auto& v){for(auto x:v){std::uint32_t u;std::memcpy(&u,&x,4);w.push_back(u);}};auto history=[&](const auto& h){for(const auto& v:h.y_gains)add(v);for(const auto& v:h.histogram)add(v);add(h.classes);add(h.similarity);};
 for(const auto& v:r.searched.curves)add(v);w.push_back(r.searched.peaks.size());add(r.searched.peaks);for(const auto* v:{&r.searched.boundary.ends,&r.searched.boundary.centers,&r.searched.boundary.groups})add(*v);add(edge_compensation_areas_fixture::words(r.searched.areas));add(edge_compensation_gray_fixture::words(r.gray));add(edge_compensation_solver_fixture::words(r.solved));
 for(const auto& v:r.postprocessed.blocks.gains)add(v);add(r.postprocessed.blocks.classes);for(const auto& v:r.postprocessed.columns.filtered)add(v);for(const auto& v:r.postprocessed.columns.gains)add(v);history(r.postprocessed.history);
 add(r.next.centers);for(const auto& v:r.next.gains)add(v);history(r.next.history);w.push_back(r.next.first_frame);return w;}
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationFrame& r){std::uint64_t h=14695981039346656037ULL;for(auto x:words(r))for(unsigned j=0;j<4;++j)h=(h^((x>>(8*j))&255))*1099511628211ULL;return h;}
}
