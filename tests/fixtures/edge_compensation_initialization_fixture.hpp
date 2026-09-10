#pragma once
#include "edge_compensation_frame_fixture.hpp"
namespace edge_compensation_initialization_fixture {
inline constexpr unsigned shapes[][2]={{64,31},{257,47},{960,96},{1920,384},{2048,128},{3840,73},{7680,256},{8192,512},{16384,16},{1024,1023},{257,256},{4096,155}};
inline std::vector<std::uint32_t> words(const panostitchkit::DjiEdgeCompensationInitialization& a){
 std::vector<std::uint32_t> out;auto add=[&](auto v){std::uint32_t u;std::memcpy(&u,&v,4);out.push_back(u);};auto vec=[&](const auto& v){out.push_back(v.size());for(auto x:v)add(x);};
 add(std::uint32_t(a.dsp_width));add(a.image_difference_threshold);
 const auto& o=a.options;add(std::uint32_t(o.height));add(std::uint32_t(o.block_width));add(std::uint32_t(o.render_width));add(o.curve_alpha);add(o.masked_threshold);add(o.extent);add(o.temporal_strength);add(o.solver.difference_threshold);add(o.solver.interior_threshold);add(std::uint32_t(o.solver.disable_brightness_boost));
 const auto& s=a.state;vec(s.centers);for(const auto& v:s.gains)vec(v);for(const auto& v:s.history.y_gains)vec(v);for(const auto& v:s.history.histogram)vec(v);vec(s.history.similarity);vec(s.history.classes);add(std::uint32_t(s.first_frame));return out;
}
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationInitialization& a){std::uint64_t h=14695981039346656037ULL;for(auto x:words(a))for(unsigned b=0;b<4;++b)h=(h^((x>>(8*b))&255))*1099511628211ULL;return h;}
inline edge_compensation_frame_fixture::Input frame(const panostitchkit::DjiEdgeCompensationInitialization& a){
 auto in=edge_compensation_frame_fixture::input(3,0);float old_height=float(in.options.height),height=float(a.options.height);
 for(auto& eye:in.frame.light_infos)for(unsigned r=0;r<8;++r)for(unsigned x=0;x<1920;++x){for(unsigned c=0;c<3;++c)eye[(c*8+r)*1920+x]=std::min(height,(eye[(c*8+r)*1920+x]/old_height)*height);eye[(24+r)*1920+x]=height;}
 for(auto& c:in.frame.columns)for(auto& n:c)n=std::int32_t(a.options.height);
 in.options=a.options;return in;
}
}
