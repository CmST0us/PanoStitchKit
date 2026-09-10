#pragma once
#include "compensation_images_fixture.hpp"
namespace compensation_initialization_fixture {
inline constexpr unsigned shapes[][2]={{257,17},{960,96},{2048,128},{3840,193},{8192,512},{16384,33}};
inline std::vector<std::uint32_t> words(const panostitchkit::DjiCompensationInitialization& a){
 std::vector<std::uint32_t> out;auto add=[&](auto v){std::uint32_t u;std::memcpy(&u,&v,4);out.push_back(u);};auto vec=[&](const auto& v){out.push_back(v.size());for(auto x:v)add(x);};
 add(std::uint32_t(a.dsp_width));add(std::uint32_t(a.dsp_height));const auto& o=a.options;
 add(std::uint32_t(o.block_width));add(std::uint32_t(o.render_width));add(o.masked_threshold);add(o.valid_threshold);add(o.curve_alpha);add(o.extent);add(std::uint32_t(o.include_dsp));
 const auto& s=a.state;vec(s.centers);for(const auto& v:s.current_means)vec(v);for(const auto& v:s.history.gains.values)vec(v);vec(s.history.gains.classes);vec(s.history.similarity);for(const auto& v:s.history.means)vec(v);for(const auto& v:s.history.normalized_histogram)vec(v);add(std::uint32_t(s.first_frame));return out;
}
inline std::uint64_t hash(const panostitchkit::DjiCompensationInitialization& a){std::uint64_t h=14695981039346656037ULL;for(auto x:words(a))for(unsigned j=0;j<4;++j)h=(h^((x>>(8*j))&255))*1099511628211ULL;return h;}
inline compensation_images_fixture::Input image(const panostitchkit::DjiCompensationInitialization& a,unsigned trial){
 compensation_images_fixture::Input in;in.options=a.options;in.state=a.state;
 auto format=trial%2?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
 in.first=compensation_histogram_fixture::input(a.dsp_width,a.dsp_height,0,trial+2,format);
 in.second=compensation_histogram_fixture::input(a.dsp_width,a.dsp_height,1,trial+2,format);
 return in;
}
}
