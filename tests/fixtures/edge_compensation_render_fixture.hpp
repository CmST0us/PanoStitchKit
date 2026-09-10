#pragma once
#include "ai_warp_fixture.hpp"
namespace edge_compensation_render_fixture {
inline constexpr unsigned widths[]={257,113,960,2048,65,257},heights[]={46,96,768,16,129,47};
inline panostitchkit::Image input(unsigned shape,unsigned eye,unsigned trial,unsigned format){return ai_warp_fixture::compensationImage(widths[shape],heights[shape],eye,trial,format?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8);}
inline std::uint64_t hash(const std::array<panostitchkit::Image,2>& images){std::uint64_t h=14695981039346656037ULL;for(const auto& im:images)for(auto b:im.pixels)h=(h^b)*1099511628211ULL;return h;}
}
