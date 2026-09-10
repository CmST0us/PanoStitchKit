#pragma once
#include "edge_compensation_interpolation_fixture.hpp"
namespace edge_compensation_postprocess_fixture {
inline std::uint64_t hash(const panostitchkit::DjiEdgeCompensationPostprocessed& r){
 std::uint64_t h=14695981039346656037ULL;
 auto add=[&](const auto& v){for(float f:v){std::uint32_t u;std::memcpy(&u,&f,4);for(unsigned j=0;j<4;++j)h=(h^((u>>(j*8))&255))*1099511628211ULL;}};
 for(const auto& v:r.blocks.gains)add(v);for(const auto& v:r.history.y_gains)add(v);for(const auto& v:r.columns.filtered)add(v);for(const auto& v:r.columns.gains)add(v);return h;
}
}
