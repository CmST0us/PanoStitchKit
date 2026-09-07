#pragma once
#include "high_precision_tensor_fixture.hpp"
#include "panostitchkit/high_precision_prepare.hpp"
namespace hp_pyramid_fixture {
inline constexpr std::size_t shapes[][2]={{2,2},{2,3},{3,2},{3,3},{4,4},{5,7},{17,19},{32,24},{257,33},{3840,384},{6000,600},{7680,768}};
inline std::uint64_t hash(const std::vector<std::uint8_t>& bytes){std::uint64_t h=14695981039346656037ULL;for(auto b:bytes)h=(h^b)*1099511628211ULL;return h;}
}
