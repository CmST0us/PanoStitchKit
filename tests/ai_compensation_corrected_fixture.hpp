#pragma once
#include "ai_compensation_analyzer_fixture.hpp"
namespace ai_compensation_corrected_fixture {
inline std::vector<std::uint32_t> words(const panostitchkit::DjiAiCompensation& p){
 std::vector<std::uint32_t> out;for(const auto* pair:{&p.vertical_alpha,&p.horizontal_factors,&p.edge_gains})for(const auto& v:*pair)for(float f:v){std::uint32_t u;std::memcpy(&u,&f,4);out.push_back(u);}return out;
}
inline std::uint64_t parameterHash(const panostitchkit::DjiAiCompensation& p){std::uint64_t h=14695981039346656037ULL;for(auto x:words(p))for(unsigned b=0;b<4;++b)h=(h^((x>>(8*b))&255))*1099511628211ULL;return h;}
inline std::uint64_t imageHash(const std::array<panostitchkit::Image,2>& images){std::uint64_t h=14695981039346656037ULL;for(const auto& im:images)for(auto b:im.pixels)h=(h^b)*1099511628211ULL;return h;}
}
