#pragma once
#include "ai_compensation_corrected_fixture.hpp"
namespace ai_cylinder_cpst_fixture {
inline std::vector<std::uint32_t> words(const panostitchkit::DjiPisFlowAiSepCpstPayload& p){
 std::vector<std::uint32_t> out{std::uint32_t(p.factor_width),std::uint32_t(p.ext_alpha_h),std::uint32_t(p.edge_ext_alpha_h),p.valid?1u:0u};
 for(auto* v:{&p.y00,&p.cr00,&p.cb00,&p.y01,&p.cr01,&p.cb01,&p.alpha00,&p.alpha01,&p.mean_gray00,&p.mean_gray01,&p.edge_y_00,&p.edge_cr_00,&p.edge_cb_00,&p.edge_y_01,&p.edge_cr_01,&p.edge_cb_01,&p.edge_alpha_00,&p.edge_alpha_01})for(float x:*v){std::uint32_t u;std::memcpy(&u,&x,4);out.push_back(u);}return out;
}
inline std::uint64_t hash(const panostitchkit::DjiPisFlowAiSepCpstPayload& p){std::uint64_t h=14695981039346656037ULL;for(auto x:words(p))for(unsigned b=0;b<4;++b)h=(h^((x>>(8*b))&255))*1099511628211ULL;return h;}
}
