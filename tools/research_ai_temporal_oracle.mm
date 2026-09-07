#include "research_ai_temporal_reference.hpp"
// 1.2.11 native Metal oracle for prepareMotionAiShader + EMAMotionFilterFusedShader.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "../tests/pis_flow_ai_temporal_fixture.hpp"
namespace {
void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}
using ai_temporal_reference::Native;
}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==3,"metallib output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 std::cout<<"metallib_sha256="<<sha.str()<<'\n';
 // Fingerprint is filled from the 1.2.11 snapshot before running this oracle.
 require(sha.str()=="5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087","Unknown reference Metal library");
 std::uint64_t hashes[2][3][2][4]{},fusion_hashes[3][4]{};std::size_t compared=0,fusion_compared=0;
 for(unsigned mode=0;mode<2;++mode)
 for(unsigned shape=0;shape<3;++shape)for(unsigned format=0;format<2;++format){
  auto w=ai_temporal_fixture::widths[shape],h=ai_temporal_fixture::heights[shape];auto pf=format?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  Native native(argv[1],w,h,pf);panostitchkit::DjiAiFusedTemporalFilter local;
  for(unsigned frame=0;frame<4;++frame){auto a=ai_temporal_fixture::image(w,h,0,frame,pf),b=ai_temporal_fixture::image(w,h,1,frame,pf);auto f=ai_temporal_fixture::flow(w,h,frame);auto left=ai_temporal_fixture::bidirectional(w,h,frame,0),right=ai_temporal_fixture::bidirectional(w,h,frame,1);
   if(mode){f.width=w;f.height=h;f.row_stride=w*2;f.values=native.fuse(left,right);auto cpu=panostitchkit::fuseDjiPisFlowAiFlows(left.view(),right.view(),7);require(cpu.ok(),"CPU fusion failed");require(cpu.value().values.size()==f.values.size()&&!memcmp(cpu.value().values.data(),f.values.data(),f.values.size()*4),"CPU/native fusion differs");fusion_compared+=f.values.size();fusion_hashes[shape][frame]=ai_temporal_fixture::hash(f.values);}
   auto expected=native.run(a,b,f,frame==0);auto actual=mode?local.processBidirectional(a.view(),b.view(),left,right):local.process(a.view(),b.view(),f);if(!actual)throw std::runtime_error(actual.status().message);
   for(std::size_t i=0;i<expected.size();++i)if(memcmp(&expected[i],&actual.value().values[i],4)){std::cerr<<"mode="<<mode<<" shape="<<shape<<" format="<<format<<" frame="<<frame<<" cell="<<i<<" expected="<<std::hexfloat<<expected[i]<<" actual="<<actual.value().values[i]<<'\n';return 1;}
   compared+=expected.size();hashes[mode][shape][format][frame]=ai_temporal_fixture::hash(expected);
  }
 }
 std::ofstream out(argv[2]);out<<"// Native DJI Studio 1.2.11 calcFlow first-frame branch + Metal temporal hashes.\n#pragma once\n#include <cstdint>\nnamespace ai_temporal_fixture {\n";
 for(unsigned mode=0;mode<2;++mode){out<<"inline constexpr std::uint64_t "<<(mode?"bidirectional_hashes":"hashes")<<"[3][2][4]={\n";for(auto&shape:hashes[mode]){out<<"{";for(auto&fmt:shape){out<<"{";for(auto h:fmt)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},";}out<<"},\n";}out<<"};\n";}
 out<<"inline constexpr std::uint64_t fusion_hashes[3][4]={\n";for(auto&shape:fusion_hashes){out<<"{";for(auto h:shape)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},\n";}out<<"};\n}\n";
 out.close();require(bool(out),"Golden write failed");std::cout<<"temporal_float_values="<<std::dec<<compared<<" fusion_float_values="<<fusion_compared<<" bit_mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
