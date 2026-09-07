#include "research_ai_edge_reference.hpp"
// Explicit 1.2.11 research-only ABI probe; never linked into the SDK.
#import <Foundation/Foundation.h>
#import <CoreVideo/CoreVideo.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "../tests/pis_flow_ai_temporal_fixture.hpp"
namespace {
void require(bool ok,const char*message){if(!ok)throw std::runtime_error(message);}
std::string sha256(const char*path){std::ifstream in(path,std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(in),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream out;for(auto b:digest)out<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);return out.str();}
// edgeProcess 0x4c454 accesses only the fields supplied below. CommitWaitSep
// (0x6140c) messages nil command-buffer/queue in the zeroed local context.
// The native routine only reads row-vector pointers, not ownership metadata.
using ai_edge_reference::Fixture;
}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==3,"DualStitcher output.hpp required");
 require(sha256(argv[1])=="b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037","Unknown DualStitcher fingerprint");
 void*library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!library)throw std::runtime_error(dlerror());
 auto edge=reinterpret_cast<void(*)(void*)>(dlsym(library,"_ZN17stitching_modules13PISFlowAi_Sep11edgeProcessEv"));require(edge,"Native edgeProcess symbol missing");
 Dl_info info{};require(dladdr(reinterpret_cast<void*>(edge),&info)!=0,"Native address unavailable");require(reinterpret_cast<std::uintptr_t>(edge)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x4c454,"Native edgeProcess address changed");
 auto initialize=reinterpret_cast<void(*)(void*)>(dlsym(library,"_ZN17stitching_modules13PISFlowAi_Sep7initMpsEv"));require(initialize,"Native initMps missing");
 std::uint64_t hashes[2][3][4]{};std::size_t compared=0;
 for(unsigned mode=0;mode<2;++mode)
 for(unsigned shape=0;shape<3;++shape)for(unsigned frame=0;frame<4;++frame){
  const auto w=ai_temporal_fixture::widths[shape],h=ai_temporal_fixture::heights[shape];auto flow=ai_temporal_fixture::bidirectional(w,h,frame,0);Fixture native(flow);if(mode)native.box(initialize);edge(native.host.data());
  auto actual=mode?panostitchkit::finishDjiAiFusedFlow(flow):panostitchkit::processDjiPisFlowAiWrapEdges(flow.view());require(actual.ok(),"Local edge processing failed");std::vector<float>expected(w*h*2);
  for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x){for(unsigned c=0;c<2;++c){float value=native.rgba[y*native.stride+x*4+c];expected[(y*w+x)*2+c]=value;if(memcmp(&value,&actual.value().values[(y*w+x)*2+c],4)){std::cerr<<"mode="<<mode<<" shape="<<shape<<" frame="<<frame<<" x="<<x<<" y="<<y<<" channel="<<c<<" expected="<<std::hexfloat<<value<<" actual="<<actual.value().values[(y*w+x)*2+c]<<'\n';return 1;}}
   if(!mode)require(native.rgba[y*native.stride+x*4+2]==123 && native.rgba[y*native.stride+x*4+3]==123,"Native altered unused channels");}
  compared+=expected.size();hashes[mode][shape][frame]=ai_temporal_fixture::hash(expected);
 }
 std::ofstream out(argv[2]);out<<"// Native DJI Studio 1.2.11 edgeProcess and initMps output hashes.\n#pragma once\n#include <cstdint>\nnamespace ai_temporal_fixture {\n";
 for(unsigned mode=0;mode<2;++mode){out<<"inline constexpr std::uint64_t "<<(mode?"finish_hashes":"edge_hashes")<<"[3][4]={\n";for(auto&shape:hashes[mode]){out<<"{";for(auto h:shape)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},\n";}out<<"};\n";}out<<"}\n";out.close();require(bool(out),"Golden write failed");std::cout<<"edge_and_finished_float_values="<<compared<<" bit_mismatches=0\n";
 dlclose(library);
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
