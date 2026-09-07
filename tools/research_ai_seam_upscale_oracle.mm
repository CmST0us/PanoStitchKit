// Native 1.2.11 host routine; research only, no framework in offline tests.
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <array>
#include <cstring>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "panostitchkit/seam.hpp"
#include "../tests/ai_seam_upscale_fixture.hpp"
@interface SeamBuffer : NSObject
@property(nonatomic,assign) void* storage;
- (void*)contents;
@end
@implementation SeamBuffer
- (void*)contents {return self.storage;}
@end
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==3,"DualStitcher output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 require(sha.str()=="b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037","Reference fingerprint mismatch");
 void* library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);require(library,"Reference load failed");
 auto upscale=reinterpret_cast<void(*)(void*)>(dlsym(library,"_ZN17stitching_modules13PISFlowAi_Sep19upscaleSeamToBufferEv"));require(upscale,"Missing native upscale");
 Dl_info info{};require(dladdr(reinterpret_cast<void*>(upscale),&info)&&reinterpret_cast<std::uintptr_t>(upscale)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x4c318,"Native address changed");
 using namespace ai_seam_upscale_fixture;
 std::ostringstream golden;golden<<"// Native DJI Studio 1.2.11 AI Sep seam buffer.\n#pragma once\n#include <cstdint>\nnamespace ai_seam_upscale_fixture {\ninline constexpr std::uint64_t hashes[8][8]={\n";
 std::size_t compared=0;
 for(unsigned trial=0;trial<8;++trial){golden<<"{";for(unsigned shape=0;shape<8;++shape){
  auto input=seam(trial);std::vector<std::int32_t> expected(widths[shape],-999);
  alignas(16) std::array<unsigned char,0x700> host{};alignas(16) std::array<unsigned char,0x100> context{};
  void* ptr=context.data();std::memcpy(host.data(),&ptr,8);
  int h=heights[shape],w=widths[shape];std::memcpy(context.data()+0x40,&h,4);std::memcpy(context.data()+0x44,&w,4);
  const auto* start=input.data();const auto* end=input.empty()?start:start+input.size();std::memcpy(host.data()+0x6c8,&start,8);std::memcpy(host.data()+0x6d0,&end,8);
  auto buffer=[[[SeamBuffer alloc]init]autorelease];buffer.storage=expected.data();std::memcpy(host.data()+0x6e0,&buffer,8);
  upscale(host.data());auto actual=panostitchkit::upscaleDjiAiSeamToBuffer(input,w,h);require(actual.ok(),"Local upscale failed");
  if(expected!=actual.value()){std::cerr<<"trial="<<trial<<" shape="<<shape<<'\n';throw std::runtime_error("Native seam buffer mismatch");}
  compared+=expected.size();golden<<"UINT64_C(0x"<<std::hex<<hash(expected)<<"),";
 }golden<<"},\n";}
 golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"seam_buffer_values="<<compared<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
