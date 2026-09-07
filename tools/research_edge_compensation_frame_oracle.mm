#import <Foundation/Foundation.h>
#include <array>
// Research-only pinned native edge frame-chain verification.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/edge_compensation_frame_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}

#include "edge_compensation_native_frame.inc"
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==3,"DualStitcher output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 require(sha.str()=="b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037","Reference fingerprint mismatch");
 void* library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!library)throw std::runtime_error(dlerror());
 void* anchor=dlsym(library,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};
 require(anchor&&dladdr(anchor,&info)&&reinterpret_cast<std::uintptr_t>(anchor)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x2fe80,"Native anchor changed");







 base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);std::ostringstream golden;golden<<"// Native 1.2.11 CPU edge frame chain; explicit overlap predecessor.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_frame_fixture {inline constexpr std::uint64_t hashes[64][4]={\n";std::size_t values=0;
 for(unsigned sequence=0;sequence<64;++sequence){auto nativeState=edge_compensation_frame_fixture::initial(sequence),sourceState=nativeState;golden<<"{";
  for(unsigned frame=0;frame<4;++frame){auto in=edge_compensation_frame_fixture::input(sequence,frame);auto expected=nativeFrame(in,nativeState);auto actual=panostitchkit::analyzeDjiEdgeCompensationFrame(in.frame,sourceState,in.options);if(!actual)throw std::runtime_error(actual.status().message);
   auto want=edge_compensation_frame_fixture::words(expected),got=edge_compensation_frame_fixture::words(actual.value());if(want!=got){std::cerr<<"sequence="<<sequence<<" frame="<<frame<<" sizes="<<want.size()<<"/"<<got.size()<<"\n";for(unsigned i=0;i<std::min(want.size(),got.size());++i)if(want[i]!=got[i]){std::cerr<<i<<" native="<<std::hex<<want[i]<<" source="<<got[i]<<"\n";break;}throw std::runtime_error("Frame chain mismatch");}
   values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<edge_compensation_frame_fixture::hash(expected)<<"),";nativeState=std::move(expected.next);sourceState=std::move(actual.value().next);
  }golden<<"},\n";
 }golden<<"};}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"edge_frame_values="<<values<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
