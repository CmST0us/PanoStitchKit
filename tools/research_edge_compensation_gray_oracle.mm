#import <Foundation/Foundation.h>
#include <array>
// Research-only calls to pinned native 1.2.11 EdgeCompensator outlier and spatial routines.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/edge_compensation_gray_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}

@interface CompensationCurveBuffer : NSObject
@property(nonatomic,assign) void* storage;
- (void*)contents;
@end
@implementation CompensationCurveBuffer
- (void*)contents {return self.storage;}
@end
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==3,"DualStitcher output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 require(sha.str()=="b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037","Reference fingerprint mismatch");
 void* library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!library)throw std::runtime_error(dlerror());
 void* anchor=dlsym(library,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};
 require(anchor&&dladdr(anchor,&info)&&reinterpret_cast<std::uintptr_t>(anchor)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x2fe80,"Native anchor changed");






 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0xc9af8);
 std::ostringstream golden;golden<<"// Native 1.2.11 edge statGrayInfo.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_gray_fixture {inline constexpr std::uint64_t hashes[512]={\n";std::size_t values=0;
 for(unsigned trial=0;trial<512;++trial){auto in=edge_compensation_gray_fixture::input(trial);panostitchkit::DjiEdgeCompensationGrayStatistics expected;expected.similarity.resize(64);expected.peak_mass.resize(64);expected.spread.resize(64);
  alignas(16) std::array<unsigned char,0x9500> host{};auto put=[&](std::size_t off,auto v){std::memcpy(host.data()+off,&v,sizeof(v));};put(0xc0,expected.similarity.data());put(0x2a0,expected.peak_mass.data());put(0x288,expected.spread.data());
  std::vector<CompensationCurveBuffer*> buffers;for(unsigned c=0;c<2;++c){auto* obj=[CompensationCurveBuffer new];obj.storage=in[c].data();buffers.push_back(obj);put(0x278+c*8,obj);}
  run(host.data());for(auto* obj:buffers)[obj release];for(unsigned eye=0;eye<2;++eye){expected.histogram[eye].resize(1024);std::memcpy(expected.histogram[eye].data(),host.data()+0x3d8+eye*0x1000,4096);}
  auto actual=panostitchkit::calculateDjiEdgeCompensationGrayStatistics(in);if(!actual)throw std::runtime_error(actual.status().message);auto want=edge_compensation_gray_fixture::words(expected),got=edge_compensation_gray_fixture::words(actual.value());
  if(want!=got){std::cerr<<"trial="<<trial<<'\n';for(unsigned i=0;i<want.size();++i)if(want[i]!=got[i]){std::cerr<<i<<" native="<<std::hex<<want[i]<<" local="<<got[i]<<'\n';break;}throw std::runtime_error("Gray mismatch");}
  values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<edge_compensation_gray_fixture::hash(expected)<<"),";
 }golden<<"};}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"edge_gray_values="<<values<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
