#import <Foundation/Foundation.h>
#include <array>
// Research-only calls to pinned native 1.2.11 EdgeCompensator outlier and spatial routines.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/edge_compensation_interpolation_fixture.hpp"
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






 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0xcb388);
 std::ostringstream golden;golden<<"// Native 1.2.11 edge interpolation.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_interpolation_fixture {inline constexpr std::uint64_t hashes[512]={\n";std::size_t values=0;
 for(unsigned trial=0;trial<512;++trial){auto in=edge_compensation_interpolation_fixture::input(trial);auto expected=in.base.frame.blocks.gains;
  alignas(16) std::array<unsigned char,0x9500> host{};auto put=[&](std::size_t off,auto v){std::memcpy(host.data()+off,&v,sizeof(v));};
  put(0x110,int(in.width));put(0x188,in.centers.data());put(0x1f8,in.base.frame.blocks.classes.data());put(0x210,in.base.frame.history.classes.data());
  for(unsigned c=0;c<6;++c)put(0x2b8+c*0x30,expected[c].data());for(unsigned eye=0;eye<2;++eye)std::memcpy(host.data()+0x3d8+eye*0x1000,in.base.frame.stats.histogram[eye].data(),4096);
  run(host.data());auto actual=panostitchkit::interpolateDjiEdgeCompensationGains(in.base.frame.blocks,in.base.frame.stats,in.base.frame.history.classes,in.centers,in.width);if(!actual)throw std::runtime_error(actual.status().message);
  auto want=edge_compensation_blocks_fixture::words(expected),got=edge_compensation_blocks_fixture::words(actual.value());
  if(want!=got){std::cerr<<"trial="<<trial<<'\n';for(std::size_t i=0;i<want.size();++i)if(want[i]!=got[i]){std::cerr<<"word="<<i<<" native="<<std::hex<<want[i]<<" local="<<got[i]<<'\n';break;}throw std::runtime_error("Interpolation differs");}
  values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<edge_compensation_blocks_fixture::hash(expected)<<"),";
 }golden<<"};}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"edge_interpolation_values="<<values<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
