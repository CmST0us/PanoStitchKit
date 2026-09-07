#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 smoothTemporalYchannel routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_gain_temporal_fixture.hpp"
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






 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x3390c);
 std::ostringstream golden;golden<<"// Original 1.2.11 smoothTemporalYchannel.\n#pragma once\n#include <cstdint>\nnamespace compensation_gain_temporal_fixture {\ninline constexpr std::uint64_t hashes[8][96]={\n";std::size_t values=0;
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned trial=0;trial<96;++trial){
  auto in=compensation_gain_temporal_fixture::input(shape,trial);int n=int(in.gains.classes.size());auto expected=in.gains;
  alignas(16) std::array<unsigned char,0x6800> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  put(0x1c8,n);put(0x1c0,in.options.first_frame);put(0x170,in.options.y_scale);put(0x174,in.options.chroma_scale);
  put(0x3b8,in.areas.overlap_valid.data());put(0x65e8,in.gray.peak_mass.data());
  for(unsigned k=0;k<6;++k){put(0x208+k*24,expected.values[k].data());put(0x298+k*24,in.previous.values[k].data());}
  for(unsigned eye=0;eye<2;++eye){std::memcpy(host.data()+0x5d0+eye*0x1800,in.gray.normalized_histogram[eye].data(),n*24*4);std::memcpy(host.data()+0x35d0+eye*0x1800,in.previous_histogram[eye].data(),n*24*4);}
  run(host.data());
  auto actual=panostitchkit::smoothDjiCompensationTemporalGains(in.gains,in.gray,in.areas,in.previous,in.previous_histogram,in.options);if(!actual)throw std::runtime_error(actual.status().message);
  bool equal=expected.classes==actual.value().classes;
  for(unsigned c=0;c<6;++c)equal=equal&&!std::memcmp(expected.values[c].data(),actual.value().values[c].data(),n*sizeof(float));
  if(!equal){
   std::cerr<<"shape="<<shape<<" trial="<<trial<<'\n';for(unsigned c=0;c<6;++c)for(unsigned i=0;i<unsigned(n);++i)if(std::memcmp(&expected.values[c][i],&actual.value().values[c][i],4)){std::cerr<<"gains["<<c<<"]["<<i<<"] native="<<std::setprecision(12)<<expected.values[c][i]<<" local="<<actual.value().values[c][i]<<'\n';break;}throw std::runtime_error("Native temporal filter differs");
  }
  values+=n*7;golden<<"UINT64_C(0x"<<std::hex<<compensation_gain_temporal_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"gain_temporal_values="<<values<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
