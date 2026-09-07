#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 interpolateInvalidGains routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_gain_interpolation_fixture.hpp"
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








 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x34f88);
 std::ostringstream golden;golden<<"// Original 1.2.11 interpolateInvalidGains.\n#pragma once\n#include <cstdint>\nnamespace compensation_gain_interpolation_fixture {\ninline constexpr std::uint64_t hashes[8][64]={\n";std::size_t values=0,combined_values=0;std::uint64_t combined[8][64]{};
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_gain_interpolation_fixture::input(shape,trial);int n=int(in.gains.classes.size());
  panostitchkit::DjiCompensationGainInterpolation expected{in.gains,in.gray.means};
  alignas(16) std::array<unsigned char,0x6800> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  put(0x1c8,n);put(0x1cc,int(in.width));put(0x360,in.blocks.centers.data());put(0x3d0,expected.gains.classes.data());put(0x3e8,in.areas.initial_flags.data());put(0x400,in.areas.mismatch.data());put(0x3b8,in.areas.overlap_valid.data());
  put(0x498,expected.means[0].data());put(0x4b0,expected.means[1].data());
  for(unsigned eye=0;eye<2;++eye)std::memcpy(host.data()+0x5d0+eye*0x1800,in.gray.normalized_histogram[eye].data(),n*24*4);
  for(unsigned k=0;k<6;++k)put(0x208+k*24,expected.gains.values[k].data());run(host.data());
  auto actual=panostitchkit::interpolateDjiCompensationInvalidGains(in.gains,in.gray,in.blocks,in.areas,in.width);
  if(!actual)throw std::runtime_error(actual.status().message);
  if(compensation_gain_interpolation_fixture::hash(expected)!=compensation_gain_interpolation_fixture::hash(actual.value())){
   std::cerr<<"shape="<<shape<<" trial="<<trial<<'\n';
   auto compare=[&](const auto&a,const auto&b,const char*label){for(unsigned i=0;i<a.size();++i)if(std::memcmp(&a[i],&b[i],4)){std::cerr<<label<<'['<<i<<"] native="<<std::setprecision(12)<<a[i]<<" local="<<b[i]<<'\n';break;}};
   for(unsigned k=0;k<6;++k)compare(expected.gains.values[k],actual.value().gains.values[k],"gains");for(unsigned eye=0;eye<2;++eye)compare(expected.means[eye],actual.value().means[eye],"means");throw std::runtime_error("Native interpolation differs");
  }
  values+=n*9;golden<<"UINT64_C(0x"<<std::hex<<compensation_gain_interpolation_fixture::hash(expected)<<"),";
  if(n>=6){
   auto remove=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x3465c);remove(host.data());
   auto filtered=panostitchkit::removeDjiCompensationGainOutliers(actual.value().gains,in.areas);require(filtered.ok(),"Connected outlier filter failed");actual.value().gains=std::move(filtered.value());
   require(compensation_gain_interpolation_fixture::hash(expected)==compensation_gain_interpolation_fixture::hash(actual.value()),"Native interpolation/outlier sequence differs");
   combined[shape][trial]=compensation_gain_interpolation_fixture::hash(expected);combined_values+=n*9;
  }

 }golden<<"},\n";}golden<<"};\ninline constexpr std::uint64_t combinedHashes[8][64]={\n";
 for(auto& row:combined){golden<<"{";for(auto h:row)golden<<"UINT64_C(0x"<<std::hex<<h<<"),";golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"gain_interpolation_values="<<values<<" combined_values="<<combined_values<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
