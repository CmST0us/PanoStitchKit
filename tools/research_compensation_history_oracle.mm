#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 refreshBuffers routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_history_fixture.hpp"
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







 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x2f550);
 auto temporal=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x3390c);
 std::size_t values=0;
 auto verify=[&](compensation_history_fixture::Input& in,bool smooth){
  auto expected=in;int n=int(in.gains.classes.size());
  alignas(16) std::array<unsigned char,0x6800> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  put(0x170,0.7f);put(0x174,0.4f);put(0x3b8,expected.areas.overlap_valid.data());put(0x65e8,expected.gray.peak_mass.data());
  put(0x1c8,n);put(0x1c0,in.first_frame);put(0x190,expected.gray.similarity.data());put(0x1a8,expected.history.similarity.data());
  put(0x3d0,expected.gains.classes.data());put(0x3e8,expected.history.gains.classes.data());
  for(unsigned k=0;k<6;++k){put(0x208+k*24,expected.gains.values[k].data());put(0x298+k*24,expected.history.gains.values[k].data());}
  for(unsigned eye=0;eye<2;++eye){
   put(0x498+eye*24,expected.gray.means[eye].data());put(0x4c8+eye*24,expected.history.means[eye].data());
   std::memcpy(host.data()+0x5d0+eye*0x1800,expected.gray.normalized_histogram[eye].data(),n*24*4);
   std::memcpy(host.data()+0x35d0+eye*0x1800,expected.history.normalized_histogram[eye].data(),n*24*4);
  }
  CompensationCurveBuffer* left=[CompensationCurveBuffer new];left.storage=expected.summary.histogram[0].data();
  CompensationCurveBuffer* right=[CompensationCurveBuffer new];right.storage=expected.summary.histogram[1].data();put(0x5b8,left);put(0x5c0,right);
  if(smooth)temporal(host.data());
  run(host.data());[left release];[right release];
  for(unsigned eye=0;eye<2;++eye){
   std::memcpy(expected.gray.normalized_histogram[eye].data(),host.data()+0x5d0+eye*0x1800,n*24*4);
   std::memcpy(expected.history.normalized_histogram[eye].data(),host.data()+0x35d0+eye*0x1800,n*24*4);
  }
  if(smooth){auto filtered=panostitchkit::smoothDjiCompensationTemporalGains(in.gains,in.gray,in.areas,in.history.gains,in.history.normalized_histogram,{in.first_frame,0.7f,0.4f});if(!filtered)throw std::runtime_error(filtered.status().message);in.gains=std::move(filtered.value());}
  auto status=panostitchkit::refreshDjiCompensationHistory(in.gains,in.gray,in.summary,in.history,in.first_frame);if(!status)throw std::runtime_error(status.message);
  auto want=compensation_history_fixture::words(expected),got=compensation_history_fixture::words(in);
  if(want!=got){for(std::size_t i=0;i<want.size();++i)if(want[i]!=got[i]){std::cerr<<"word="<<i<<" native="<<std::hex<<want[i]<<" local="<<got[i]<<'\n';break;}throw std::runtime_error("Native history refresh differs");}
  values+=want.size();return compensation_history_fixture::hash(expected);
 };
 std::ostringstream golden;golden<<"// Original 1.2.11 refreshBuffers.\n#pragma once\n#include <cstdint>\nnamespace compensation_history_fixture {\ninline constexpr std::uint64_t hashes[8][96]={\n";
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned trial=0;trial<96;++trial){
  auto in=compensation_history_fixture::input(shape,trial);golden<<"UINT64_C(0x"<<std::hex<<verify(in,false)<<"),";
 }golden<<"},\n";}golden<<"};\ninline constexpr std::uint64_t sequence_hashes[8][16][6]={\n";
 auto independent_values=values;
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned sequence=0;sequence<16;++sequence){golden<<"{";
  panostitchkit::DjiCompensationHistory history;
  for(unsigned frame=0;frame<6;++frame){auto in=compensation_history_fixture::input(shape,sequence*6+frame);in.first_frame=frame==0;if(frame)in.history=history;
   golden<<"UINT64_C(0x"<<std::hex<<verify(in,true)<<"),";history=in.history;
  }golden<<"},";}golden<<"},\n";}golden<<"};\n}\n";
 std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");
 std::cout<<"history_refresh_values="<<independent_values<<" temporal_refresh_sequence_values="<<values-independent_values<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
