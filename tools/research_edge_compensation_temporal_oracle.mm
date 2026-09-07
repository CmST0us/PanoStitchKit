#import <Foundation/Foundation.h>
#include <array>
// Research-only calls to pinned native 1.2.11 EdgeCompensator temporal and history routines.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/edge_compensation_temporal_fixture.hpp"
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






 auto refresh=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0xc8958);
 auto temporal=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0xcbb54);
 std::ostringstream golden;golden<<"// Native 1.2.11 edge temporal: independent and six-frame temporal/history sequences.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_temporal_fixture {inline constexpr std::uint64_t hashes[2][64][6]={\n";std::size_t values=0;
 for(unsigned mode=0;mode<2;++mode){golden<<"{";for(unsigned trial=0;trial<64;++trial){golden<<"{";panostitchkit::DjiEdgeCompensationHistory last;
 for(unsigned frame=0;frame<6;++frame){auto fixture=edge_compensation_temporal_fixture::input(trial,frame);auto expected=fixture.frame;
  if(mode){expected.first=frame==0;if(frame)expected.history=last;}auto actual=expected;fixture.options.first_frame=expected.first;
  auto& b=expected.blocks;auto& scratch=expected.scratch;auto& history=expected.history;
  alignas(16) std::array<unsigned char,0x9500> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  auto vec=[&](std::size_t offset,auto& v){put(offset,v.data());put(offset+8,v.data()+v.size());put(offset+16,v.data()+v.size());};
  put(0xfc,expected.first);put(0x110,int(scratch.columns[0].size()));
  put(0xac,fixture.options.strength);put(0x2a0,fixture.peak.data());
  std::vector<std::int32_t> padded_overlap{fixture.options.preceding_overlap};padded_overlap.insert(padded_overlap.end(),b.overlap_valid.begin(),b.overlap_valid.end());
  vec(0xc0,scratch.similarity);vec(0xd8,history.similarity);put(0x1e0,padded_overlap.data()+1);put(0x1e8,padded_overlap.data()+65);vec(0x1f8,b.classes);vec(0x210,history.classes);
  for(unsigned c=0;c<6;++c)vec(0x2b8+c*0x30,b.gains[c]);
  for(unsigned eye=0;eye<2;++eye){vec(0x2d0+eye*0x30,history.y_gains[eye]);
   std::memcpy(host.data()+0x3d8+eye*0x1000,expected.stats.histogram[eye].data(),4096);
   std::memcpy(host.data()+0x23d8+eye*0x1000,history.histogram[eye].data(),4096);}
  std::vector<CompensationCurveBuffer*> buffers;auto bind=[&](std::size_t offset,auto& v){auto* obj=[CompensationCurveBuffer new];obj.storage=v.data();buffers.push_back(obj);put(offset,obj);};
  for(unsigned eye=0;eye<2;++eye)bind(0x278+eye*8,scratch.histogram[eye]);for(unsigned c=0;c<3;++c)bind(0x1c8+c*8,scratch.columns[c]);
  temporal(host.data());if(mode)refresh(host.data());
  std::copy(padded_overlap.begin()+1,padded_overlap.end(),b.overlap_valid.begin());for(auto* obj:buffers)[obj release];
  for(unsigned eye=0;eye<2;++eye){std::memcpy(expected.stats.histogram[eye].data(),host.data()+0x3d8+eye*0x1000,4096);std::memcpy(history.histogram[eye].data(),host.data()+0x23d8+eye*0x1000,4096);}
  require(host[0xfc]==expected.first,"Native refresh advanced first-frame flag");
  auto result=panostitchkit::smoothDjiEdgeCompensationTemporalGains(actual.blocks,actual.stats,actual.history,fixture.peak,fixture.options);if(!result)throw std::runtime_error(result.status().message);actual.blocks.gains=result.value().gains;actual.history=result.value().history;
  if(mode){auto status=panostitchkit::refreshDjiEdgeCompensationHistory(actual.blocks,actual.stats,actual.scratch,actual.history,actual.first);if(!status)throw std::runtime_error(status.message);}
  auto want=edge_compensation_history_fixture::words(expected),got=edge_compensation_history_fixture::words(actual);
  if(want!=got){std::cerr<<"mode="<<mode<<" trial="<<trial<<" frame="<<frame<<'\n';for(std::size_t i=0;i<want.size();++i)if(want[i]!=got[i]){std::cerr<<"word="<<i<<" native="<<std::hex<<want[i]<<" local="<<got[i]<<'\n';break;}throw std::runtime_error("Edge history differs");}
  last=history;values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<edge_compensation_history_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"},\n";}golden<<"};}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"edge_temporal_values="<<values<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
