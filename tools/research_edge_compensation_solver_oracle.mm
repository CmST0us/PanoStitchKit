#import <Foundation/Foundation.h>
#include <array>
// Research-only whole calcGains call; extracts its block/complete gain solver outputs.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/edge_compensation_solver_fixture.hpp"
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






 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0xc9f08);
 std::ostringstream golden;golden<<"// Native 1.2.11 calcGains complete gain solver outputs.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_solver_fixture {inline constexpr std::uint64_t hashes[1536]={\n";std::size_t values=0;
 for(unsigned trial=0;trial<1536;++trial){auto fixture=edge_compensation_solver_fixture::input(trial);auto in=fixture.regions;auto classes=fixture.previous.classes;in.overlap=fixture.previous.overlap_valid;
  alignas(16) std::array<unsigned char,0x9500> host{};auto put=[&](std::size_t off,auto v){std::memcpy(host.data()+off,&v,sizeof(v));};
  put(0x170,in.ends.data());put(0x1e0,in.overlap.data());put(0x1f8,classes.data());put(0x114,int(in.height));put(0x124,int(in.bw));put(0xf8,fixture.options.interior_threshold);put(0x108,fixture.options.difference_threshold);put(0xa2,std::uint8_t(fixture.options.disable_brightness_boost));
  auto gains=fixture.previous.gains;for(unsigned c=0;c<6;++c){gains[c].resize(64);put(0x2b8+c*0x30,gains[c].data());}
  auto peak=fixture.gray.peak_mass,similarity=fixture.gray.similarity,mismatch=fixture.mismatch;put(0x2a0,peak.data());put(0xc0,similarity.data());put(0x240,mismatch.data());
  std::vector<CompensationCurveBuffer*> buffers;for(unsigned eye=0;eye<2;++eye){auto* obj=[CompensationCurveBuffer new];obj.storage=in.infos[eye].data();buffers.push_back(obj);put(0x93d8+eye*8,obj);}
  run(host.data());for(auto* obj:buffers)[obj release];panostitchkit::DjiEdgeCompensationSolved expected;expected.blocks=fixture.previous;expected.blocks.gains=gains;expected.blocks.classes=classes;
  for(unsigned eye=0;eye<2;++eye){for(unsigned c=0;c<3;++c){expected.regions.means[c*2+eye].resize(512);std::memcpy(expected.regions.means[c*2+eye].data(),host.data()+0x43d8+eye*0x2800+c*0x800,2048);}expected.regions.valid[eye].resize(512);std::memcpy(expected.regions.valid[eye].data(),host.data()+0x5bd8+eye*0x2800,2048);}
  auto actual=panostitchkit::solveDjiEdgeCompensationGains(in.infos,fixture.previous,fixture.gray,fixture.mismatch,in.height,in.bw,fixture.options);if(!actual)throw std::runtime_error(actual.status().message);auto want=edge_compensation_solver_fixture::words(expected),got=edge_compensation_solver_fixture::words(actual.value());
  if(want!=got){std::cerr<<"trial="<<trial<<'\n';for(unsigned i=0;i<want.size();++i)if(want[i]!=got[i]){std::cerr<<i<<" native="<<std::hex<<want[i]<<" source="<<got[i]<<'\n';break;}throw std::runtime_error("Edge solver mismatch");}
  values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<edge_compensation_solver_fixture::hash(expected)<<"),";
 }golden<<"};}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"edge_solver_values="<<values<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
