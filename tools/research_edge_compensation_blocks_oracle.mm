#import <Foundation/Foundation.h>
#include <array>
// Research-only calls to pinned native 1.2.11 EdgeCompensator outlier and spatial routines.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/edge_compensation_blocks_fixture.hpp"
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






 auto base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);
 auto outlier=reinterpret_cast<void(*)(void*,std::vector<float>&,std::vector<float>&)>(base+0xcb010);
 auto spatial=reinterpret_cast<void(*)(void*,std::vector<float>&,std::vector<float>&,float)>(base+0xcc130);
 std::ostringstream golden;golden<<"// Native 1.2.11 edge outliers, spatial, and their arithmetic composition.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_blocks_fixture {inline constexpr std::uint64_t hashes[3][256]={\n";std::size_t values=0,changed=0,zeroed=0;
 for(unsigned mode=0;mode<3;++mode){golden<<"{";for(unsigned trial=0;trial<256;++trial){
  auto in=edge_compensation_blocks_fixture::input(trial);auto expected=in.blocks.gains;
  alignas(16) std::array<unsigned char,0x9500> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  put(0x1e0,in.blocks.overlap_valid.data());put(0x1f8,in.blocks.classes.data());put(0x228,in.stats.groups.data());
  std::memcpy(host.data()+0x3d8,in.stats.histogram[0].data(),4096);std::memcpy(host.data()+0x13d8,in.stats.histogram[1].data(),4096);
  for(unsigned channel=0;channel<3;++channel){if(mode!=1)outlier(host.data(),expected[channel*2],expected[channel*2+1]);if(mode!=0)spatial(host.data(),expected[channel*2],expected[channel*2+1],channel?in.chroma:in.y);}
  auto actual=in.blocks.gains;
  if(mode!=1){auto r=panostitchkit::removeDjiEdgeCompensationOutliers(in.blocks);if(!r)throw std::runtime_error(r.status().message);actual=std::move(r.value());}
  if(mode!=0){auto r=panostitchkit::smoothDjiEdgeCompensationBlocks(actual,in.stats,in.y,in.chroma);if(!r)throw std::runtime_error(r.status().message);actual=std::move(r.value());}
  auto want=edge_compensation_blocks_fixture::words(expected),got=edge_compensation_blocks_fixture::words(actual);
  if(want!=got){std::cerr<<"mode="<<mode<<" trial="<<trial<<'\n';for(std::size_t i=0;i<want.size();++i)if(want[i]!=got[i]){std::cerr<<"word="<<i<<" native="<<std::hex<<want[i]<<" local="<<got[i]<<'\n';break;}throw std::runtime_error("Edge block outputs differ");}
  if(mode==0)for(unsigned c=0;c<6;++c)for(unsigned i=0;i<64;++i){changed+=expected[c][i]!=in.blocks.gains[c][i];zeroed+=expected[c][i]==0&&in.blocks.gains[c][i]!=0;}
  values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<edge_compensation_blocks_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"edge_block_values="<<values<<" changed="<<changed<<" zeroed="<<zeroed<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
