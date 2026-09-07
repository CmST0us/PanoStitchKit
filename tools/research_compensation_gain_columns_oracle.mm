#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 extendGains routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_gain_columns_fixture.hpp"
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






 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x32e4c);
 std::ostringstream golden;golden<<"// Original 1.2.11 extendGains.\n#pragma once\n#include <cstdint>\nnamespace compensation_gain_columns_fixture {\ninline constexpr std::uint64_t hashes[8][64]={\n";std::size_t values=0;
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_gain_columns_fixture::input(shape,trial);int n=int(in.gains.classes.size()),width=int(in.gray[0].size());panostitchkit::DjiCompensationColumnGains expected;
  for(auto& v:expected.render)v.assign(in.render_width*4,-999);if(in.include_dsp)for(auto& v:expected.dsp)v.assign(width*4,-999);
  alignas(16) std::array<unsigned char,0x6800> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  put(0x1c8,n);put(0x1cc,width);put(0x1d8,int(in.render_width));put(0x8,in.include_dsp);put(0x348,in.blocks.ends.data());
  for(unsigned k=0;k<6;++k)put(0x208+k*24,in.gains.values[k].data());for(unsigned eye=0;eye<2;++eye)put(0x498+eye*24,in.means[eye].data());
  std::vector<CompensationCurveBuffer*> buffers;auto bind=[&](std::size_t offset,std::vector<float>& v){auto* b=[CompensationCurveBuffer new];b.storage=v.data();buffers.push_back(b);put(offset,b);};
  bind(0x478,in.gray[0]);bind(0x488,in.gray[1]);for(unsigned k=0;k<4;++k){bind(0x6738+k*8,expected.render[k]);if(in.include_dsp)bind(0x6768+k*8,expected.dsp[k]);}
  run(host.data());for(auto* b:buffers)[b release];
  auto actual=panostitchkit::extendDjiCompensationGains(in.gains,in.means,in.blocks,in.gray,in.render_width,in.include_dsp);if(!actual)throw std::runtime_error(actual.status().message);
  auto want=compensation_gain_columns_fixture::words(expected),got=compensation_gain_columns_fixture::words(actual.value());
  if(want!=got){std::cerr<<"shape="<<shape<<" trial="<<trial<<'\n';for(std::size_t i=0;i<want.size();++i)if(want[i]!=got[i]){std::cerr<<"word="<<i<<" native="<<std::hex<<want[i]<<" local="<<got[i]<<'\n';break;}throw std::runtime_error("Native column gains differ");}
  values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<compensation_gain_columns_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"gain_column_values="<<values<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
