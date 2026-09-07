#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 calcGains routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_gain_solver_fixture.hpp"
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







 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x31b64);
 panostitchkit::DjiCompensationGainOptions defaults;
 const std::array<float,2>*ranges[]={&defaults.invalid_y,&defaults.weak_valid_y,&defaults.invalid_chroma,&defaults.weak_valid_chroma};
 float limits[8];for(unsigned k=0;k<4;++k){limits[k*2]=(*ranges[k])[1];limits[k*2+1]=(*ranges[k])[0];}
 require(!std::memcmp(limits,reinterpret_cast<unsigned char*>(info.dli_fbase)+0xf8b98,24)&&!std::memcmp(limits+6,reinterpret_cast<unsigned char*>(info.dli_fbase)+0xf8a98,8),"Native gain clamp defaults differ");
 std::ostringstream golden;golden<<"// Original 1.2.11 full calcGains.\n#pragma once\n#include <cstdint>\nnamespace compensation_gain_solver_fixture {\ninline constexpr std::uint64_t hashes[8][96]={\n";std::size_t values=0;
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned trial=0;trial<96;++trial){
  auto in=compensation_gain_solver_fixture::input(shape,trial);int n=int(in.blocks.ends.size()),w=int(in.color.counts.size()/4);
  auto expected=in.previous;expected.classes=in.factors.classes;
  alignas(16) std::array<unsigned char,0x6800> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  auto buffer=[&](std::size_t offset,void*ptr){auto b=[[[CompensationCurveBuffer alloc]init]autorelease];b.storage=ptr;put(offset,b);};
  put(0x1c8,n);put(0x1cc,w);put(0x348,in.blocks.ends.data());put(0x3b8,in.areas.overlap_valid.data());put(0x3d0,expected.classes.data());put(0x400,in.areas.mismatch.data());put(0x418,in.areas.coverage.data());
  put(0x190,in.gray.similarity.data());put(0x65d0,in.gray.spread.data());put(0x65e8,in.gray.peak_mass.data());put(0x498,in.gray.means[0].data());put(0x4b0,in.gray.means[1].data());
  put(0xa8,in.options.peak_threshold);put(0xac,in.options.spread_threshold);
  const std::array<float,2>*ranges[]={&in.options.invalid_y,&in.options.weak_valid_y,&in.options.invalid_chroma,&in.options.weak_valid_chroma};for(unsigned k=0;k<4;++k){put(0xb8+k*8,(*ranges[k])[1]);put(0xbc+k*8,(*ranges[k])[0]);}
  buffer(0x328,in.color.counts.data());buffer(0x330,in.color.y.data());buffer(0x338,in.color.cr.data());buffer(0x340,in.color.cb.data());
  for(unsigned k=0;k<6;++k){put(0xd8+k*24,in.factors.values[k].data());put(0x208+k*24,expected.values[k].data());}
  run(host.data());
  auto actual=panostitchkit::calculateDjiCompensationGains(in.color,in.gray,in.blocks,in.areas,in.factors,in.previous,in.options);
  if(!actual)throw std::runtime_error(actual.status().message);
  if(compensation_gain_solver_fixture::hash(expected)!=compensation_gain_solver_fixture::hash(actual.value())){
   std::cerr<<"shape="<<shape<<" trial="<<trial<<'\n';
   for(unsigned c=0;c<6;++c)for(unsigned i=0;i<unsigned(n);++i)if(std::memcmp(&expected.values[c][i],&actual.value().values[c][i],4)){std::cerr<<"gain["<<c<<"]["<<i<<"] native="<<std::setprecision(12)<<expected.values[c][i]<<" local="<<actual.value().values[c][i]<<" class="<<in.factors.classes[i]<<" peak="<<in.gray.peak_mass[i]<<" sim="<<in.gray.similarity[i]<<'\n';break;}
   for(unsigned i=0;i<unsigned(n);++i)if(expected.classes[i]!=actual.value().classes[i])std::cerr<<"class["<<i<<"] native="<<expected.classes[i]<<" local="<<actual.value().classes[i]<<'\n';
   throw std::runtime_error("Native gains differ");
  }
  values+=n*7;golden<<"UINT64_C(0x"<<std::hex<<compensation_gain_solver_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"gain_solver_values="<<values<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
