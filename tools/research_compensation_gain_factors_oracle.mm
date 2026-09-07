#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 adjustGainFactors routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_gain_factors_fixture.hpp"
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






 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x31840);
 auto parameters=[](auto& host,const panostitchkit::DjiCompensationGainFactorOptions& options){
  auto put=[&](std::size_t offset,float value){std::memcpy(host.data()+offset,&value,4);};
  for(unsigned c=0;c<3;++c){const auto&p=options.channels[c];put(0x60+c*16,p.baseline[0]);put(0x64+c*16,p.peak[0]);put(0x68+c*16,p.peak[1]);put(0x6c+c*16,p.baseline[1]);put(0x90+c*8,p.spread[0]);put(0x94+c*8,p.spread[1]);}
  put(0xa8,options.peak_threshold);put(0xac,options.spread_threshold);
 };
 std::array<unsigned char,0xb0> defaults{};parameters(defaults,panostitchkit::DjiCompensationGainFactorOptions{});
 require(!std::memcmp(defaults.data()+0x60,reinterpret_cast<unsigned char*>(info.dli_fbase)+0xf8b40,80),"Native constructor defaults differ");
 std::ostringstream golden;golden<<"// Original 1.2.11 adjustGainFactors.\n#pragma once\n#include <cstdint>\nnamespace compensation_gain_factors_fixture {\ninline constexpr std::uint64_t hashes[8][64]={\n";std::size_t values=0;
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_gain_factors_fixture::input(shape,trial);int n=int(in.gray.similarity.size());
  panostitchkit::DjiCompensationGainFactors expected;expected.classes.assign(n,-999);for(auto&v:expected.values)v.resize(n,-999);
  alignas(16) std::array<unsigned char,0x6800> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  auto buffer=[&](std::size_t offset,void*ptr){auto b=[[[CompensationCurveBuffer alloc]init]autorelease];b.storage=ptr;put(offset,b);};
  parameters(host,in.options);put(0x1c8,n);put(0x3b8,in.areas.overlap_valid.data());put(0x3d0,expected.classes.data());
  put(0x190,in.gray.similarity.data());put(0x65d0,in.gray.spread.data());put(0x65e8,in.gray.peak_mass.data());buffer(0x6630,in.gray.metadata.data());
  for(unsigned i=0;i<6;++i)put(0xd8+i*24,expected.values[i].data());auto before_peak=in.gray.peak_mass;run(host.data());require(before_peak==in.gray.peak_mass,"Native changed peak mass");
  auto actual=panostitchkit::adjustDjiCompensationGainFactors(in.gray,in.areas,in.options);if(!actual){std::cerr<<"shape="<<shape<<" trial="<<trial<<" peak_threshold="<<in.options.peak_threshold<<" spread_threshold="<<in.options.spread_threshold<<" n="<<n<<"\n";for(unsigned j=0;j<unsigned(n);++j)std::cerr<<j<<" sim="<<in.gray.similarity[j]<<" peak="<<in.gray.peak_mass[j]<<" spread="<<in.gray.spread[j]<<" overlap="<<in.areas.overlap_valid[j]<<" class="<<in.gray.metadata[384+j]<<"\n";throw std::runtime_error(actual.status().message);}
  if(compensation_gain_factors_fixture::hash(expected)!=compensation_gain_factors_fixture::hash(actual.value())){
   std::cerr<<"shape="<<shape<<" trial="<<trial<<'\n';
   for(unsigned c=0;c<6;++c)for(unsigned i=0;i<unsigned(n);++i)if(std::memcmp(&expected.values[c][i],&actual.value().values[c][i],4)){std::cerr<<"factor["<<c<<"]["<<i<<"] native="<<std::setprecision(12)<<expected.values[c][i]<<" local="<<actual.value().values[c][i]<<'\n';break;}
   throw std::runtime_error("Native gain factors differ");
  }
  values+=n*7;golden<<"UINT64_C(0x"<<std::hex<<compensation_gain_factors_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"gain_factor_values="<<values<<" mismatches=0 constructor_defaults=exact\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
