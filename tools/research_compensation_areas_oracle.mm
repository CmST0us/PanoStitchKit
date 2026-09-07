#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 init_alpha_vector routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_areas_fixture.hpp"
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



 auto run=reinterpret_cast<void(*)(void*)>(dlsym(library,"_ZN17stitching_modules11Compensator15searchValidAreaEv"));require(run&&reinterpret_cast<std::uintptr_t>(run)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x30efc,"Native area routine changed");
 std::ostringstream golden;golden<<"// Native 1.2.11 searchValidArea.\n#pragma once\n#include <cstdint>\nnamespace compensation_areas_fixture {\ninline constexpr std::uint64_t hashes[8][6]={\n";std::size_t count=0;
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned trial=0;trial<6;++trial){
  auto input=compensation_areas_fixture::input(shape,trial);int n=int(input.ends.size());
  panostitchkit::DjiCompensationAreas expected;expected.mismatch.resize(n,-999);expected.coverage.resize(n,-999);
  alignas(16) std::array<unsigned char,0x600> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  put(0x1d0,int(input.height));put(0x1c8,n);put(0x348,input.ends.data());put(0x400,expected.mismatch.data());put(0x418,expected.coverage.data());
  using Vector=std::vector<std::int32_t>;auto valid=new(host.data()+0x3b8)Vector;auto usable=new(host.data()+0x3d0)Vector;auto initial=new(host.data()+0x3e8)Vector;
  const unsigned offsets[]={0x398,0x3a0,0x390};std::vector<std::int32_t>* arrays[]={&input.left,&input.right,&input.matches};
  for(unsigned i=0;i<3;++i){auto buffer=[[[CompensationCurveBuffer alloc]init]autorelease];buffer.storage=arrays[i]->data();put(offsets[i],buffer);}
  run(host.data());expected.overlap_valid=*valid;expected.usable=*usable;expected.initial_flags=*initial;valid->~Vector();usable->~Vector();initial->~Vector();
  auto actual=panostitchkit::evaluateDjiCompensationAreas(input.height,input.left,input.right,input.matches,input.ends);require(actual.ok(),"Local area evaluation failed");
  if(expected.overlap_valid!=actual.value().overlap_valid||expected.usable!=actual.value().usable||expected.initial_flags!=actual.value().initial_flags||std::memcmp(expected.mismatch.data(),actual.value().mismatch.data(),n*4)||std::memcmp(expected.coverage.data(),actual.value().coverage.data(),n*4)){std::cerr<<"shape="<<shape<<" trial="<<trial<<'\n';throw std::runtime_error("Native area outputs differ");}
  count+=n*5;golden<<"UINT64_C(0x"<<std::hex<<compensation_areas_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"area_values="<<count<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
