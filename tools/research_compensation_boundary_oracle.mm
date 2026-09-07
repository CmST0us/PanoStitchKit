#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 init_alpha_vector routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_boundary_fixture.hpp"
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




 auto run=reinterpret_cast<void(*)(void*)>(dlsym(library,"_ZN17stitching_modules11Compensator14searchBoundaryEv"));require(run&&reinterpret_cast<std::uintptr_t>(run)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x30bd4,"Native boundary routine changed");
 std::ostringstream golden;golden<<"// Original 1.2.11 full searchBoundary sequence.\n#pragma once\n#include <cstdint>\nnamespace compensation_boundary_fixture {\ninline constexpr std::uint64_t hashes[10][8]={\n";std::size_t values=0;
 for(unsigned shape=0;shape<10;++shape){golden<<"{";for(unsigned trial=0;trial<8;++trial){
  auto in=compensation_boundary_fixture::input(shape,trial);int w=int(in.summary.gray[0].size()),n=int(in.centers.size());
  panostitchkit::DjiCompensationBoundary expected;expected.filtered=in.summary;expected.blocks.centers=in.centers;expected.blocks.ends.resize(n,-999);expected.blocks.column_blocks.resize(w,-999);expected.areas.mismatch.resize(n,-999);expected.areas.coverage.resize(n,-999);
  alignas(16) std::array<unsigned char,0x600> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  auto vec=[&](std::size_t offset,std::vector<std::int32_t>&v){auto p=v.data();auto end=p?p+v.size():p;put(offset,p);put(offset+8,end);put(offset+16,end);};
  auto buffer=[&](std::size_t offset,void*ptr){auto b=[[[CompensationCurveBuffer alloc]init]autorelease];b.storage=ptr;put(offset,b);};
  put(0x1d0,int(in.height));put(0x1cc,w);put(0x1c8,n);put(0x1e0,int(in.block_width));put(0x188,in.alpha);
  vec(0x348,expected.blocks.ends);vec(0x360,expected.blocks.centers);put(0x400,expected.areas.mismatch.data());put(0x418,expected.areas.coverage.data());
  using Vector=std::vector<std::int32_t>;const unsigned slots[]={0x378,0x460,0x3b8,0x3d0,0x3e8};Vector* vectors[5];for(unsigned i=0;i<5;++i)vectors[i]=new(host.data()+slots[i])Vector;
  buffer(0x398,in.partial.valid_left.data());buffer(0x3a0,in.partial.valid_right.data());buffer(0x390,in.partial.matches.data());buffer(0x5c8,expected.blocks.column_blocks.data());
  for(unsigned eye=0;eye<2;++eye){buffer(0x478+eye*16,expected.filtered.gray[eye].data());buffer(0x480+eye*16,expected.filtered.reversed_gray[eye].data());}
  run(host.data());expected.peaks=*vectors[0];expected.blocks.peak_groups=*vectors[1];expected.areas.overlap_valid=*vectors[2];expected.areas.usable=*vectors[3];expected.areas.initial_flags=*vectors[4];for(auto*v:vectors)v->~Vector();
  auto actual=panostitchkit::searchDjiCompensationBoundary(in.summary,in.partial,in.height,in.block_width,in.centers,in.alpha);require(actual.ok(),"Local boundary search failed");
  if(compensation_boundary_fixture::hash(expected)!=compensation_boundary_fixture::hash(actual.value())){std::cerr<<"shape="<<shape<<" trial="<<trial<<" native peaks=";for(auto p:expected.peaks)std::cerr<<p<<',';std::cerr<<" local=";for(auto p:actual.value().peaks)std::cerr<<p<<',';std::cerr<<'\n';throw std::runtime_error("Native boundary outputs differ");}
  values+=w*5+n*8+expected.peaks.size();golden<<"UINT64_C(0x"<<std::hex<<compensation_boundary_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"boundary_values="<<values<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
