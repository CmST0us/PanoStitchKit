#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 statGrayInfo routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_gray_fixture.hpp"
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





 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x30298);
 std::ostringstream golden;golden<<"// Original 1.2.11 statGrayInfo, including prior state and metadata.\n#pragma once\n#include <cstdint>\nnamespace compensation_gray_fixture {\ninline constexpr std::uint64_t hashes[10][64]={\n";std::size_t values=0;std::array<unsigned,5> classes{};
 for(unsigned shape=0;shape<10;++shape){golden<<"{";for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_gray_fixture::input(shape,trial);int w=int(in.summary.gray[0].size()),n=int(in.blocks.ends.size());
  panostitchkit::DjiCompensationGrayStatistics expected;expected.means=in.previous;expected.classes=in.areas.usable;
  expected.similarity.resize(n);expected.peak_mass.resize(n);expected.spread.resize(n);for(auto&h:expected.normalized_histogram)h.resize(n*24);
  alignas(16) std::array<unsigned char,0x6800> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  auto buffer=[&](std::size_t offset,void*ptr){auto b=[[[CompensationCurveBuffer alloc]init]autorelease];b.storage=ptr;put(offset,b);};
  put(0x1cc,w);put(0x1c8,n);put(0x1e0,int(in.block_width));put(0xac,in.threshold);
  put(0x348,in.blocks.ends.data());put(0x3b8,in.areas.overlap_valid.data());put(0x3d0,expected.classes.data());put(0x400,in.areas.mismatch.data());put(0x418,in.areas.coverage.data());
  put(0x498,expected.means[0].data());put(0x4b0,expected.means[1].data());put(0x190,expected.similarity.data());put(0x65d0,expected.spread.data());put(0x65e8,expected.peak_mass.data());
  for(unsigned eye=0;eye<2;++eye){buffer(0x478+eye*16,in.summary.gray[eye].data());buffer(0x5b8+eye*8,in.summary.histogram[eye].data());}
  buffer(0x6630,expected.metadata.data());run(host.data());
  for(unsigned eye=0;eye<2;++eye)std::memcpy(expected.normalized_histogram[eye].data(),host.data()+0x5d0+eye*0x1800,n*24*4);
  auto actual=panostitchkit::calculateDjiCompensationGrayStatistics(in.summary,in.blocks,in.areas,in.block_width,in.previous,in.threshold);require(actual.ok(),"Local gray statistics failed");
  if(compensation_gray_fixture::hash(expected)!=compensation_gray_fixture::hash(actual.value())){
   std::cerr<<"shape="<<shape<<" trial="<<trial<<'\n';
   auto compare=[&](const auto&a,const auto&b,const char*label){for(unsigned i=0;i<a.size();++i)if(std::memcmp(&a[i],&b[i],4)){std::cerr<<label<<'['<<i<<"] native="<<std::setprecision(12)<<a[i]<<" local="<<b[i]<<'\n';break;}};
   for(unsigned e=0;e<2;++e){compare(expected.means[e],actual.value().means[e],"means");compare(expected.normalized_histogram[e],actual.value().normalized_histogram[e],"hist");}
   compare(expected.similarity,actual.value().similarity,"similarity");compare(expected.peak_mass,actual.value().peak_mass,"mass");compare(expected.spread,actual.value().spread,"spread");compare(expected.classes,actual.value().classes,"classes");compare(expected.metadata,actual.value().metadata,"metadata");
   throw std::runtime_error("Native gray statistics differ");
  }
  for(auto c:expected.classes)++classes[c];values+=n*54+448;golden<<"UINT64_C(0x"<<std::hex<<compensation_gray_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"gray_values="<<values<<" mismatches=0 classes=";for(auto c:classes)std::cout<<c<<',';std::cout<<'\n';
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
