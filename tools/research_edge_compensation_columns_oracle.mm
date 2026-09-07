#import <Foundation/Foundation.h>
#include <array>
// Research-only calls to pinned native 1.2.11 EdgeCompensator column routines.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/edge_compensation_fixture.hpp"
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
 auto extend=reinterpret_cast<void(*)(void*)>(base+0xcc660),smooth=reinterpret_cast<void(*)(void*)>(base+0xcc7b8);
 std::ostringstream golden;golden<<"// Native 1.2.11 EdgeCompensator extendGains + smoothExtendedGains.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_fixture {inline constexpr std::uint64_t hashes[8][64]={\n";std::size_t values=0;
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned trial=0;trial<64;++trial){
  auto in=edge_compensation_fixture::input(shape,trial);auto& b=in.blocks;
  panostitchkit::DjiEdgeCompensationColumns expected;for(auto& v:expected.filtered)v.assign(in.width*3,-999);for(auto& v:expected.gains)v.assign(in.width,-999);
  alignas(16) std::array<unsigned char,0x9500> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  put(0x10c,int(b.ends.size()));put(0x110,int(in.dsp_width));put(0x11c,int(in.width));put(0,in.extent);
  put(0x170,b.ends.data());put(0x1e0,b.overlap_valid.data());put(0x1f8,b.classes.data());
  for(unsigned c=0;c<6;++c)put(0x2b8+c*0x30,b.gains[c].data());
  float span=float(in.width)*0.013020833022892475f;
  put(0xb0,std::exp(-2.5902671813964844f/std::fmax(span,20.0f)));put(0xb4,std::exp(-2.995732307434082f/std::fmax(span,25.0f)));
  std::vector<CompensationCurveBuffer*> buffers;auto bind=[&](std::size_t offset,std::vector<float>& v){auto* obj=[CompensationCurveBuffer new];obj.storage=v.data();buffers.push_back(obj);put(offset,obj);};
  for(unsigned c=0;c<4;++c)bind(0x48+c*8,expected.filtered[c]);for(unsigned c=0;c<6;++c)bind(0x18+c*8,expected.gains[c]);
  extend(host.data());expected.expanded=expected.filtered;smooth(host.data());for(auto* obj:buffers)[obj release];
  auto actual=panostitchkit::extendDjiEdgeCompensationGains(b,in.dsp_width,in.width,in.extent);if(!actual)throw std::runtime_error(actual.status().message);
  auto want=edge_compensation_fixture::words(expected),got=edge_compensation_fixture::words(actual.value());
  if(want!=got){std::cerr<<"shape="<<shape<<" trial="<<trial<<'\n';for(std::size_t i=0;i<want.size();++i)if(want[i]!=got[i]){std::cerr<<"word="<<i<<" native="<<std::hex<<want[i]<<" local="<<got[i]<<'\n';break;}throw std::runtime_error("Edge columns differ");}
  values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<edge_compensation_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"edge_column_values="<<values<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
