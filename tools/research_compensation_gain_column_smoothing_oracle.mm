#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 smoothExtendedGains routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_gain_column_smoothing_fixture.hpp"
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






 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x33244);
 std::ostringstream golden;golden<<"// Original 1.2.11 smoothExtendedGains.\n#pragma once\n#include <cstdint>\nnamespace compensation_gain_column_smoothing_fixture {\ninline constexpr std::uint64_t hashes[8][64]={\n";std::size_t values=0;
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_gain_column_smoothing_fixture::input(shape,trial);int n=int(in.classes.size()),width=int(in.dsp_width),render_width=int(in.columns.render[0].size()/4);panostitchkit::DjiCompensationSmoothedColumns expected;expected.columns=in.columns;
  for(auto& v:expected.gains)v.assign(render_width,-999);for(auto& v:expected.gray)v.assign(render_width,-999);
  alignas(16) std::array<unsigned char,0x6800> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  put(0x1c8,n);put(0x1cc,width);put(0x1d8,render_width);put(0x8,!in.columns.dsp[0].empty());put(0x4,in.extent);put(0x348,in.blocks.ends.data());
  put(0x3b8,in.areas.overlap_valid.data());put(0x418,in.areas.coverage.data());put(0x3d0,in.classes.data());put(0x460,in.blocks.peak_groups.data());
  for(unsigned kind=0;kind<2;++kind){float w=float(kind?width:render_width)*0.0078125f;put(0x178+kind*8,std::exp(-1.8971199989318848f/std::fmax(w,20.0f)));put(0x17c+kind*8,std::exp(-1.6094379425048828f/std::fmax(w,25.0f)));}
  std::vector<CompensationCurveBuffer*> buffers;auto bind=[&](std::size_t offset,std::vector<float>& v){auto* b=[CompensationCurveBuffer new];b.storage=v.data();buffers.push_back(b);put(offset,b);};
  for(unsigned k=0;k<4;++k){bind(0x6738+k*8,expected.columns.render[k]);if(!in.columns.dsp[0].empty())bind(0x6768+k*8,expected.columns.dsp[k]);}
  const std::vector<unsigned> offsets{0x66f0,0x66f8,0x6700,0x6710,0x6718,0x6720};for(unsigned k=0;k<6;++k)bind(offsets.at(k),expected.gains[k]);bind(0x6728,expected.gray[0]);bind(0x6730,expected.gray[1]);
  run(host.data());for(auto* b:buffers)[b release];
  auto actual=panostitchkit::smoothDjiCompensationColumnGains(in.columns,in.blocks,in.areas,in.classes,in.dsp_width,in.extent);if(!actual)throw std::runtime_error(actual.status().message);
  auto want=compensation_gain_column_smoothing_fixture::words(expected),got=compensation_gain_column_smoothing_fixture::words(actual.value());
  if(want!=got){std::cerr<<"shape="<<shape<<" trial="<<trial<<'\n';for(std::size_t i=0;i<want.size();++i)if(want[i]!=got[i]){std::cerr<<"word="<<i<<" native="<<std::hex<<want[i]<<" local="<<got[i]<<'\n';break;}throw std::runtime_error("Native column gains differ");}
  values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<compensation_gain_column_smoothing_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"gain_column_smoothing_values="<<values<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
