#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 postProcessGains routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_postprocess_fixture.hpp"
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






 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x3589c);
 std::ostringstream golden;golden<<"// Original 1.2.11 postProcessGains.\n#pragma once\n#include <cstdint>\nnamespace compensation_postprocess_fixture {\ninline constexpr std::uint64_t hashes[5][64]={\n";std::size_t values=0;
 for(unsigned shape=0;shape<5;++shape){golden<<"{";for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_postprocess_fixture::input(shape,trial);int n=int(in.gains.classes.size()),width=int(in.column_gray[0].size()),render_width=int(in.render_width);
  panostitchkit::DjiCompensationPostprocessedGains expected;expected.gains=in.gains;expected.means=in.gray.means;
  for(auto& v:expected.columns.columns.render)v.assign(render_width*4,-999);if(in.include_dsp)for(auto& v:expected.columns.columns.dsp)v.assign(width*4,-999);
  for(auto& v:expected.columns.gains)v.assign(render_width,-999);for(auto& v:expected.columns.gray)v.assign(render_width,-999);
  alignas(16) std::array<unsigned char,0x6800> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  put(0x1c8,n);put(0x1cc,width);put(0x1d8,render_width);put(0x8,in.include_dsp);put(0x4,in.extent);put(0x348,in.blocks.ends.data());
  put(0x3b8,in.areas.overlap_valid.data());put(0x418,in.areas.coverage.data());put(0x3d0,expected.gains.classes.data());put(0x460,in.blocks.peak_groups.data());
  for(unsigned kind=0;kind<2;++kind){float w=float(kind?width:render_width)*0.0078125f;put(0x178+kind*8,std::exp(-1.8971199989318848f/std::fmax(w,20.0f)));put(0x17c+kind*8,std::exp(-1.6094379425048828f/std::fmax(w,25.0f)));}
  std::vector<CompensationCurveBuffer*> buffers;auto bind=[&](std::size_t offset,std::vector<float>& v){auto* b=[CompensationCurveBuffer new];b.storage=v.data();buffers.push_back(b);put(offset,b);};
  for(unsigned k=0;k<4;++k){bind(0x6738+k*8,expected.columns.columns.render[k]);if(in.include_dsp)bind(0x6768+k*8,expected.columns.columns.dsp[k]);}
  const std::vector<unsigned> offsets{0x66f0,0x66f8,0x6700,0x6710,0x6718,0x6720};for(unsigned k=0;k<6;++k)bind(offsets.at(k),expected.columns.gains[k]);bind(0x6728,expected.columns.gray[0]);bind(0x6730,expected.columns.gray[1]);
  put(0x1c0,in.temporal.first_frame);put(0x170,in.temporal.y_scale);put(0x174,in.temporal.chroma_scale);put(0x360,in.blocks.centers.data());put(0x3e8,in.areas.initial_flags.data());put(0x400,in.areas.mismatch.data());put(0x65e8,in.gray.peak_mass.data());
  for(unsigned k=0;k<6;++k){put(0x208+k*24,expected.gains.values[k].data());put(0x298+k*24,in.history.gains.values[k].data());}
  for(unsigned eye=0;eye<2;++eye){put(0x498+eye*24,expected.means[eye].data());std::memcpy(host.data()+0x5d0+eye*0x1800,in.gray.normalized_histogram[eye].data(),n*24*4);std::memcpy(host.data()+0x35d0+eye*0x1800,in.history.normalized_histogram[eye].data(),n*24*4);}
  bind(0x478,in.column_gray[0]);bind(0x488,in.column_gray[1]);
  run(host.data());for(auto* b:buffers)[b release];
  auto actual=panostitchkit::postprocessDjiCompensationGains(in.gains,in.gray,in.blocks,in.areas,in.history,in.column_gray,in.render_width,in.include_dsp,in.extent,in.temporal);if(!actual){std::cerr<<"shape="<<shape<<" trial="<<trial<<'\n';throw std::runtime_error(actual.status().message);}
  auto want=compensation_postprocess_fixture::words(expected),got=compensation_postprocess_fixture::words(actual.value());
  if(want!=got){std::cerr<<"shape="<<shape<<" trial="<<trial<<'\n';for(std::size_t i=0;i<want.size();++i)if(want[i]!=got[i]){std::cerr<<"word="<<i<<" native="<<std::hex<<want[i]<<" local="<<got[i]<<'\n';break;}throw std::runtime_error("Native column gains differ");}
  values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<compensation_postprocess_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"postprocess_values="<<values<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
