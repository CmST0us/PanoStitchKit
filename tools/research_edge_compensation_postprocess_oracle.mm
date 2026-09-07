#import <Foundation/Foundation.h>
#include <array>
// Research-only calls to pinned native 1.2.11 EdgeCompensator outlier and spatial routines.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/edge_compensation_interpolation_fixture.hpp"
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






 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0xcc5c0);
 std::ostringstream golden;golden<<"// Native 1.2.11 edge full postProcessGains.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_postprocess_fixture {inline constexpr std::uint64_t hashes[128]={\n";std::size_t values=0;
 for(unsigned trial=0;trial<128;++trial){auto in=edge_compensation_interpolation_fixture::input(trial);for(unsigned i=0;i<64;++i)in.base.frame.blocks.ends[i]=(i+1)*in.width/64;auto expected=in.base.frame.blocks.gains;
  alignas(16) std::array<unsigned char,0x9500> host{};auto put=[&](std::size_t off,auto v){std::memcpy(host.data()+off,&v,sizeof(v));};
  put(0x110,int(in.width));put(0x188,in.centers.data());put(0x1f8,in.base.frame.blocks.classes.data());put(0x210,in.base.frame.history.classes.data());
  for(unsigned c=0;c<6;++c)put(0x2b8+c*0x30,expected[c].data());for(unsigned eye=0;eye<2;++eye)std::memcpy(host.data()+0x3d8+eye*0x1000,in.base.frame.stats.histogram[eye].data(),4096);
  auto& frame=in.base.frame;unsigned render_width=trial%2?3840:257;float extent=trial%3?2.0f:1.0f;
  auto expected_history=frame.history;
  for(unsigned eye=0;eye<2;++eye){put(0x2d0+eye*0x30,expected_history.y_gains[eye].data());std::memcpy(host.data()+0x23d8+eye*0x1000,frame.history.histogram[eye].data(),4096);}
  std::vector<std::int32_t> padded{in.base.options.preceding_overlap};padded.insert(padded.end(),frame.blocks.overlap_valid.begin(),frame.blocks.overlap_valid.end());put(0x1e0,padded.data()+1);
  put(0x170,frame.blocks.ends.data());put(0x228,frame.stats.groups.data());put(0x2a0,in.base.peak.data());put(0xfc,in.base.options.first_frame);put(0xac,in.base.options.strength);put(0xa4,.8f);put(0xa8,.35f);put(0x10c,64);put(0x11c,int(render_width));put(0,extent);
  float span=float(render_width)*0.013020833022892475f;put(0xb0,std::exp(-2.5902671813964844f/std::fmax(span,20.0f)));put(0xb4,std::exp(-2.995732307434082f/std::fmax(span,25.0f)));
  panostitchkit::DjiEdgeCompensationColumns columns;std::vector<CompensationCurveBuffer*> buffers;
  auto bind=[&](unsigned off,std::vector<float>& v,unsigned size){v.resize(size);auto* obj=[CompensationCurveBuffer new];obj.storage=v.data();buffers.push_back(obj);put(off,obj);};
  for(unsigned c=0;c<4;++c)bind(0x48+c*8,columns.filtered[c],render_width*3);for(unsigned c=0;c<6;++c)bind(0x18+c*8,columns.gains[c],render_width);
  run(host.data());for(auto* obj:buffers)[obj release];
  auto actual=panostitchkit::postprocessDjiEdgeCompensationGains(frame.blocks,frame.stats,frame.history,in.centers,in.base.peak,in.width,render_width,extent,in.base.options);if(!actual)throw std::runtime_error(actual.status().message);
  auto flatten=[](const auto& gains,const auto& history,const auto& cols){auto words=edge_compensation_blocks_fixture::words(gains);for(const auto& v:history.y_gains)for(float f:v){std::uint32_t u;std::memcpy(&u,&f,4);words.push_back(u);}for(const auto& pair:{cols.filtered})for(const auto& v:pair)for(float f:v){std::uint32_t u;std::memcpy(&u,&f,4);words.push_back(u);}auto planes=edge_compensation_blocks_fixture::words(cols.gains);words.insert(words.end(),planes.begin(),planes.end());return words;};
  auto want=flatten(expected,expected_history,columns),got=flatten(actual.value().blocks.gains,actual.value().history,actual.value().columns);
  if(want!=got){std::cerr<<"trial="<<trial<<'\n';throw std::runtime_error("Full postprocess differs");}
  std::uint64_t hash=14695981039346656037ULL;for(auto w:want)for(unsigned j=0;j<4;++j)hash=(hash^((w>>(j*8))&255))*1099511628211ULL;
  values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<hash<<"),";
 }golden<<"};}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"edge_postprocess_values="<<values<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
