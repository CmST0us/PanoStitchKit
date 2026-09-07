#import <Foundation/Foundation.h>
#include <array>
// Research-only calls to pinned native 1.2.11 EdgeCompensator outlier and spatial routines.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/edge_compensation_search_fixture.hpp"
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






 auto run=reinterpret_cast<void(*)(void*)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0xc9594);
 std::ostringstream golden;golden<<"// Native 1.2.11 edge searchBoundary.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_search_fixture {inline constexpr std::uint64_t hashes[128]={\n";
 for(unsigned trial=0;trial<128;++trial){auto in=edge_compensation_search_fixture::input(trial);panostitchkit::DjiEdgeCompensationSearchedBoundary expected;expected.curves=in.curves;expected.boundary.ends.resize(64);expected.boundary.centers=in.centers;expected.areas.mismatch.resize(64);
  alignas(16) std::array<unsigned char,0x9500> host{};auto put=[&](std::size_t off,auto v){std::memcpy(host.data()+off,&v,sizeof(v));};put(0x10c,64);put(0x110,int(in.curves[0].size()));put(0x124,int(in.bw));put(0x170,expected.boundary.ends.data());put(0x188,expected.boundary.centers.data());put(0x114,int(in.areas.height));put(0x100,in.areas.threshold);put(0xb8,in.alpha);put(0x240,expected.areas.mismatch.data());
  std::vector<CompensationCurveBuffer*> buffers;auto bind=[&](unsigned off,auto& v){auto* obj=[CompensationCurveBuffer new];obj.storage=v.data();buffers.push_back(obj);put(off,obj);};for(unsigned c=0;c<4;++c)bind(0x258+c*8,expected.curves[c]);for(unsigned c=0;c<3;++c)bind(0x1c8+c*8,in.areas.columns[c]);
  for(unsigned off:{0x1a0,0x1e0,0x1f8,0x210,0x228})new(host.data()+off)std::vector<std::int32_t>();
  run(host.data());unsigned offsets[]={0x1a0,0x1e0,0x1f8,0x210,0x228};unsigned k=0;for(auto* v:{&expected.peaks,&expected.areas.overlap_valid,&expected.areas.classes,&expected.areas.previous_classes,&expected.boundary.groups}){auto* original=reinterpret_cast<std::vector<std::int32_t>*>(host.data()+offsets[k++]);*v=*original;original->~vector();}for(auto* obj:buffers)[obj release];
  auto actual=panostitchkit::searchDjiEdgeCompensationBoundary(in.curves,in.areas.columns,in.centers,in.areas.height,in.bw,in.alpha,in.areas.threshold);if(!actual)throw std::runtime_error(actual.status().message);
  for(unsigned c=0;c<4;++c)require(!std::memcmp(expected.curves[c].data(),actual.value().curves[c].data(),expected.curves[c].size()*4),"Filtered curve bits differ");
  require(expected.peaks==actual.value().peaks&&expected.boundary.ends==actual.value().boundary.ends&&expected.boundary.centers==actual.value().boundary.centers&&expected.boundary.groups==actual.value().boundary.groups,"Boundary integer outputs differ");
  require(edge_compensation_areas_fixture::words(expected.areas)==edge_compensation_areas_fixture::words(actual.value().areas),"Boundary area words differ");
  if(edge_compensation_search_fixture::hash(expected)!=edge_compensation_search_fixture::hash(actual.value())){std::cerr<<"trial="<<trial<<'\n';throw std::runtime_error("Full boundary differs");}
  golden<<"UINT64_C(0x"<<std::hex<<edge_compensation_search_fixture::hash(expected)<<"),";
 }golden<<"};}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"128 full edge boundary cases match\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
