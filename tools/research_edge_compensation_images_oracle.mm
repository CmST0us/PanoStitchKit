#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <array>
// Research-only pinned native edge frame-chain verification.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/edge_compensation_images_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}

#include "edge_compensation_native_frame.inc"
#include "edge_compensation_native_image_statistics.inc"
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==4,"DualStitcher metallib output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 require(sha.str()=="b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037","Reference fingerprint mismatch");
 void* library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!library)throw std::runtime_error(dlerror());
 void* anchor=dlsym(library,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};
 require(anchor&&dladdr(anchor,&info)&&reinterpret_cast<std::uintptr_t>(anchor)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x2fe80,"Native anchor changed");








 std::ifstream metalFile(argv[2],std::ios::binary);std::vector<char> metalBytes{std::istreambuf_iterator<char>(metalFile),{}};CC_SHA256(metalBytes.data(),CC_LONG(metalBytes.size()),digest);std::ostringstream metalSha;for(auto b:digest)metalSha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);require(metalSha.str()=="5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087","Metal fingerprint mismatch");
 base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);panostitchkit::reference_base=base;panostitchkit::reference_path=argv[2];
 std::ostringstream golden;golden<<"// Original 1.2.11 mask, single-SIMD light kernel and CPU frame chain.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_images_fixture {inline constexpr std::uint64_t hashes[8][4]={\n";std::size_t values=0;
 for(unsigned sequence=0;sequence<8;++sequence){auto nativeState=edge_compensation_images_fixture::initial(sequence),sourceState=nativeState;golden<<"{";
  for(unsigned frame=0;frame<4;++frame){using namespace panostitchkit;auto a=edge_compensation_images_fixture::image(sequence,frame,0),b=edge_compensation_images_fixture::image(sequence,frame,1);auto options=edge_compensation_images_fixture::options(sequence);
   auto mask=nativeMask(a.view(),b.view(),.08f);if(!mask)throw std::runtime_error(mask.status().message);edge_compensation_frame_fixture::Input nativeInput;nativeInput.options=options;nativeInput.frame.columns=mask.value().columns;ConstImageView images[]={a.view(),b.view()};
   for(unsigned eye=0;eye<2;++eye){auto light=nativeLight(images[eye],mask.value().mask.view(),mask.value().columns[0],mask.value().columns[1],eye);if(!light)throw std::runtime_error(light.status().message);nativeInput.frame.curves[eye*2]=std::move(light.value().curves[0]);nativeInput.frame.curves[eye*2+1]=std::move(light.value().curves[1]);nativeInput.frame.histogram[eye]=std::move(light.value().histogram);nativeInput.frame.light_infos[eye]=std::move(light.value().infos);}
   auto expected=nativeFrame(std::move(nativeInput),nativeState);auto actual=analyzeDjiEdgeCompensationImages(a.view(),b.view(),sourceState,options);if(!actual)throw std::runtime_error(actual.status().message);
   auto want=edge_compensation_frame_fixture::words(expected),got=edge_compensation_frame_fixture::words(actual.value());if(want!=got){std::cerr<<"sequence="<<sequence<<" frame="<<frame<<" sizes="<<want.size()<<"/"<<got.size()<<"\n";for(unsigned i=0;i<std::min(want.size(),got.size());++i)if(want[i]!=got[i]){std::cerr<<i<<" native="<<std::hex<<want[i]<<" source="<<got[i]<<"\n";break;}throw std::runtime_error("Image chain mismatch");}
   values+=want.size();golden<<"UINT64_C(0x"<<std::hex<<edge_compensation_frame_fixture::hash(expected)<<"),";nativeState=std::move(expected.next);sourceState=std::move(actual.value().next);
  }golden<<"},\n";
 }golden<<"};}\n";std::ofstream out(argv[3]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"edge_image_values="<<values<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
