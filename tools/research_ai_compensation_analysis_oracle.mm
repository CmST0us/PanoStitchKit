#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/ai_compensation_analysis_fixture.hpp"
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}
void fingerprint(const char* path,const char* expected){std::ifstream f(path,std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);require(sha.str()==expected,"Reference fingerprint mismatch");}}
#include "edge_compensation_native_frame.inc"
#include "edge_compensation_native_image_statistics.inc"
#include "compensation_native_preparation.inc"
#include "compensation_native_image_statistics.inc"
#include "compensation_native_analyzed_images.inc"
int main(int argc,char** argv)try{@autoreleasepool{
 require(argc==4,"DualStitcher metallib output.hpp required");fingerprint(argv[1],"b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037");fingerprint(argv[2],"5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087");void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());void* anchor=dlsym(lib,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};require(anchor&&dladdr(anchor,&info),"Anchor absent");base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);require(reinterpret_cast<std::uintptr_t>(anchor)-base==0x2fe80,"Anchor changed");panostitchkit::reference_base=base;panostitchkit::reference_path=argv[2];
 std::ostringstream golden;golden<<"// Original 1.2.11 preparation, ordinary analysis and single-SIMD edge analysis.\n#pragma once\n#include <cstdint>\nnamespace ai_compensation_analysis_fixture {inline constexpr std::uint64_t hashes[6][4]={\n";std::size_t compared=0;
 for(unsigned seq=0;seq<6;++seq){auto initial=ai_compensation_analysis_fixture::input(seq,0);auto nativeOrdinary=initial.ordinary,sourceOrdinary=nativeOrdinary;auto nativeEdge=initial.edge,sourceEdge=nativeEdge;golden<<"{";
  for(unsigned frame=0;frame<4;++frame){@autoreleasepool{using namespace panostitchkit;auto a=ai_compensation_analysis_fixture::input(seq,frame);
   auto p=nativePreparation(a.first.view(),a.second.view(),unsigned((a.first.height-a.roi)/2),a.roi,a.dsp_width,a.edge_options.height);require(bool(p),"Native preparation failed");
   compensation_images_fixture::Input ordinary;ordinary.first=p.value().statistics[0];ordinary.second=p.value().statistics[1];ordinary.state=nativeOrdinary;ordinary.options=a.ordinary_options;
   DjiAiCompensationAnalyzedSeams expected;expected.ordinary=nativeAnalyzedImages(ordinary,base,argv[2]);
   const auto left=p.value().statistics[0].view(),right=p.value().statistics[1].view();auto mask=nativeMask(left,right,.08f);require(bool(mask),"Native edge mask failed");edge_compensation_frame_fixture::Input edge;edge.options=a.edge_options;edge.frame.columns=mask.value().columns;
   for(unsigned eye=0;eye<2;++eye){auto light=nativeLight(eye?right:left,mask.value().mask.view(),mask.value().columns[0],mask.value().columns[1],eye);require(bool(light),"Native light failed");edge.frame.curves[eye*2]=light.value().curves[0];edge.frame.curves[eye*2+1]=light.value().curves[1];edge.frame.histogram[eye]=light.value().histogram;edge.frame.light_infos[eye]=light.value().infos;}
   expected.edge=nativeFrame(edge,nativeEdge);
   auto actual=analyzeDjiAiCompensationSeams(a.first.view(),a.second.view(),a.roi,a.dsp_width,sourceOrdinary,a.ordinary_options,sourceEdge,a.edge_options);if(!actual)throw std::runtime_error(actual.status().message);
   auto want=ai_compensation_analysis_fixture::words(expected),got=ai_compensation_analysis_fixture::words(actual.value());if(want!=got){std::cerr<<"sequence="<<seq<<" frame="<<frame<<" sizes="<<want.size()<<"/"<<got.size()<<'\n';for(unsigned i=0;i<std::min(want.size(),got.size());++i)if(want[i]!=got[i]){std::cerr<<"word="<<i<<" native="<<std::hex<<want[i]<<" source="<<got[i]<<'\n';break;}throw std::runtime_error("AI compensation analysis differs");}
   compared+=want.size();golden<<"UINT64_C(0x"<<std::hex<<ai_compensation_analysis_fixture::hash(expected)<<"),";nativeOrdinary=std::move(expected.ordinary.state);nativeEdge=std::move(expected.edge.next);sourceOrdinary=std::move(actual.value().ordinary.state);sourceEdge=std::move(actual.value().edge.next);
  }}golden<<"},\n";
 }golden<<"};}\n";std::ofstream out(argv[3]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"ai_compensation_analysis_words="<<compared<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
