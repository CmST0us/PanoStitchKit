#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/ai_cylinder_cpst_fixture.hpp"
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}
void fingerprint(const char* path,const char* expected){std::ifstream f(path,std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);require(sha.str()==expected,"Reference fingerprint mismatch");}}
#include "edge_compensation_native_frame.inc"
#include "edge_compensation_native_image_statistics.inc"
#include "compensation_native_preparation.inc"
#include "compensation_native_image_statistics.inc"
#include "compensation_native_analyzed_images.inc"
#include "compensation_native_initialization.inc"
#include "compensation_native_blend.inc"
#include "compensation_native_cylinder.inc"
#include "../tests/ai_warp_fixture.hpp"
namespace {
unsigned nativeRoi(unsigned height){
 float scale;std::memcpy(&scale,reinterpret_cast<const void*>(base+0xf92e0),4);unsigned roi;
 // Exact arithmetic instruction sequence at 0x4f150..0x4f168.
 asm volatile("ucvtf s0, %w1\nfmul s0, s0, %s2\nfcvtzs %w0, s0\nadd %w0, %w0, %w0, lsr #31\nand %w0, %w0, #0xfffffffe" : "=&r"(roi) : "r"(height),"w"(scale) : "v0");
 return roi;
}
}

int main(int argc,char** argv)try{@autoreleasepool{
 require(argc==4,"DualStitcher metallib output.hpp required");fingerprint(argv[1],"b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037");fingerprint(argv[2],"5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087");void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());void* anchor=dlsym(lib,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};require(anchor&&dladdr(anchor,&info),"Anchor absent");base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);require(reinterpret_cast<std::uintptr_t>(anchor)-base==0x2fe80,"Anchor changed");panostitchkit::reference_base=base;panostitchkit::reference_path=argv[2];

 auto device=[MTLCreateSystemDefaultDevice()autorelease];NSError* error=nil;auto metal=[[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]] error:&error]autorelease];auto queue=[[device newCommandQueue]autorelease];require(metal&&queue,"Metal unavailable");
 std::ostringstream golden;golden<<"// Original 1.2.11 analysis, constructor vertical buffers and fused compensation/blend.\n#pragma once\n#include <cstdint>\nnamespace ai_cylinder_cpst_fixture {inline constexpr std::uint64_t hashes[12][4][4]={\n";std::size_t compared=0,parameter_words=0,blended_bytes=0,cpst_words=0;
 for(unsigned seq=0;seq<12;++seq){const auto& shape=ai_compensation_analyzer_fixture::shapes[seq%6];unsigned w=shape[0],h=shape[1],roi=nativeRoi(h);
  std::array<std::vector<float>,2> nativeAlpha,nativeCaps;auto ordinaryInitial=nativeOrdinaryInitialize(base,device,metal,queue,w,roi,h,0,&nativeAlpha,&nativeCaps);ordinaryInitial.options.include_dsp=true;
  auto edgeInitial=nativeEdgeInitialize(device,metal,queue,w,roi,h,0);edgeInitial.options.preceding_overlap=seq%2;
  auto nativeOrdinary=ordinaryInitial.state;auto nativeEdge=edgeInitial.state;
  panostitchkit::DjiAiCompensationAnalyzer source;require(bool(source.initialize(w,h,seq%2)),"Source analyzer initialization failed");require(source.roiHeight()==roi,"ROI differs from original instructions");golden<<"{";
  for(unsigned frame=0;frame<4;++frame){@autoreleasepool{using namespace panostitchkit;
   auto a=ai_compensation_analyzer_fixture::image(seq,frame,0),b=ai_compensation_analyzer_fixture::image(seq,frame,1);
   auto p=nativePreparation(a.view(),b.view(),(h-roi)/2,roi,ordinaryInitial.dsp_width,ordinaryInitial.dsp_height);require(bool(p),"Native preparation failed");
   compensation_images_fixture::Input ordinary;ordinary.first=p.value().statistics[0];ordinary.second=p.value().statistics[1];ordinary.state=nativeOrdinary;ordinary.options=ordinaryInitial.options;
   DjiAiCompensationAnalyzedSeams expected;expected.ordinary=nativeAnalyzedImages(ordinary,base,argv[2]);
   const auto left=p.value().statistics[0].view(),right=p.value().statistics[1].view();auto mask=nativeMask(left,right,.08f);require(bool(mask),"Native edge mask failed");edge_compensation_frame_fixture::Input edge;edge.options=edgeInitial.options;edge.options.solver.disable_brightness_boost=frame%2;edge.frame.columns=mask.value().columns;
   for(unsigned eye=0;eye<2;++eye){auto light=nativeLight(eye?right:left,mask.value().mask.view(),mask.value().columns[0],mask.value().columns[1],eye);require(bool(light),"Native light failed");edge.frame.curves[eye*2]=light.value().curves[0];edge.frame.curves[eye*2+1]=light.value().curves[1];edge.frame.histogram[eye]=light.value().histogram;edge.frame.light_infos[eye]=light.value().infos;}
   expected.edge=nativeFrame(edge,nativeEdge);
   DjiAiCompensation parameters;parameters.vertical_alpha=nativeAlpha;for(unsigned eye=0;eye<2;++eye){parameters.horizontal_factors[eye]=expected.ordinary.frame.output.columns.columns.render[eye];parameters.edge_gains[eye]=expected.edge.postprocessed.columns.filtered[eye];}
   auto bounds=ai_warp_fixture::blendBounds(w,h,frame);auto seam=ai_warp_fixture::blendSeam(w,h,frame);
   auto corrected=nativeCompensatedBlend(a.view(),b.view(),bounds,seam,parameters,seq%2+1);require(bool(corrected),"Native correction failed");
   auto actual=source.processAndBlend(a.view(),b.view(),bounds,seam,seq%2+1,frame%2);if(!actual)throw std::runtime_error(actual.status().message);
   auto want=ai_compensation_analysis_fixture::words(expected),got=ai_compensation_analysis_fixture::words(actual.value().compensation.analysis);if(want!=got){std::cerr<<"sequence="<<seq<<" frame="<<frame<<" sizes="<<want.size()<<"/"<<got.size()<<'\n';for(unsigned i=0;i<std::min(want.size(),got.size());++i)if(want[i]!=got[i]){std::cerr<<"word="<<i<<" native="<<std::hex<<want[i]<<" source="<<got[i]<<'\n';break;}throw std::runtime_error("AI compensation analyzer differs");}
   require(ai_compensation_corrected_fixture::words(parameters)==ai_compensation_corrected_fixture::words(actual.value().compensation.parameters),"Native render parameters differ");parameter_words+=ai_compensation_corrected_fixture::words(parameters).size();
   {const auto& native=corrected.value().pixels;const auto& local=actual.value().image.pixels;if(native!=local){for(unsigned i=0;i<native.size();++i)if(native[i]!=local[i]){std::cerr<<"seq="<<seq<<" frame="<<frame<<" byte="<<i<<" native="<<unsigned(native[i])<<" source="<<unsigned(local[i])<<'\n';break;}throw std::runtime_error("Corrected pixels differ");}blended_bytes+=native.size();}
   auto cpst=nativeCylinderCpst(device,expected.ordinary.frame.output.columns,nativeCaps,ordinaryInitial.options.extent,h);
   require(ai_cylinder_cpst_fixture::words(cpst)==ai_cylinder_cpst_fixture::words(actual.value().compensation.cylinder_cpst),"Original Cylinder payload differs");cpst_words+=ai_cylinder_cpst_fixture::words(cpst).size();
   require(source.frameCount()==frame+1,"Source frame count differs");compared+=want.size();golden<<"{UINT64_C(0x"<<std::hex<<ai_compensation_analysis_fixture::hash(expected)<<"),UINT64_C(0x"<<ai_compensation_corrected_fixture::parameterHash(parameters)<<"),UINT64_C(0x"<<ai_warp_fixture::hash(corrected.value())<<"),UINT64_C(0x"<<ai_cylinder_cpst_fixture::hash(cpst)<<")},";nativeOrdinary=std::move(expected.ordinary.state);nativeEdge=std::move(expected.edge.next);
  }}golden<<"},\n";
 }golden<<"};}\n";std::ofstream out(argv[3]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"analysis_words="<<compared<<" parameter_words="<<parameter_words<<" blended_bytes="<<blended_bytes<<" cpst_words="<<cpst_words<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
