#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_initialization_fixture.hpp"
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}
void fingerprint(const char* path,const char* expected){std::ifstream f(path,std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);require(sha.str()==expected,"Reference fingerprint mismatch");}}
@interface CompensationCurveBuffer : NSObject
@property(nonatomic,assign) void* storage;
- (void*)contents;
@end
@implementation CompensationCurveBuffer
- (void*)contents {return self.storage;}
@end
#include "compensation_native_image_statistics.inc"
#include "compensation_native_analyzed_images.inc"
namespace {
panostitchkit::DjiCompensationInitialization nativeInitialize(std::uintptr_t base,id<MTLDevice> device,id<MTLLibrary> metal,id<MTLCommandQueue> queue,unsigned width,unsigned height,unsigned extent_height,unsigned char fill){
 alignas(16) std::array<unsigned char,0x200> context{};auto put=[&](unsigned o,auto v){std::memcpy(context.data()+o,&v,sizeof(v));};put(0,device);put(8,metal);put(0x10,2ULL);put(0x18,MTLPixelFormatRGBA8Unorm);put(0x20,queue);put(0x30,[[queue commandBuffer]retain]);put(0x190,true);
 alignas(16) std::array<unsigned char,0x6800> host;host.fill(fill);void* shared[]={context.data(),nullptr};
 reinterpret_cast<void(*)(void*,void*,int,int,int)>(base+0x2c644)(host.data(),shared,width,height,extent_height);
 auto f=[&](unsigned o){float v;std::memcpy(&v,host.data()+o,4);return v;};auto i=[&](unsigned o){int v;std::memcpy(&v,host.data()+o,4);return v;};
 auto fv=[&](unsigned o){return *reinterpret_cast<std::vector<float>*>(host.data()+o);};auto iv=[&](unsigned o){return *reinterpret_cast<std::vector<int>*>(host.data()+o);};
 panostitchkit::DjiCompensationInitialization out;out.dsp_width=i(0x1cc);out.dsp_height=i(0x1d0);
 out.options={std::size_t(i(0x1e0)),std::size_t(i(0x1d8)),f(0xb4),f(0xb0),f(0x188),f(4),host[8]!=0};
 auto& s=out.state;s.centers=iv(0x360);s.first_frame=host[0x1c0]!=0;s.history.gains.classes=iv(0x3e8);s.history.similarity=fv(0x1a8);
 for(unsigned c=0;c<6;++c)s.history.gains.values[c]=fv(0x298+c*24);
 for(unsigned eye=0;eye<2;++eye){s.current_means[eye]=fv(0x498+eye*24);s.history.means[eye]=fv(0x4c8+eye*24);s.history.normalized_histogram[eye].resize(64*24);std::memcpy(s.history.normalized_histogram[eye].data(),host.data()+0x35d0+eye*0x1800,64*24*4);}
 require(context[0x190],"Native allocation failed");require(iv(0x348).back()==int(width),"Initial last block end changed");
 reinterpret_cast<void(*)(void*)>(base+0x5e49c)(host.data());id command;std::memcpy(&command,context.data()+0x30,8);[command release];return out;
}
}
int main(int argc,char** argv)try{@autoreleasepool{
 require(argc==4,"DualStitcher metallib output.hpp required");fingerprint(argv[1],"b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037");fingerprint(argv[2],"5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087");void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());void* anchor=dlsym(lib,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};require(anchor&&dladdr(anchor,&info),"Anchor absent");auto base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);require(reinterpret_cast<std::uintptr_t>(anchor)-base==0x2fe80,"Anchor changed");
 auto device=[MTLCreateSystemDefaultDevice()autorelease];NSError* error=nil;auto metal=[[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]] error:&error]autorelease];auto queue=[[device newCommandQueue]autorelease];require(metal&&queue,"Metal unavailable");
 std::ostringstream golden;golden<<"// Original 1.2.11 ordinary constructor configuration and first image analysis.\n#pragma once\n#include <cstdint>\nnamespace compensation_initialization_fixture {inline constexpr std::uint64_t hashes[6][2][3]={\n";std::size_t initial_words=0,frame_words=0;
 for(const auto& shape:compensation_initialization_fixture::shapes){golden<<"{";for(unsigned variant=0;variant<2;++variant){unsigned override_height=variant?shape[1]+17:0;auto actual=panostitchkit::initializeDjiCompensation(shape[0],shape[1],override_height);require(bool(actual),"Source initialization failed");std::uint64_t init_hash=0,frame_hashes[2]{};
  for(unsigned char fill:{0,0x3f}){@autoreleasepool{
   auto expected=nativeInitialize(base,device,metal,queue,shape[0],shape[1],override_height,fill),normalized=expected;
   for(auto& h:normalized.state.history.normalized_histogram){for(float v:h){std::uint32_t u;std::memcpy(&u,&v,4);require(u==(fill?0x3f3f3f3fu:0u),"Initial native histogram changed");}std::fill(h.begin(),h.end(),0);}
   auto want=compensation_initialization_fixture::words(normalized),got=compensation_initialization_fixture::words(actual.value());if(want!=got){for(unsigned i=0;i<std::min(want.size(),got.size());++i)if(want[i]!=got[i])std::cerr<<"initial word="<<i<<" native="<<std::hex<<want[i]<<" source="<<got[i]<<'\n';throw std::runtime_error("Ordinary constructor differs");}initial_words+=want.size();init_hash=compensation_initialization_fixture::hash(normalized);
   for(unsigned mode=0;mode<2;++mode){auto input=compensation_initialization_fixture::image(expected,mode);input.options.include_dsp=mode;auto native=nativeAnalyzedImages(input,base,argv[2]);auto options=actual.value().options;options.include_dsp=mode;auto source=panostitchkit::analyzeDjiCompensationImages(input.first.view(),input.second.view(),actual.value().state,options);if(!source)throw std::runtime_error(source.status().message);
    auto nw=compensation_frame_fixture::words(native.frame),sw=compensation_frame_fixture::words(source.value().frame);require(nw==sw&&native.state.centers==source.value().state.centers,"First image frame differs");frame_words+=nw.size();frame_hashes[mode]=compensation_frame_fixture::hash(native.frame);
   }
  }}golden<<"{UINT64_C(0x"<<std::hex<<init_hash<<"),UINT64_C(0x"<<frame_hashes[0]<<"),UINT64_C(0x"<<frame_hashes[1]<<")},";
 }golden<<"},\n";}golden<<"};}\n";std::ofstream out(argv[3]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"ordinary_constructor_cases=24 initialization_words="<<initial_words<<" first_frame_words="<<frame_words<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
