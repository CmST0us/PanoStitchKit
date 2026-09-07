#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/edge_compensation_initialization_fixture.hpp"
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}}
#include "edge_compensation_native_frame.inc"
namespace {
void fingerprint(const char* path,const char* expected){std::ifstream f(path,std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);require(sha.str()==expected,"Reference fingerprint mismatch");}
panostitchkit::DjiEdgeCompensationInitialization nativeInitialize(id<MTLDevice> device,id<MTLLibrary> metal,id<MTLCommandQueue> queue,unsigned width,unsigned height,int type,unsigned char fill){
 alignas(16) std::array<unsigned char,0x200> context{};auto put=[&](unsigned o,auto v){std::memcpy(context.data()+o,&v,sizeof(v));};put(0,device);put(8,metal);put(0x18,MTLPixelFormatRGBA8Unorm);put(0x20,queue);put(0x30,[[queue commandBuffer]retain]);put(0x190,true);
 alignas(16) std::array<unsigned char,0x9500> host;host.fill(fill);void* shared[]={context.data(),nullptr};
 reinterpret_cast<void(*)(void*,void*,int,int,int)>(base+0xc6bb0)(host.data(),shared,width,height,type);
 auto f=[&](unsigned o){float v;std::memcpy(&v,host.data()+o,4);return v;};auto i=[&](unsigned o){int v;std::memcpy(&v,host.data()+o,4);return v;};auto b=[&](unsigned o){return host[o]!=0;};
 auto fv=[&](unsigned o){return *reinterpret_cast<std::vector<float>*>(host.data()+o);};auto iv=[&](unsigned o){return *reinterpret_cast<std::vector<int>*>(host.data()+o);};
 panostitchkit::DjiEdgeCompensationInitialization out;auto& s=out.state;auto& o=out.options;
 out.dsp_width=i(0x110);out.image_difference_threshold=f(0x9400);o.height=i(0x114);o.block_width=i(0x124);o.render_width=i(0x11c);o.extent=f(0);o.curve_alpha=f(0xb8);o.masked_threshold=f(0x100);o.temporal_strength=f(0xac);o.solver.difference_threshold=f(0x108);o.solver.interior_threshold=f(0xf8);o.solver.disable_brightness_boost=b(0xa2);
 s.centers=iv(0x188);s.first_frame=b(0xfc);s.history.classes=iv(0x210);s.history.similarity=fv(0xd8);for(unsigned c=0;c<6;++c)s.gains[c]=fv(0x2b8+c*0x30);for(unsigned eye=0;eye<2;++eye){s.history.y_gains[eye]=fv(0x2d0+eye*0x30);s.history.histogram[eye].resize(1024);std::memcpy(s.history.histogram[eye].data(),host.data()+0x23d8+eye*0x1000,4096);}
 require(context[0x190],"Native allocation failure");require(iv(0x170).back()==int(width),"Initial last block end changed");
 reinterpret_cast<void(*)(void*)>(base+0x5eb00)(host.data());id command;std::memcpy(&command,context.data()+0x30,8);[command release];return out;
}
}
int main(int argc,char** argv)try{@autoreleasepool{
 require(argc==4,"DualStitcher metallib output.hpp required");fingerprint(argv[1],"b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037");fingerprint(argv[2],"5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087");void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());void* anchor=dlsym(lib,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};require(anchor&&dladdr(anchor,&info),"Anchor absent");base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);require(reinterpret_cast<std::uintptr_t>(anchor)-base==0x2fe80,"Anchor changed");
 auto device=[MTLCreateSystemDefaultDevice()autorelease];NSError* error=nil;auto metal=[[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]] error:&error]autorelease];auto queue=[[device newCommandQueue]autorelease];require(metal&&queue,"Metal unavailable");
 std::ostringstream golden;golden<<"// Native 1.2.11 constructor defaults and first CPU frame.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_initialization_fixture {inline constexpr std::uint64_t hashes[][2]={\n";std::size_t init_words=0,frame_words=0;unsigned cases=0;
 for(const auto& shape:edge_compensation_initialization_fixture::shapes){auto actual=panostitchkit::initializeDjiEdgeCompensation(shape[0],shape[1]);require(bool(actual),"Source initialization failed");std::uint64_t frame_hash=0;
  for(int type=0;type<3;++type)for(unsigned char fill:{0,0x3f}){@autoreleasepool{
   auto expected=nativeInitialize(device,metal,queue,shape[0],shape[1],type,fill);auto normalized=expected;
   for(auto& h:normalized.state.history.histogram){for(float v:h){std::uint32_t bits;std::memcpy(&bits,&v,4);require(bits==(fill?0x3f3f3f3fu:0u),"Initial native history storage changed");}std::fill(h.begin(),h.end(),0);}
   auto want=edge_compensation_initialization_fixture::words(normalized),got=edge_compensation_initialization_fixture::words(actual.value());if(want!=got){for(unsigned i=0;i<want.size();++i)if(want[i]!=got[i])std::cerr<<"initial word="<<i<<" native="<<std::hex<<want[i]<<" source="<<got[i]<<'\n';throw std::runtime_error("Constructor defaults mismatch");}init_words+=want.size();
   auto input=edge_compensation_initialization_fixture::frame(expected);auto native=nativeFrame(input,expected.state);auto source=panostitchkit::analyzeDjiEdgeCompensationFrame(input.frame,actual.value().state,actual.value().options);require(bool(source),"Source first frame failed");
   // This diagnostic snapshot precedes refresh and deliberately exposes the
   // native unspecified initial histogram. All computed outputs and next state
   // are compared without normalization.
   for(auto& h:native.postprocessed.history.histogram)std::fill(h.begin(),h.end(),0);
   auto nw=edge_compensation_frame_fixture::words(native),sw=edge_compensation_frame_fixture::words(source.value());require(nw==sw,"First frame from native constructor differs");frame_words+=nw.size();frame_hash=edge_compensation_frame_fixture::hash(native);++cases;
  }}golden<<"{UINT64_C(0x"<<std::hex<<edge_compensation_initialization_fixture::hash(actual.value())<<"),UINT64_C(0x"<<frame_hash<<")},\n";
 }golden<<"};}\n";std::ofstream out(argv[3]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"constructor_cases="<<cases<<" initialization_words="<<init_words<<" first_frame_words="<<frame_words<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
