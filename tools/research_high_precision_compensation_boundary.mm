// Research-only 1.2.11 calc(use_edge=true) input-mutation probe.
// Does not claim full HighPrecision compensation or edge-state parity.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <array>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/high_precision_area_fixture.hpp"
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
void fingerprint(const char* p,const char* expected){std::ifstream f(p,std::ios::binary);require(bool(f),"Library read failed");std::vector<char>b{std::istreambuf_iterator<char>(f),{}};unsigned char d[32];CC_SHA256(b.data(),CC_LONG(b.size()),d);std::ostringstream s;for(auto v:d)s<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(v);require(s.str()==expected,"Wrong reference version");}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==3,"Usage: DualStitcher default.metallib");
 fingerprint(argv[1],"b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037");
 fingerprint(argv[2],"5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087");
 void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 auto anchor=dlsym(lib,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};require(anchor&&dladdr(anchor,&info),"Missing anchor");auto base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);require(reinterpret_cast<std::uintptr_t>(anchor)-base==0x2fe80,"Changed anchor");
 auto device=[MTLCreateSystemDefaultDevice()autorelease];NSError* error=nil;
 auto metal=[[device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&error]autorelease];auto queue=[[device newCommandQueue]autorelease];require(metal&&queue,"Metal unavailable");
 std::size_t count=0;
 for(unsigned w:{3840,6000,7680}){@autoreleasepool{
 unsigned h=w/10;float scale;std::memcpy(&scale,reinterpret_cast<void*>(base+0xf92e0),4);unsigned roi;
 asm volatile("ucvtf s0, %w1\nfmul s0, s0, %s2\nfcvtzs %w0, s0\nadd %w0, %w0, %w0, lsr #31\nand %w0, %w0, #0xfffffffe":"=&r"(roi):"r"(h),"w"(scale):"v0");
 alignas(16) std::array<unsigned char,0x200> ctx{};
 auto put=[&](unsigned off,auto v){std::memcpy(ctx.data()+off,&v,sizeof(v));};
 put(0,device);put(8,metal);put(0x10,2ULL);put(0x18,MTLPixelFormatBGRA8Unorm);put(0x20,queue);put(0x30,[[queue commandBuffer]retain]);put(0x190,true);
 alignas(16) std::array<unsigned char,0x6800> host{};void* shared[]={ctx.data(),nullptr};
 reinterpret_cast<void(*)(void*,void*,int,int,int)>(base+0x2c644)(host.data(),shared,w,roi,h);
 require(ctx[0x190],"Native constructor failed");
 auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
 id<MTLTexture> textures[2]={[device newTextureWithDescriptor:desc],[device newTextureWithDescriptor:desc]};require(textures[0]&&textures[1],"Texture allocation failed");
 for(unsigned frame=0;frame<2;++frame){std::array<std::vector<unsigned char>,2> inputs;
 for(unsigned eye=0;eye<2;++eye){auto fixture=hp_area_fixture::input(w,h,true,frame+eye);inputs[eye].resize(w*h*4);for(unsigned y=0;y<h;++y)std::memcpy(inputs[eye].data()+y*w*4,fixture.bytes.data()+y*fixture.stride,w*4);[textures[eye]replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:inputs[eye].data() bytesPerRow:w*4];}
 reinterpret_cast<void(*)(void*,id,id,unsigned,unsigned)>(base+0x361cc)(host.data(),textures[0],textures[1],(h-roi)/2,roi);
 reinterpret_cast<void*(*)(void*,id,id,bool)>(base+0x3642c)(host.data(),textures[0],textures[1],true);
 auto commit=reinterpret_cast<void(*)(void*)>(dlsym(lib,"_ZN17stitching_modules21StitcherSharedContext10CommitWaitEv"));require(commit,"Missing commit");commit(ctx.data());
 for(unsigned eye=0;eye<2;++eye){std::vector<unsigned char> out(w*h*4);[textures[eye]getBytes:out.data() bytesPerRow:w*4 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];require(out==inputs[eye],"Native calc modified full-size Warp image");count+=out.size();}
 std::cerr<<"Native calc use_edge=true w="<<w<<" frame="<<frame<<" full_input_unchanged=1\n";
 }
 for(auto t:textures)[t release];reinterpret_cast<void(*)(void*)>(base+0x5e49c)(host.data());id command;std::memcpy(&command,ctx.data()+0x30,8);[command release];
 }}
 std::cout<<"Original calc full-size unchanged bytes="<<count<<"; edge callback and full selector remain separate gates\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
