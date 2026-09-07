// Research-only original complete ai_compensateWarpedSeams helper probe.
// Explicit native constructor context; does not execute product initialization.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <array>
#include <map>
#include "panostitchkit/edge_compensation.hpp"
#import <objc/runtime.h>
BOOL probeLowLevel(id,SEL){return NO;}
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/high_precision_area_fixture.hpp"
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
void fingerprint(const char* p,const char* expected){std::ifstream f(p,std::ios::binary);require(bool(f),"Library read failed");std::vector<char>b{std::istreambuf_iterator<char>(f),{}};unsigned char d[32];CC_SHA256(b.data(),CC_LONG(b.size()),d);std::ostringstream s;for(auto v:d)s<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(v);require(s.str()==expected,"Wrong reference version");}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==4,"Usage: DualStitcher default.metallib golden.hpp");
 std::ofstream golden(argv[3]);golden<<"#pragma once\n#include <cstdint>\nnamespace hp_compensation_fixture { inline constexpr std::uint64_t hashes[]={\n";
 fingerprint(argv[1],"b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037");
 fingerprint(argv[2],"5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087");
 void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 auto anchor=dlsym(lib,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};require(anchor&&dladdr(anchor,&info),"Missing anchor");auto base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);require(reinterpret_cast<std::uintptr_t>(anchor)-base==0x2fe80,"Changed anchor");
 auto device=[MTLCreateSystemDefaultDevice()autorelease];NSError* error=nil;
 auto metal=[[device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&error]autorelease];auto queue=[[device newCommandQueue]autorelease];require(metal&&queue,"Metal unavailable");
 std::size_t count=0,cpstWords=0;
 for(unsigned w:{3840,6000,7680}){@autoreleasepool{
 unsigned h=w/10;float scale;std::memcpy(&scale,reinterpret_cast<void*>(base+0xf92e0),4);unsigned roi;
 asm volatile("ucvtf s0, %w1\nfmul s0, s0, %s2\nfcvtzs %w0, s0\nadd %w0, %w0, %w0, lsr #31\nand %w0, %w0, #0xfffffffe":"=&r"(roi):"r"(h),"w"(scale):"v0");
 alignas(16) std::array<unsigned char,0x200> ctx{};
 auto put=[&](unsigned off,auto v){std::memcpy(ctx.data()+off,&v,sizeof(v));};
 put(0,device);put(8,metal);put(0x10,2ULL);put(0x18,MTLPixelFormatBGRA8Unorm);put(0x20,queue);put(0x30,[[queue commandBuffer]retain]);put(0x190,true);
 alignas(16) std::array<unsigned char,0x6800> host{};void* shared[]={ctx.data(),nullptr};
 reinterpret_cast<void(*)(void*,void*,int,int,int)>(base+0x2c644)(host.data(),shared,w,roi,h);
 alignas(16) std::array<unsigned char,0x9500> edgeHost{};
 reinterpret_cast<void(*)(void*,void*,int,int,int)>(base+0xc6bb0)(edgeHost.data(),shared,w,roi,0);
 require(ctx[0x190],"Native constructor failed");
 put(0x40,h);put(0x44,w);
 Class probe=objc_getClass("PanoHpCompensationHelperProbe");
 if(!probe){probe=objc_allocateClassPair([NSObject class],"PanoHpCompensationHelperProbe",0);require(probe,"Probe class allocation failed");class_addMethod(probe,sel_registerName("lowLevelColorAdjust"),reinterpret_cast<IMP>(probeLowLevel),"B@:");class_addMethod(probe,sel_registerName("getCpstFactorsResult"),reinterpret_cast<IMP>(base+0x58794),"@@:");objc_registerClassPair(probe);}
 id receiver=class_createInstance(probe,0x300);require(receiver,"Probe instance allocation failed");auto raw=reinterpret_cast<unsigned char*>(receiver);
 auto bind=[&](unsigned offset,auto value){std::memcpy(raw+offset,&value,sizeof(value));};
 bind(8,ctx.data());bind(0x128,host.data());bind(0x138,edgeHost.data());bind(0x2dc,roi);
 using Map=std::map<std::string,void*>;static_assert(sizeof(Map)==24);
 auto ordinary=new(raw+0x250) Map;auto edgeMap=new(raw+0x268) Map;
 auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
 id<MTLTexture> textures[2]={[device newTextureWithDescriptor:desc],[device newTextureWithDescriptor:desc]};require(textures[0]&&textures[1],"Texture allocation failed");
 panostitchkit::DjiAiCompensationAnalyzer source;require(bool(source.initialize(w,h,0)),"Source analyzer init failed");
 for(unsigned frame=0;frame<2;++frame){std::array<std::vector<unsigned char>,2> inputs;
 for(unsigned eye=0;eye<2;++eye){auto fixture=hp_area_fixture::input(w,h,true,frame+eye);inputs[eye].resize(w*h*4);for(unsigned y=0;y<h;++y)std::memcpy(inputs[eye].data()+y*w*4,fixture.bytes.data()+y*fixture.stride,w*4);[textures[eye]replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:inputs[eye].data() bytesPerRow:w*4];}
 NSDictionary* result=reinterpret_cast<id(*)(id,SEL,id,id,BOOL)>(base+0x4ebf4)(receiver,sel_registerName("ai_compensateWarpedSeams:seam1:useLSC:"),textures[0],textures[1],NO);
 require(result&&result[@"ext_alpha_h"]&&result[@"edge_ext_alpha_h"],"Helper returned invalid CPST dictionary");
 require([result[@"edge_ext_alpha_h"] intValue]==0&&!result[@"edge_y_00"],"Helper exposed unexpected edge CPST");
 std::cerr<<"Helper w="<<w<<" frame="<<frame<<" ext_alpha_h="<<[result[@"ext_alpha_h"] intValue]<<" keys="<<result.count<<'\n';
 auto commit=reinterpret_cast<void(*)(void*)>(dlsym(lib,"_ZN17stitching_modules21StitcherSharedContext10CommitWaitEv"));require(commit,"Missing commit");commit(ctx.data());
 auto local=source.processForRender({inputs[0].data(),w,h,w*4,panostitchkit::PixelFormat::bgra8},{inputs[1].data(),w,h,w*4,panostitchkit::PixelFormat::bgra8},false);
 if(!local)throw std::runtime_error(local.status().message);
 const auto& cpst=local.value().cylinder_cpst;
 require(cpst.ext_alpha_h==[result[@"ext_alpha_h"] intValue]&&cpst.edge_ext_alpha_h==[result[@"edge_ext_alpha_h"] intValue],"CPST extent mismatch");
 const char* keys[]={"y00","cr00","cb00","y01","cr01","cb01","alpha00","alpha01","mean_gray00","mean_gray01"};
 const std::vector<float>* values[]={&cpst.y00,&cpst.cr00,&cpst.cb00,&cpst.y01,&cpst.cr01,&cpst.cb01,&cpst.alpha00,&cpst.alpha01,&cpst.mean_gray00,&cpst.mean_gray01};
 for(unsigned k=0;k<10;++k){id<MTLBuffer> buffer=result[@(keys[k])];require(buffer&&buffer.length==values[k]->size()*4,"CPST buffer size mismatch");if(std::memcmp(buffer.contents,values[k]->data(),buffer.length))throw std::runtime_error(std::string("Full helper CPST float mismatch: ")+keys[k]);cpstWords+=values[k]->size();std::uint64_t hash=14695981039346656037ULL;auto bytes=static_cast<const unsigned char*>(buffer.contents);for(std::size_t i=0;i<buffer.length;++i)hash=(hash^bytes[i])*1099511628211ULL;golden<<"UINT64_C(0x"<<std::hex<<hash<<"),\n";}
 for(unsigned eye=0;eye<2;++eye){std::vector<unsigned char> out(w*h*4);[textures[eye]getBytes:out.data() bytesPerRow:w*4 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];require(out==inputs[eye],"Native complete helper modified full-size Warp image");count+=out.size();}
 std::cerr<<"Native complete helper w="<<w<<" frame="<<frame<<" full_input_unchanged=1\n";
 }
 for(auto t:textures)[t release];
 for(auto& entry:*ordinary)[static_cast<id>(entry.second) release];
 for(auto& entry:*edgeMap)[static_cast<id>(entry.second) release];
 ordinary->~Map();edgeMap->~Map();object_dispose(receiver);
 reinterpret_cast<void(*)(void*)>(base+0x5e49c)(host.data());
 reinterpret_cast<void(*)(void*)>(base+0x5eb00)(edgeHost.data());id command;std::memcpy(&command,ctx.data()+0x30,8);[command release];
 }}
 golden<<"};}\n";golden.close();require(bool(golden),"Golden write failed");
 std::cout<<"Original complete helper full-size unchanged bytes="<<count<<"; CPST float words="<<cpstWords<<" exact; product constructor routing and edge internal state remain separate gates\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
