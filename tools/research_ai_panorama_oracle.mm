#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <cstring>
#include "../tests/ai_panorama_fixture.hpp"
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}}
int main(int argc,char** argv)try{@autoreleasepool{
 require(argc==3,"DualStitcher output.hpp required");std::ifstream f(argv[1],std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);require(sha.str()=="b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037","Reference fingerprint mismatch");
 void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 void* anchor=dlsym(lib,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};require(anchor&&dladdr(anchor,&info),"Native anchor absent");auto base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);require(reinterpret_cast<std::uintptr_t>(anchor)-base==0x2fe80,"Anchor changed");
 auto copy=reinterpret_cast<void(*)(id,id,void*,int,int,int)>(base+0x5a4a8);

 auto device=[MTLCreateSystemDefaultDevice()autorelease];auto queue=[[device newCommandQueue]autorelease];require(device&&queue,"Metal unavailable");std::ofstream out(argv[2]);out<<"// Pinned 1.2.11 three native CropCopyTo calls, raw byte comparisons.\n#pragma once\n#include <cstdint>\nnamespace ai_panorama_fixture {inline constexpr std::uint64_t hashes[4][2]={\n";std::size_t compared=0;
 for(unsigned shape=0;shape<4;++shape){out<<"{";for(unsigned format=0;format<2;++format){@autoreleasepool{using namespace panostitchkit;
  auto a=ai_panorama_fixture::image(shape,0,format),b=ai_panorama_fixture::image(shape,1,format),blend=ai_panorama_fixture::image(shape,2,format);const auto cap=a.height-blend.height,H=a.height+cap;auto pf=format?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  id<MTLTexture> t[4];ConstImageView inputs[]={a.view(),b.view(),blend.view()};for(unsigned i=0;i<4;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:a.width height:i==3?H:inputs[i].height mipmapped:NO];desc.storageMode=MTLStorageModeShared;t[i]=[[device newTextureWithDescriptor:desc]autorelease];require(t[i],"Texture allocation failed");if(i<3)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,inputs[i].height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  auto cmd=[queue commandBuffer];alignas(16) unsigned char context[0x200]{};std::memcpy(context+0x30,&cmd,sizeof(cmd));void* shared[]={context,nullptr};
  if(cap)copy(t[0],t[3],shared,0,0,int(cap));copy(t[2],t[3],shared,0,int(cap),int(blend.height));if(cap)copy(t[1],t[3],shared,int(blend.height),int(a.height),int(cap));
  [cmd commit];[cmd waitUntilCompleted];require(cmd.status==MTLCommandBufferStatusCompleted,"Original copy failed");auto expected=Image::allocate(a.width,H,a.format);require(expected.ok(),"Output allocation failed");[t[3] getBytes:expected.value().pixels.data() bytesPerRow:expected.value().row_stride fromRegion:MTLRegionMake2D(0,0,a.width,H) mipmapLevel:0];
  auto actual=assembleDjiAiProjectedPanorama(a.view(),b.view(),blend.view());require(actual.ok()&&expected.value().pixels==actual.value().pixels,"Native panorama bytes differ");compared+=expected.value().pixels.size();out<<"UINT64_C(0x"<<std::hex<<ai_panorama_fixture::hash(expected.value())<<"),";
 }}out<<"},\n";}out<<"};}\n";out.close();require(bool(out),"Golden write failed");std::cout<<"panorama_bytes="<<compared<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
