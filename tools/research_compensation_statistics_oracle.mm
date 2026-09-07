#include "panostitchkit/pis_flow_ai_warp.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_histogram_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
namespace panostitchkit {namespace {const char* reference_path=nullptr;Status fail(const char*m){return Status::error(ErrorCode::unsupported,m);}}}
#include <dlfcn.h>
#include <array>

namespace panostitchkit {
DjiCompensationHistogramSummary nativeStatistics(ConstImageView a,ConstImageView b,float masked,float valid,void(*run)(void*)){
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];require(d,"Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];require(lib,"Native metallib failed");auto f=[[lib newFunctionWithName:@"StatisticsHistPreShader"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];require(pipeline&&q,"Native pipeline failed");
  alignas(16) std::array<unsigned char,0x6800> host{};alignas(16) std::array<unsigned char,0x100> context{};
  auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  put(0x1e8,context.data());put(0x1cc,int(a.width));put(0xb4,masked);put(0xb0,valid);put(0x6670,pipeline);
  std::memcpy(context.data()+0x20,&q,8);auto command=[[q commandBuffer]retain];std::memcpy(context.data()+0x30,&command,8);
  ConstImageView inputs[]={a,b};auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;auto t=[[d newTextureWithDescriptor:desc]autorelease];require(t,"Native texture allocation failed");if(i<2)[t replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];put(0x10+i*8,t);}
  const unsigned offsets[]={0x398,0x3a0,0x3a8,0x3b0,0x390,0x478,0x480,0x488,0x490,0x5b8,0x5c0};
  const std::size_t sizes[]={a.width,a.width,a.width*4,a.width*48,a.width,a.width,a.width,a.width,a.width,64*24,64*24};
  id<MTLBuffer> buffers[11];for(unsigned i=0;i<11;++i){buffers[i]=[[d newBufferWithLength:sizes[i]*4 options:MTLResourceStorageModeShared]autorelease];require(buffers[i],"Native buffer allocation failed");put(offsets[i],buffers[i]);}
  run(host.data());std::memcpy(&command,context.data()+0x30,8);[command release];
  DjiCompensationHistogramSummary out;
  for(unsigned eye=0;eye<2;++eye){auto copy=[&](auto&dst,unsigned i){dst.resize(sizes[i]);std::memcpy(dst.data(),buffers[i].contents,sizes[i]*4);};copy(out.gray[eye],5+eye*2);copy(out.reversed_gray[eye],6+eye*2);copy(out.histogram[eye],9+eye);}
  return out;
 }
}
}
int main(int argc,char**argv)try{
 require(argc==4,"DualStitcher metallib output.hpp required");
 auto verify=[](const char*path,const char*expected){std::ifstream f(path,std::ios::binary);std::vector<char>b{std::istreambuf_iterator<char>(f),{}};unsigned char d[32];CC_SHA256(b.data(),CC_LONG(b.size()),d);std::ostringstream sha;for(auto v:d)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(v);require(sha.str()==expected,"Native fingerprint mismatch");};
 verify(argv[1],"b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037");verify(argv[2],"5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087");panostitchkit::reference_path=argv[2];
 auto library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!library)throw std::runtime_error(dlerror());auto run=reinterpret_cast<void(*)(void*)>(dlsym(library,"_ZN17stitching_modules11Compensator12statHistInfoEv"));Dl_info info{};require(run&&dladdr((void*)run,&info)&&reinterpret_cast<std::uintptr_t>(run)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x3127c,"Native statHistInfo changed");
 std::ostringstream golden;golden<<"// Original 1.2.11 statHistInfo GPU+CPU sequence.\n#pragma once\n#include <cstdint>\nnamespace compensation_histogram_fixture {\ninline constexpr std::uint64_t summaryHashes[9][2][3]={\n";std::size_t floats=0,integers=0;
 for(unsigned shape=0;shape<9;++shape){golden<<"{";for(unsigned fmt=0;fmt<2;++fmt){golden<<"{";for(unsigned trial=0;trial<3;++trial){
  unsigned w=compensation_histogram_fixture::summaryWidths[shape],h=compensation_histogram_fixture::summaryHeights[shape];auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto a=compensation_histogram_fixture::input(w,h,0,trial*2,pf),b=compensation_histogram_fixture::input(w,h,1,trial*2,pf);
  auto e=panostitchkit::nativeStatistics(a.view(),b.view(),0.6f,0.15f,run);auto partial=panostitchkit::collectDjiCompensationHistogram(a.view(),b.view(),0.6f,0.15f);require(partial.ok(),"Local histogram failed");auto v=panostitchkit::reduceDjiCompensationHistogram(partial.value());require(v.ok(),"Local summary failed");
  for(unsigned eye=0;eye<2;++eye){require(!std::memcmp(e.gray[eye].data(),v.value().gray[eye].data(),w*4)&&!std::memcmp(e.reversed_gray[eye].data(),v.value().reversed_gray[eye].data(),w*4),"Native gray averages differ");require(e.histogram[eye]==v.value().histogram[eye],"Native reduced histogram differs");}floats+=w*4;integers+=64*24*2;golden<<"UINT64_C(0x"<<std::hex<<compensation_histogram_fixture::summaryHash(e)<<"),";
 }golden<<"},";}golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[3]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"gray_floats="<<floats<<" histogram_integers="<<integers<<" mismatches=0\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
