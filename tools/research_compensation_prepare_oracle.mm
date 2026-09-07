#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <cstring>
#include "../tests/compensation_prepare_fixture.hpp"
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}
void fingerprint(const char* path,const char* expected){std::ifstream f(path,std::ios::binary);std::vector<char> b{std::istreambuf_iterator<char>(f),{}};unsigned char d[32];CC_SHA256(b.data(),CC_LONG(b.size()),d);std::ostringstream s;for(auto v:d)s<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(v);require(s.str()==expected,"Reference fingerprint mismatch");}}
namespace panostitchkit {namespace {const char* reference_path;std::uintptr_t reference_base;Status fail(const char* m){return Status::error(ErrorCode::unsupported,m);}}
Result<DjiCompensationPreparedImages> nativePreparation(
 ConstImageView a,ConstImageView b,std::uint32_t top,std::uint32_t roi,
 std::size_t w,std::size_t h){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||
    a.width>16384||a.height>16384||!w||!h||w>16384||h>16384||!roi||top>=a.height||roi>a.height-top)
  return Status::error(ErrorCode::invalid_argument,"Invalid compensation crop inputs");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");
  auto q=[[d newCommandQueue]autorelease];NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Compensation crop compilation failed");
  auto f=[[lib newFunctionWithName:@"CropResizeBilinearShader"]autorelease];
  auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];
  auto blur=[[[MPSImageGaussianBlur alloc]initWithDevice:d sigma:1.5f]autorelease];blur.edgeMode=MPSImageEdgeModeClamp;
  if(!q||!pipeline||!blur)return fail("Compensation preparation pipeline failed");
  auto format=a.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  id<MTLTexture> t[6];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<6;++i){
   auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?a.width:w height:i<2?a.height:h mipmapped:NO];
   td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
   t[i]=[[d newTextureWithDescriptor:td]autorelease];if(!t[i])return fail("Compensation preparation texture allocation failed");
   if(i<2)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];
  }
  auto cmd=[q commandBuffer];
  alignas(16) std::array<unsigned char,0x6800> host{};
  alignas(16) std::array<unsigned char,0x200> context{};
  auto put=[](auto& bytes,std::size_t offset,auto value){std::memcpy(bytes.data()+offset,&value,sizeof(value));};
  put(context,0,d);put(context,0x20,q);put(context,0x30,cmd);
  put(host,0x1e8,context.data());put(host,0x28,t[2]);put(host,0x30,t[3]);put(host,0x6678,pipeline);
  auto crop=reinterpret_cast<void(*)(void*,id,id,std::uint32_t,std::uint32_t)>(reference_base+0x361cc);
  crop(host.data(),t[0],t[1],top,roi);require(host[0x6688]==1,"Native crop did not set prefilled flag");
  for(unsigned eye=0;eye<2;++eye)[blur encodeToCommandBuffer:cmd sourceTexture:t[eye+2] destinationTexture:t[eye+4]];
  [cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Compensation preparation execution failed");
  DjiCompensationPreparedImages result;
  for(unsigned i=0;i<4;++i){auto& out=i<2?result.cropped[i]:result.statistics[i-2];out.width=w;out.height=h;out.format=a.format;out.row_stride=w*4;out.pixels.resize(w*h*4);[t[i+2] getBytes:out.pixels.data() bytesPerRow:out.row_stride fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];}
  return result;
 }
}

}
int main(int argc,char** argv)try{@autoreleasepool{
 require(argc==4,"DualStitcher metallib output.hpp required");
 fingerprint(argv[1],"b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037");
 fingerprint(argv[2],"5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087");
 auto lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 auto anchor=dlsym(lib,"_ZN17stitching_modules11Compensator18cropAndResizeToDspEPU21objcproto10MTLTexture11objc_objectS2_jj");Dl_info info{};
 require(anchor&&dladdr(anchor,&info)&&reinterpret_cast<std::uintptr_t>(anchor)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x361cc,"Native crop anchor changed");
 panostitchkit::reference_base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);panostitchkit::reference_path=argv[2];
 std::ostringstream out;out<<"// 1.2.11 native cropAndResizeToDsp, followed by system MPS sigma 1.5 clamp.\n#pragma once\n#include <cstdint>\nnamespace compensation_prepare_fixture {inline constexpr std::uint64_t hashes[6][2][4]={\n";
 std::size_t bytes=0;
 for(unsigned shape=0;shape<6;++shape){out<<"{";for(unsigned fmt=0;fmt<2;++fmt){out<<"{";for(unsigned trial=0;trial<4;++trial){
  using namespace compensation_prepare_fixture;using namespace panostitchkit;
  auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;auto a=compensation_prepare_fixture::input(widths[shape],heights[shape],0,trial,pf),b=compensation_prepare_fixture::input(widths[shape],heights[shape],1,trial,pf);
  unsigned top=trial==0?0:(heights[shape]-1)*trial/4,roi=heights[shape]-top;if(trial==3)roi=1;
  auto expected=nativePreparation(a.view(),b.view(),top,roi,outputWidths[shape],outputHeights[shape]);auto actual=prepareDjiCompensationImages(a.view(),b.view(),top,roi,outputWidths[shape],outputHeights[shape]);
  require(expected.ok()&&actual.ok(),"Preparation failed");
  for(unsigned eye=0;eye<2;++eye){require(expected.value().cropped[eye].pixels==actual.value().cropped[eye].pixels,"Native crop bytes differ");require(expected.value().statistics[eye].pixels==actual.value().statistics[eye].pixels,"Prepared statistics bytes differ");bytes+=expected.value().cropped[eye].pixels.size()*2;}
  out<<"UINT64_C(0x"<<std::hex<<hash(expected.value())<<"),";
 }out<<"},";}out<<"},\n";}out<<"};}\n";
 std::ofstream file(argv[3]);file<<out.str();file.close();require(bool(file),"Golden write failed");std::cout<<"48 native crop pairs and MPS preparation: bytes="<<bytes<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
