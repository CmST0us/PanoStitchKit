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
#include "../tests/edge_compensation_mask_fixture.hpp"
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}
void fingerprint(const char* path,const char* expected){std::ifstream f(path,std::ios::binary);std::vector<char> b{std::istreambuf_iterator<char>(f),{}};unsigned char d[32];CC_SHA256(b.data(),CC_LONG(b.size()),d);std::ostringstream s;for(auto v:d)s<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(v);require(s.str()==expected,"Reference fingerprint mismatch");}}
namespace panostitchkit {namespace {const char* reference_path;std::uintptr_t reference_base;Status fail(const char* m){return Status::error(ErrorCode::unsupported,m);}}
Result<DjiEdgeCompensationMaskStatistics> nativeMask(ConstImageView a,ConstImageView b,float threshold){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||!std::isfinite(threshold)||threshold<0||threshold>1)return Status::error(ErrorCode::invalid_argument,"Invalid edge mask images");
 @autoreleasepool {
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Edge mask compilation failed");
  auto f=[[lib newFunctionWithName:@"CmpValidTexture_GenerateDstAndMarks"]autorelease],g=[[lib newFunctionWithName:@"TextureFloatToBufferScatter"]autorelease];
  auto maskPipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease],scatterPipeline=[[d newComputePipelineStateWithFunction:g error:&e]autorelease];
  auto reduce=[[[MPSImageReduceColumnSum alloc]initWithDevice:d]autorelease];if(!q||!maskPipeline||!scatterPipeline||!reduce)return fail("Edge mask pipeline failed");
  id<MTLTexture> t[4];ConstImageView inputs[]={a,b};auto format=a.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:i<2?format:i==2?MTLPixelFormatRGBA8Unorm:MTLPixelFormatRGBA32Float width:a.width height:i==3?1:a.height mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=[[d newTextureWithDescriptor:td]autorelease];if(!t[i])return fail("Edge texture allocation failed");if(i<2)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  id<MTLBuffer> buffers[3];for(unsigned c=0;c<3;++c){buffers[c]=[[d newBufferWithLength:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!buffers[c])return fail("Edge buffer allocation failed");}
  auto cmd=[q commandBuffer];alignas(16) std::array<unsigned char,0x9500> host{};alignas(16) std::array<unsigned char,0x200> context{};
  auto put=[](auto& bytes,unsigned off,auto value){std::memcpy(bytes.data()+off,&value,sizeof(value));};put(context,0,d);put(context,0x20,q);put(context,0x30,cmd);
  put(host,0x130,context.data());put(host,0x110,int(a.width));put(host,0x114,int(a.height));put(host,0x9400,threshold);put(host,0x9408,maskPipeline);put(host,0x9420,scatterPipeline);put(host,0x9438,reduce);
  put(host,0x140,t[0]);put(host,0x148,t[1]);put(host,0x150,t[2]);put(host,0x168,t[3]);for(unsigned c=0;c<3;++c)put(host,0x1c8+c*8,buffers[c]);
  reinterpret_cast<void(*)(void*)>(reference_base+0xc8b18)(host.data());[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Native edge command failed");
  DjiEdgeCompensationMaskStatistics out;out.mask.width=a.width;out.mask.height=a.height;out.mask.format=PixelFormat::rgba8;out.mask.row_stride=a.width*4;out.mask.pixels.resize(a.width*a.height*4);[t[2] getBytes:out.mask.pixels.data() bytesPerRow:out.mask.row_stride fromRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0];for(unsigned c=0;c<3;++c){out.columns[c].resize(a.width);std::memcpy(out.columns[c].data(),buffers[c].contents,a.width*4);}return out;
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
 std::ostringstream out;out<<"// Native 1.2.11 CmpValidArea whole method.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_mask_fixture {inline constexpr std::uint64_t hashes[5][2][6]={\n";std::size_t bytes=0,values=0;
 for(unsigned shape=0;shape<5;++shape){out<<"{";for(unsigned fmt=0;fmt<2;++fmt){out<<"{";for(unsigned trial=0;trial<6;++trial){
  auto a=edge_compensation_mask_fixture::input(shape,0,trial,fmt),b=edge_compensation_mask_fixture::input(shape,1,trial,fmt);float threshold=trial==0?0:trial==1?1:.08f;
  auto expected=panostitchkit::nativeMask(a.view(),b.view(),threshold),actual=panostitchkit::collectDjiEdgeCompensationMaskStatistics(a.view(),b.view(),threshold);require(expected.ok()&&actual.ok(),"Mask calculation failed");if(expected.value().mask.pixels!=actual.value().mask.pixels||expected.value().columns!=actual.value().columns){std::cerr<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" native count="<<expected.value().columns[0][0]<<" source="<<actual.value().columns[0][0]<<" mask="<<unsigned(expected.value().mask.pixels[0])<<"/"<<unsigned(actual.value().mask.pixels[0])<<"\n";throw std::runtime_error("Mask/statistics differ");}bytes+=expected.value().mask.pixels.size();values+=a.width*3;out<<"UINT64_C(0x"<<std::hex<<edge_compensation_mask_fixture::hash(expected.value())<<"),";
 }out<<"},";}out<<"},\n";}out<<"};}\n";std::ofstream file(argv[3]);file<<out.str();file.close();require(bool(file),"Golden write failed");std::cout<<"mask_bytes="<<bytes<<" column_values="<<values<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
