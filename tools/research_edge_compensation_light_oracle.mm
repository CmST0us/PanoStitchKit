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
#include "../tests/edge_compensation_light_fixture.hpp"
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}
void fingerprint(const char* path,const char* expected){std::ifstream f(path,std::ios::binary);std::vector<char> b{std::istreambuf_iterator<char>(f),{}};unsigned char d[32];CC_SHA256(b.data(),CC_LONG(b.size()),d);std::ostringstream s;for(auto v:d)s<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(v);require(s.str()==expected,"Reference fingerprint mismatch");}}
namespace panostitchkit {namespace {bool native_dispatch=false;const char* reference_path;std::uintptr_t reference_base;Status fail(const char* m){return Status::error(ErrorCode::unsupported,m);}}

Result<DjiEdgeCompensationLightStatistics> nativeLight(ConstImageView a,ConstImageView mask,const std::vector<std::int32_t>& left,const std::vector<std::int32_t>& right,std::int32_t eye){
 if(!a.validate()||!mask.validate()||!hasAlpha(a.format)||mask.format!=PixelFormat::rgba8||a.width!=mask.width||a.height!=mask.height||a.width>1920||a.height>16384||left.size()!=a.width||right.size()!=a.width||(eye!=0&&eye!=1))return Status::error(ErrorCode::invalid_argument,"Invalid edge light inputs");
 for(std::size_t i=0;i<a.width;++i)if(left[i]<0||right[i]<0||left[i]>int(a.height)||right[i]>int(a.height))return Status::error(ErrorCode::invalid_argument,"Invalid edge column count");
 @autoreleasepool {
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Edge light compilation failed");
  auto f=[[lib newFunctionWithName:@"EdgeStatLightInfoShader"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!q||!pipeline)return fail("Edge light pipeline failed");
  id<MTLTexture> t[2];ConstImageView inputs[]={a,mask};for(unsigned i=0;i<2;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:inputs[i].format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm width:a.width height:a.height mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead;t[i]=[[d newTextureWithDescriptor:td]autorelease];if(!t[i])return fail("Edge light texture allocation failed");[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  std::size_t sizes[]={a.width*4,a.width*4,a.width*4,a.width*4,1024*4,32*1920*4};id<MTLBuffer> b[6];for(unsigned i=0;i<6;++i){b[i]=[[d newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared]autorelease];if(!b[i])return fail("Edge light buffer allocation failed");std::memset(b[i].contents,0,sizes[i]);}std::memcpy(b[0].contents,left.data(),sizes[0]);std::memcpy(b[1].contents,right.data(),sizes[1]);
  auto cmd=[q commandBuffer];alignas(16) std::array<unsigned char,0x9500> host{};alignas(16) std::array<unsigned char,0x200> context{};
  auto put=[](auto& bytes,unsigned off,auto value){std::memcpy(bytes.data()+off,&value,sizeof(value));};put(context,0,d);put(context,0x20,q);put(context,0x30,cmd);
  put(host,0x130,context.data());put(host,0x110,int(a.width));put(host,0x9410,pipeline);put(host,0x150,t[1]);put(host,0x1c8,b[0]);put(host,0x1d0,b[1]);
  if(native_dispatch){reinterpret_cast<void(*)(void*,id,id,id,id,id,int)>(reference_base+0xc8d48)(host.data(),t[0],b[2],b[3],b[4],b[5],eye);}
  else {auto enc=[cmd computeCommandEncoder];[enc setComputePipelineState:pipeline];for(unsigned i=0;i<2;++i)[enc setTexture:t[i] atIndex:i];for(unsigned i=0;i<6;++i)[enc setBuffer:b[i] offset:0 atIndex:i];[enc setBytes:&eye length:4 atIndex:6];[enc dispatchThreads:MTLSizeMake(a.width,1,1) threadsPerThreadgroup:MTLSizeMake(std::min<std::size_t>(a.width,pipeline.threadExecutionWidth),1,1)];[enc endEncoding];}
  [cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Edge light execution failed");
  DjiEdgeCompensationLightStatistics out;for(unsigned i=0;i<2;++i){out.curves[i].resize(a.width);std::memcpy(out.curves[i].data(),b[i+2].contents,sizes[i+2]);}out.histogram.resize(1024);std::memcpy(out.histogram.data(),b[4].contents,sizes[4]);out.infos.resize(32*1920);std::memcpy(out.infos.data(),b[5].contents,sizes[5]);return out;
 }
}

}
int main(int argc,char** argv)try{@autoreleasepool{
 require(argc==4||argc==5,"DualStitcher metallib output.hpp [--native-dispatch] required");
 if(argc==5){require(std::string(argv[4])=="--native-dispatch","Unknown option");panostitchkit::native_dispatch=true;}
 fingerprint(argv[1],"b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037");
 fingerprint(argv[2],"5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087");
 auto lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 auto anchor=dlsym(lib,"_ZN17stitching_modules11Compensator18cropAndResizeToDspEPU21objcproto10MTLTexture11objc_objectS2_jj");Dl_info info{};
 require(anchor&&dladdr(anchor,&info)&&reinterpret_cast<std::uintptr_t>(anchor)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x361cc,"Native crop anchor changed");
 panostitchkit::reference_base=reinterpret_cast<std::uintptr_t>(info.dli_fbase);panostitchkit::reference_path=argv[2];
 std::ostringstream out;out<<"// Native 1.2.11 EdgeStatLightInfoShader, single SIMD group to avoid native initialization race.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_light_fixture {inline constexpr std::uint64_t hashes[6][2][6][2]={\n";std::size_t values=0;
 for(unsigned shape=0;shape<6;++shape){out<<"{";for(unsigned fmt=0;fmt<2;++fmt){out<<"{";for(unsigned trial=0;trial<6;++trial){out<<"{";for(unsigned eye=0;eye<2;++eye){
  auto a=edge_compensation_light_fixture::input(shape,eye,trial,fmt);
  auto expected=panostitchkit::nativeLight(a.image.view(),a.mask.view(),a.left,a.right,eye),actual=panostitchkit::collectDjiEdgeCompensationLightStatistics(a.image.view(),a.mask.view(),a.left,a.right,eye);if(!expected)throw std::runtime_error(expected.status().message);if(!actual)throw std::runtime_error(actual.status().message);
  auto compare=[&](const auto& e,const auto& a,const char* name){require(e.size()==a.size(),"size mismatch");for(unsigned i=0;i<e.size();++i)if(std::memcmp(&e[i],&a[i],4)){std::cerr<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" eye="<<eye<<" "<<name<<"["<<i<<"] "<<std::setprecision(12)<<e[i]<<" / "<<a[i]<<"\n";throw std::runtime_error("Light statistics differ");}values+=e.size();};
  for(unsigned i=0;i<2;++i)compare(expected.value().curves[i],actual.value().curves[i],"curve");compare(expected.value().histogram,actual.value().histogram,"histogram");compare(expected.value().infos,actual.value().infos,"infos");
  out<<"UINT64_C(0x"<<std::hex<<edge_compensation_light_fixture::hash(expected.value())<<"),";
 }out<<"},";}out<<"},";}out<<"},\n";}out<<"};}\n";std::ofstream file(argv[3]);file<<out.str();file.close();require(bool(file),"Golden write failed");std::cout<<"values="<<values<<" mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
