#include "panostitchkit/pis_flow_ai_warp.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_color_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
namespace panostitchkit {namespace {const char* reference_path=nullptr;void(*native_stat_color)(void*)=nullptr;Status fail(const char*m){return Status::error(ErrorCode::unsupported,m);}}}
namespace panostitchkit {

Result<DjiCompensationColorStatistics> nativeColor(
 ConstImageView a,ConstImageView b,const DjiCompensationHistogram& histogram,
 const DjiCompensationGrayStatistics& gray,const DjiCompensationBlocks& blocks){
 auto invalid=[](){return Status::error(ErrorCode::invalid_argument,"Invalid compensation color inputs");};
 const auto mask=histogram.comparison.view();
 if(!a.validate()||!b.validate()||!mask.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||
    a.width>16384||a.height>16384||mask.width!=a.width||mask.height!=a.height||mask.format!=a.format||
    histogram.valid_left.size()!=a.width||histogram.valid_right.size()!=a.width||blocks.column_blocks.size()!=a.width)return invalid();
 for(std::size_t x=0;x<a.width;++x){
  for(int v:{histogram.valid_left[x],histogram.valid_right[x]})if(v<0||v>int(a.height))return invalid();
  int block=blocks.column_blocks[x];if(block<0||block>=64||gray.metadata[384+block]>4)return invalid();
  for(unsigned plane=0;plane<4;++plane){float v;std::memcpy(&v,&gray.metadata[128+plane*64+block],4);if(!std::isfinite(v)||v<0)return invalid();}
 }
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Color statistics compilation failed");
  auto f=[[lib newFunctionWithName:@"StatisticsYCrCbInfoShader"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!pipeline||!q)return fail("Color statistics pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> textures[3];ConstImageView inputs[]={a,b,mask};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead;textures[i]=[[d newTextureWithDescriptor:desc]autorelease];if(!textures[i])return fail("Color statistics texture allocation failed");[textures[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  const void* data[]={histogram.valid_left.data(),histogram.valid_right.data(),gray.metadata.data(),blocks.column_blocks.data()};
  const std::size_t sizes[]={a.width*4,a.width*4,sizeof(gray.metadata),a.width*4};id<MTLBuffer> buffers[8];
  for(unsigned i=0;i<8;++i){buffers[i]=i<4?[[d newBufferWithLength:a.width*16 options:MTLResourceStorageModeShared]autorelease]:[[d newBufferWithBytes:data[i-4] length:sizes[i-4] options:MTLResourceStorageModeShared]autorelease];if(!buffers[i])return fail("Color statistics buffer allocation failed");}
  auto cmd=[q commandBuffer];
  alignas(16) std::array<unsigned char,0x6800> host{};alignas(16) std::array<unsigned char,0x40> context{};
  auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  auto ctx=[&](std::size_t offset,auto value){std::memcpy(context.data()+offset,&value,sizeof(value));};
  ctx(0,d);ctx(0x20,q);ctx(0x30,cmd);put(0x1e8,context.data());put(0x1cc,int(a.width));put(0x6660,pipeline);
  for(unsigned i=0;i<3;++i)put(0x10+i*8,textures[i]);
  const unsigned offsets[]={0x328,0x330,0x338,0x340,0x398,0x3a0,0x6630,0x5c8};for(unsigned i=0;i<8;++i)put(offsets[i],buffers[i]);
  native_stat_color(host.data());[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Native statColorInfo execution failed");
  DjiCompensationColorStatistics out;out.counts.resize(a.width*4);out.y.resize(a.width*4);out.cr.resize(a.width*4);out.cb.resize(a.width*4);
  void* destinations[]={out.counts.data(),out.y.data(),out.cr.data(),out.cb.data()};for(unsigned i=0;i<4;++i)std::memcpy(destinations[i],buffers[i].contents,a.width*16);return out;
 }
}

}
int main(int argc,char**argv)try{
 require(argc==4,"metallib output.hpp DualStitcher required");std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char d[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),d);std::ostringstream sha;for(auto b:d)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);require(sha.str()=="5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087","Unknown native metallib");panostitchkit::reference_path=argv[1];


 std::ifstream dual(argv[3],std::ios::binary);std::vector<char> dual_bytes{std::istreambuf_iterator<char>(dual),{}};unsigned char dual_digest[32];CC_SHA256(dual_bytes.data(),CC_LONG(dual_bytes.size()),dual_digest);std::ostringstream dual_sha;for(auto b:dual_digest)dual_sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);require(dual_sha.str()=="b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037","Unknown native DualStitcher");
 void* library=dlopen(argv[3],RTLD_NOW|RTLD_LOCAL);if(!library)throw std::runtime_error(dlerror());
 auto native=dlsym(library,"_ZN17stitching_modules11Compensator13statColorInfoEv");Dl_info info{};require(native&&dladdr(native,&info)&&reinterpret_cast<std::uintptr_t>(native)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x316bc,"Native statColorInfo changed");panostitchkit::native_stat_color=reinterpret_cast<void(*)(void*)>(native);
 std::uint64_t hashes[8][2][12]{};std::size_t values=0;
 for(unsigned shape=0;shape<8;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<12;++trial){
  auto in=compensation_color_fixture::input(shape,fmt,trial);
  auto e=panostitchkit::nativeColor(in.first.view(),in.second.view(),in.histogram,in.gray,in.blocks);
  auto v=panostitchkit::collectDjiCompensationColorStatistics(in.first.view(),in.second.view(),in.histogram,in.gray,in.blocks);
  if(!e)throw std::runtime_error(e.status().message);if(!v)throw std::runtime_error(v.status().message);
  if(compensation_color_fixture::hash(e.value())!=compensation_color_fixture::hash(v.value())){
   std::cerr<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<'\n';
   auto compare=[&](const auto&a,const auto&b,const char*label){for(unsigned i=0;i<a.size();++i)if(std::memcmp(&a[i],&b[i],4)){std::cerr<<label<<'['<<i<<"] native="<<std::setprecision(12)<<a[i]<<" local="<<b[i]<<'\n';break;}};
   compare(e.value().counts,v.value().counts,"count");compare(e.value().y,v.value().y,"Y");compare(e.value().cr,v.value().cr,"Cr");compare(e.value().cb,v.value().cb,"Cb");throw std::runtime_error("Color statistics differs");
  }
  values+=in.first.width*16;hashes[shape][fmt][trial]=compensation_color_fixture::hash(e.value());
 }
 std::uint64_t integrated_hashes[3][2][4]{};std::size_t integrated_values=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto in=compensation_color_fixture::integratedInput(shape,fmt,trial);
  auto e=panostitchkit::nativeColor(in.first.view(),in.second.view(),in.histogram,in.gray,in.blocks);
  auto v=panostitchkit::collectDjiCompensationColorStatistics(in.first.view(),in.second.view(),in.histogram,in.gray,in.blocks);
  require(e.ok()&&v.ok(),"Connected color statistics failed");require(compensation_color_fixture::hash(e.value())==compensation_color_fixture::hash(v.value()),"Connected native color output differs");
  integrated_hashes[shape][fmt][trial]=compensation_color_fixture::hash(e.value());integrated_values+=in.first.width*16;
 }
 std::ofstream out(argv[2]);out<<"// Native 1.2.11 statColorInfo and StatisticsYCrCbInfoShader.\n#pragma once\n#include <cstdint>\nnamespace compensation_color_fixture {\ninline constexpr std::uint64_t hashes[8][2][12]={\n";for(auto&shape:hashes){out<<"{";for(auto&fmt:shape){out<<"{";for(auto h:fmt)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},";}out<<"},\n";}out<<"};\ninline constexpr std::uint64_t integratedHashes[3][2][4]={\n";
 for(auto&shape:integrated_hashes){out<<"{";for(auto&fmt:shape){out<<"{";for(auto h:fmt)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},";}out<<"},\n";}out<<"};\n}\n";out.close();require(bool(out),"Golden write failed");std::cout<<"color_statistic_values="<<values<<" integrated_values="<<integrated_values<<" mismatches=0\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
