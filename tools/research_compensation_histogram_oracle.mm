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
namespace panostitchkit {

Result<DjiCompensationHistogram> nativeHistogram(ConstImageView a,ConstImageView b,float masked,float valid){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||!std::isfinite(masked)||!std::isfinite(valid)||masked<0||masked>1||valid<0||valid>1)
  return Status::error(ErrorCode::invalid_argument,"Invalid compensation histogram inputs");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Histogram compilation failed");
  auto f=[[lib newFunctionWithName:@"StatisticsHistPreShader"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!pipeline||!q)return fail("Histogram pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[3];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=[[d newTextureWithDescriptor:desc]autorelease];if(!t[i])return fail("Histogram texture allocation failed");if(i<2)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  const std::size_t sizes[]={a.width,a.width,a.width*4,a.width*48,a.width};id<MTLBuffer> buffers[5];
  for(unsigned i=0;i<5;++i){buffers[i]=[[d newBufferWithLength:sizes[i]*4 options:MTLResourceStorageModeShared]autorelease];if(!buffers[i])return fail("Histogram buffer allocation failed");}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Histogram command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<3;++i)[enc setTexture:t[i] atIndex:i];for(unsigned i=0;i<5;++i)[enc setBuffer:buffers[i] offset:0 atIndex:i];[enc setBytes:&masked length:4 atIndex:5];[enc setBytes:&valid length:4 atIndex:6];[enc dispatchThreads:MTLSizeMake(a.width,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Histogram execution failed");
  DjiCompensationHistogram out;out.valid_left.resize(a.width);out.valid_right.resize(a.width);out.gray.resize(a.width*4);out.histogram.resize(a.width*48);out.matches.resize(a.width);
  void* data[]={out.valid_left.data(),out.valid_right.data(),out.gray.data(),out.histogram.data(),out.matches.data()};for(unsigned i=0;i<5;++i)std::memcpy(data[i],buffers[i].contents,sizes[i]*4);
  auto& im=out.comparison;im.width=a.width;im.height=a.height;im.format=a.format;im.row_stride=a.width*4;im.pixels.resize(a.width*a.height*4);[t[2] getBytes:im.pixels.data() bytesPerRow:im.row_stride fromRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0];return out;
 }
}

}
int main(int argc,char**argv)try{
 require(argc==3,"metallib output.hpp required");std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char d[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),d);std::ostringstream sha;for(auto b:d)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);require(sha.str()=="5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087","Unknown native metallib");panostitchkit::reference_path=argv[1];

 std::uint64_t hashes[3][2][6]{};
 std::size_t compared_bytes=0,values=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<6;++trial){
  unsigned w=ai_warp_fixture::thresholdWidths[shape],h=ai_warp_fixture::thresholdHeights[shape];auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto a=compensation_histogram_fixture::input(w,h,0,trial,pf),b=compensation_histogram_fixture::input(w,h,1,trial,pf);
  float masked=trial==0?0.0f:0.6f,valid=trial==3?1.0f:0.15f;
  auto e=panostitchkit::nativeHistogram(a.view(),b.view(),masked,valid),v=panostitchkit::collectDjiCompensationHistogram(a.view(),b.view(),masked,valid);require(e.ok()&&v.ok(),"Histogram failed");
  require(e.value().comparison.pixels==v.value().comparison.pixels,"Histogram comparison mask differs");require(e.value().valid_left==v.value().valid_left&&e.value().valid_right==v.value().valid_right&&e.value().matches==v.value().matches&&e.value().histogram==v.value().histogram,"Histogram integer buffers differ");require(!std::memcmp(e.value().gray.data(),v.value().gray.data(),w*16),"Histogram gray bits differ");compared_bytes+=e.value().comparison.pixels.size();values+=w*55;hashes[shape][fmt][trial]=compensation_histogram_fixture::hash(e.value());
 }
 std::ofstream out(argv[2]);out<<"// Native 1.2.11 StatisticsHistPreShader.\n#pragma once\n#include <cstdint>\nnamespace compensation_histogram_fixture {\ninline constexpr std::uint64_t hashes[3][2][6]={\n";for(auto&shape:hashes){out<<"{";for(auto&fmt:shape){out<<"{";for(auto h:fmt)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},";}out<<"},\n";}out<<"};\n}\n";out.close();require(bool(out),"Golden write failed");
 std::cout<<"comparison_bytes="<<compared_bytes<<" statistic_values="<<values<<" mismatches=0\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
