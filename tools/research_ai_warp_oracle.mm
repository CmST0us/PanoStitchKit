#include "panostitchkit/pis_flow_ai_warp.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>
#include <cmath>
namespace panostitchkit {
namespace {
const char* reference_path=nullptr;
// Native shared-context vertex buffer at 1.2.11 VA 0x12c2a0, six 32-byte vertices.
constexpr float vertices[6][8]={
 {1,-1,0,1,1,1,0,0},{-1,-1,0,1,0,1,0,0},{-1,1,0,1,0,0,0,0},
 {1,-1,0,1,1,1,0,0},{-1,1,0,1,0,0,0,0},{1,1,0,1,1,0,0,0}
};
Status fail(const char*m){return Status::error(ErrorCode::unsupported,m);}
}
Result<std::array<Image,2>> nativeWarp(ConstImageView first,ConstImageView second,
 const FlowField& flow,const std::vector<float>& threshold,std::size_t w,std::size_t h,float sx,float sy){
 if(!first.validate()||!second.validate()||first.width!=second.width||first.height!=second.height||first.format!=second.format||
  !hasAlpha(first.format)||!flow.validate()||!w||!h||w>16384||h>16384||first.width>16384||first.height>16384||flow.width>16384||flow.height>16384||threshold.size()!=w||!std::isfinite(sx)||!std::isfinite(sy))
  return Status::error(ErrorCode::invalid_argument,"Invalid AI warp images, flow, dimensions or scales");
 for(float t:threshold)if(!std::isfinite(t))return Status::error(ErrorCode::invalid_argument,"Nonfinite AI warp threshold");
 for(std::size_t y=0;y<flow.height;++y)for(std::size_t x=0;x<flow.width*2;++x)if(!std::isfinite(flow.values[y*flow.row_stride+x]))return Status::error(ErrorCode::invalid_argument,"Nonfinite AI warp flow");
 @autoreleasepool{
  auto device=[MTLCreateSystemDefaultDevice()autorelease];if(!device)return fail("Metal unavailable");auto queue=[[device newCommandQueue]autorelease];NSError*error=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto library=[[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&error]autorelease];if(!library)return fail("AI warp compilation failed");
  auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];descriptor.vertexFunction=[[library newFunctionWithName:@"MeshVertexShader"]autorelease];descriptor.fragmentFunction=[[library newFunctionWithName:@"FlowResizeWithRGBAWarpAiFragment"]autorelease];
  auto format=first.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<2;++i)descriptor.colorAttachments[i].pixelFormat=format;
  auto pipeline=[[device newRenderPipelineStateWithDescriptor:descriptor error:&error]autorelease];if(!queue||!pipeline)return fail("AI warp pipeline failed");
  id<MTLTexture> textures[4];ConstImageView inputs[]={first,second};std::array<Image,2> outputs;
  auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?first.width:w height:i<2?first.height:h mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;textures[i]=[[device newTextureWithDescriptor:td]autorelease];if(!textures[i])return fail("AI warp texture allocation failed");
   if(i<2)[textures[i] replaceRegion:MTLRegionMake2D(0,0,first.width,first.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];
   else {auto attachment=pass.colorAttachments[i-2];attachment.texture=textures[i];attachment.loadAction=MTLLoadActionClear;attachment.storeAction=MTLStoreActionStore;attachment.clearColor=MTLClearColorMake(0,0,1,1);}
  }
  auto fd=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:flow.width height:flow.height mipmapped:NO];fd.storageMode=MTLStorageModeShared;fd.usage=MTLTextureUsageShaderRead;
  auto ft=[[device newTextureWithDescriptor:fd]autorelease];if(!ft)return fail("Flow texture allocation failed");
  std::vector<float> rgba(flow.width*flow.height*4,0);for(std::size_t y=0;y<flow.height;++y)for(std::size_t x=0;x<flow.width;++x)for(unsigned c=0;c<2;++c)rgba[(y*flow.width+x)*4+c]=flow.values[y*flow.row_stride+x*2+c];
  [ft replaceRegion:MTLRegionMake2D(0,0,flow.width,flow.height) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:flow.width*16];
  auto tb=[[device newBufferWithBytes:threshold.data() length:threshold.size()*4 options:MTLResourceStorageModeShared]autorelease];if(!tb)return fail("Threshold allocation failed");
  auto command=[queue commandBuffer];auto encoder=[command renderCommandEncoderWithDescriptor:pass];if(!command||!encoder)return fail("AI warp command failed");
  [encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];[encoder setFragmentTexture:ft atIndex:0];for(unsigned i=0;i<2;++i)[encoder setFragmentTexture:textures[i] atIndex:i+1];[encoder setFragmentBuffer:tb offset:0 atIndex:0];[encoder setFragmentBytes:&sx length:4 atIndex:1];[encoder setFragmentBytes:&sy length:4 atIndex:2];[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[encoder endEncoding];[command commit];[command waitUntilCompleted];if(command.status!=MTLCommandBufferStatusCompleted)return fail("AI warp execution failed");
  for(unsigned i=0;i<2;++i){auto&out=outputs[i];out.width=w;out.height=h;out.format=first.format;out.row_stride=w*4;out.pixels.resize(w*h*4);[textures[i+2] getBytes:out.pixels.data() bytesPerRow:out.row_stride fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];}return outputs;
 }
}
}

namespace panostitchkit {
Result<std::vector<float>> nativeThreshold(ConstImageView a,ConstImageView b){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384)
  return Status::error(ErrorCode::invalid_argument,"Invalid AI threshold images");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Threshold compilation failed");
  auto f=[[lib newFunctionWithName:@"calFlowThreShader"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!pipeline||!q)return fail("Threshold pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[2];ConstImageView inputs[]={a,b};
  for(unsigned eye=0;eye<2;++eye){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead;t[eye]=[[d newTextureWithDescriptor:desc]autorelease];if(!t[eye])return fail("Threshold texture allocation failed");[t[eye] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[eye].data bytesPerRow:inputs[eye].row_stride];}
  auto out=[[d newBufferWithLength:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!out)return fail("Threshold buffer failed");auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Threshold command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<2;++i)[enc setTexture:t[i] atIndex:i];[enc setBuffer:out offset:0 atIndex:0];[enc dispatchThreads:MTLSizeMake(a.width,1,1) threadsPerThreadgroup:MTLSizeMake(16,1,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Threshold execution failed");std::vector<float> result(a.width);std::memcpy(result.data(),out.contents,a.width*4);return result;
 }
}

}

namespace panostitchkit {
Result<Image> nativeBlend(ConstImageView a,ConstImageView b,
 const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||bounds.imageL_last_valid_row.size()!=a.width||bounds.imageR_first_valid_row.size()!=a.width||seam.size()!=a.width)
  return Status::error(ErrorCode::invalid_argument,"Invalid seam blend images or column buffers");
 const std::vector<std::int32_t>* data[]={&bounds.imageL_last_valid_row,&bounds.imageR_first_valid_row,&seam};
 // The right boundary may equal height when its bottom pixel is invalid.
 for(unsigned i=0;i<3;++i)for(auto y:*data[i])if(y<0||y>static_cast<int>(a.height)-(i==1?0:1))return Status::error(ErrorCode::out_of_bounds,"Seam blend row outside image");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Blend compilation failed");auto f=[[lib newFunctionWithName:@"SeamBlendShader"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!pipeline||!q)return fail("Blend pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[3];id<MTLBuffer> buffers[3];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=[[d newTextureWithDescriptor:desc]autorelease];buffers[i]=[[d newBufferWithBytes:data[i]->data() length:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!t[i]||!buffers[i])return fail("Blend allocation failed");if(i<2)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Blend command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<3;++i){[enc setTexture:t[i] atIndex:i];[enc setBuffer:buffers[i] offset:0 atIndex:i];}[enc dispatchThreads:MTLSizeMake(a.width,a.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Blend execution failed");Image result;result.width=a.width;result.height=a.height;result.row_stride=a.width*4;result.format=a.format;result.pixels.resize(a.width*a.height*4);[t[2] getBytes:result.pixels.data() bytesPerRow:result.row_stride fromRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0];return result;
 }
}

}

namespace panostitchkit {
Result<Image> nativeCompensatedBlend(ConstImageView a,ConstImageView b,
 const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam,const DjiAiCompensation& c,std::int32_t device_type){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||bounds.imageL_last_valid_row.size()!=a.width||bounds.imageR_first_valid_row.size()!=a.width||seam.size()!=a.width)
  return Status::error(ErrorCode::invalid_argument,"Invalid seam blend images or column buffers");
 const std::vector<std::int32_t>* data[]={&bounds.imageL_last_valid_row,&bounds.imageR_first_valid_row,&seam};
 // The right boundary may equal height when its bottom pixel is invalid.
 for(unsigned i=0;i<3;++i)for(auto y:*data[i])if(y<0||y>static_cast<int>(a.height)-(i==1?0:1))return Status::error(ErrorCode::out_of_bounds,"Seam blend row outside image");
 if(device_type!=1&&device_type!=2)return Status::error(ErrorCode::invalid_argument,"Invalid compensation device type");
 if(static_cast<unsigned>(float(a.height)*0.5f+float(a.width)*0.019f)==0)return Status::error(ErrorCode::invalid_argument,"Zero compensation height");
 const std::vector<float>* gains[]={&c.vertical_alpha[0],&c.vertical_alpha[1],&c.horizontal_factors[0],&c.horizontal_factors[1],&c.edge_gains[0],&c.edge_gains[1]};
 for(unsigned i=0;i<6;++i){if(gains[i]->size()!=(i<2?a.height:a.width*(i<4?4:3)))return Status::error(ErrorCode::invalid_argument,"Invalid compensation buffer size");for(float v:*gains[i])if(!std::isfinite(v)||(i<2&&(v<0||v>1)))return Status::error(ErrorCode::invalid_argument,"Invalid compensation value");}
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Blend compilation failed");auto f=[[lib newFunctionWithName:@"AiCompensateAndSeamBlendShader"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!pipeline||!q)return fail("Blend pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[3];id<MTLBuffer> buffers[3];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=[[d newTextureWithDescriptor:desc]autorelease];buffers[i]=[[d newBufferWithBytes:data[i]->data() length:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!t[i]||!buffers[i])return fail("Blend allocation failed");if(i<2)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Blend command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<3;++i){[enc setTexture:t[i] atIndex:i];[enc setBuffer:buffers[i] offset:0 atIndex:i+7];}[enc setBytes:&device_type length:4 atIndex:6];for(unsigned i=0;i<6;++i){auto gain=[[d newBufferWithBytes:gains[i]->data() length:gains[i]->size()*4 options:MTLResourceStorageModeShared]autorelease];if(!gain)return fail("Compensation allocation failed");[enc setBuffer:gain offset:0 atIndex:i];}[enc dispatchThreads:MTLSizeMake(a.width,a.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Blend execution failed");Image result;result.width=a.width;result.height=a.height;result.row_stride=a.width*4;result.format=a.format;result.pixels.resize(a.width*a.height*4);[t[2] getBytes:result.pixels.data() bytesPerRow:result.row_stride fromRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0];return result;
 }
}

}
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/ai_warp_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
int main(int argc,char**argv)try{
 require(argc==3,"metallib output.hpp required");std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char d[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),d);std::ostringstream sha;for(auto b:d)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);require(sha.str()=="5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087","Unknown native metallib");panostitchkit::reference_path=argv[1];
 std::uint64_t hashes[3][2][4][2]{};std::size_t compared=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto w=ai_warp_fixture::widths[shape],h=ai_warp_fixture::heights[shape];auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto a=ai_temporal_fixture::image(w,h,0,trial,pf),b=ai_temporal_fixture::image(w,h,1,trial,pf);auto flow=ai_warp_fixture::flow(trial);auto t=ai_warp_fixture::threshold(w,trial);
  float sx=trial==3?-7.0f:float(w)/480.0f,sy=trial==3?9.0f:float(h)/48.0f;
  auto expected=panostitchkit::nativeWarp(a.view(),b.view(),flow,t,w,h,sx,sy);require(expected.ok(),"Native warp failed");auto actual=panostitchkit::warpDjiAiImages(a.view(),b.view(),flow,t,w,h,sx,sy);if(!actual)throw std::runtime_error(actual.status().message);
  for(unsigned eye=0;eye<2;++eye){auto&e=expected.value()[eye].pixels;auto&v=actual.value()[eye].pixels;if(e!=v){unsigned count=0;for(unsigned i=0;i<e.size();++i)if(e[i]!=v[i]){if(count<3)std::cerr<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" eye="<<eye<<" byte="<<i<<" native="<<unsigned(e[i])<<" local="<<unsigned(v[i])<<'\n';++count;}std::cerr<<"differences="<<count<<'\n';return 1;}hashes[shape][fmt][trial][eye]=ai_warp_fixture::hash(expected.value()[eye]);compared+=e.size();}
 }

 std::uint64_t thresholdHashes[3][2][4]{};std::size_t thresholdCompared=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto w=ai_warp_fixture::thresholdWidths[shape],h=ai_warp_fixture::thresholdHeights[shape];auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto a=ai_warp_fixture::thresholdImage(w,h,0,trial,pf),b=ai_warp_fixture::thresholdImage(w,h,1,trial,pf);
  auto expected=panostitchkit::nativeThreshold(a.view(),b.view()),actual=panostitchkit::calculateDjiAiWarpThresholds(a.view(),b.view());require(expected.ok()&&actual.ok(),"Threshold computation failed");
  require(expected.value().size()==actual.value().size()&&!std::memcmp(expected.value().data(),actual.value().data(),w*4),"Native thresholds differ");thresholdHashes[shape][fmt][trial]=ai_temporal_fixture::hash(expected.value());thresholdCompared+=w;
 }

 std::uint64_t blendHashes[3][2][4]{};std::size_t blendCompared=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto w=ai_warp_fixture::thresholdWidths[shape],h=ai_warp_fixture::thresholdHeights[shape];auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto a=ai_warp_fixture::thresholdImage(w,h,0,trial,pf),b=ai_warp_fixture::thresholdImage(w,h,1,trial,pf);auto bounds=ai_warp_fixture::blendBounds(w,h,trial);auto seam=ai_warp_fixture::blendSeam(w,h,trial);
  auto expected=panostitchkit::nativeBlend(a.view(),b.view(),bounds,seam),actual=panostitchkit::blendDjiAiSeamImages(a.view(),b.view(),bounds,seam);require(expected.ok()&&actual.ok(),"Blend failed");require(expected.value().pixels==actual.value().pixels,"Native seam blend differs");blendHashes[shape][fmt][trial]=ai_warp_fixture::hash(expected.value());blendCompared+=expected.value().pixels.size();
  if(trial==3){for(auto& y:bounds.imageR_first_valid_row)y=h;auto e=panostitchkit::nativeBlend(a.view(),b.view(),bounds,seam),v=panostitchkit::blendDjiAiSeamImages(a.view(),b.view(),bounds,seam);require(e.ok()&&v.ok()&&e.value().pixels==v.value().pixels,"Native empty-right boundary blend differs");blendCompared+=e.value().pixels.size();}
 }
 std::uint64_t compensationHashes[4][2][4][2]{};std::size_t compensationCompared=0;

 for(unsigned shape=0;shape<4;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial)for(int device=1;device<=2;++device){
  auto w=shape<3?ai_warp_fixture::thresholdWidths[shape]:2048u,h=shape<3?ai_warp_fixture::thresholdHeights[shape]:16u;
  auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto a=ai_warp_fixture::compensationImage(w,h,0,trial,pf),b=ai_warp_fixture::compensationImage(w,h,1,trial,pf);auto bounds=ai_warp_fixture::blendBounds(w,h,trial);auto seam=ai_warp_fixture::blendSeam(w,h,trial);auto c=ai_warp_fixture::compensation(w,h,trial);
  auto actual=panostitchkit::blendDjiAiCompensatedImages(a.view(),b.view(),bounds,seam,c,device);if(!actual)throw std::runtime_error(actual.status().message);
  auto expected=panostitchkit::nativeCompensatedBlend(a.view(),b.view(),bounds,seam,c,device);require(expected.ok(),"Native compensation failed");
  if(expected.value().pixels!=actual.value().pixels){unsigned count=0;auto&e=expected.value().pixels;auto&v=actual.value().pixels;for(unsigned i=0;i<e.size();++i)if(e[i]!=v[i]){if(count<4)std::cerr<<"comp shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" device="<<device<<" byte="<<i<<" native="<<unsigned(e[i])<<" local="<<unsigned(v[i])<<'\n';++count;}std::cerr<<"differences="<<count<<'\n';return 1;}
  compensationHashes[shape][fmt][trial][device-1]=ai_warp_fixture::hash(expected.value());compensationCompared+=expected.value().pixels.size();
  if(trial==3){for(auto& y:bounds.imageR_first_valid_row)y=h;auto e=panostitchkit::nativeCompensatedBlend(a.view(),b.view(),bounds,seam,c,device),v=panostitchkit::blendDjiAiCompensatedImages(a.view(),b.view(),bounds,seam,c,device);require(e.ok()&&v.ok()&&e.value().pixels==v.value().pixels,"Native empty-right compensated boundary differs");compensationCompared+=e.value().pixels.size();}
 }
 std::ofstream out(argv[2]);out<<"// Native DJI Studio 1.2.11 ordinary AI warp.\n#pragma once\n#include <cstdint>\nnamespace ai_warp_fixture {\ninline constexpr std::uint64_t hashes[3][2][4][2]={\n";for(auto&shape:hashes){out<<"{";for(auto&fmt:shape){out<<"{";for(auto&trial:fmt){out<<"{";for(auto h:trial)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},";}out<<"},";}out<<"},\n";}out<<"};\ninline constexpr std::uint64_t thresholdHashes[3][2][4]={\n";for(auto&shape:thresholdHashes){out<<"{";for(auto&fmt:shape){out<<"{";for(auto h:fmt)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},";}out<<"},\n";}out<<"};\ninline constexpr std::uint64_t blendHashes[3][2][4]={\n";for(auto&shape:blendHashes){out<<"{";for(auto&fmt:shape){out<<"{";for(auto h:fmt)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},";}out<<"},\n";}out<<"};\n}\n";out<<"namespace ai_warp_fixture {\ninline constexpr std::uint64_t compensationHashes[4][2][4][2]={\n";for(auto&shape:compensationHashes){out<<"{";for(auto&fmt:shape){out<<"{";for(auto&trial:fmt){out<<"{";for(auto h:trial)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},";}out<<"},";}out<<"},\n";}out<<"};\n}\n";std::cout<<"compensation_bytes="<<compensationCompared<<"\n";out.close();require(bool(out),"Golden write failed");std::cout<<"warp_bytes="<<compared<<" threshold_floats="<<thresholdCompared<<" blend_bytes="<<blendCompared<<" mismatches=0\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
