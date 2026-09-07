#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "panostitchkit/edge_compensation.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "internal/ai_metal_cache.hpp"
#include "internal/ai_transfer_batch.hpp"
#include "internal/ai_gpu_overlap.hpp"
#include "internal/stage_profile.hpp"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cstring>
#include <cmath>
namespace panostitchkit {
namespace {
constexpr const char* source=
#include "pis_flow_ai_warp_metal.inc"
#include "compensation_histogram_metal.inc"
#include "compensation_color_metal.inc"
#include "compensation_prepare_metal.inc"
#include "edge_compensation_metal.inc"
;
// Native shared-context vertex buffer at 1.2.11 VA 0x12c2a0, six 32-byte vertices.
constexpr float vertices[6][8]={
 {1,-1,0,1,1,1,0,0},{-1,-1,0,1,0,1,0,0},{-1,1,0,1,0,0,0,0},
 {1,-1,0,1,1,1,0,0},{-1,1,0,1,0,0,0,0},{1,1,0,1,1,0,0,0}
};
Status fail(const char*m){return Status::error(ErrorCode::unsupported,m);}
}
static Result<std::array<Image,2>> warpAiImagesImpl(ConstImageView first,ConstImageView second,
 const FlowField& flow,const std::vector<float>* threshold,std::size_t w,std::size_t h,float sx,float sy){
 internal::StageProfile profile;
 if(!first.validate()||!second.validate()||first.width!=second.width||first.height!=second.height||first.format!=second.format||
  !hasAlpha(first.format)||!flow.validate()||!w||!h||w>16384||h>16384||first.width>16384||first.height>16384||flow.width>16384||flow.height>16384||(threshold && threshold->size()!=w)||!std::isfinite(sx)||!std::isfinite(sy))
  return Status::error(ErrorCode::invalid_argument,"Invalid AI warp images, flow, dimensions or scales");
 if(threshold)for(float t:*threshold)if(!std::isfinite(t))return Status::error(ErrorCode::invalid_argument,"Nonfinite AI warp threshold");
 for(std::size_t y=0;y<flow.height;++y)for(std::size_t x=0;x<flow.width*2;++x)if(!std::isfinite(flow.values[y*flow.row_stride+x]))return Status::error(ErrorCode::invalid_argument,"Nonfinite AI warp flow");
 @autoreleasepool{
  auto device=[MTLCreateSystemDefaultDevice()autorelease];if(!device)return fail("Metal unavailable");auto queue=internal::aiMetalQueue(device);NSError*error=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto library=internal::aiMetalLibrary(device,source,options,&error);if(!library)return fail("AI warp compilation failed");
  auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];descriptor.vertexFunction=internal::aiMetalFunction(library,@"pano_ai_vertex");descriptor.fragmentFunction=internal::aiMetalFunction(library,@"pano_ai_warp");
  auto format=first.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<2;++i)descriptor.colorAttachments[i].pixelFormat=format;
  auto pipeline=internal::aiMetalRender(device,library,descriptor,&error);if(!queue||!pipeline)return fail("AI warp pipeline failed");
  internal::AiTransferBatch batch(device,queue);
  id<MTLTexture> textures[4];ConstImageView inputs[]={first,second};std::array<Image,2> outputs;
  auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?first.width:w height:i<2?first.height:h mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;textures[i]=internal::aiMetalTexture(device,td,__FILE__,__LINE__,i);if(!textures[i])return fail("AI warp texture allocation failed");
   if(i<2){if(!batch.upload(textures[i],inputs[i].data,inputs[i].row_stride))return fail("AI image upload failed");}
   else {auto attachment=pass.colorAttachments[i-2];attachment.texture=textures[i];attachment.loadAction=MTLLoadActionClear;attachment.storeAction=MTLStoreActionStore;attachment.clearColor=MTLClearColorMake(0,0,1,1);}
  }
  auto fd=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:flow.width height:flow.height mipmapped:NO];fd.storageMode=MTLStorageModeShared;fd.usage=MTLTextureUsageShaderRead;
  auto ft=internal::aiMetalTexture(device,fd,__FILE__,__LINE__,0);if(!ft)return fail("Flow texture allocation failed");
  std::vector<float> rgba(flow.width*flow.height*4,0);for(std::size_t y=0;y<flow.height;++y)for(std::size_t x=0;x<flow.width;++x)for(unsigned c=0;c<2;++c)rgba[(y*flow.width+x)*4+c]=flow.values[y*flow.row_stride+x*2+c];
  [ft replaceRegion:MTLRegionMake2D(0,0,flow.width,flow.height) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:flow.width*16];
  auto tb=[(threshold ? [device newBufferWithBytes:threshold->data() length:threshold->size()*4 options:MTLResourceStorageModeShared] : [device newBufferWithLength:w*4 options:MTLResourceStorageModeShared]) autorelease];if(!tb)return fail("Threshold allocation failed");
  profile.mark("warp_upload");
  auto command=batch.command;
  if(!command)return fail("AI warp command failed");
  if(!threshold){
   auto function=internal::aiMetalFunction(library,@"pano_ai_threshold");
   auto compute=internal::aiMetalCompute(device,library,function,&error);
   auto encoder=[command computeCommandEncoder];if(!compute||!encoder)return fail("AI warp threshold encoder failed");
   [encoder setComputePipelineState:compute];
   for(unsigned i=0;i<2;++i)[encoder setTexture:textures[i] atIndex:i];
   [encoder setBuffer:tb offset:0 atIndex:0];
   [encoder dispatchThreads:MTLSizeMake(w,1,1) threadsPerThreadgroup:MTLSizeMake(std::min<std::size_t>(64,compute.maxTotalThreadsPerThreadgroup),1,1)];
   [encoder endEncoding];
  }
  auto encoder=[command renderCommandEncoderWithDescriptor:pass];if(!command||!encoder)return fail("AI warp command failed");
  [encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];[encoder setFragmentTexture:ft atIndex:0];for(unsigned i=0;i<2;++i)[encoder setFragmentTexture:textures[i] atIndex:i+1];[encoder setFragmentBuffer:tb offset:0 atIndex:0];[encoder setFragmentBytes:&sx length:4 atIndex:1];[encoder setFragmentBytes:&sy length:4 atIndex:2];[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[encoder endEncoding];
  profile.mark("warp_encode");
  for(unsigned i=0;i<2;++i){auto&out=outputs[i];out.width=w;out.height=h;out.format=first.format;out.row_stride=w*4;out.pixels.resize(w*h*4);if(!batch.readback(textures[i+2],out.pixels.data(),out.row_stride))return fail("AI image readback failed");}
  if(!batch.finish())return fail("AI warp batch execution failed");
  profile.mark("warp_gpu_and_readback");return outputs;
 }
}

Result<internal::AiGpuOverlap> internal::renderAiOverlapGpu(ConstImageView first,ConstImageView second,
 const FlowField& flow,const std::vector<std::int32_t>& seam,float sx,float sy,
 DjiAiCompensationAnalyzer& analyzer,std::int32_t device_type,bool use_lsc,const MetalBgra8UnormFrame* native_first,const MetalBgra8UnormFrame* native_second,MetalBgra8UnormFrame* native_output){
 internal::StageProfile profile;
 const auto w=first.width,h=first.height;
 if(((!native_first||!native_second)&&(!first.validate()||!second.validate()))||first.width!=second.width||first.height!=second.height||first.format!=second.format||!hasAlpha(first.format)||!flow.validate()||w>16384||h>16384||!analyzer.ready()||analyzer.roiHeight()>h||seam.size()!=w||(device_type!=1&&device_type!=2)||!std::isfinite(sx)||!std::isfinite(sy))return Status::error(ErrorCode::invalid_argument,"Invalid GPU overlap inputs");
 for(auto y:seam)if(y<0||y>=static_cast<int>(h))return Status::error(ErrorCode::out_of_bounds,"GPU overlap seam outside image");
 const std::vector<float>* threshold=nullptr;
 @autoreleasepool{
  auto device=[MTLCreateSystemDefaultDevice()autorelease];
  id<MTLTexture> native[2]={nil,nil};
  if(native_first&&native_second){
   native[0]=static_cast<id<MTLTexture>>(MetalBgra8UnormFrameAppleBridge::borrowedAppleTexture(*native_first));native[1]=static_cast<id<MTLTexture>>(MetalBgra8UnormFrameAppleBridge::borrowedAppleTexture(*native_second));
   if(!native[0]||!native[1]||native[0].device!=device||native[1].device!=device)return fail("Native overlap device mismatch");
  }
if(!device)return fail("Metal unavailable");auto queue=internal::aiMetalQueue(device);NSError*error=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto library=internal::aiMetalLibrary(device,source,options,&error);if(!library)return fail("AI warp compilation failed");
  auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];descriptor.vertexFunction=internal::aiMetalFunction(library,@"pano_ai_vertex");descriptor.fragmentFunction=internal::aiMetalFunction(library,@"pano_ai_warp");
  auto format=first.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<2;++i)descriptor.colorAttachments[i].pixelFormat=format;
  auto pipeline=internal::aiMetalRender(device,library,descriptor,&error);if(!queue||!pipeline)return fail("AI warp pipeline failed");
  internal::AiTransferBatch batch(device,queue);
  id<MTLTexture> textures[4];ConstImageView inputs[]={first,second};
  auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?first.width:w height:i<2?first.height:h mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;textures[i]=(i<2&&native[i])?native[i]:internal::aiMetalTexture(device,td,__FILE__,__LINE__,i);if(!textures[i])return fail("AI warp texture allocation failed");
   if(i<2){if(!native[i]&&!batch.upload(textures[i],inputs[i].data,inputs[i].row_stride))return fail("AI image upload failed");}
   else {auto attachment=pass.colorAttachments[i-2];attachment.texture=textures[i];attachment.loadAction=MTLLoadActionClear;attachment.storeAction=MTLStoreActionStore;attachment.clearColor=MTLClearColorMake(0,0,1,1);}
  }
  auto fd=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:flow.width height:flow.height mipmapped:NO];fd.storageMode=MTLStorageModeShared;fd.usage=MTLTextureUsageShaderRead;
  auto ft=internal::aiMetalTexture(device,fd,__FILE__,__LINE__,0);if(!ft)return fail("Flow texture allocation failed");
  std::vector<float> rgba(flow.width*flow.height*4,0);for(std::size_t y=0;y<flow.height;++y)for(std::size_t x=0;x<flow.width;++x)for(unsigned c=0;c<2;++c)rgba[(y*flow.width+x)*4+c]=flow.values[y*flow.row_stride+x*2+c];
  [ft replaceRegion:MTLRegionMake2D(0,0,flow.width,flow.height) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:flow.width*16];
  auto tb=[(threshold ? [device newBufferWithBytes:threshold->data() length:threshold->size()*4 options:MTLResourceStorageModeShared] : [device newBufferWithLength:w*4 options:MTLResourceStorageModeShared]) autorelease];if(!tb)return fail("Threshold allocation failed");
  profile.mark("warp_upload");
  auto command=batch.command;
  if(!command)return fail("AI warp command failed");
  if(!threshold){
   auto function=internal::aiMetalFunction(library,@"pano_ai_threshold");
   auto compute=internal::aiMetalCompute(device,library,function,&error);
   auto encoder=[command computeCommandEncoder];if(!compute||!encoder)return fail("AI warp threshold encoder failed");
   [encoder setComputePipelineState:compute];
   for(unsigned i=0;i<2;++i)[encoder setTexture:textures[i] atIndex:i];
   [encoder setBuffer:tb offset:0 atIndex:0];
   [encoder dispatchThreads:MTLSizeMake(w,1,1) threadsPerThreadgroup:MTLSizeMake(std::min<std::size_t>(64,compute.maxTotalThreadsPerThreadgroup),1,1)];
   [encoder endEncoding];
  }
  auto encoder=[command renderCommandEncoderWithDescriptor:pass];if(!command||!encoder)return fail("AI warp command failed");
  [encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];[encoder setFragmentTexture:ft atIndex:0];for(unsigned i=0;i<2;++i)[encoder setFragmentTexture:textures[i] atIndex:i+1];[encoder setFragmentBuffer:tb offset:0 atIndex:0];[encoder setFragmentBytes:&sx length:4 atIndex:1];[encoder setFragmentBytes:&sy length:4 atIndex:2];[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[encoder endEncoding];

  auto boundaryFunction=internal::aiMetalFunction(library,@"pano_ai_boundaries");
  auto boundaryPipeline=internal::aiMetalCompute(device,library,boundaryFunction,&error);
  id<MTLBuffer> boundsBuffers[2];
  for(unsigned i=0;i<2;++i){boundsBuffers[i]=[[device newBufferWithLength:w*4 options:MTLResourceStorageModeShared]autorelease];if(!boundsBuffers[i])return fail("Boundary allocation failed");}
  auto be=[command computeCommandEncoder];if(!be||!boundaryPipeline)return fail("Boundary pipeline failed");
  [be setComputePipelineState:boundaryPipeline];
  for(unsigned i=0;i<2;++i){[be setTexture:textures[i+2] atIndex:i];[be setBuffer:boundsBuffers[i] offset:0 atIndex:i];}
  [be dispatchThreads:MTLSizeMake(w,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];[be endEncoding];
  const auto sw=analyzer.statisticsWidth(),sh=analyzer.statisticsHeight();
  const std::uint32_t roi=analyzer.roiHeight(),top=(h-roi)/2;
  id<MTLTexture> statsTextures[4];
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:sw height:sh mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;statsTextures[i]=internal::aiMetalTexture(device,td,__FILE__,__LINE__,i);if(!statsTextures[i])return fail("Statistics allocation failed");}
  auto cropFunction=internal::aiMetalFunction(library,@"pano_compensation_crop");
  auto cropPipeline=internal::aiMetalCompute(device,library,cropFunction,&error);
  auto ce=[command computeCommandEncoder];if(!ce||!cropPipeline)return fail("Statistics crop pipeline failed");
  [ce setComputePipelineState:cropPipeline];[ce setBytes:&top length:4 atIndex:0];[ce setBytes:&roi length:4 atIndex:1];
  for(unsigned i=0;i<2;++i){[ce setTexture:textures[i+2] atIndex:0];[ce setTexture:statsTextures[i] atIndex:1];[ce dispatchThreads:MTLSizeMake(sw,sh,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];}[ce endEncoding];
  auto blur=[[[MPSImageGaussianBlur alloc]initWithDevice:device sigma:1.5f]autorelease];if(!blur)return fail("Statistics blur allocation failed");blur.edgeMode=MPSImageEdgeModeClamp;
  std::array<Image,2> stats;
  for(unsigned i=0;i<2;++i){[blur encodeToCommandBuffer:command sourceTexture:statsTextures[i] destinationTexture:statsTextures[i+2]];auto& out=stats[i];out.width=sw;out.height=sh;out.format=first.format;out.row_stride=sw*4;out.pixels.resize(sw*sh*4);if(!batch.readback(statsTextures[i+2],out.pixels.data(),out.row_stride))return fail("Statistics readback failed");}
  if(!batch.finish())return fail("GPU overlap preparation failed");
  profile.mark("overlap_warp_statistics");
  DjiWarpedMaskBoundaries bounds;bounds.imageL_last_valid_row.resize(w);bounds.imageR_first_valid_row.resize(w);
  std::memcpy(bounds.imageL_last_valid_row.data(),boundsBuffers[0].contents,w*4);std::memcpy(bounds.imageR_first_valid_row.data(),boundsBuffers[1].contents,w*4);
  auto candidate=analyzer;
  auto frame=candidate.processStatisticsForRender(stats[0].view(),stats[1].view(),use_lsc);if(!frame)return frame.status();
  profile.mark("overlap_compensation");
  const auto& c=frame.value().parameters;
  const std::vector<float>* gains[]={&c.vertical_alpha[0],&c.vertical_alpha[1],&c.horizontal_factors[0],&c.horizontal_factors[1],&c.edge_gains[0],&c.edge_gains[1]};
  auto outputDescriptor=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];outputDescriptor.storageMode=MTLStorageModeShared;outputDescriptor.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;if(native_output)outputDescriptor.usage|=MTLTextureUsageRenderTarget;
  MetalBgra8UnormFrame output_frame;
  id<MTLTexture> output=nil;
  if(native_output){
   auto allocated=internal::aiMetalOutputFrame(device,outputDescriptor);if(!allocated)return allocated.status();
   output_frame=std::move(allocated).value();output=static_cast<id<MTLTexture>>(MetalBgra8UnormFrameAppleBridge::borrowedAppleTexture(output_frame));
  } else output=internal::aiMetalTexture(device,outputDescriptor,__FILE__,__LINE__,0);
  if(!output)return fail("Overlap blend allocation failed");
  auto blendFunction=internal::aiMetalFunction(library,@"pano_ai_compensate_blend");auto blendPipeline=internal::aiMetalCompute(device,library,blendFunction,&error);
  auto seamBuffer=[[device newBufferWithBytes:seam.data() length:w*4 options:MTLResourceStorageModeShared]autorelease];
  internal::AiTransferBatch blendBatch(device,queue);auto blendEncoder=[blendBatch.command computeCommandEncoder];if(!blendEncoder||!blendPipeline||!seamBuffer)return fail("Overlap blend pipeline failed");
  [blendEncoder setComputePipelineState:blendPipeline];[blendEncoder setTexture:output atIndex:2];
  for(unsigned i=0;i<2;++i){[blendEncoder setTexture:textures[i+2] atIndex:i];[blendEncoder setBuffer:boundsBuffers[i] offset:0 atIndex:i+7];}
  [blendEncoder setBuffer:seamBuffer offset:0 atIndex:9];[blendEncoder setBytes:&device_type length:4 atIndex:6];
  for(unsigned i=0;i<6;++i){auto gain=[[device newBufferWithBytes:gains[i]->data() length:gains[i]->size()*4 options:MTLResourceStorageModeShared]autorelease];if(!gain)return fail("Overlap gain allocation failed");[blendEncoder setBuffer:gain offset:0 atIndex:i];}
  [blendEncoder dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[blendEncoder endEncoding];
  Image result;
  if(native_output){
   if(!blendBatch.finish())return fail("Overlap blend execution failed");
   *native_output=std::move(output_frame);
  } else {
   result.width=w;result.height=h;result.row_stride=w*4;result.format=first.format;result.pixels.resize(w*h*4);
   if(!blendBatch.readback(output,result.pixels.data(),result.row_stride)||!blendBatch.finish())return fail("Overlap blend readback failed");
  }
  profile.mark("overlap_blend");analyzer=std::move(candidate);
  return internal::AiGpuOverlap{std::move(bounds),{std::move(frame).value(),std::move(result)}};
 }
}

Result<std::array<Image,2>> warpDjiAiImages(ConstImageView first,ConstImageView second,
 const FlowField& flow,const std::vector<float>& threshold,std::size_t w,std::size_t h,float sx,float sy){
 return warpAiImagesImpl(first,second,flow,&threshold,w,h,sx,sy);
}
Result<std::vector<float>> calculateDjiAiWarpThresholds(ConstImageView a,ConstImageView b){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384)
  return Status::error(ErrorCode::invalid_argument,"Invalid AI threshold images");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=internal::aiMetalQueue(d);NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=internal::aiMetalLibrary(d,source,options,&e);if(!lib)return fail("Threshold compilation failed");
  auto f=internal::aiMetalFunction(lib,@"pano_ai_threshold");auto pipeline=internal::aiMetalCompute(d,lib,f,&e);if(!pipeline||!q)return fail("Threshold pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[2];ConstImageView inputs[]={a,b};
  for(unsigned eye=0;eye<2;++eye){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead;t[eye]=internal::aiMetalTexture(d,desc,__FILE__,__LINE__,eye);if(!t[eye])return fail("Threshold texture allocation failed");if(!internal::aiMetalUpload(d,q,t[eye],inputs[eye].data,inputs[eye].row_stride))return fail("AI image upload failed");}
  auto out=[[d newBufferWithLength:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!out)return fail("Threshold buffer failed");auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Threshold command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<2;++i)[enc setTexture:t[i] atIndex:i];[enc setBuffer:out offset:0 atIndex:0];[enc dispatchThreads:MTLSizeMake(a.width,1,1) threadsPerThreadgroup:MTLSizeMake(16,1,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Threshold execution failed");std::vector<float> result(a.width);std::memcpy(result.data(),out.contents,a.width*4);return result;
 }
}

Result<std::array<Image,2>> warpDjiAiImages(ConstImageView first,ConstImageView second,
 const FlowField& flow,float sx,float sy){
 return warpAiImagesImpl(first,second,flow,nullptr,first.width,first.height,sx,sy);
}

Result<Image> blendDjiAiSeamImages(ConstImageView a,ConstImageView b,
 const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||bounds.imageL_last_valid_row.size()!=a.width||bounds.imageR_first_valid_row.size()!=a.width||seam.size()!=a.width)
  return Status::error(ErrorCode::invalid_argument,"Invalid seam blend images or column buffers");
 const std::vector<std::int32_t>* data[]={&bounds.imageL_last_valid_row,&bounds.imageR_first_valid_row,&seam};
 // The right boundary may equal height when its bottom pixel is invalid.
 for(unsigned i=0;i<3;++i)for(auto y:*data[i])if(y<0||y>static_cast<int>(a.height)-(i==1?0:1))return Status::error(ErrorCode::out_of_bounds,"Seam blend row outside image");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=internal::aiMetalQueue(d);NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=internal::aiMetalLibrary(d,source,options,&e);if(!lib)return fail("Blend compilation failed");auto f=internal::aiMetalFunction(lib,@"pano_ai_seam_blend");auto pipeline=internal::aiMetalCompute(d,lib,f,&e);if(!pipeline||!q)return fail("Blend pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[3];id<MTLBuffer> buffers[3];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=internal::aiMetalTexture(d,desc,__FILE__,__LINE__,i);buffers[i]=[[d newBufferWithBytes:data[i]->data() length:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!t[i]||!buffers[i])return fail("Blend allocation failed");if(i<2){if(!internal::aiMetalUpload(d,q,t[i],inputs[i].data,inputs[i].row_stride))return fail("AI image upload failed");}}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Blend command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<3;++i){[enc setTexture:t[i] atIndex:i];[enc setBuffer:buffers[i] offset:0 atIndex:i];}[enc dispatchThreads:MTLSizeMake(a.width,a.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Blend execution failed");Image result;result.width=a.width;result.height=a.height;result.row_stride=a.width*4;result.format=a.format;result.pixels.resize(a.width*a.height*4);if(!internal::aiMetalReadback(d,q,t[2],result.pixels.data(),result.row_stride))return fail("Blend image readback failed");return result;
 }
}
Result<Image> blendDjiAiCompensatedImages(ConstImageView a,ConstImageView b,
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
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=internal::aiMetalQueue(d);NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=internal::aiMetalLibrary(d,source,options,&e);if(!lib)return fail("Blend compilation failed");auto f=internal::aiMetalFunction(lib,@"pano_ai_compensate_blend");auto pipeline=internal::aiMetalCompute(d,lib,f,&e);if(!pipeline||!q)return fail("Blend pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[3];id<MTLBuffer> buffers[3];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=internal::aiMetalTexture(d,desc,__FILE__,__LINE__,i);buffers[i]=[[d newBufferWithBytes:data[i]->data() length:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!t[i]||!buffers[i])return fail("Blend allocation failed");if(i<2){if(!internal::aiMetalUpload(d,q,t[i],inputs[i].data,inputs[i].row_stride))return fail("AI image upload failed");}}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Blend command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<3;++i){[enc setTexture:t[i] atIndex:i];[enc setBuffer:buffers[i] offset:0 atIndex:i+7];}[enc setBytes:&device_type length:4 atIndex:6];for(unsigned i=0;i<6;++i){auto gain=[[d newBufferWithBytes:gains[i]->data() length:gains[i]->size()*4 options:MTLResourceStorageModeShared]autorelease];if(!gain)return fail("Compensation allocation failed");[enc setBuffer:gain offset:0 atIndex:i];}[enc dispatchThreads:MTLSizeMake(a.width,a.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Blend execution failed");Image result;result.width=a.width;result.height=a.height;result.row_stride=a.width*4;result.format=a.format;result.pixels.resize(a.width*a.height*4);if(!internal::aiMetalReadback(d,q,t[2],result.pixels.data(),result.row_stride))return fail("Blend image readback failed");return result;
 }
}

Result<DjiCompensationHistogram> collectDjiCompensationHistogram(ConstImageView a,ConstImageView b,float masked,float valid){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||!std::isfinite(masked)||!std::isfinite(valid)||masked<0||masked>1||valid<0||valid>1)
  return Status::error(ErrorCode::invalid_argument,"Invalid compensation histogram inputs");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=internal::aiMetalQueue(d);NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=internal::aiMetalLibrary(d,source,options,&e);if(!lib)return fail("Histogram compilation failed");
  auto f=internal::aiMetalFunction(lib,@"pano_compensation_histogram");auto pipeline=internal::aiMetalCompute(d,lib,f,&e);if(!pipeline||!q)return fail("Histogram pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[3];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=internal::aiMetalTexture(d,desc,__FILE__,__LINE__,i);if(!t[i])return fail("Histogram texture allocation failed");if(i<2){if(!internal::aiMetalUpload(d,q,t[i],inputs[i].data,inputs[i].row_stride))return fail("AI image upload failed");}}
  const std::size_t sizes[]={a.width,a.width,a.width*4,a.width*48,a.width};id<MTLBuffer> buffers[5];
  for(unsigned i=0;i<5;++i){buffers[i]=[[d newBufferWithLength:sizes[i]*4 options:MTLResourceStorageModeShared]autorelease];if(!buffers[i])return fail("Histogram buffer allocation failed");}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Histogram command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<3;++i)[enc setTexture:t[i] atIndex:i];for(unsigned i=0;i<5;++i)[enc setBuffer:buffers[i] offset:0 atIndex:i];[enc setBytes:&masked length:4 atIndex:5];[enc setBytes:&valid length:4 atIndex:6];[enc dispatchThreads:MTLSizeMake(a.width,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Histogram execution failed");
  DjiCompensationHistogram out;out.valid_left.resize(a.width);out.valid_right.resize(a.width);out.gray.resize(a.width*4);out.histogram.resize(a.width*48);out.matches.resize(a.width);
  void* data[]={out.valid_left.data(),out.valid_right.data(),out.gray.data(),out.histogram.data(),out.matches.data()};for(unsigned i=0;i<5;++i)std::memcpy(data[i],buffers[i].contents,sizes[i]*4);
  auto& im=out.comparison;im.width=a.width;im.height=a.height;im.format=a.format;im.row_stride=a.width*4;im.pixels.resize(a.width*a.height*4);[t[2] getBytes:im.pixels.data() bytesPerRow:im.row_stride fromRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0];return out;
 }
}

Result<DjiCompensationColorStatistics> collectDjiCompensationColorStatistics(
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
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=internal::aiMetalQueue(d);NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=internal::aiMetalLibrary(d,source,options,&e);if(!lib)return fail("Color statistics compilation failed");
  auto f=internal::aiMetalFunction(lib,@"pano_compensation_color");auto pipeline=internal::aiMetalCompute(d,lib,f,&e);if(!pipeline||!q)return fail("Color statistics pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> textures[3];ConstImageView inputs[]={a,b,mask};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead;textures[i]=internal::aiMetalTexture(d,desc,__FILE__,__LINE__,i);if(!textures[i])return fail("Color statistics texture allocation failed");if(!internal::aiMetalUpload(d,q,textures[i],inputs[i].data,inputs[i].row_stride))return fail("AI image upload failed");}
  const void* data[]={histogram.valid_left.data(),histogram.valid_right.data(),gray.metadata.data(),blocks.column_blocks.data()};
  const std::size_t sizes[]={a.width*4,a.width*4,sizeof(gray.metadata),a.width*4};id<MTLBuffer> buffers[8];
  for(unsigned i=0;i<8;++i){buffers[i]=i<4?[[d newBufferWithLength:a.width*16 options:MTLResourceStorageModeShared]autorelease]:[[d newBufferWithBytes:data[i-4] length:sizes[i-4] options:MTLResourceStorageModeShared]autorelease];if(!buffers[i])return fail("Color statistics buffer allocation failed");}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Color statistics command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<3;++i)[enc setTexture:textures[i] atIndex:i];for(unsigned i=0;i<8;++i)[enc setBuffer:buffers[i] offset:0 atIndex:i];[enc dispatchThreads:MTLSizeMake(a.width,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Color statistics execution failed");
  DjiCompensationColorStatistics out;out.counts.resize(a.width*4);out.y.resize(a.width*4);out.cr.resize(a.width*4);out.cb.resize(a.width*4);
  void* destinations[]={out.counts.data(),out.y.data(),out.cr.data(),out.cb.data()};for(unsigned i=0;i<4;++i)std::memcpy(destinations[i],buffers[i].contents,a.width*16);return out;
 }
}

Result<DjiCompensationPreparedImages> prepareDjiCompensationImages(
 ConstImageView a,ConstImageView b,std::uint32_t top,std::uint32_t roi,
 std::size_t w,std::size_t h){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||
    a.width>16384||a.height>16384||!w||!h||w>16384||h>16384||!roi||top>=a.height||roi>a.height-top)
  return Status::error(ErrorCode::invalid_argument,"Invalid compensation crop inputs");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");
  auto q=internal::aiMetalQueue(d);NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=internal::aiMetalLibrary(d,source,options,&e);if(!lib)return fail("Compensation crop compilation failed");
  auto f=internal::aiMetalFunction(lib,@"pano_compensation_crop");
  auto pipeline=internal::aiMetalCompute(d,lib,f,&e);
  auto blur=[[[MPSImageGaussianBlur alloc]initWithDevice:d sigma:1.5f]autorelease];blur.edgeMode=MPSImageEdgeModeClamp;
  if(!q||!pipeline||!blur)return fail("Compensation preparation pipeline failed");
  auto format=a.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  id<MTLTexture> t[6];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<6;++i){
   auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?a.width:w height:i<2?a.height:h mipmapped:NO];
   td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
   t[i]=internal::aiMetalTexture(d,td,__FILE__,__LINE__,i);if(!t[i])return fail("Compensation preparation texture allocation failed");
   if(i<2){if(!internal::aiMetalUpload(d,q,t[i],inputs[i].data,inputs[i].row_stride))return fail("AI image upload failed");}
  }
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!cmd||!enc)return fail("Compensation crop command failed");
  [enc setComputePipelineState:pipeline];[enc setBytes:&top length:4 atIndex:0];[enc setBytes:&roi length:4 atIndex:1];
  for(unsigned eye=0;eye<2;++eye){[enc setTexture:t[eye] atIndex:0];[enc setTexture:t[eye+2] atIndex:1];[enc dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];}
  [enc endEncoding];
  for(unsigned eye=0;eye<2;++eye)[blur encodeToCommandBuffer:cmd sourceTexture:t[eye+2] destinationTexture:t[eye+4]];
  [cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Compensation preparation execution failed");
  DjiCompensationPreparedImages result;
  for(unsigned i=0;i<4;++i){auto& out=i<2?result.cropped[i]:result.statistics[i-2];out.width=w;out.height=h;out.format=a.format;out.row_stride=w*4;out.pixels.resize(w*h*4);[t[i+2] getBytes:out.pixels.data() bytesPerRow:out.row_stride fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];}
  return result;
 }
}

Result<DjiEdgeCompensationMaskStatistics> collectDjiEdgeCompensationMaskStatistics(ConstImageView a,ConstImageView b,float threshold){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width<32||a.width>16384||a.height>16384||!std::isfinite(threshold)||threshold<0||threshold>1)return Status::error(ErrorCode::invalid_argument,"Invalid edge mask images");
 @autoreleasepool {
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=internal::aiMetalQueue(d);NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=internal::aiMetalLibrary(d,source,options,&e);if(!lib)return fail("Edge mask compilation failed");
  auto f=internal::aiMetalFunction(lib,@"pano_edge_mask"),g=internal::aiMetalFunction(lib,@"pano_edge_scatter");
  auto maskPipeline=internal::aiMetalCompute(d,lib,f,&e),scatterPipeline=internal::aiMetalCompute(d,lib,g,&e);
  auto reduce=[[[MPSImageReduceColumnSum alloc]initWithDevice:d]autorelease];if(!q||!maskPipeline||!scatterPipeline||!reduce)return fail("Edge mask pipeline failed");
  id<MTLTexture> t[4];ConstImageView inputs[]={a,b};auto format=a.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:i<2?format:i==2?MTLPixelFormatRGBA8Unorm:MTLPixelFormatRGBA32Float width:a.width height:i==3?1:a.height mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=internal::aiMetalTexture(d,td,__FILE__,__LINE__,i);if(!t[i])return fail("Edge texture allocation failed");if(i<2){if(!internal::aiMetalUpload(d,q,t[i],inputs[i].data,inputs[i].row_stride))return fail("AI image upload failed");}}
  id<MTLBuffer> buffers[3];for(unsigned c=0;c<3;++c){buffers[c]=[[d newBufferWithLength:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!buffers[c])return fail("Edge buffer allocation failed");}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!cmd||!enc)return fail("Edge command failed");[enc setComputePipelineState:maskPipeline];for(unsigned c=0;c<3;++c)[enc setTexture:t[c] atIndex:c];[enc setBytes:&threshold length:4 atIndex:0];[enc dispatchThreads:MTLSizeMake(a.width,a.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];
  [reduce encodeToCommandBuffer:cmd sourceTexture:t[2] destinationTexture:t[3]];
  enc=[cmd computeCommandEncoder];if(!enc)return fail("Edge scatter command failed");[enc setComputePipelineState:scatterPipeline];[enc setTexture:t[3] atIndex:0];for(unsigned c=0;c<3;++c)[enc setBuffer:buffers[c] offset:0 atIndex:c];[enc dispatchThreads:MTLSizeMake(a.width,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Edge statistics execution failed");
  DjiEdgeCompensationMaskStatistics out;out.mask.width=a.width;out.mask.height=a.height;out.mask.format=PixelFormat::rgba8;out.mask.row_stride=a.width*4;out.mask.pixels.resize(a.width*a.height*4);[t[2] getBytes:out.mask.pixels.data() bytesPerRow:out.mask.row_stride fromRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0];for(unsigned c=0;c<3;++c){out.columns[c].resize(a.width);std::memcpy(out.columns[c].data(),buffers[c].contents,a.width*4);}return out;
 }
}

Result<DjiEdgeCompensationLightStatistics> collectDjiEdgeCompensationLightStatistics(ConstImageView a,ConstImageView mask,const std::vector<std::int32_t>& left,const std::vector<std::int32_t>& right,std::int32_t eye){
 if(!a.validate()||!mask.validate()||!hasAlpha(a.format)||mask.format!=PixelFormat::rgba8||a.width!=mask.width||a.height!=mask.height||a.width>1920||a.height>16384||left.size()!=a.width||right.size()!=a.width||(eye!=0&&eye!=1))return Status::error(ErrorCode::invalid_argument,"Invalid edge light inputs");
 for(std::size_t i=0;i<a.width;++i)if(left[i]<0||right[i]<0||left[i]>int(a.height)||right[i]>int(a.height))return Status::error(ErrorCode::invalid_argument,"Invalid edge column count");
 @autoreleasepool {
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=internal::aiMetalQueue(d);NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=internal::aiMetalLibrary(d,source,options,&e);if(!lib)return fail(e.localizedDescription.UTF8String);
  auto f=internal::aiMetalFunction(lib,@"pano_edge_light");auto pipeline=internal::aiMetalCompute(d,lib,f,&e);if(!q||!pipeline)return fail("Edge light pipeline failed");
  id<MTLTexture> t[2];ConstImageView inputs[]={a,mask};for(unsigned i=0;i<2;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:inputs[i].format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm width:a.width height:a.height mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead;t[i]=internal::aiMetalTexture(d,td,__FILE__,__LINE__,i);if(!t[i])return fail("Edge light texture allocation failed");if(!internal::aiMetalUpload(d,q,t[i],inputs[i].data,inputs[i].row_stride))return fail("AI image upload failed");}
  std::size_t sizes[]={a.width*4,a.width*4,a.width*4,a.width*4,1024*4,32*1920*4};id<MTLBuffer> b[6];for(unsigned i=0;i<6;++i){b[i]=[[d newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared]autorelease];if(!b[i])return fail("Edge light buffer allocation failed");std::memset(b[i].contents,0,sizes[i]);}std::memcpy(b[0].contents,left.data(),sizes[0]);std::memcpy(b[1].contents,right.data(),sizes[1]);
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!cmd||!enc)return fail("Edge light command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<2;++i)[enc setTexture:t[i] atIndex:i];for(unsigned i=0;i<6;++i)[enc setBuffer:b[i] offset:0 atIndex:i];[enc setBytes:&eye length:4 atIndex:6];[enc dispatchThreads:MTLSizeMake(a.width,1,1) threadsPerThreadgroup:MTLSizeMake(std::min<std::size_t>(256,std::min<std::size_t>(a.width,pipeline.maxTotalThreadsPerThreadgroup)),1,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Edge light execution failed");
  DjiEdgeCompensationLightStatistics out;for(unsigned i=0;i<2;++i){out.curves[i].resize(a.width);std::memcpy(out.curves[i].data(),b[i+2].contents,sizes[i+2]);}out.histogram.resize(1024);std::memcpy(out.histogram.data(),b[4].contents,sizes[4]);out.infos.resize(32*1920);std::memcpy(out.infos.data(),b[5].contents,sizes[5]);return out;
 }
}

Result<DjiEdgeCompensationFrame> analyzeDjiEdgeCompensationImages(ConstImageView first,ConstImageView second,const DjiEdgeCompensationFrameState& state,DjiEdgeCompensationFrameOptions options,float threshold){
 if(options.height!=first.height||first.width>1920)return Status::error(ErrorCode::invalid_argument,"Invalid edge DSP geometry");
 auto mask=collectDjiEdgeCompensationMaskStatistics(first,second,threshold);if(!mask)return mask.status();
 DjiEdgeCompensationFrameInput input;input.columns=mask.value().columns;ConstImageView images[]={first,second};
 for(unsigned eye=0;eye<2;++eye){auto light=collectDjiEdgeCompensationLightStatistics(images[eye],mask.value().mask.view(),input.columns[0],input.columns[1],eye);if(!light)return light.status();input.curves[eye*2]=std::move(light.value().curves[0]);input.curves[eye*2+1]=std::move(light.value().curves[1]);input.histogram[eye]=std::move(light.value().histogram);input.light_infos[eye]=std::move(light.value().infos);}
 return analyzeDjiEdgeCompensationFrame(input,state,options);
}
Result<std::array<Image,2>> correctDjiAiSeamImages(ConstImageView first,ConstImageView second,const DjiAiCompensation& c,std::int32_t device_type){
 if(!first.validate()||!second.validate()||first.width!=second.width||first.height!=second.height||first.format!=second.format||!hasAlpha(first.format)||first.width>16384||first.height>16384||(device_type!=1&&device_type!=2))return Status::error(ErrorCode::invalid_argument,"Invalid compensation image inputs");
 const auto w=first.width,h=first.height;unsigned effective=h;if(float(w)*.038f<float(h))effective=unsigned(float(h)*.5f+float(unsigned(float(w)*.019f)));if(!effective)return Status::error(ErrorCode::invalid_argument,"Zero effective compensation height");
 const std::vector<float>* gains[]={&c.vertical_alpha[0],&c.vertical_alpha[1],&c.horizontal_factors[0],&c.horizontal_factors[1],&c.edge_gains[0],&c.edge_gains[1]};
 for(unsigned i=0;i<6;++i){if(gains[i]->size()!=(i<2?h:w*(i<4?4:3)))return Status::error(ErrorCode::invalid_argument,"Invalid compensation buffer size");for(float v:*gains[i])if(!std::isfinite(v)||(i<2&&(v<0||v>1)))return Status::error(ErrorCode::invalid_argument,"Invalid compensation buffer value");}
 @autoreleasepool{
  auto device=[MTLCreateSystemDefaultDevice()autorelease];if(!device)return fail("Metal unavailable");auto queue=internal::aiMetalQueue(device);NSError*error=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto library=internal::aiMetalLibrary(device,source,options,&error);if(!library)return fail("AI correction compilation failed");
  auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];descriptor.vertexFunction=internal::aiMetalFunction(library,@"pano_ai_vertex");descriptor.fragmentFunction=internal::aiMetalFunction(library,@"pano_ai_compensate_separate");
  auto format=first.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<2;++i)descriptor.colorAttachments[i].pixelFormat=format;
  auto pipeline=internal::aiMetalRender(device,library,descriptor,&error);if(!queue||!pipeline)return fail("AI correction pipeline failed");
  id<MTLTexture> textures[4];ConstImageView inputs[]={first,second};std::array<Image,2> outputs;
  auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?first.width:w height:i<2?first.height:h mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;textures[i]=internal::aiMetalTexture(device,td,__FILE__,__LINE__,i);if(!textures[i])return fail("AI correction texture allocation failed");
   if(i<2){if(!internal::aiMetalUpload(device,queue,textures[i],inputs[i].data,inputs[i].row_stride))return fail("AI image upload failed");}
   else {auto attachment=pass.colorAttachments[i-2];attachment.texture=textures[i];attachment.loadAction=MTLLoadActionClear;attachment.storeAction=MTLStoreActionStore;attachment.clearColor=MTLClearColorMake(0,0,1,1);}
  }
  auto command=[queue commandBuffer];auto encoder=[command renderCommandEncoderWithDescriptor:pass];if(!command||!encoder)return fail("Compensation command failed");
  [encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];for(unsigned eye=0;eye<2;++eye)[encoder setFragmentTexture:textures[eye] atIndex:eye];
  for(unsigned i=0;i<6;++i){auto buffer=[[device newBufferWithBytes:gains[i]->data() length:gains[i]->size()*4 options:MTLResourceStorageModeShared]autorelease];if(!buffer)return fail("Compensation buffer allocation failed");[encoder setFragmentBuffer:buffer offset:0 atIndex:i];}[encoder setFragmentBytes:&device_type length:4 atIndex:6];[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[encoder endEncoding];[command commit];[command waitUntilCompleted];if(command.status!=MTLCommandBufferStatusCompleted)return fail("Compensation render failed");
  for(unsigned i=0;i<2;++i){auto& out=outputs[i];out.width=w;out.height=h;out.format=first.format;out.row_stride=w*4;out.pixels.resize(w*h*4);if(!internal::aiMetalReadback(device,queue,textures[i+2],out.pixels.data(),out.row_stride))return fail("AI image readback failed");}return outputs;
 }
}

}
