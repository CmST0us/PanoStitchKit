#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "panostitchkit/edge_compensation.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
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
Result<std::array<Image,2>> warpDjiAiImages(ConstImageView first,ConstImageView second,
 const FlowField& flow,const std::vector<float>& threshold,std::size_t w,std::size_t h,float sx,float sy){
 if(!first.validate()||!second.validate()||first.width!=second.width||first.height!=second.height||first.format!=second.format||
  !hasAlpha(first.format)||!flow.validate()||!w||!h||w>16384||h>16384||first.width>16384||first.height>16384||flow.width>16384||flow.height>16384||threshold.size()!=w||!std::isfinite(sx)||!std::isfinite(sy))
  return Status::error(ErrorCode::invalid_argument,"Invalid AI warp images, flow, dimensions or scales");
 for(float t:threshold)if(!std::isfinite(t))return Status::error(ErrorCode::invalid_argument,"Nonfinite AI warp threshold");
 for(std::size_t y=0;y<flow.height;++y)for(std::size_t x=0;x<flow.width*2;++x)if(!std::isfinite(flow.values[y*flow.row_stride+x]))return Status::error(ErrorCode::invalid_argument,"Nonfinite AI warp flow");
 @autoreleasepool{
  auto device=[MTLCreateSystemDefaultDevice()autorelease];if(!device)return fail("Metal unavailable");auto queue=[[device newCommandQueue]autorelease];NSError*error=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto library=[[device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error]autorelease];if(!library)return fail("AI warp compilation failed");
  auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];descriptor.vertexFunction=[[library newFunctionWithName:@"pano_ai_vertex"]autorelease];descriptor.fragmentFunction=[[library newFunctionWithName:@"pano_ai_warp"]autorelease];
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
Result<std::vector<float>> calculateDjiAiWarpThresholds(ConstImageView a,ConstImageView b){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384)
  return Status::error(ErrorCode::invalid_argument,"Invalid AI threshold images");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&e]autorelease];if(!lib)return fail("Threshold compilation failed");
  auto f=[[lib newFunctionWithName:@"pano_ai_threshold"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!pipeline||!q)return fail("Threshold pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[2];ConstImageView inputs[]={a,b};
  for(unsigned eye=0;eye<2;++eye){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead;t[eye]=[[d newTextureWithDescriptor:desc]autorelease];if(!t[eye])return fail("Threshold texture allocation failed");[t[eye] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[eye].data bytesPerRow:inputs[eye].row_stride];}
  auto out=[[d newBufferWithLength:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!out)return fail("Threshold buffer failed");auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Threshold command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<2;++i)[enc setTexture:t[i] atIndex:i];[enc setBuffer:out offset:0 atIndex:0];[enc dispatchThreads:MTLSizeMake(a.width,1,1) threadsPerThreadgroup:MTLSizeMake(16,1,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Threshold execution failed");std::vector<float> result(a.width);std::memcpy(result.data(),out.contents,a.width*4);return result;
 }
}

Result<std::array<Image,2>> warpDjiAiImages(ConstImageView first,ConstImageView second,
 const FlowField& flow,float sx,float sy){
 auto threshold=calculateDjiAiWarpThresholds(first,second);
 if(!threshold)return threshold.status();
 return warpDjiAiImages(first,second,flow,threshold.value(),first.width,first.height,sx,sy);
}

Result<Image> blendDjiAiSeamImages(ConstImageView a,ConstImageView b,
 const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||bounds.imageL_last_valid_row.size()!=a.width||bounds.imageR_first_valid_row.size()!=a.width||seam.size()!=a.width)
  return Status::error(ErrorCode::invalid_argument,"Invalid seam blend images or column buffers");
 const std::vector<std::int32_t>* data[]={&bounds.imageL_last_valid_row,&bounds.imageR_first_valid_row,&seam};
 // The right boundary may equal height when its bottom pixel is invalid.
 for(unsigned i=0;i<3;++i)for(auto y:*data[i])if(y<0||y>static_cast<int>(a.height)-(i==1?0:1))return Status::error(ErrorCode::out_of_bounds,"Seam blend row outside image");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&e]autorelease];if(!lib)return fail("Blend compilation failed");auto f=[[lib newFunctionWithName:@"pano_ai_seam_blend"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!pipeline||!q)return fail("Blend pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[3];id<MTLBuffer> buffers[3];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=[[d newTextureWithDescriptor:desc]autorelease];buffers[i]=[[d newBufferWithBytes:data[i]->data() length:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!t[i]||!buffers[i])return fail("Blend allocation failed");if(i<2)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Blend command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<3;++i){[enc setTexture:t[i] atIndex:i];[enc setBuffer:buffers[i] offset:0 atIndex:i];}[enc dispatchThreads:MTLSizeMake(a.width,a.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Blend execution failed");Image result;result.width=a.width;result.height=a.height;result.row_stride=a.width*4;result.format=a.format;result.pixels.resize(a.width*a.height*4);[t[2] getBytes:result.pixels.data() bytesPerRow:result.row_stride fromRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0];return result;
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
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&e]autorelease];if(!lib)return fail("Blend compilation failed");auto f=[[lib newFunctionWithName:@"pano_ai_compensate_blend"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!pipeline||!q)return fail("Blend pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[3];id<MTLBuffer> buffers[3];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=[[d newTextureWithDescriptor:desc]autorelease];buffers[i]=[[d newBufferWithBytes:data[i]->data() length:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!t[i]||!buffers[i])return fail("Blend allocation failed");if(i<2)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Blend command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<3;++i){[enc setTexture:t[i] atIndex:i];[enc setBuffer:buffers[i] offset:0 atIndex:i+7];}[enc setBytes:&device_type length:4 atIndex:6];for(unsigned i=0;i<6;++i){auto gain=[[d newBufferWithBytes:gains[i]->data() length:gains[i]->size()*4 options:MTLResourceStorageModeShared]autorelease];if(!gain)return fail("Compensation allocation failed");[enc setBuffer:gain offset:0 atIndex:i];}[enc dispatchThreads:MTLSizeMake(a.width,a.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Blend execution failed");Image result;result.width=a.width;result.height=a.height;result.row_stride=a.width*4;result.format=a.format;result.pixels.resize(a.width*a.height*4);[t[2] getBytes:result.pixels.data() bytesPerRow:result.row_stride fromRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0];return result;
 }
}

Result<DjiCompensationHistogram> collectDjiCompensationHistogram(ConstImageView a,ConstImageView b,float masked,float valid){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||!std::isfinite(masked)||!std::isfinite(valid)||masked<0||masked>1||valid<0||valid>1)
  return Status::error(ErrorCode::invalid_argument,"Invalid compensation histogram inputs");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&e]autorelease];if(!lib)return fail("Histogram compilation failed");
  auto f=[[lib newFunctionWithName:@"pano_compensation_histogram"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!pipeline||!q)return fail("Histogram pipeline failed");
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
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&e]autorelease];if(!lib)return fail("Color statistics compilation failed");
  auto f=[[lib newFunctionWithName:@"pano_compensation_color"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!pipeline||!q)return fail("Color statistics pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> textures[3];ConstImageView inputs[]={a,b,mask};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead;textures[i]=[[d newTextureWithDescriptor:desc]autorelease];if(!textures[i])return fail("Color statistics texture allocation failed");[textures[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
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
  auto q=[[d newCommandQueue]autorelease];NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&e]autorelease];if(!lib)return fail("Compensation crop compilation failed");
  auto f=[[lib newFunctionWithName:@"pano_compensation_crop"]autorelease];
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
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&e]autorelease];if(!lib)return fail("Edge mask compilation failed");
  auto f=[[lib newFunctionWithName:@"pano_edge_mask"]autorelease],g=[[lib newFunctionWithName:@"pano_edge_scatter"]autorelease];
  auto maskPipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease],scatterPipeline=[[d newComputePipelineStateWithFunction:g error:&e]autorelease];
  auto reduce=[[[MPSImageReduceColumnSum alloc]initWithDevice:d]autorelease];if(!q||!maskPipeline||!scatterPipeline||!reduce)return fail("Edge mask pipeline failed");
  id<MTLTexture> t[4];ConstImageView inputs[]={a,b};auto format=a.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:i<2?format:i==2?MTLPixelFormatRGBA8Unorm:MTLPixelFormatRGBA32Float width:a.width height:i==3?1:a.height mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=[[d newTextureWithDescriptor:td]autorelease];if(!t[i])return fail("Edge texture allocation failed");if(i<2)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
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
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&e]autorelease];if(!lib)return fail(e.localizedDescription.UTF8String);
  auto f=[[lib newFunctionWithName:@"pano_edge_light"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!q||!pipeline)return fail("Edge light pipeline failed");
  id<MTLTexture> t[2];ConstImageView inputs[]={a,mask};for(unsigned i=0;i<2;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:inputs[i].format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm width:a.width height:a.height mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead;t[i]=[[d newTextureWithDescriptor:td]autorelease];if(!t[i])return fail("Edge light texture allocation failed");[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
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
  auto device=[MTLCreateSystemDefaultDevice()autorelease];if(!device)return fail("Metal unavailable");auto queue=[[device newCommandQueue]autorelease];NSError*error=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto library=[[device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error]autorelease];if(!library)return fail("AI correction compilation failed");
  auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];descriptor.vertexFunction=[[library newFunctionWithName:@"pano_ai_vertex"]autorelease];descriptor.fragmentFunction=[[library newFunctionWithName:@"pano_ai_compensate_separate"]autorelease];
  auto format=first.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<2;++i)descriptor.colorAttachments[i].pixelFormat=format;
  auto pipeline=[[device newRenderPipelineStateWithDescriptor:descriptor error:&error]autorelease];if(!queue||!pipeline)return fail("AI correction pipeline failed");
  id<MTLTexture> textures[4];ConstImageView inputs[]={first,second};std::array<Image,2> outputs;
  auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?first.width:w height:i<2?first.height:h mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;textures[i]=[[device newTextureWithDescriptor:td]autorelease];if(!textures[i])return fail("AI correction texture allocation failed");
   if(i<2)[textures[i] replaceRegion:MTLRegionMake2D(0,0,first.width,first.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];
   else {auto attachment=pass.colorAttachments[i-2];attachment.texture=textures[i];attachment.loadAction=MTLLoadActionClear;attachment.storeAction=MTLStoreActionStore;attachment.clearColor=MTLClearColorMake(0,0,1,1);}
  }
  auto command=[queue commandBuffer];auto encoder=[command renderCommandEncoderWithDescriptor:pass];if(!command||!encoder)return fail("Compensation command failed");
  [encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];for(unsigned eye=0;eye<2;++eye)[encoder setFragmentTexture:textures[eye] atIndex:eye];
  for(unsigned i=0;i<6;++i){auto buffer=[[device newBufferWithBytes:gains[i]->data() length:gains[i]->size()*4 options:MTLResourceStorageModeShared]autorelease];if(!buffer)return fail("Compensation buffer allocation failed");[encoder setFragmentBuffer:buffer offset:0 atIndex:i];}[encoder setFragmentBytes:&device_type length:4 atIndex:6];[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[encoder endEncoding];[command commit];[command waitUntilCompleted];if(command.status!=MTLCommandBufferStatusCompleted)return fail("Compensation render failed");
  for(unsigned i=0;i<2;++i){auto& out=outputs[i];out.width=w;out.height=h;out.format=first.format;out.row_stride=w*4;out.pixels.resize(w*h*4);[textures[i+2] getBytes:out.pixels.data() bytesPerRow:out.row_stride fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];}return outputs;
 }
}

}
