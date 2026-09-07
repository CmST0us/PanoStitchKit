#include "panostitchkit/pis_flow_ai_resample.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>
namespace panostitchkit {
namespace {
constexpr const char* source=
#include "pis_flow_ai_resample_metal.inc"
;
// Native shared-context vertex buffer at 1.2.11 VA 0x12c2a0, six 32-byte vertices.
constexpr float vertices[6][8]={
 {1,-1,0,1,1,1,0,0},{-1,-1,0,1,0,1,0,0},{-1,1,0,1,0,0,0,0},
 {1,-1,0,1,1,1,0,0},{-1,1,0,1,0,0,0,0},{1,1,0,1,1,0,0,0}
};
Status fail(const char*m){return Status::error(ErrorCode::unsupported,m);}
}
Result<std::array<Image,2>> resampleDjiAiImages(ConstImageView first,ConstImageView second,std::size_t w,std::size_t h,DjiAiImageResampling operation){
 if(!first.validate()||!second.validate()||first.width!=second.width||first.height!=second.height||first.format!=second.format||
   (first.format!=PixelFormat::rgba8&&first.format!=PixelFormat::bgra8)||!w||!h||w>16384||h>16384||first.width>16384||first.height>16384||
   (operation!=DjiAiImageResampling::linear_half&&operation!=DjiAiImageResampling::gaussian_sigma_1_5))
  return Status::error(ErrorCode::invalid_argument,"Invalid dual resampling images, dimensions or operation");
 @autoreleasepool{
  auto device=[MTLCreateSystemDefaultDevice()autorelease];if(!device)return fail("Metal unavailable");auto queue=[[device newCommandQueue]autorelease];NSError*error=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto library=[[device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error]autorelease];if(!library)return fail("Resampling compilation failed");
  auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];descriptor.vertexFunction=[[library newFunctionWithName:@"pano_ai_vertex"]autorelease];descriptor.fragmentFunction=[[library newFunctionWithName:operation==DjiAiImageResampling::linear_half?@"pano_ai_linear":@"pano_ai_gaussian"]autorelease];
  auto format=first.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<2;++i)descriptor.colorAttachments[i].pixelFormat=format;
  auto pipeline=[[device newRenderPipelineStateWithDescriptor:descriptor error:&error]autorelease];if(!queue||!pipeline)return fail("Resampling pipeline failed");
  id<MTLTexture> textures[4];ConstImageView inputs[]={first,second};std::array<Image,2> outputs;
  auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?first.width:w height:i<2?first.height:h mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;textures[i]=[[device newTextureWithDescriptor:td]autorelease];if(!textures[i])return fail("Resampling texture allocation failed");
   if(i<2)[textures[i] replaceRegion:MTLRegionMake2D(0,0,first.width,first.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];
   else {auto attachment=pass.colorAttachments[i-2];attachment.texture=textures[i];attachment.loadAction=MTLLoadActionClear;attachment.storeAction=MTLStoreActionStore;attachment.clearColor=MTLClearColorMake(0,0,1,1);}
  }
  auto command=[queue commandBuffer];auto encoder=[command renderCommandEncoderWithDescriptor:pass];if(!command||!encoder)return fail("Resampling command failed");
  [encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];for(unsigned i=0;i<2;++i)[encoder setFragmentTexture:textures[i] atIndex:i];[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[encoder endEncoding];[command commit];[command waitUntilCompleted];if(command.status!=MTLCommandBufferStatusCompleted)return fail("Resampling execution failed");
  for(unsigned i=0;i<2;++i){auto&out=outputs[i];out.width=w;out.height=h;out.format=first.format;out.row_stride=w*4;out.pixels.resize(w*h*4);[textures[i+2] getBytes:out.pixels.data() bytesPerRow:out.row_stride fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];}return outputs;
 }
}
}
