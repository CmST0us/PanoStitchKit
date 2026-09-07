#include "panostitchkit/pis_flow_ai_resample.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "internal/ai_metal_cache.hpp"
#include "internal/ai_transfer_batch.hpp"
#include "internal/ai_prepare_gpu.hpp"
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
  auto device=[MTLCreateSystemDefaultDevice()autorelease];if(!device)return fail("Metal unavailable");auto queue=internal::aiMetalQueue(device);NSError*error=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto library=internal::aiMetalLibrary(device,source,options,&error);if(!library)return fail("Resampling compilation failed");
  auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];descriptor.vertexFunction=internal::aiMetalFunction(library,@"pano_ai_vertex");descriptor.fragmentFunction=internal::aiMetalFunction(library,operation==DjiAiImageResampling::linear_half?@"pano_ai_linear":@"pano_ai_gaussian");
  auto format=first.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<2;++i)descriptor.colorAttachments[i].pixelFormat=format;
  auto pipeline=internal::aiMetalRender(device,library,descriptor,&error);if(!queue||!pipeline)return fail("Resampling pipeline failed");
  id<MTLTexture> textures[4];ConstImageView inputs[]={first,second};std::array<Image,2> outputs;
  auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?first.width:w height:i<2?first.height:h mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;textures[i]=internal::aiMetalTexture(device,td,__FILE__,__LINE__,i);if(!textures[i])return fail("Resampling texture allocation failed");
   if(i<2){if(!internal::aiMetalUpload(device,queue,textures[i],inputs[i].data,inputs[i].row_stride))return fail("AI image upload failed");}
   else {auto attachment=pass.colorAttachments[i-2];attachment.texture=textures[i];attachment.loadAction=MTLLoadActionClear;attachment.storeAction=MTLStoreActionStore;attachment.clearColor=MTLClearColorMake(0,0,1,1);}
  }
  auto command=[queue commandBuffer];auto encoder=[command renderCommandEncoderWithDescriptor:pass];if(!command||!encoder)return fail("Resampling command failed");
  [encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];for(unsigned i=0;i<2;++i)[encoder setFragmentTexture:textures[i] atIndex:i];[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[encoder endEncoding];[command commit];[command waitUntilCompleted];if(command.status!=MTLCommandBufferStatusCompleted)return fail("Resampling execution failed");
  for(unsigned i=0;i<2;++i){auto&out=outputs[i];out.width=w;out.height=h;out.format=first.format;out.row_stride=w*4;out.pixels.resize(w*h*4);[textures[i+2] getBytes:out.pixels.data() bytesPerRow:out.row_stride fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];}return outputs;
 }
}
namespace internal {
Result<DjiAiPreparedImages> prepareAiImagesGpu(ConstImageView first,ConstImageView second,
                                              std::size_t mw,std::size_t mh,const MetalBgra8UnormFrame* native_first,const MetalBgra8UnormFrame* native_second) {
 @autoreleasepool {
  auto device=[MTLCreateSystemDefaultDevice() autorelease];
  if (!device) return fail("Metal unavailable");
  auto queue=aiMetalQueue(device); NSError* error=nil;
  auto options=[[[MTLCompileOptions alloc] init] autorelease];
  options.languageVersion=MTLLanguageVersion2_2;
  auto library=aiMetalLibrary(device,source,options,&error);
  if (!library || !queue) return fail("Preparation program unavailable");
  const auto format=first.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  using Pair=std::array<id<MTLTexture>,2>;
  unsigned texture_slot=0;
  auto allocate=[&](std::size_t w,std::size_t h) {
    Pair out{};
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;
    for (auto& texture:out) texture=aiMetalTexture(device,td,__FILE__,__LINE__,texture_slot++);
    return out;
  };
  AiTransferBatch batch(device,queue);
  Pair input{};
  if(native_first && native_second){
    input={static_cast<id<MTLTexture>>(MetalBgra8UnormFrameAppleBridge::borrowedAppleTexture(*native_first)),static_cast<id<MTLTexture>>(MetalBgra8UnormFrameAppleBridge::borrowedAppleTexture(*native_second))};
    if(!input[0]||!input[1]||input[0].device!=device||input[1].device!=device)return fail("Native preparation device mismatch");
  } else input=allocate(first.width,first.height);
  ConstImageView views[]={first,second};
  for (unsigned i=0;i<2;++i) {
    if (!input[i]) return fail("Preparation input allocation failed");
    if(!native_first && !batch.upload(input[i],views[i].data,views[i].row_stride))return fail("AI image upload failed");
  }
  auto command=batch.command;
  if (!command) return fail("Preparation command unavailable");
  auto encode=[&](const Pair& in,std::size_t w,std::size_t h,bool gaussian,Pair& out) {
    out=allocate(w,h); if (!out[0] || !out[1]) return false;
    auto descriptor=[[[MTLRenderPipelineDescriptor alloc] init] autorelease];
    descriptor.vertexFunction=internal::aiMetalFunction(library,@"pano_ai_vertex");
    descriptor.fragmentFunction=internal::aiMetalFunction(library,gaussian?@"pano_ai_gaussian":@"pano_ai_linear");
    auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
    for (unsigned i=0;i<2;++i) {
      descriptor.colorAttachments[i].pixelFormat=format;
      auto a=pass.colorAttachments[i];a.texture=out[i];a.loadAction=MTLLoadActionClear;
      a.storeAction=MTLStoreActionStore;a.clearColor=MTLClearColorMake(0,0,1,1);
    }
    auto pipeline=aiMetalRender(device,library,descriptor,&error);
    if (!pipeline) return false;
    auto encoder=[command renderCommandEncoderWithDescriptor:pass];
    if (!encoder) return false;
    [encoder setRenderPipelineState:pipeline];
    [encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];
    for (unsigned i=0;i<2;++i) [encoder setFragmentTexture:in[i] atIndex:i];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    [encoder endEncoding];return true;
  };
  // Preserve every intermediate UNORM8 render/rounding boundary. Only CPU
  // readback/upload and intermediate command-buffer waits are eliminated.
  std::size_t w=first.width,h=first.height;
  if (h>384) do {
    w/=2;h/=2;Pair next;
    if (!encode(input,w,h,false,next)) return fail("Preparation cascade failed");
    input=next;
  } while(h>=384);
  Pair model,seam,motion;
  if (!encode(input,960,96,true,model) || !encode(model,480,48,false,seam) ||
      !encode(model,mw,mh,true,motion)) return fail("Preparation outputs failed");
  DjiAiPreparedImages result;
  auto read=[&](const Pair& textures,std::array<Image,2>& images) {
    for (unsigned i=0;i<2;++i) {
      auto& image=images[i];image.width=textures[i].width;image.height=textures[i].height;
      image.row_stride=image.width*4;image.format=first.format;image.pixels.resize(image.row_stride*image.height);
      if(!batch.readback(textures[i],image.pixels.data(),image.row_stride))return false;
    }
    return true;
  };
  if(!read(model,result.model)||!read(seam,result.seam)||!read(motion,result.motion)||!batch.finish())return fail("Preparation batch execution failed");
  return result;
 }
}
}

}
