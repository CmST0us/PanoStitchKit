#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include "panostitchkit/pis_flow_ai_temporal.hpp"
namespace ai_temporal_reference {
inline void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}
struct Native {
 id<MTLDevice> d=nil;id<MTLCommandQueue> q=nil;id<MTLComputePipelineState> motion=nil,ema=nil,fusion=nil;id<MTLTexture> t[8]{};
 Native(const char*path,std::size_t w,std::size_t h,panostitchkit::PixelFormat format){
  d=MTLCreateSystemDefaultDevice();q=[d newCommandQueue];NSError*e=nil;
  auto lib=[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]] error:&e];require(lib,"Native library load failed");
  auto f=[lib newFunctionWithName:@"prepareMotionAiShader"];motion=[d newComputePipelineStateWithFunction:f error:&e];[f release];
  f=[lib newFunctionWithName:@"EMAMotionFilterFusedShader"];ema=[d newComputePipelineStateWithFunction:f error:&e];[f release];[lib release];require(motion&&ema,"Missing native pipelines");
  f=[libFusion(path) newFunctionWithName:@"FusionMaxFlowShader"];fusion=[d newComputePipelineStateWithFunction:f error:&e];[f release];require(fusion,"Missing fusion pipeline");
  for(int i=0;i<8;++i){auto pf=i<4?(format==panostitchkit::PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm):(i<6?MTLPixelFormatR32Float:MTLPixelFormatRGBA32Float);auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=[d newTextureWithDescriptor:desc];require(t[i],"Texture failed");}
 }
 id<MTLLibrary> libFusion(const char*path){NSError*e=nil;return [[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]] error:&e] autorelease];}
 ~Native(){for(auto texture:t)[texture release];[motion release];[ema release];[fusion release];[q release];[d release];}
 std::vector<float> fuse(const panostitchkit::FlowField&a,const panostitchkit::FlowField&b) {
  const auto w=a.width,h=a.height;
  struct Owned {id<MTLTexture> t[3]{};~Owned(){for(auto v:t)[v release];}} owned;
  std::vector<float> rgba(w*h*4,0);
  for(unsigned eye=0;eye<3;++eye){
   auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:w height:h mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
   owned.t[eye]=[d newTextureWithDescriptor:desc];require(owned.t[eye],"Fusion texture allocation failed");
   if(eye<2){const auto&flow=eye?b:a;for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x)for(unsigned c=0;c<2;++c)rgba[(y*w+x)*4+c]=flow.values[y*flow.row_stride+x*2+c];[owned.t[eye] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:w*16];}
  }
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];[enc setComputePipelineState:fusion];for(unsigned i=0;i<3;++i)[enc setTexture:owned.t[i] atIndex:i];const int maxclip=7;[enc setBytes:&maxclip length:4 atIndex:3];[enc dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];require(cmd.status==MTLCommandBufferStatusCompleted,"Native fusion command failed");
  [owned.t[2] getBytes:rgba.data() bytesPerRow:w*16 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];std::vector<float>out(w*h*2);for(std::size_t i=0;i<w*h;++i){out[i*2]=rgba[i*4];out[i*2+1]=rgba[i*4+1];}return out;
 }
 std::vector<float> run(const panostitchkit::Image&a,const panostitchkit::Image&b,const panostitchkit::FlowField&flow,bool first){
  auto w=flow.width,h=flow.height;std::vector<float>rgba(w*h*4,0);
  for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x)for(int c=0;c<2;++c)rgba[(y*w+x)*4+c]=flow.values[y*flow.row_stride+x*2+c];
  [t[0] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:a.pixels.data() bytesPerRow:a.row_stride];
  [t[1] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:b.pixels.data() bytesPerRow:b.row_stride];
  [t[7] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:w*16];
  if(first){[t[2] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:a.pixels.data() bytesPerRow:a.row_stride];[t[3] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:b.pixels.data() bytesPerRow:b.row_stride];[t[6] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:w*16];}
  // Native calcFlow first-frame branch 0x4ca74..0x4cab0 bypasses both kernels.
  if(first){std::vector<float>out(w*h*2);for(std::size_t y=0;y<h;++y)std::copy_n(flow.values.data()+y*flow.row_stride,w*2,out.data()+y*w*2);return out;}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];[enc setComputePipelineState:motion];for(int i=0;i<6;++i)[enc setTexture:t[i] atIndex:i];[enc dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];
  enc=[cmd computeCommandEncoder];[enc setComputePipelineState:ema];for(int i=0;i<4;++i)[enc setTexture:t[i+4] atIndex:i];[enc dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];require(cmd.status==MTLCommandBufferStatusCompleted,"Native command failed");
  [t[7] getBytes:rgba.data() bytesPerRow:w*16 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];std::vector<float>out(w*h*2);for(std::size_t i=0;i<w*h;++i){out[i*2]=rgba[i*4];out[i*2+1]=rgba[i*4+1];}return out;
 }
};
}
