#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreVideo/CoreVideo.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <array>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include "panostitchkit/pis_flow_ai_temporal.hpp"
namespace ai_edge_reference {
inline void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}
struct Fixture {
 alignas(16) std::array<unsigned char,0x700> host{};
 alignas(16) std::array<unsigned char,0x100> context{};
 std::vector<std::vector<float>> x,y,sx,sy;
 std::vector<float> ax,ay,rgba;
 CVPixelBufferRef pixel=nullptr;
 std::size_t stride;
 template<class T>void put(std::size_t offset,T value){std::memcpy(host.data()+offset,&value,sizeof(value));}
 explicit Fixture(const panostitchkit::FlowField&flow):x(flow.height,std::vector<float>(20)),y(x),sx(x),sy(x),ax(flow.height),ay(flow.height),rgba((flow.width*4+16)*flow.height,123),stride(flow.width*4+16){
  static_assert(sizeof(std::vector<float>)==24,"Native libc++ row ABI changed");
  for(std::size_t r=0;r<flow.height;++r)for(std::size_t c=0;c<flow.width;++c){rgba[r*stride+c*4]=flow.values[r*flow.row_stride+c*2];rgba[r*stride+c*4+1]=flow.values[r*flow.row_stride+c*2+1];}
  require(CVPixelBufferCreateWithBytes(kCFAllocatorDefault,flow.width,flow.height,kCVPixelFormatType_128RGBAFloat,rgba.data(),stride*4,nullptr,nullptr,nullptr,&pixel)==kCVReturnSuccess,"Pixel-buffer allocation failed");
  put(0,context.data());put(0x2e8,pixel);put(0x4e0,x.data());put(0x4f8,y.data());put(0x510,sx.data());put(0x528,sy.data());put(0x540,ax.data());put(0x558,ay.data());put(0x570,int(10));put(0x578,int(5));
 }
 void box(void(*initialize)(void*)) {
  id<MTLDevice> device=[MTLCreateSystemDefaultDevice() autorelease];require(device,"Metal unavailable");std::memcpy(context.data(),&device,sizeof(device));
  initialize(host.data());
  MPSImageConvolution* filter=nil;std::memcpy(&filter,host.data()+0x10,sizeof(filter));require(filter,"Native MPS initialization failed");[filter autorelease];
  const auto w=CVPixelBufferGetWidth(pixel),h=CVPixelBufferGetHeight(pixel);
  auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:w height:h mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
  auto input=[[device newTextureWithDescriptor:desc] autorelease],output=[[device newTextureWithDescriptor:desc] autorelease];require(input&&output,"Native box texture allocation failed");
  [input replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:stride*4];
  auto queue=[[device newCommandQueue] autorelease];auto command=[queue commandBuffer];require(command,"Native box command failed");
  [filter encodeToCommandBuffer:command sourceTexture:input destinationTexture:output];[command commit];[command waitUntilCompleted];require(command.status==MTLCommandBufferStatusCompleted,"Native MPS execution failed");
  [output getBytes:rgba.data() bytesPerRow:stride*4 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
 }
 ~Fixture(){if(pixel)CVPixelBufferRelease(pixel);}
};
}
