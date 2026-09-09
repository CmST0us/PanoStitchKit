#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "../src/internal/mps_gaussian_portable.hpp"
#include <iostream>
#include <fstream>
#include <stdexcept>
int main(int argc,char** argv)try{@autoreleasepool{
 if(argc>2)throw std::runtime_error("Optional NEW_REFERENCE_OUTPUT");
 std::ofstream saved;
 if(argc==2){if(std::ifstream(argv[1]).good())throw std::runtime_error("Output exists");saved.open(argv[1],std::ios::binary);if(!saved)throw std::runtime_error("Cannot create output");}
 using namespace panostitchkit;
 auto d=MTLCreateSystemDefaultDevice();auto q=[d newCommandQueue];if(!d || !q)throw std::runtime_error("Metal unavailable");
 const unsigned shapes[][2]={{1,1},{1,17},{17,1},{17,19},{33,33},{257,129},{1920,129},{512,257}};
 unsigned failed=0,cases=0;std::size_t bytes=0;
 for(unsigned shape=0;shape<8;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<2;++trial){@autoreleasepool{
  Image input;input.width=shapes[shape][0];input.height=shapes[shape][1];input.row_stride=input.width*4+28;
  input.format=fmt?PixelFormat::bgra8:PixelFormat::rgba8;input.pixels.resize(input.row_stride*input.height,0xa5);
  std::uint32_t state=0x7419a2c5u+trial;
  for(unsigned y=0;y<input.height;++y)for(unsigned x=0;x<input.width*4;++x){state^=state<<13;state^=state>>17;state^=state<<5;input.pixels[y*input.row_stride+x]=state&255;}
  auto original=input.pixels;
  auto actual=internal::blurMpsGaussian15Portable(input.view());if(!actual)throw std::runtime_error(actual.status().message);
  auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm width:input.width height:input.height mipmapped:NO];
  desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
  auto a=[d newTextureWithDescriptor:desc],b=[d newTextureWithDescriptor:desc];
  [a replaceRegion:MTLRegionMake2D(0,0,input.width,input.height) mipmapLevel:0 withBytes:input.pixels.data() bytesPerRow:input.row_stride];
  auto blur=[[MPSImageGaussianBlur alloc]initWithDevice:d sigma:1.5f];blur.edgeMode=MPSImageEdgeModeClamp;
  auto cmd=[q commandBuffer];[blur encodeToCommandBuffer:cmd sourceTexture:a destinationTexture:b];[cmd commit];[cmd waitUntilCompleted];
  if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("MPS failed");
  std::vector<unsigned char> reference(input.width*input.height*4);
  [b getBytes:reference.data() bytesPerRow:input.width*4 fromRegion:MTLRegionMake2D(0,0,input.width,input.height) mipmapLevel:0];
  if(saved.is_open())saved.write(reinterpret_cast<const char*>(reference.data()),reference.size());
  std::size_t diff=0;for(std::size_t i=0;i<reference.size();++i)diff+=reference[i]!=actual.value().pixels[i];
  if(input.pixels!=original)throw std::runtime_error("Input or padding modified");
  if(diff){++failed;std::cout<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" differing_bytes="<<diff<<std::endl;}
  ++cases;bytes+=reference.size();[blur release];[a release];[b release];
 }}
 if(saved.is_open()){saved.close();if(!saved)throw std::runtime_error("Write failed");}
 [q release];[d release];std::cout<<"cases="<<cases<<" bytes="<<bytes<<" failed="<<failed<<std::endl;return failed?1:0;
}}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
