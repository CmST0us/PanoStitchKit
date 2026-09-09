// Source-owned AIR coordinate diagnostics, no private runtime or image input.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <stdexcept>
int main(int argc,char**argv)try{@autoreleasepool{
 if(argc!=3||std::filesystem::exists(argv[2]))throw std::runtime_error("Usage: probe SOURCE-metallib NEW-directory");
 std::filesystem::create_directory(argv[2]);
 auto device=MTLCreateSystemDefaultDevice();auto queue=[device newCommandQueue];NSError* error=nil;
 auto library=[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&error];
 if(!library)throw std::runtime_error(error.description.UTF8String);
 auto desc=[MTLRenderPipelineDescriptor new];desc.vertexFunction=[library newFunctionWithName:@"psk_global_rotation_vertex"];desc.fragmentFunction=[library newFunctionWithName:@"psk_global_rotation_fragment"];desc.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA32Float;
 auto pipeline=[device newRenderPipelineStateWithDescriptor:desc error:&error];if(!pipeline)throw std::runtime_error(error.description.UTF8String);
 const float vertices[]={-1,-1,0,1,1,-1,0,1,-1,1,0,1,1,1,0,1};
 const float uv[]={0,0,1,0,0,1,1,1};const unsigned indices[]={0,2,1,3};
 auto index=[device newBufferWithBytes:indices length:sizeof(indices) options:MTLResourceStorageModeShared];
 const float matrix[]={1,0,0,0,0,1,0,0,0,0,1,0};
 for(auto size:std::array<std::array<unsigned,2>,5>{{{1,1},{16,8},{31,17},{64,32},{113,15}}}){
  unsigned w=size[0],h=size[1];float dimensions[]={float(w),float(h)};
  auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:w height:h mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;
  auto target=[device newTextureWithDescriptor:td];auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=target;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;
  auto command=[queue commandBuffer];auto encoder=[command renderCommandEncoderWithDescriptor:pass];
  [encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];[encoder setVertexBytes:uv length:sizeof(uv) atIndex:1];
  [encoder setFragmentBytes:matrix length:sizeof(matrix) atIndex:0];[encoder setFragmentBytes:dimensions length:sizeof(dimensions) atIndex:1];[encoder setFragmentBytes:dimensions length:sizeof(dimensions) atIndex:2];
  [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip indexCount:4 indexType:MTLIndexTypeUInt32 indexBuffer:index indexBufferOffset:0];
  [encoder endEncoding];[command commit];[command waitUntilCompleted];
  if(command.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("Render failed");
  std::vector<float> data(w*h*4);
  [target getBytes:data.data() bytesPerRow:w*16 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
  auto path=std::filesystem::path(argv[2])/(std::to_string(w)+"x"+std::to_string(h)+".f32le");
  std::ofstream file(path,std::ios::binary);if(!file.write(reinterpret_cast<const char*>(data.data()),data.size()*4))throw std::runtime_error("Write failed");
  std::cout<<w<<'x'<<h<<" raster_u/raster_v/stage_x/stage_y written\n";
 }
 return 0;
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
