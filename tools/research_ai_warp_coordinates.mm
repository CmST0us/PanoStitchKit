// Local-only source-coordinate instrumentation; unchanged native hashes gate every render.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../tests/ai_warp_fixture.hpp"
#include "../tests/ai_warp_golden.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
static void replace(std::string& s,const std::string& a,const std::string& b){auto at=s.find(a);if(at==std::string::npos)throw std::runtime_error("Shader source contract changed");s.replace(at,a.size(),b);}
int main(int argc,char** argv)try{@autoreleasepool{
 if(argc!=2 || std::filesystem::exists(argv[1]))throw std::runtime_error("Pass a new output directory");
 std::filesystem::path directory=argv[1];std::filesystem::create_directories(directory);
 std::string source=
#include "../src/pis_flow_ai_warp_metal.inc"
 ;
 source.resize(source.find("kernel void pano_ai_threshold"));
 replace(source,"float4 b [[color(1)]];","float4 b [[color(1)]];float4 trace [[color(2)]];float4 raw [[color(3)]];");
 replace(source,"Pair out={float4(0),float4(0)};","Pair out={float4(0),float4(0),float4(in.uv,f),float4(-1000)};");
 replace(source,"float2 f=flow.sample(s,in.uv).xy;","float2 raw=flow.sample(s,in.uv).xy;float2 f=raw;");
 replace(source,"out.a=a.sample(s,float2(ax/aw,clamp(ay,0.0f,ah)/ah));","out.raw.xy=float2(ax/aw,clamp(ay,0.0f,ah)/ah);out.a=a.sample(s,float2(ax/aw,clamp(ay,0.0f,ah)/ah));");
 replace(source,"out.b=b.sample(s,float2(bx/bw,clamp(by,0.0f,bh)/bh));","out.raw.zw=float2(bx/bw,clamp(by,0.0f,bh)/bh);out.b=b.sample(s,float2(bx/bw,clamp(by,0.0f,bh)/bh));");
 auto device=MTLCreateSystemDefaultDevice();auto queue=[device newCommandQueue];NSError* error=nil;
 auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
 auto library=[[device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()] options:options error:&error]autorelease];
 if(!library)throw std::runtime_error(error.localizedDescription.UTF8String);
 auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];
 descriptor.vertexFunction=[[library newFunctionWithName:@"pano_ai_vertex"]autorelease];descriptor.fragmentFunction=[[library newFunctionWithName:@"pano_ai_warp"]autorelease];
 descriptor.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;descriptor.colorAttachments[1].pixelFormat=MTLPixelFormatRGBA8Unorm;descriptor.colorAttachments[2].pixelFormat=MTLPixelFormatRGBA32Float;descriptor.colorAttachments[3].pixelFormat=MTLPixelFormatRGBA32Float;
 auto pipeline=[[device newRenderPipelineStateWithDescriptor:descriptor error:&error]autorelease];
 if(!pipeline || !queue)throw std::runtime_error("Metal pipeline unavailable");
 constexpr float vertices[6][8]={{1,-1,0,1,1,1,0,0},{-1,-1,0,1,0,1,0,0},{-1,1,0,1,0,0,0,0},{1,-1,0,1,1,1,0,0},{-1,1,0,1,0,0,0,0},{1,1,0,1,1,0,0,0}};
 unsigned checks=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned trial=0;trial<4;++trial){@autoreleasepool{
  using namespace panostitchkit;const auto w=ai_warp_fixture::widths[shape],h=ai_warp_fixture::heights[shape];
  const auto a=ai_temporal_fixture::image(w,h,0,trial,PixelFormat::rgba8),b=ai_temporal_fixture::image(w,h,1,trial,PixelFormat::rgba8);
  const auto flow=ai_warp_fixture::flow(trial);const auto thresholds=ai_warp_fixture::threshold(w,trial);
  const float sx=trial==3?-7.f:float(w)/480.f,sy=trial==3?9.f:float(h)/48.f;
  auto texture=[&](MTLPixelFormat format,unsigned width,unsigned height){auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:width height:height mipmapped:NO];d.storageMode=MTLStorageModeShared;d.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;auto t=[[device newTextureWithDescriptor:d]autorelease];if(!t)throw std::runtime_error("Texture allocation failed");return t;};
  id<MTLTexture> input[2]={texture(MTLPixelFormatRGBA8Unorm,w,h),texture(MTLPixelFormatRGBA8Unorm,w,h)};
  [input[0] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:a.pixels.data() bytesPerRow:a.row_stride];
  [input[1] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:b.pixels.data() bytesPerRow:b.row_stride];
  auto ft=texture(MTLPixelFormatRGBA32Float,flow.width,flow.height);std::vector<float> rgba(flow.width*flow.height*4,0);
  for(unsigned y=0;y<flow.height;++y)for(unsigned x=0;x<flow.width;++x)for(unsigned c=0;c<2;++c)rgba[(y*flow.width+x)*4+c]=flow.values[y*flow.row_stride+x*2+c];
  [ft replaceRegion:MTLRegionMake2D(0,0,flow.width,flow.height) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:flow.width*16];
  id<MTLTexture> output[4]={texture(MTLPixelFormatRGBA8Unorm,w,h),texture(MTLPixelFormatRGBA8Unorm,w,h),texture(MTLPixelFormatRGBA32Float,w,h),texture(MTLPixelFormatRGBA32Float,w,h)};
  auto pass=[MTLRenderPassDescriptor renderPassDescriptor];for(unsigned i=0;i<4;++i){pass.colorAttachments[i].texture=output[i];pass.colorAttachments[i].loadAction=MTLLoadActionClear;pass.colorAttachments[i].storeAction=MTLStoreActionStore;}
  auto tb=[[device newBufferWithBytes:thresholds.data() length:thresholds.size()*4 options:MTLResourceStorageModeShared]autorelease];
  auto command=[queue commandBuffer];auto encoder=[command renderCommandEncoderWithDescriptor:pass];
  [encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:vertices length:sizeof(vertices) atIndex:0];[encoder setFragmentTexture:ft atIndex:0];
  for(unsigned i=0;i<2;++i)[encoder setFragmentTexture:input[i] atIndex:i+1];
  [encoder setFragmentBuffer:tb offset:0 atIndex:0];[encoder setFragmentBytes:&sx length:4 atIndex:1];[encoder setFragmentBytes:&sy length:4 atIndex:2];
  [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[encoder endEncoding];[command commit];[command waitUntilCompleted];
  if(command.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("Instrumented render failed");
  for(unsigned eye=0;eye<2;++eye){Image out;out.width=w;out.height=h;out.format=PixelFormat::rgba8;out.row_stride=w*4;out.pixels.resize(w*h*4);
   [output[eye] getBytes:out.pixels.data() bytesPerRow:out.row_stride fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
   if(ai_warp_fixture::hash(out)!=ai_warp_fixture::hashes[shape][0][trial][eye])throw std::runtime_error("Instrumentation changed native image; trace invalid");++checks;
  }
  std::vector<float> trace(w*h*4);[output[2] getBytes:trace.data() bytesPerRow:w*16 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
  std::ofstream file(directory/(std::to_string(shape)+"-"+std::to_string(trial)+".f32le"),std::ios::binary);
  if(!file.write(reinterpret_cast<const char*>(trace.data()),trace.size()*4))throw std::runtime_error("Trace write failed");
  [output[3] getBytes:trace.data() bytesPerRow:w*16 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
  std::ofstream rawFile(directory/(std::to_string(shape)+"-"+std::to_string(trial)+"-source.f32le"),std::ios::binary);
  if(!rawFile.write(reinterpret_cast<const char*>(trace.data()),trace.size()*4))throw std::runtime_error("Raw sample write failed");
 }}
 std::cout<<"native_image_checks="<<checks<<" traces=12\n";[queue release];[device release];return 0;
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
