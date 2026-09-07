// Research-only 1.2.11 ResizeRescaleSeparateShader oracle.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "../tests/pis_flow_ai_temporal_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==3,"metallib output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 require(sha.str()=="5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087","Unknown native metallib");
 auto device=[MTLCreateSystemDefaultDevice() autorelease];require(device,"Metal unavailable");auto queue=[[device newCommandQueue] autorelease];NSError*error=nil;
 auto lib=[[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&error] autorelease];require(lib,"Native library unavailable");
 auto function=[[lib newFunctionWithName:@"ResizeRescaleSeparateShader"] autorelease];auto pipeline=[[device newComputePipelineStateWithFunction:function error:&error] autorelease];require(pipeline,"Native resize unavailable");
 constexpr unsigned widths[]={37,480,17,960,601},heights[]={49,48,7,96,60};std::uint64_t hashes[5][4]{};std::size_t compared=0;
 for(unsigned shape=0;shape<5;++shape)for(unsigned frame=0;frame<4;++frame){@autoreleasepool{
  const auto w=widths[shape],h=heights[shape];const float sx=float(w)/480.0f,sy=float(h)/48.0f;
  const auto input=ai_temporal_fixture::bidirectional(480,48,frame,0);auto actual=panostitchkit::resizeDjiAiFlow(input,w,h,sx,sy);require(actual.ok(),"Local resize failed");
  std::vector<float>rgba(480*48*4,0),output(w*h*4),expected(w*h*2);for(unsigned y=0;y<48;++y)for(unsigned x=0;x<480;++x)for(unsigned c=0;c<2;++c)rgba[(y*480+x)*4+c]=input.values[y*input.row_stride+x*2+c];
  id<MTLTexture>textures[2];for(unsigned i=0;i<2;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:i?w:480 height:i?h:48 mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;textures[i]=[[device newTextureWithDescriptor:desc] autorelease];require(textures[i],"Texture allocation failed");}
  [textures[0] replaceRegion:MTLRegionMake2D(0,0,480,48) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:480*16];
  auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];[encoder setComputePipelineState:pipeline];[encoder setTexture:textures[0] atIndex:0];[encoder setTexture:textures[1] atIndex:1];[encoder setBytes:&sx length:4 atIndex:0];[encoder setBytes:&sy length:4 atIndex:1];[encoder dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[encoder endEncoding];[command commit];[command waitUntilCompleted];require(command.status==MTLCommandBufferStatusCompleted,"Native resize failed");
  [textures[1] getBytes:output.data() bytesPerRow:w*16 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
  for(std::size_t i=0;i<w*h;++i)for(unsigned c=0;c<2;++c){expected[i*2+c]=output[i*4+c];if(memcmp(&expected[i*2+c],&actual.value().values[i*2+c],4)){std::cerr<<"shape="<<shape<<" frame="<<frame<<" pixel="<<i<<" channel="<<c<<" native="<<std::hexfloat<<expected[i*2+c]<<" local="<<actual.value().values[i*2+c]<<'\n';return 1;}}
  hashes[shape][frame]=ai_temporal_fixture::hash(expected);compared+=expected.size();
 }}
 std::ofstream out(argv[2]);out<<"// Native DJI Studio 1.2.11 ResizeRescaleSeparateShader output hashes.\n#pragma once\n#include <cstdint>\nnamespace ai_resize_fixture {\ninline constexpr unsigned widths[]={37,480,17,960,601},heights[]={49,48,7,96,60};\ninline constexpr std::uint64_t hashes[5][4]={\n";for(auto&shape:hashes){out<<"{";for(auto h:shape)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},\n";}out<<"};\n}\n";out.close();require(bool(out),"Golden output failed");std::cout<<"resize_float_values="<<compared<<" bit_mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
