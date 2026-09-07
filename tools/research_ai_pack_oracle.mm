// 1.2.11 native model-input packing oracle; research only.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "../tests/pis_flow_ai_pack_fixture.hpp"
#include "../tests/pis_flow_ai_temporal_fixture.hpp"
namespace{void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==3,"metallib output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 require(sha.str()=="5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087","Unknown native metallib");
 auto device=[MTLCreateSystemDefaultDevice()autorelease];require(device,"Metal unavailable");auto queue=[[device newCommandQueue]autorelease];NSError*error=nil;
 auto lib=[[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&error]autorelease];require(lib,"Native library unavailable");auto function=[[lib newFunctionWithName:@"hwc2chw_compute"]autorelease];auto pipeline=[[device newComputePipelineStateWithFunction:function error:&error]autorelease];require(pipeline,"Native packing unavailable");
 std::uint64_t hashes[2][2]{};std::size_t compared=0;
 for(unsigned format=0;format<2;++format)for(unsigned flag=0;flag<2;++flag){@autoreleasepool{
  const auto pf=format?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];[encoder setComputePipelineState:pipeline];id<MTLBuffer>buffers[2];std::vector<float>actual[2];
  for(unsigned eye=0;eye<2;++eye){const auto input=ai_pack_fixture::input(eye,pf);auto packed=panostitchkit::packDjiAiCoreMlInput(input.view());require(packed.ok(),"Local packing failed");actual[eye]=std::move(packed).value();
   auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm width:960 height:96 mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead;auto texture=[[device newTextureWithDescriptor:desc]autorelease];require(texture,"Texture allocation failed");[texture replaceRegion:MTLRegionMake2D(0,0,960,96) mipmapLevel:0 withBytes:input.pixels.data() bytesPerRow:input.row_stride];[encoder setTexture:texture atIndex:eye];
   buffers[eye]=[[device newBufferWithLength:960*96*3*4 options:MTLResourceStorageModeShared]autorelease];require(buffers[eye],"Buffer allocation failed");[encoder setBuffer:buffers[eye] offset:0 atIndex:eye+2];
  }
  [encoder setBytes:&flag length:4 atIndex:4];[encoder dispatchThreads:MTLSizeMake(960,96,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[encoder endEncoding];[command commit];[command waitUntilCompleted];require(command.status==MTLCommandBufferStatusCompleted,"Native packing failed");
  for(unsigned eye=0;eye<2;++eye){std::vector<float>expected(960*96*3);std::memcpy(expected.data(),buffers[eye].contents,expected.size()*4);for(std::size_t i=0;i<expected.size();++i)if(memcmp(&expected[i],&actual[eye][i],4)){std::cerr<<"format="<<format<<" flag="<<flag<<" eye="<<eye<<" cell="<<i<<" native="<<std::hexfloat<<expected[i]<<" local="<<actual[eye][i]<<'\n';return 1;}
   auto hash=ai_temporal_fixture::hash(expected);if(flag)require(hash==hashes[format][eye],"Native format flag changed output");hashes[format][eye]=hash;compared+=expected.size();
  }
 }}
 std::ofstream out(argv[2]);out<<"// Native DJI Studio 1.2.11 hwc2chw_compute output hashes.\n#pragma once\n#include <cstdint>\nnamespace ai_pack_fixture {\ninline constexpr std::uint64_t hashes[2][2]={";for(auto&format:hashes){out<<"{";for(auto h:format)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},";}out<<"};\n}\n";out.close();require(bool(out),"Golden write failed");std::cout<<"packing_float_values="<<compared<<" bit_mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
