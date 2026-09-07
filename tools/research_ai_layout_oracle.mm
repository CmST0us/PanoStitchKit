// Native 1.2.11 CHW binary16 -> RGBA32Float oracle, research only.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include "../tests/pis_flow_ai_layout_fixture.hpp"
#include "../tests/pis_flow_ai_temporal_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==3,"metallib output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 require(sha.str()=="5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087","Unknown native metallib");
 auto device=[MTLCreateSystemDefaultDevice() autorelease];require(device,"Metal unavailable");auto queue=[[device newCommandQueue] autorelease];NSError*error=nil;
 auto lib=[[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&error] autorelease];require(lib,"Native library unavailable");
 auto function=[[lib newFunctionWithName:@"chw2hwc_compute_half"] autorelease];auto pipeline=[[device newComputePipelineStateWithFunction:function error:&error] autorelease];require(pipeline,"Native layout kernel unavailable");
 const auto input=ai_layout_fixture::input();auto actual=panostitchkit::decodeDjiPisFlowAiCoreMlOutput(input);require(actual.ok(),"Local layout conversion failed");
 auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];[encoder setComputePipelineState:pipeline];
 id<MTLTexture> textures[2];
 for(unsigned eye=0;eye<2;++eye){
  auto buffer=[[device newBufferWithBytes:input.half_bits[eye].data() length:input.half_bits[eye].size()*2 options:MTLResourceStorageModeShared] autorelease];require(buffer,"Input allocation failed");[encoder setBuffer:buffer offset:0 atIndex:eye];
  auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:480 height:48 mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;textures[eye]=[[device newTextureWithDescriptor:desc] autorelease];require(textures[eye],"Texture allocation failed");[encoder setTexture:textures[eye] atIndex:eye+2];
 }
 [encoder dispatchThreads:MTLSizeMake(480,48,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[encoder endEncoding];[command commit];[command waitUntilCompleted];require(command.status==MTLCommandBufferStatusCompleted,"Native layout execution failed");
 std::uint64_t hashes[2];
 for(unsigned eye=0;eye<2;++eye){std::vector<float>rgba(480*48*4),expected(480*48*2);[textures[eye] getBytes:rgba.data() bytesPerRow:480*16 fromRegion:MTLRegionMake2D(0,0,480,48) mipmapLevel:0];const auto&flow=eye?actual.value().second_to_first:actual.value().first_to_second;
  for(std::size_t i=0;i<480*48;++i){require(rgba[i*4+2]==0&&rgba[i*4+3]==0,"Native extra channels not zero");for(unsigned c=0;c<2;++c){expected[i*2+c]=rgba[i*4+c];if(memcmp(&expected[i*2+c],&flow.values[i*2+c],4)){std::cerr<<"eye="<<eye<<" pixel="<<i<<" channel="<<c<<" half=0x"<<std::hex<<input.half_bits[eye][c*480*48+i]<<" native="<<std::hexfloat<<expected[i*2+c]<<" local="<<flow.values[i*2+c]<<'\n';return 1;}}}
  hashes[eye]=ai_temporal_fixture::hash(expected);
 }
 std::ofstream out(argv[2]);out<<"// Native DJI Studio 1.2.11 chw2hwc_compute_half, all finite binary16 patterns.\n#pragma once\n#include <cstdint>\nnamespace ai_layout_fixture {\ninline constexpr std::uint64_t hashes[2]={";for(auto hash:hashes)out<<"UINT64_C(0x"<<std::hex<<hash<<"),";out<<"};\n}\n";out.close();require(bool(out),"Golden output failed");std::cout<<"finite_half_patterns=63488 compared_float_values=92160 bit_mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
