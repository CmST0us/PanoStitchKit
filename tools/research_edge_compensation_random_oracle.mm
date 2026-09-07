// Original 1.2.11 initRndTexture's intiRndShader versus portable source.
#include "../tests/edge_compensation_random_fixture.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
int main(int argc,char** argv)try{@autoreleasepool{
 if(argc!=3)throw std::runtime_error("metallib output.hpp required");
 std::ifstream f(argv[1],std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 if(sha.str()!="5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087")throw std::runtime_error("Metal fingerprint mismatch");
 auto device=[MTLCreateSystemDefaultDevice()autorelease];NSError* error=nil;
 auto library=[[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&error]autorelease];
 auto function=[[library newFunctionWithName:@"intiRndShader"]autorelease];
 auto pipeline=[[device newComputePipelineStateWithFunction:function error:&error]autorelease];
 auto queue=[[device newCommandQueue]autorelease];if(!pipeline||!queue)throw std::runtime_error("Native random pipeline unavailable");
 std::ostringstream out;out<<"// Original DJI Studio 1.2.11 intiRndShader, full float-bit comparisons.\n#pragma once\n#include <cstdint>\nnamespace edge_compensation_random_fixture {inline constexpr std::uint64_t hashes[]={\n";
 std::size_t compared=0;
 for(const auto& shape:edge_compensation_random_fixture::shapes){@autoreleasepool{
  unsigned w=shape[0],h=shape[1];auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:w height:h mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
  auto texture=[[device newTextureWithDescriptor:td]autorelease];if(!texture)throw std::runtime_error("Texture allocation failed");
  auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];if(!encoder)throw std::runtime_error("Encoder unavailable");
  [encoder setComputePipelineState:pipeline];[encoder setTexture:texture atIndex:0];[encoder dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[encoder endEncoding];[command commit];[command waitUntilCompleted];if(command.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("Native dispatch failed");
  std::vector<float> expected(std::size_t(w)*h);[texture getBytes:expected.data() bytesPerRow:w*4 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];auto actual=edge_compensation_random_fixture::source(w,h);
  for(std::size_t i=0;i<expected.size();++i)if(std::memcmp(&expected[i],&actual[i],4)){std::cerr<<"shape="<<w<<"x"<<h<<" x="<<i%w<<" y="<<i/w<<" expected="<<std::hexfloat<<expected[i]<<" actual="<<actual[i]<<'\n';throw std::runtime_error("Random texel mismatch");}
  compared+=expected.size();out<<"UINT64_C(0x"<<std::hex<<edge_compensation_random_fixture::hash(expected)<<"),\n";
 }}out<<"};}\n";std::ofstream file(argv[2]);file<<out.str();file.close();if(!file)throw std::runtime_error("Golden write failed");std::cout<<"random_texels="<<compared<<" bit_mismatches=0\n";
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
