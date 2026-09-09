// Pure mathematical probe for system Metal trigonometric reduction.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <vector>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cmath>
#include <cstdint>
#include <cstring>
int main(int argc,char**argv)try{@autoreleasepool{
 const bool customInput=argc==6&&std::string(argv[4])=="--inputs";
 const bool loadArchive=(argc==4||customInput)&&std::string(argv[2])=="--archive-in";
 if((argc!=2&&argc!=3&&!loadArchive)||std::filesystem::exists(argv[1])||(argc==3&&std::filesystem::exists(argv[2])))throw std::runtime_error("Pass NEW-output.f32le [NEW-native-archive | --archive-in existing-archive [--inputs mathematical-f32le]]");
 std::vector<float> input;
 for(float center:{0.0f,0x1.921fb4p+0f,0x1.921fb4p+1f,0x1.921fb6p+1f,0x1.921fb4p+2f})for(float toward:{-INFINITY,INFINITY}){
  float x=center;for(unsigned i=0;i<256;++i){input.push_back(x);input.push_back(-x);x=std::nextafter(x,toward);}
 }
 std::uint32_t state=0x17283941u;
 for(unsigned i=0;i<1048576;++i){state=state*1664525u+1013904223u;input.push_back(float(int(state>>8)-8388608)*0x1p-20f);}
 if(customInput){
  std::ifstream file(argv[5],std::ios::binary|std::ios::ate);
  if(!file||file.tellg()<=0||file.tellg()%4)throw std::runtime_error("Invalid float32 input file");
  input.resize(static_cast<std::size_t>(file.tellg())/4);file.seekg(0);
  if(!file.read(reinterpret_cast<char*>(input.data()),input.size()*4))throw std::runtime_error("Input read failed");
  for(float value:input)if(!std::isfinite(value))throw std::runtime_error("Nonfinite math input");
 }
 auto device=MTLCreateSystemDefaultDevice();auto queue=[device newCommandQueue];NSError* error=nil;
 auto options=[MTLCompileOptions new];options.languageVersion=MTLLanguageVersion2_2;
 auto library=[device newLibraryWithSource:@R"METAL(
#include <metal_stdlib>
using namespace metal;
kernel void probe(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint i [[thread_position_in_grid]]){
 float x=input[i];float t=x*as_type<float>(0x3ea2f983u);
 output[i*6]=x;output[i*6+1]=fast::sin(x);output[i*6+2]=fast::cos(x);
 output[i*6+3]=sinpi(t);output[i*6+4]=cospi(t);output[i*6+5]=t;
}
)METAL" options:options error:&error];
 if(!library)throw std::runtime_error(error.description.UTF8String);
 auto function=[library newFunctionWithName:@"probe"];
 if(argc==3){
  auto archive=[device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&error];
  auto descriptor=[MTLComputePipelineDescriptor new];descriptor.computeFunction=function;
  if(!archive || ![archive addComputePipelineFunctionsWithDescriptor:descriptor error:&error] ||
     ![archive serializeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]] error:&error])
   throw std::runtime_error(error.description.UTF8String);
 }
 id<MTLComputePipelineState> pipeline=nil;
 if(loadArchive){
  auto archiveDescriptor=[MTLBinaryArchiveDescriptor new];archiveDescriptor.url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[3]]];
  auto archive=[device newBinaryArchiveWithDescriptor:archiveDescriptor error:&error];
  if(!archive)throw std::runtime_error(error.description.UTF8String);
  auto descriptor=[MTLComputePipelineDescriptor new];descriptor.computeFunction=function;descriptor.binaryArchives=@[archive];
  pipeline=[device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&error];
 }else pipeline=[device newComputePipelineStateWithFunction:function error:&error];
 if(!pipeline)throw std::runtime_error(error.description.UTF8String);
 auto source=[device newBufferWithBytes:input.data() length:input.size()*4 options:MTLResourceStorageModeShared];
 auto output=[device newBufferWithLength:input.size()*24 options:MTLResourceStorageModeShared];
 auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];
 [encoder setComputePipelineState:pipeline];[encoder setBuffer:source offset:0 atIndex:0];[encoder setBuffer:output offset:0 atIndex:1];
 [encoder dispatchThreads:MTLSizeMake(input.size(),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[encoder endEncoding];[command commit];[command waitUntilCompleted];
 if(command.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("Execution failed");
 auto values=static_cast<const float*>(output.contents);std::uint64_t ds=0,dc=0;
 for(std::size_t i=0;i<input.size();++i){ds+=std::memcmp(values+i*6+1,values+i*6+3,4)!=0;dc+=std::memcmp(values+i*6+2,values+i*6+4,4)!=0;}
 std::ofstream file(argv[1],std::ios::binary);if(!file.write(reinterpret_cast<const char*>(values),input.size()*24))throw std::runtime_error("Write failed");
 std::cout<<"samples="<<input.size()<<" sin_sinpi_differences="<<ds<<" cos_cospi_differences="<<dc<<'\n';return 0;
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
