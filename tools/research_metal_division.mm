// Pure arithmetic probe: float numerator/denominator pairs -> fourteen candidates.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>
int main(int argc,char** argv) {
    if(argc!=3 || std::filesystem::exists(argv[2])) {
        std::fprintf(stderr,"Usage: research_metal_division input-pairs.f32le NEW-output.f32le\n");return 1;
    }
    std::ifstream input(argv[1],std::ios::binary|std::ios::ate);
    if(!input || input.tellg()<=0 || input.tellg()%8) return 1;
    std::vector<float> pairs(static_cast<size_t>(input.tellg())/4);
    input.seekg(0);input.read(reinterpret_cast<char*>(pairs.data()),pairs.size()*4);
    if(!input) return 1;
    const size_t count=pairs.size()/2;
    std::vector<float> result(count*14);
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();if(!device)return 1;
        auto queue=[device newCommandQueue];
        auto source=[device newBufferWithBytes:pairs.data() length:pairs.size()*4 options:MTLResourceStorageModeShared];
        auto destination=[device newBufferWithLength:count*7*4 options:MTLResourceStorageModeShared];
        auto reciprocals=[device newBufferWithLength:count*3*4 options:MTLResourceStorageModeShared];
        if(!queue || !source || !destination || !reciprocals)return 1;
        for(unsigned fast=0;fast<2;++fast) {
            NSError* error=nil;
            auto options=[MTLCompileOptions new];options.languageVersion=MTLLanguageVersion2_2;
            options.fastMathEnabled=fast;
            auto library=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void divide(device const float2* input [[buffer(0)]], device float* output [[buffer(1)]], uint i [[thread_position_in_grid]]) {float n=input[i].x,d=input[i].y;float r=fast::divide(1.0f,d);float q=n*r;output[i*7]=n/d;output[i*7+1]=fast::divide(n,d);output[i*7+2]=precise::divide(n,d);output[i*7+3]=fma(fma(-q,d,n),r,q);}\nkernel void reciprocal(device const float2* input [[buffer(0)]],device float* output [[buffer(1)]],uint i [[thread_position_in_grid]]) {float d=input[i].y;output[i*3]=1.0f/d;output[i*3+1]=fast::divide(1.0f,d);output[i*3+2]=precise::divide(1.0f,d);}\nkernel void multiply(device const float2* input [[buffer(0)]],device float* output [[buffer(1)]],device const float* reciprocal [[buffer(2)]],uint i [[thread_position_in_grid]]) {for(uint j=0;j<3;++j)output[i*7+4+j]=input[i].x*reciprocal[i*3+j];}" options:options error:&error];
            if(!library){std::fprintf(stderr,"%s\n",error.description.UTF8String);return 1;}
            auto pipeline=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"divide"] error:&error];
            if(!pipeline)return 1;
            auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];[encoder setBuffer:source offset:0 atIndex:0];
            [encoder setBuffer:destination offset:0 atIndex:1];
            [encoder dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [encoder endEncoding];
            // Separate encoders and device memory force float32 reciprocal
            // materialization; the compiler cannot fold back into n/d.
            for(unsigned stage=0;stage<2;++stage) {
                auto stagePipeline=[device newComputePipelineStateWithFunction:[library newFunctionWithName:stage?@"multiply":@"reciprocal"] error:&error];
                if(!stagePipeline)return 1;
                auto stageEncoder=[command computeCommandEncoder];
                [stageEncoder setComputePipelineState:stagePipeline];
                [stageEncoder setBuffer:source offset:0 atIndex:0];
                [stageEncoder setBuffer:stage?destination:reciprocals offset:0 atIndex:1];
                if(stage)[stageEncoder setBuffer:reciprocals offset:0 atIndex:2];
                [stageEncoder dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [stageEncoder endEncoding];
            }
            [command commit];[command waitUntilCompleted];
            if(command.status!=MTLCommandBufferStatusCompleted)return 1;
            const float* values=static_cast<const float*>(destination.contents);
            for(size_t i=0;i<count;++i)for(unsigned j=0;j<7;++j)result[i*14+fast*7+j]=values[i*7+j];
        }
        std::ofstream output(argv[2],std::ios::binary);output.write(reinterpret_cast<const char*>(result.data()),result.size()*4);
        std::fprintf(stderr,"device=%s pairs=%zu candidates=14\n",device.name.UTF8String,count);
        return output?0:1;
    }
}
