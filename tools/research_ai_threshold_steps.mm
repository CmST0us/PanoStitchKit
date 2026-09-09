// Arithmetic compatibility data generator. Uses system Metal only; no DJI code.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include "../tests/ai_warp_fixture.hpp"
#include "../tests/ai_warp_golden.hpp"
int main(int argc,char** argv) {
    if(argc!=2){std::fprintf(stderr,"Usage: research_ai_threshold_steps output.txt\n");return 1;}
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();
        if(!device){std::fprintf(stderr,"Metal unavailable\n");return 1;}
        auto queue=[device newCommandQueue];NSError* error=nil;
        auto options=[MTLCompileOptions new];options.languageVersion=MTLLanguageVersion2_2;
        auto library=[device newLibraryWithSource:@R"METAL(
#include <metal_stdlib>
using namespace metal;
kernel void reciprocal(device float* out [[buffer(0)]],uint x [[thread_position_in_grid]]){
 int top=767-int((x*7)%256),bottom=int((x*3)%256);
 float margin=(float(top-bottom)-45.0f)*0.5f,size=768.0f+1.0e-6f;
 float den=1.0f-(float(top)-margin)/size;
 float first=margin/den+1.0e-6f;
 float second=(size*margin)/(float(bottom)+margin)+1.0e-6f;
 out[x*16]=top-bottom<45?0.0f:min(min(first,second),768.0f);
 out[x*16+1]=margin;out[x*16+2]=den;out[x*16+3]=1.0f/den;
 out[x*16+4]=first;out[x*16+5]=second;out[x*16+6]=1.0f/size;
 out[x*16+7]=float(bottom)+margin;out[x*16+8]=1.0f/(float(bottom)+margin);
 out[x*16+9]=float(top);out[x*16+10]=float(bottom);
}
)METAL" options:options error:&error];
        if(!library){std::fprintf(stderr,"%s\n",error.description.UTF8String);return 1;}
        auto pipeline=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"reciprocal"] error:&error];
        auto buffer=[device newBufferWithLength:960*16*4 options:MTLResourceStorageModeShared];
        if(!queue || !pipeline || !buffer){std::fprintf(stderr,"Metal allocation failed\n");return 1;}
        auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];[encoder setBuffer:buffer offset:0 atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(960,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder endEncoding];[command commit];[command waitUntilCompleted];
        if(command.status!=MTLCommandBufferStatusCompleted){std::fprintf(stderr,"Metal execution failed\n");return 1;}
        const auto* checked=static_cast<const float*>(buffer.contents);
        std::vector<float> final(960);for(unsigned i=0;i<960;++i)final[i]=checked[i*16];
        if(ai_temporal_fixture::hash(final)!=ai_warp_fixture::thresholdHashes[2][0][2]){
            std::fprintf(stderr,"Instrumented threshold final hash differs from native; intermediates invalid\n");return 1;
        }
        FILE* output=std::fopen(argv[1],"w");if(!output){std::perror(argv[1]);return 1;}
        const auto* values=static_cast<const float*>(buffer.contents);
        for(unsigned i=0;i<960;++i){for(unsigned j=0;j<11;++j)std::fprintf(output,"%a%s",values[i*16+j],j==10?"\n":" ");}
        const bool failed=std::ferror(output)!=0;const int closed=std::fclose(output);
        return failed || closed?1:0;
    }
}
