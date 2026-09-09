// Arithmetic compatibility data generator. Uses system Metal only; no DJI code.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
int main(int argc,char** argv) {
    if(argc!=2){std::fprintf(stderr,"Usage: research_metal_integer_reciprocals output.inc\n");return 1;}
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();
        if(!device){std::fprintf(stderr,"Metal unavailable\n");return 1;}
        auto queue=[device newCommandQueue];NSError* error=nil;
        auto options=[MTLCompileOptions new];options.languageVersion=MTLLanguageVersion2_2;
        auto library=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;kernel void reciprocal(device float* out [[buffer(0)]],uint i [[thread_position_in_grid]]){out[i]=1.0f/float(i+1);}" options:options error:&error];
        if(!library){std::fprintf(stderr,"%s\n",error.description.UTF8String);return 1;}
        auto pipeline=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"reciprocal"] error:&error];
        auto buffer=[device newBufferWithLength:16384*4 options:MTLResourceStorageModeShared];
        if(!queue || !pipeline || !buffer){std::fprintf(stderr,"Metal allocation failed\n");return 1;}
        auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];[encoder setBuffer:buffer offset:0 atIndex:0];
        [encoder dispatchThreads:MTLSizeMake(16384,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder endEncoding];[command commit];[command waitUntilCompleted];
        if(command.status!=MTLCommandBufferStatusCompleted){std::fprintf(stderr,"Metal execution failed\n");return 1;}
        FILE* output=std::fopen(argv[1],"w");if(!output){std::perror(argv[1]);return 1;}
        std::fprintf(output,"// Metal 2.2 fast reciprocal for integer denominators 1..16384, %s.\n",device.name.UTF8String);
        const auto* values=static_cast<const float*>(buffer.contents);
        for(unsigned i=0;i<16384;++i){std::uint32_t bits;std::memcpy(&bits,values+i,4);std::fprintf(output,"0x%08xu,%s",bits,i%8==7?"\n":" ");}
        const bool failed=std::ferror(output)!=0;const int closed=std::fclose(output);
        return failed || closed?1:0;
    }
}
