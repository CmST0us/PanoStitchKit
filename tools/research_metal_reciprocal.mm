// Arithmetic compatibility data generator. Uses system Metal only; no DJI code.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <filesystem>
int main(int argc,char** argv) {
    if(argc!=3){std::fprintf(stderr,"Usage: research_metal_reciprocal mantissa|scales new_output.bin\n");return 1;}
    if(std::filesystem::exists(argv[2])){std::fprintf(stderr,"Output exists\n");return 1;}
    std::vector<std::uint32_t> input;
    if(std::strcmp(argv[1],"mantissa")==0){input.resize(1u<<23);for(unsigned i=0;i<input.size();++i)input[i]=0x3f800000u+i;}
    else if(std::strcmp(argv[1],"scales")==0){
        for(unsigned sign=0;sign<2;++sign)for(unsigned exponent=2;exponent<253;++exponent)for(unsigned i=0;i<1024;++i)
            input.push_back((sign<<31)|(exponent<<23)|((i*8191u)&0x7fffffu));
    }else {std::fprintf(stderr,"Unknown mode\n");return 1;}
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();
        if(!device){std::fprintf(stderr,"Metal unavailable\n");return 1;}
        auto queue=[device newCommandQueue];NSError* error=nil;
        auto options=[MTLCompileOptions new];options.languageVersion=MTLLanguageVersion2_2;
        auto library=[device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;kernel void reciprocal(device float* out [[buffer(0)]],device const uint* in [[buffer(1)]],uint i [[thread_position_in_grid]]){out[i]=1.0f/as_type<float>(in[i]);}" options:options error:&error];
        if(!library){std::fprintf(stderr,"%s\n",error.description.UTF8String);return 1;}
        auto pipeline=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"reciprocal"] error:&error];
        auto buffer=[device newBufferWithLength:input.size()*4 options:MTLResourceStorageModeShared];
        auto source=[device newBufferWithBytes:input.data() length:input.size()*4 options:MTLResourceStorageModeShared];
        if(!queue || !pipeline || !buffer || !source){std::fprintf(stderr,"Metal allocation failed\n");return 1;}
        auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];[encoder setBuffer:buffer offset:0 atIndex:0];
        [encoder setBuffer:source offset:0 atIndex:1];
        [encoder dispatchThreads:MTLSizeMake(input.size(),1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [encoder endEncoding];[command commit];[command waitUntilCompleted];
        if(command.status!=MTLCommandBufferStatusCompleted){std::fprintf(stderr,"Metal execution failed\n");return 1;}
        FILE* output=std::fopen(argv[2],"wb");if(!output){std::perror(argv[2]);return 1;}
        // Little-endian input/output uint32 pairs on the supported Apple host.
        const auto* values=static_cast<const std::uint32_t*>(buffer.contents);
        for(unsigned i=0;i<input.size();++i){std::fwrite(&input[i],4,1,output);std::fwrite(values+i,4,1,output);}
        std::fprintf(stderr,"device=%s samples=%zu\n",device.name.UTF8String,input.size());
        const bool failed=std::ferror(output)!=0;const int closed=std::fclose(output);
        return failed || closed?1:0;
    }
}
