#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <algorithm>
#include <cmath>
#include <cstring>
namespace panostitchkit {
namespace {
constexpr const char* source =
#include "pis_flow_ai_temporal_metal.inc"
;
Status failure(const char* message) { return Status::error(ErrorCode::unsupported,message); }
Image copyImage(ConstImageView input) {
    Image out; out.width=input.width;out.height=input.height;out.format=input.format;
    out.row_stride=input.width*4;out.pixels.resize(out.row_stride*out.height);
    for(std::size_t y=0;y<input.height;++y)std::memcpy(out.pixels.data()+y*out.row_stride,input.data+y*input.row_stride,out.row_stride);
    return out;
}
struct Textures {
    id<MTLTexture> items[8]{};
    ~Textures(){for(auto t:items)[t release];}
};
}
struct DjiAiFusedTemporalFilter::Impl {
    id<MTLDevice> device=nil;
    id<MTLCommandQueue> queue=nil;
    id<MTLComputePipelineState> motion=nil,ema=nil;
    Image first,second;
    FlowField previous;
    std::size_t frames=0;
    ~Impl(){[ema release];[motion release];[queue release];[device release];}
};
Result<std::vector<float>> packDjiAiCoreMlInput(ConstImageView input) {
    if(!input.validate()||input.width!=960||input.height!=96||
       (input.format!=PixelFormat::rgba8&&input.format!=PixelFormat::bgra8))
        return Status::error(ErrorCode::invalid_argument,"Model packing requires a 960x96 RGBA8/BGRA8 image");
    @autoreleasepool {
        auto device=[MTLCreateSystemDefaultDevice() autorelease];if(!device)return failure("Metal unavailable");
        auto queue=[[device newCommandQueue]autorelease];NSError*error=nil;
        auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
        auto library=[[device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error]autorelease];if(!library)return failure("Packing kernel compilation failed");
        auto function=[[library newFunctionWithName:@"pano_ai_pack"]autorelease];auto pipeline=[[device newComputePipelineStateWithFunction:function error:&error]autorelease];if(!queue||!pipeline)return failure("Packing pipeline unavailable");
        auto descriptor=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:input.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm width:960 height:96 mipmapped:NO];descriptor.storageMode=MTLStorageModeShared;descriptor.usage=MTLTextureUsageShaderRead;
        auto texture=[[device newTextureWithDescriptor:descriptor]autorelease];
        std::vector<float> output(960*96*3);auto buffer=[[device newBufferWithLength:output.size()*sizeof(float) options:MTLResourceStorageModeShared]autorelease];if(!texture||!buffer)return failure("Packing allocation failed");
        [texture replaceRegion:MTLRegionMake2D(0,0,960,96) mipmapLevel:0 withBytes:input.data bytesPerRow:input.row_stride];
        auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];if(!command||!encoder)return failure("Packing command failed");
        [encoder setComputePipelineState:pipeline];[encoder setTexture:texture atIndex:0];[encoder setBuffer:buffer offset:0 atIndex:2];[encoder dispatchThreads:MTLSizeMake(960,96,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[encoder endEncoding];[command commit];[command waitUntilCompleted];if(command.status!=MTLCommandBufferStatusCompleted)return failure("Packing execution failed");
        std::memcpy(output.data(),buffer.contents,output.size()*sizeof(float));return output;
    }
}
Result<FlowField> resizeDjiAiFlow(const FlowField& flow,std::size_t w,std::size_t h,float sx,float sy) {
    const auto status=flow.validate();if(!status)return status;
    if(!w||!h||w>16384||h>16384||flow.width>16384||flow.height>16384||!std::isfinite(sx)||!std::isfinite(sy))
        return Status::error(ErrorCode::invalid_argument,"Invalid flow resize dimensions or scale");
    for(std::size_t y=0;y<flow.height;++y)for(std::size_t x=0;x<flow.width*2;++x)
        if(!std::isfinite(flow.values[y*flow.row_stride+x]))return Status::error(ErrorCode::invalid_argument,"Nonfinite resize input");
    @autoreleasepool {
        auto device=[MTLCreateSystemDefaultDevice() autorelease];if(!device)return failure("Metal unavailable");
        auto queue=[[device newCommandQueue] autorelease];NSError*error=nil;
        auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
        auto library=[[device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error]autorelease];if(!library)return failure("Resize kernel compilation failed");
        auto function=[[library newFunctionWithName:@"pano_ai_resize"]autorelease];auto pipeline=[[device newComputePipelineStateWithFunction:function error:&error]autorelease];if(!queue||!pipeline)return failure("Resize pipeline unavailable");
        Textures textures;
        for(unsigned i=0;i<2;++i){auto descriptor=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:i?w:flow.width height:i?h:flow.height mipmapped:NO];descriptor.storageMode=MTLStorageModeShared;descriptor.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;textures.items[i]=[device newTextureWithDescriptor:descriptor];if(!textures.items[i])return failure("Resize texture allocation failed");}
        std::vector<float> input(flow.width*flow.height*4,0),output(w*h*4);
        for(std::size_t y=0;y<flow.height;++y)for(std::size_t x=0;x<flow.width;++x)for(unsigned c=0;c<2;++c)input[(y*flow.width+x)*4+c]=flow.values[y*flow.row_stride+x*2+c];
        [textures.items[0] replaceRegion:MTLRegionMake2D(0,0,flow.width,flow.height) mipmapLevel:0 withBytes:input.data() bytesPerRow:flow.width*16];
        auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];if(!command||!encoder)return failure("Resize command failed");
        [encoder setComputePipelineState:pipeline];[encoder setTexture:textures.items[0] atIndex:0];[encoder setTexture:textures.items[1] atIndex:1];[encoder setBytes:&sx length:4 atIndex:0];[encoder setBytes:&sy length:4 atIndex:1];[encoder dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[encoder endEncoding];[command commit];[command waitUntilCompleted];if(command.status!=MTLCommandBufferStatusCompleted)return failure("Resize execution failed");
        [textures.items[1] getBytes:output.data() bytesPerRow:w*16 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
        FlowField result;result.width=w;result.height=h;result.row_stride=w*2;result.values.resize(w*h*2);
        for(std::size_t i=0;i<w*h;++i)for(unsigned c=0;c<2;++c){float value=output[i*4+c];if(!std::isfinite(value))return Status::error(ErrorCode::invalid_format,"Nonfinite resize output");result.values[i*2+c]=value;}return result;
    }
}
Result<FlowField> finishDjiAiFusedFlow(const FlowField& flow) {
    const auto status=flow.validate();
    if (!status) return status;
    // Native reflect101 in edgeProcess assumes at least three rows.
    if (flow.width<10 || flow.height<3 || flow.width>16384 || flow.height>16384)
        return Status::error(ErrorCode::invalid_argument,"AI postprocessing requires width >=10, height >=3, dimensions <=16384");
    for (std::size_t y=0;y<flow.height;++y) for(std::size_t x=0;x<flow.width*2;++x)
        if(!std::isfinite(flow.values[y*flow.row_stride+x]))
            return Status::error(ErrorCode::invalid_argument,"Nonfinite postprocessing input");
    @autoreleasepool {
        id<MTLDevice> device=[MTLCreateSystemDefaultDevice() autorelease];
        if(!device) return failure("Metal device unavailable");
        id<MTLCommandQueue> queue=[[device newCommandQueue] autorelease];
        float weights[25];std::fill_n(weights,25,0.04f);
        auto box=[[[MPSImageConvolution alloc] initWithDevice:device kernelWidth:5 kernelHeight:5 weights:weights] autorelease];
        box.edgeMode=MPSImageEdgeModeClamp;
        const auto w=flow.width,h=flow.height;
        Textures textures;
        auto descriptor=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:w height:h mipmapped:NO];
        descriptor.storageMode=MTLStorageModeShared;descriptor.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
        for(unsigned i=0;i<2;++i) textures.items[i]=[device newTextureWithDescriptor:descriptor];
        if(!queue||!box||!textures.items[0]||!textures.items[1]) return failure("Postprocessing allocation failed");
        std::vector<float> rgba(w*h*4,0);
        for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x)for(unsigned c=0;c<2;++c)
            rgba[(y*w+x)*4+c]=flow.values[y*flow.row_stride+x*2+c];
        [textures.items[0] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:w*16];
        auto command=[queue commandBuffer];if(!command)return failure("Postprocessing command creation failed");
        [box encodeToCommandBuffer:command sourceTexture:textures.items[0] destinationTexture:textures.items[1]];
        [command commit];[command waitUntilCompleted];
        if(command.status!=MTLCommandBufferStatusCompleted)return failure("Postprocessing GPU execution failed");
        [textures.items[1] getBytes:rgba.data() bytesPerRow:w*16 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
        FlowField filtered;filtered.width=w;filtered.height=h;filtered.row_stride=w*2;filtered.values.resize(w*h*2);
        for(std::size_t i=0;i<w*h;++i)for(unsigned c=0;c<2;++c) {
            const float value=rgba[i*4+c];
            if(!std::isfinite(value))return Status::error(ErrorCode::invalid_format,"Postprocessing output is nonfinite");
            filtered.values[i*2+c]=value;
        }
        return processDjiPisFlowAiWrapEdges(filtered.view());
    }
}
DjiAiFusedTemporalFilter::DjiAiFusedTemporalFilter()=default;
DjiAiFusedTemporalFilter::~DjiAiFusedTemporalFilter()=default;
void DjiAiFusedTemporalFilter::reset() noexcept {impl_.reset();}
std::size_t DjiAiFusedTemporalFilter::frameCount() const noexcept {return impl_?impl_->frames:0;}
Result<FlowField> DjiAiFusedTemporalFilter::process(ConstImageView first,ConstImageView second,const FlowField& fused) {
    if(!first.validate()||!second.validate()||!fused.validate() ||
       (first.format!=PixelFormat::rgba8&&first.format!=PixelFormat::bgra8)||second.format!=first.format||
       first.width!=second.width||first.height!=second.height||first.width!=fused.width||first.height!=fused.height||
       first.width>16384||first.height>16384)
        return Status::error(ErrorCode::invalid_argument,"Temporal images/flow must have equal supported dimensions and RGBA8/BGRA8 format");
    for(std::size_t y=0;y<fused.height;++y)for(std::size_t x=0;x<fused.width*2;++x)
        if(!std::isfinite(fused.values[y*fused.row_stride+x]))return Status::error(ErrorCode::invalid_argument,"Nonfinite temporal input");
    if(impl_&&impl_->frames&&(impl_->first.width!=first.width||impl_->first.height!=first.height||impl_->first.format!=first.format))
        return Status::error(ErrorCode::invalid_argument,"Temporal clip geometry/format changed; reset required");
    @autoreleasepool {
        if(!impl_) {
            auto next=std::make_unique<Impl>();next->device=MTLCreateSystemDefaultDevice();
            if(!next->device)return failure("Metal device unavailable");
            next->queue=[next->device newCommandQueue];
            MTLCompileOptions* options=[[[MTLCompileOptions alloc]init]autorelease];
            options.languageVersion=MTLLanguageVersion2_2;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0, *)) options.mathMode=MTLMathModeFast;
            else
#endif
            {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                options.fastMathEnabled=YES;
#pragma clang diagnostic pop
            }
            NSError* error=nil;
            id<MTLLibrary> library=[next->device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
            if(!library)return failure("Cannot compile local temporal kernels");
            id<MTLFunction> motion=[library newFunctionWithName:@"pano_ai_motion"],ema=[library newFunctionWithName:@"pano_ai_fused_ema"];
            next->motion=[next->device newComputePipelineStateWithFunction:motion error:&error];
            next->ema=[next->device newComputePipelineStateWithFunction:ema error:&error];
            [motion release];[ema release];[library release];
            if(!next->queue||!next->motion||!next->ema)return failure("Cannot initialize temporal pipelines");
            impl_=std::move(next);
        }
        auto& state=*impl_;const std::size_t w=first.width,h=first.height;
        // Allocate all CPU results before committing GPU work. State advances only on success.
        Image next_first=copyImage(first),next_second=copyImage(second);
        FlowField output;output.width=w;output.height=h;output.row_stride=w*2;output.values.resize(w*h*2);
        // calcFlow 0x4ca74..0x4cab0 seeds history and branches past both kernels.
        if (!state.frames) {
            for (std::size_t y=0; y<h; ++y)
                std::copy_n(fused.values.data()+y*fused.row_stride,w*2,output.values.data()+y*w*2);
            state.previous=output;
            state.first=std::move(next_first);state.second=std::move(next_second);++state.frames;
            return output;
        }
        std::vector<float> rgba(w*h*4,0),previous(w*h*4,0);
        for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w;++x)for(std::size_t c=0;c<2;++c){
            rgba[(y*w+x)*4+c]=fused.values[y*fused.row_stride+x*2+c];
            previous[(y*w+x)*4+c]=state.frames?state.previous.values[(y*w+x)*2+c]:rgba[(y*w+x)*4+c];
        }
        Textures textures;
        for(int i=0;i<8;++i){
            MTLPixelFormat format=i<4?(first.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm):(i<6?MTLPixelFormatR32Float:MTLPixelFormatRGBA32Float);
            auto descriptor=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
            descriptor.storageMode=MTLStorageModeShared;descriptor.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
            textures.items[i]=[state.device newTextureWithDescriptor:descriptor];
            if(!textures.items[i])return failure("Temporal texture allocation failed");
        }
        ConstImageView views[]={first,second,state.frames?state.first.view():first,state.frames?state.second.view():second};
        for(int i=0;i<4;++i)[textures.items[i] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:views[i].data bytesPerRow:views[i].row_stride];
        [textures.items[6] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:previous.data() bytesPerRow:w*16];
        [textures.items[7] replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:w*16];
        auto command=[state.queue commandBuffer];auto encoder=[command computeCommandEncoder];
        if(!command||!encoder)return failure("Temporal command creation failed");
        [encoder setComputePipelineState:state.motion];
        for(int i=0;i<6;++i)[encoder setTexture:textures.items[i] atIndex:i];
        [encoder dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[encoder endEncoding];
        encoder=[command computeCommandEncoder];if(!encoder)return failure("Temporal EMA encoder creation failed");
        [encoder setComputePipelineState:state.ema];
        for(int i=0;i<4;++i)[encoder setTexture:textures.items[i+4] atIndex:i];
        [encoder dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[encoder endEncoding];
        [command commit];[command waitUntilCompleted];if(command.status!=MTLCommandBufferStatusCompleted)return failure("Temporal GPU execution failed");
        [textures.items[7] getBytes:rgba.data() bytesPerRow:w*16 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
        for(std::size_t i=0;i<w*h;++i)for(std::size_t c=0;c<2;++c){
            const float value=rgba[i*4+c];if(!std::isfinite(value))return Status::error(ErrorCode::invalid_format,"Temporal output is nonfinite");
            output.values[i*2+c]=value;
        }
        state.previous=output;state.first=std::move(next_first);state.second=std::move(next_second);++state.frames;
        return output;
    }
}
} // namespace panostitchkit
