#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include "panostitchkit/metal_gpu.hpp"

// Pinned 1.2.11 global vertex with a diagnostic source fragment.
// Reports raster UVs, not original fragment colors or full pipeline parity.
// 它直接加载产品 pano.metallib，不参与 SDK 正式运行时。
namespace {

struct Vertex {
    float x;
    float y;
    float z;
    float w;
};

struct Uv {
    float u;
    float v;
};

// Metal float3x3 的每一列按 16 字节对齐，总长固定 48 字节。
struct Matrix3x3Metal {
    std::array<float, 4> column0{{1.0F, 0.0F, 0.0F, 0.0F}};
    std::array<float, 4> column1{{0.0F, 1.0F, 0.0F, 0.0F}};
    std::array<float, 4> column2{{0.0F, 0.0F, 1.0F, 0.0F}};
};

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if(argc<2)return 2;
        std::ifstream f(argv[1],std::ios::binary);std::vector<char> data{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(data.data(),CC_LONG(data.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);if(sha.str()!="910f58b8b9c1c207125c2cefd1e845d3f0460eee8f7203647eb7adba1988d25f")return 3;
        const char* default_path =
            "/Applications/DJI Studio.app/Contents/Resources/Media/"
            "pano.metallib";
        NSString* path = [NSString
            stringWithUTF8String:argc > 1 ? argv[1] : default_path];
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError* error = nil;
        id<MTLLibrary> library = [device
            newLibraryWithURL:[NSURL fileURLWithPath:path]
                         error:&error];
        if (library == nil) {
            std::cerr << "加载 metallib 失败: "
                      << error.localizedDescription.UTF8String << '\n';
            return 1;
        }
        id<MTLFunction> vertex =
            [library newFunctionWithName:@"rectEisCylinderRotateVertexShader"];
        NSString* shader=@"#include <metal_stdlib>\nusing namespace metal; struct Raster {float4 clipSpacePosition [[position]];float3 modelPosition;float2 texCoordinate00;float2 texCoordinate01;float2 texCoordinate02;};fragment float4 inspect_uv(Raster in [[stage_in]]){return float4(in.texCoordinate00,0,1);}";
        auto diagnostic=[device newLibraryWithSource:shader options:nil error:&error];
        id<MTLFunction> fragment=[diagnostic newFunctionWithName:@"inspect_uv"];
        MTLRenderPipelineDescriptor* pipeline_desc =
            [[MTLRenderPipelineDescriptor alloc] init];
        pipeline_desc.vertexFunction = vertex;
        pipeline_desc.fragmentFunction = fragment;
        pipeline_desc.colorAttachments[0].pixelFormat =
            MTLPixelFormatRGBA32Float;
        id<MTLRenderPipelineState> pipeline =
            [device newRenderPipelineStateWithDescriptor:pipeline_desc
                                                   error:&error];
        if (pipeline == nil) {
            std::cerr << "创建 pipeline 失败: "
                      << error.localizedDescription.UTF8String << '\n';
            return 1;
        }

        const std::size_t width = argc>3?std::stoul(argv[3]):512;
        const std::size_t height = width/2;
        std::vector<Vertex> vertices;
        std::vector<Uv> uvs;
        for (std::size_t y = 0; y < 2; ++y) {
            for (std::size_t x = 0; x < 2; ++x) {
                const float u = static_cast<float>(x) /
                    1.0F;
                const float v = static_cast<float>(y) /
                    1.0F;
                vertices.push_back(
                    {2.0F * u - 1.0F, 2.0F * v - 1.0F, 0.0F, 1.0F});
                uvs.push_back({u, v});
            }
        }
        const std::array<std::uint32_t, 4> indices{{0, 2, 1, 3}};

        std::vector<float> source(width * height * 4U);
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t base = 4U * (y * width + x);
                for(unsigned c=0;c<3;++c)source[base+c]=panostitchkit::encodeIeee754Binary16(float((x/7+y/3+c*31)%256)/255.f);
                source[base+3]=0x3c00;
            }
        }

        MTLTextureDescriptor* input_desc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                         width:width
                                        height:height
                                     mipmapped:NO];
        input_desc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> input = [device newTextureWithDescriptor:input_desc];
        [input replaceRegion:MTLRegionMake2D(0, 0, width, height)
                 mipmapLevel:0
                   withBytes:source.data()
                 bytesPerRow:width * 16U];

        MTLTextureDescriptor* output_desc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                         width:width
                                        height:height
                                     mipmapped:NO];
        output_desc.usage = MTLTextureUsageRenderTarget;
        output_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> output = [device newTextureWithDescriptor:output_desc];

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> command = [queue commandBuffer];
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = output;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> encoder =
            [command renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:pipeline];
        [encoder setVertexBytes:vertices.data()
                         length:vertices.size() * sizeof(Vertex)
                        atIndex:0];
        [encoder setVertexBytes:uvs.data()
                         length:uvs.size() * sizeof(Uv)
                        atIndex:1];
        Matrix3x3Metal matrix{};
        // 第二个参数用于实机 OSV frame 0 的非单位阵差分探针。CPU API 接受
        // row-major；这里按 Metal float3x3 ABI 转成三个 16 字节对齐的列。
        if (argc > 2 && std::string(argv[2]) == "--osv-frame0") {
            matrix.column0 = {{0.995196784359F,
                               0.063764090487F,
                              -0.074279883996F,
                               0.0F}};
            matrix.column1 = {{-0.057576006599F,
                                0.994912907697F,
                                0.082663834673F,
                                0.0F}};
            matrix.column2 = {{ 0.079172999604F,
                               -0.077990043358F,
                                0.993805408151F,
                                0.0F}};
        }
        const std::array<float, 2> size{{static_cast<float>(width),
                                         static_cast<float>(height)}};
        [encoder setFragmentTexture:input atIndex:0];
        [encoder setFragmentBytes:&matrix length:sizeof(matrix) atIndex:0];
        [encoder setFragmentBytes:size.data() length:sizeof(size) atIndex:1];
        [encoder setFragmentBytes:size.data() length:sizeof(size) atIndex:2];
        id<MTLBuffer> index_buffer = [device
            newBufferWithBytes:indices.data()
                          length:sizeof(indices)
                         options:MTLResourceStorageModeShared];
        [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip
                            indexCount:indices.size()
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:index_buffer
                     indexBufferOffset:0];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.error != nil) {
            std::cerr << "GPU 执行失败: "
                      << command.error.localizedDescription.UTF8String << '\n';
            return 1;
        }

        std::vector<float> result(width * height * 4U);
        [output getBytes:result.data()
              bytesPerRow:width * 16U
                fromRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0];
        for(unsigned y:{0U,1U,957U,1919U})for(unsigned x:{0U,1U,839U,2012U,3839U}){if(x>=width||y>=height)continue;std::cout<<x<<","<<y<<" "<<std::hexfloat<<result[(y*width+x)*4]<<" "<<result[(y*width+x)*4+1]<<" analytic="<<(float(x)+.5f)/float(width)<<" "<<1.f-(float(y)+.5f)/float(height)<<" fma="<<std::fma(float(x),1.f/float(width),.5f/float(width))<<" "<<std::fma(float(y),-1.f/float(height),1.f-.5f/float(height))<<std::defaultfloat<<"\n";}
        return 0;
    }
}
