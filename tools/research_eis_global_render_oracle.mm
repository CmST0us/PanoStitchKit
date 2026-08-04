#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

// 该探针只用于核对 DJI Studio 1.1.45 的 rect.eisCylinderRotate 光栅方向。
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
        id<MTLFunction> fragment = [library
            newFunctionWithName:@"rectEisCylinderRotate16UISamplingShader"];
        MTLRenderPipelineDescriptor* pipeline_desc =
            [[MTLRenderPipelineDescriptor alloc] init];
        pipeline_desc.vertexFunction = vertex;
        pipeline_desc.fragmentFunction = fragment;
        pipeline_desc.colorAttachments[0].pixelFormat =
            MTLPixelFormatRGBA16Uint;
        id<MTLRenderPipelineState> pipeline =
            [device newRenderPipelineStateWithDescriptor:pipeline_desc
                                                   error:&error];
        if (pipeline == nil) {
            std::cerr << "创建 pipeline 失败: "
                      << error.localizedDescription.UTF8String << '\n';
            return 1;
        }

        constexpr std::size_t width = 4;
        constexpr std::size_t height = 2;
        std::vector<Vertex> vertices;
        std::vector<Uv> uvs;
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const float u = static_cast<float>(x) /
                    static_cast<float>(width - 1U);
                const float v = static_cast<float>(y) /
                    static_cast<float>(height - 1U);
                vertices.push_back(
                    {2.0F * u - 1.0F, 2.0F * v - 1.0F, 0.0F, 1.0F});
                uvs.push_back({u, v});
            }
        }
        const std::array<std::uint32_t, 8> indices{{0, 4, 1, 5, 2, 6, 3, 7}};

        std::array<std::uint16_t, width * height * 4U> source{};
        for (std::size_t y = 0; y < height; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                const std::size_t base = 4U * (y * width + x);
                source[base] = static_cast<std::uint16_t>(1000U + y * 100U + x);
                source[base + 1U] = static_cast<std::uint16_t>(2000U + y * 100U + x);
                source[base + 2U] = static_cast<std::uint16_t>(3000U + y * 100U + x);
                source[base + 3U] = 65535U;
            }
        }

        MTLTextureDescriptor* input_desc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Uint
                                         width:width
                                        height:height
                                     mipmapped:NO];
        input_desc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> input = [device newTextureWithDescriptor:input_desc];
        [input replaceRegion:MTLRegionMake2D(0, 0, width, height)
                 mipmapLevel:0
                   withBytes:source.data()
                 bytesPerRow:width * 8U];

        MTLTextureDescriptor* output_desc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Uint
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

        std::array<std::uint16_t, width * height * 4U> result{};
        [output getBytes:result.data()
              bytesPerRow:width * 8U
                fromRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0];
        for (std::size_t y = 0; y < height; ++y) {
            std::cout << "row " << y << ':';
            for (std::size_t x = 0; x < width; ++x) {
                std::cout << ' ' << result[4U * (y * width + x)];
            }
            std::cout << '\n';
        }
    }
    return 0;
}
