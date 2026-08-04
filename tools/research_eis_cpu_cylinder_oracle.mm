#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

// 直接运行 DJI Studio 1.1.45 pano.metallib 的 eisCpuCylinder 16UI
// vertex/fragment，用于固定纹理顺序、texCoord02 方向、seam V 映射和 ushort
// 舍入。它只是研究 oracle，不是 SDK 运行时依赖。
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

struct EffectControl {
    std::int32_t texture_height;
    std::int32_t padding;
};

template <std::size_t Width, std::size_t Height>
id<MTLTexture> makeTexture(id<MTLDevice> device, std::uint16_t base) {
    std::array<std::uint16_t, Width * Height * 4U> pixels{};
    for (std::size_t y = 0U; y < Height; ++y) {
        for (std::size_t x = 0U; x < Width; ++x) {
            const std::uint16_t value = static_cast<std::uint16_t>(
                base + 100U * y + x);
            const std::size_t index = 4U * (y * Width + x);
            pixels[index] = value;
            pixels[index + 1U] = static_cast<std::uint16_t>(value + 10U);
            pixels[index + 2U] = static_cast<std::uint16_t>(value + 20U);
            pixels[index + 3U] = 65535U;
        }
    }
    MTLTextureDescriptor* descriptor = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Uint
                                     width:Width
                                    height:Height
                                 mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    [texture replaceRegion:MTLRegionMake2D(0, 0, Width, Height)
              mipmapLevel:0
                withBytes:pixels.data()
              bytesPerRow:Width * 8U];
    return texture;
}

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
            [library newFunctionWithName:@"rectEisCpuCylinderVertexShader"];
        id<MTLFunction> fragment = [library
            newFunctionWithName:@"rectEisCpuCylinder16UISamplingShader"];
        MTLRenderPipelineDescriptor* pipeline_descriptor =
            [[MTLRenderPipelineDescriptor alloc] init];
        pipeline_descriptor.vertexFunction = vertex;
        pipeline_descriptor.fragmentFunction = fragment;
        pipeline_descriptor.colorAttachments[0].pixelFormat =
            MTLPixelFormatRGBA16Uint;
        id<MTLRenderPipelineState> pipeline = [device
            newRenderPipelineStateWithDescriptor:pipeline_descriptor
                                           error:&error];
        if (pipeline == nil) {
            std::cerr << "创建 cylinder pipeline 失败: "
                      << error.localizedDescription.UTF8String << '\n';
            return 1;
        }

        constexpr std::size_t width = 4U;
        constexpr std::size_t height = 4U;
        std::vector<Vertex> vertices;
        std::vector<Uv> texcoord00;
        std::vector<Uv> texcoord01;
        std::vector<Uv> texcoord02;
        for (std::size_t y = 0U; y < height; ++y) {
            const float fy = static_cast<float>(y) /
                             static_cast<float>(height - 1U);
            for (std::size_t x = 0U; x < width; ++x) {
                const float fx = static_cast<float>(x) /
                                 static_cast<float>(width - 1U);
                vertices.push_back(
                    {2.0F * fx - 1.0F, 1.0F - 2.0F * fy, 0.0F, 1.0F});
                texcoord00.push_back({fx, fy});
                texcoord01.push_back({1.0F - fx, 1.0F - fy});
                // initCylinderWithCpuGrid 的真实第三套纹理坐标：framebuffer
                // 顶行是 v=0、底行是 v=1，不能在 Host 侧额外翻转。
                texcoord02.push_back({fx, fy});
            }
        }
        std::vector<std::uint32_t> indices;
        for (std::size_t y = 0U; y + 1U < height; ++y) {
            if (y != 0U) {
                indices.push_back(static_cast<std::uint32_t>(
                    (y + 1U) * width - 1U));
                indices.push_back(static_cast<std::uint32_t>(y * width));
            }
            for (std::size_t x = 0U; x < width; ++x) {
                indices.push_back(static_cast<std::uint32_t>(y * width + x));
                indices.push_back(static_cast<std::uint32_t>(
                    (y + 1U) * width + x));
            }
        }

        id<MTLTexture> texture0 = makeTexture<width, height>(device, 1000U);
        id<MTLTexture> texture1 = makeTexture<width, height>(device, 2000U);
        id<MTLTexture> seam = makeTexture<width, 2U>(device, 3000U);
        MTLTextureDescriptor* output_descriptor = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Uint
                                         width:width
                                        height:height
                                     mipmapped:NO];
        output_descriptor.usage = MTLTextureUsageRenderTarget;
        output_descriptor.storageMode = MTLStorageModeShared;
        id<MTLTexture> output =
            [device newTextureWithDescriptor:output_descriptor];

        id<MTLCommandBuffer> command = [[device newCommandQueue] commandBuffer];
        MTLRenderPassDescriptor* pass =
            [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = output;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> encoder =
            [command renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:pipeline];
        [encoder setVertexBytes:vertices.data()
                         length:vertices.size() * sizeof(Vertex)
                        atIndex:0];
        [encoder setVertexBytes:texcoord00.data()
                         length:texcoord00.size() * sizeof(Uv)
                        atIndex:1];
        [encoder setVertexBytes:texcoord01.data()
                         length:texcoord01.size() * sizeof(Uv)
                        atIndex:2];
        [encoder setVertexBytes:texcoord02.data()
                         length:texcoord02.size() * sizeof(Uv)
                        atIndex:3];
        [encoder setFragmentTexture:texture0 atIndex:0];
        [encoder setFragmentTexture:texture1 atIndex:1];
        [encoder setFragmentTexture:seam atIndex:2];
        EffectControl control{4, 0};
        float stitch_width = 0.5F;
        std::int32_t zero = 0;
        [encoder setFragmentBytes:&control length:sizeof(control) atIndex:0];
        [encoder setFragmentBytes:&stitch_width
                           length:sizeof(stitch_width)
                          atIndex:1];
        for (NSUInteger index = 2U; index <= 9U; ++index) {
            [encoder setFragmentBytes:&zero length:sizeof(zero) atIndex:index];
        }
        id<MTLBuffer> index_buffer = [device
            newBufferWithBytes:indices.data()
                          length:indices.size() * sizeof(std::uint32_t)
                         options:MTLResourceStorageModeShared];
        [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip
                            indexCount:indices.size()
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:index_buffer
                     indexBufferOffset:0U];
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
        for (std::size_t y = 0U; y < height; ++y) {
            std::cout << "row " << y << ':';
            for (std::size_t x = 0U; x < width; ++x) {
                std::cout << ' ' << result[4U * (y * width + x)];
            }
            std::cout << '\n';
        }
    }
    return 0;
}
