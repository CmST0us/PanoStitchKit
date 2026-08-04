// DJI Studio 1.1.45 build 26798 PanoRect Metal shader 黑盒探针。
//
// 该工具不进入正式构建。它直接加载 Studio 的 pano.metallib，以确定 CPU mesh
// 变体的参数索引、三角形插值、mask 通道和采样坐标。
//
// 编译：
//   xcrun clang++ -std=c++17 -fobjc-arc \
//     tools/research_pano_rect_shader_oracle.mm \
//     -framework Foundation -framework Metal -o /tmp/pano_rect_shader_oracle

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr const char* kLibraryPath =
    "/Applications/DJI Studio.app/Contents/Resources/Media/pano.metallib";

struct Float2 {
    float x;
    float y;
};

struct Float4 {
    float x;
    float y;
    float z;
    float w;
};

id<MTLTexture> makeTexture(id<MTLDevice> device,
                           NSUInteger width,
                           NSUInteger height,
                           const std::vector<Float4>& pixels,
                           NSString* label) {
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:
                                  MTLPixelFormatRGBA32Float
                                                       width:width
                                                      height:height
                                                   mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead |
                       MTLTextureUsageRenderTarget;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    texture.label = label;
    if (!pixels.empty()) {
        [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
                   mipmapLevel:0
                     withBytes:pixels.data()
                   bytesPerRow:width * sizeof(Float4)];
    }
    return texture;
}

void printArguments(NSArray<MTLArgument*>* arguments, const char* stage) {
    std::cout << stage << " arguments:\n";
    for (MTLArgument* argument in arguments) {
        std::cout << "  index=" << argument.index
                  << " type=" << argument.type
                  << " access=" << argument.access
                  << " name=" << argument.name.UTF8String;
        if (argument.type == MTLArgumentTypeBuffer) {
            std::cout << " bufferSize=" << argument.bufferDataSize
                      << " align=" << argument.bufferAlignment;
        } else if (argument.type == MTLArgumentTypeTexture) {
            std::cout << " textureType=" << argument.textureType
                      << " dataType=" << argument.textureDataType;
        }
        std::cout << '\n';
    }
}

std::vector<Float4> readTexture(id<MTLTexture> texture) {
    std::vector<Float4> pixels(texture.width * texture.height);
    [texture getBytes:pixels.data()
          bytesPerRow:texture.width * sizeof(Float4)
           fromRegion:MTLRegionMake2D(0, 0, texture.width, texture.height)
          mipmapLevel:0];
    return pixels;
}

void printTexture(const char* name,
                  NSUInteger width,
                  NSUInteger height,
                  const std::vector<Float4>& pixels) {
    std::cout << name << ":\n" << std::fixed << std::setprecision(6);
    for (NSUInteger y = 0; y < height; ++y) {
        for (NSUInteger x = 0; x < width; ++x) {
            const Float4& p = pixels[y * width + x];
            std::cout << "  (" << x << ',' << y << ")=["
                      << p.x << ',' << p.y << ',' << p.z << ',' << p.w
                      << "]\n";
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (device == nil) {
                throw std::runtime_error("没有可用 Metal device");
            }
            MTKTextureLoader* textureLoader =
                [[MTKTextureLoader alloc] initWithDevice:device];
            NSString* maskPath = argc >= 2
                ? [NSString stringWithUTF8String:argv[1]]
                : @"/Applications/DJI Studio.app/Contents/Frameworks/"
                   "DualStitcher.framework/Versions/A/Resources/"
                   "Stitcher-Mac.bundle/case_00/"
                   "101_mask_fisheye_91_8_l.png";
            NSURL* maskURL = [NSURL fileURLWithPath:maskPath];
            NSError* maskError = nil;
            id<MTLTexture> productMask = [textureLoader
                newTextureWithContentsOfURL:maskURL
                                    options:nil
                                      error:&maskError];
            if (productMask == nil) {
                throw std::runtime_error(
                    maskError.localizedDescription.UTF8String);
            }
            std::cout << "product mask: " << productMask.width << 'x'
                      << productMask.height << " pixelFormat="
                      << productMask.pixelFormat << " storage="
                      << productMask.storageMode << '\n';
            std::vector<std::uint8_t> productMaskBytes(
                productMask.width * productMask.height * 4U);
            [productMask getBytes:productMaskBytes.data()
                       bytesPerRow:productMask.width * 4U
                        fromRegion:MTLRegionMake2D(
                            0, 0, productMask.width, productMask.height)
                       mipmapLevel:0];
            std::uint64_t maskHash = UINT64_C(14695981039346656037);
            for (NSUInteger index = 0;
                 index < productMask.width * productMask.height;
                 ++index) {
                // BGRA8 且灰度三通道相等，取 R/B 均可。
                maskHash ^= productMaskBytes[index * 4U];
                maskHash *= UINT64_C(1099511628211);
            }
            std::cout << "product mask encoded-gray fnv1a64=0x"
                      << std::hex << maskHash << std::dec << '\n';
            if (argc >= 3) {
                std::ofstream output(argv[2], std::ios::binary);
                if (!output) {
                    throw std::runtime_error("无法创建 mask 灰度导出文件");
                }
                for (NSUInteger index = 0;
                     index < productMask.width * productMask.height;
                     ++index) {
                    output.put(static_cast<char>(
                        productMaskBytes[index * 4U]));
                }
                if (!output) {
                    throw std::runtime_error("写入 mask 灰度导出文件失败");
                }
            }
            NSError* error = nil;
            id<MTLLibrary> library = [device
                newLibraryWithFile:[NSString stringWithUTF8String:kLibraryPath]
                             error:&error];
            if (library == nil) {
                throw std::runtime_error(error.localizedDescription.UTF8String);
            }
            id<MTLFunction> vertex =
                [library newFunctionWithName:@"rectEisCpuSeamVertexShader"];
            id<MTLFunction> fragment =
                [library newFunctionWithName:@"rectEisCpuMaskSamplingShader"];
            if (vertex == nil || fragment == nil) {
                throw std::runtime_error("未找到目标 PanoRect shader");
            }

            MTLRenderPipelineDescriptor* pipelineDescriptor =
                [[MTLRenderPipelineDescriptor alloc] init];
            pipelineDescriptor.vertexFunction = vertex;
            pipelineDescriptor.fragmentFunction = fragment;
            pipelineDescriptor.colorAttachments[0].pixelFormat =
                MTLPixelFormatRGBA32Float;
            pipelineDescriptor.colorAttachments[1].pixelFormat =
                MTLPixelFormatRGBA32Float;
            MTLRenderPipelineReflection* reflection = nil;
            id<MTLRenderPipelineState> pipeline = [device
                newRenderPipelineStateWithDescriptor:pipelineDescriptor
                                              options:
                    MTLPipelineOptionArgumentInfo |
                    MTLPipelineOptionBufferTypeInfo
                                           reflection:&reflection
                                                error:&error];
            if (pipeline == nil) {
                throw std::runtime_error(error.localizedDescription.UTF8String);
            }
            printArguments(reflection.vertexArguments, "vertex");
            printArguments(reflection.fragmentArguments, "fragment");

            constexpr NSUInteger width = 4;
            constexpr NSUInteger height = 4;
            const std::array<Float4, 4> positions{{
                {-1.0F, 1.0F, 0.0F, 1.0F},
                {1.0F, 1.0F, 0.0F, 1.0F},
                {-1.0F, -1.0F, 0.0F, 1.0F},
                {1.0F, -1.0F, 0.0F, 1.0F},
            }};
            const std::array<Float2, 4> uv0{{
                {0.0F, 0.0F}, {0.0F, 0.0F},
                {0.0F, 0.0F}, {0.0F, 0.0F},
            }};
            const std::array<Float2, 4> uv1{{
                {1.0F, 1.0F}, {1.0F, 1.0F},
                {1.0F, 1.0F}, {1.0F, 1.0F},
            }};
            const std::array<std::uint32_t, 4> indices{{0, 2, 1, 3}};
            const float overlap = 1.0F;
            id<MTLBuffer> positionBuffer = [device
                newBufferWithBytes:positions.data()
                            length:sizeof(positions)
                           options:MTLResourceStorageModeShared];
            id<MTLBuffer> uv0Buffer = [device newBufferWithBytes:uv0.data()
                                                            length:sizeof(uv0)
                                                           options:MTLResourceStorageModeShared];
            id<MTLBuffer> uv1Buffer = [device newBufferWithBytes:uv1.data()
                                                            length:sizeof(uv1)
                                                           options:MTLResourceStorageModeShared];
            id<MTLBuffer> overlapBuffer = [device
                newBufferWithBytes:&overlap
                            length:sizeof(overlap)
                           options:MTLResourceStorageModeShared];
            id<MTLBuffer> indexBuffer = [device
                newBufferWithBytes:indices.data()
                            length:sizeof(indices)
                           options:MTLResourceStorageModeShared];

            std::vector<Float4> raw0(width * height, {0.2F, 0.3F, 0.4F, 0.5F});
            std::vector<Float4> raw1(width * height, {0.6F, 0.7F, 0.8F, 0.9F});
            std::vector<Float4> mask0(width * height);
            std::vector<Float4> mask1(width * height);
            for (NSUInteger y = 0; y < height; ++y) {
                for (NSUInteger x = 0; x < width; ++x) {
                    mask0[y * width + x] = {
                        static_cast<float>(y + 1) / 10.0F,
                        static_cast<float>(x + 1) / 10.0F,
                        0.8F,
                        0.9F,
                    };
                    mask1[y * width + x] = {
                        static_cast<float>(y + 5) / 10.0F,
                        static_cast<float>(x + 5) / 10.0F,
                        0.7F,
                        0.6F,
                    };
                }
            }
            id<MTLTexture> rawTexture0 =
                makeTexture(device, width, height, raw0, @"raw0");
            id<MTLTexture> rawTexture1 =
                makeTexture(device, width, height, raw1, @"raw1");
            id<MTLTexture> maskTexture0 =
                makeTexture(device, width, height, mask0, @"mask0");
            id<MTLTexture> maskTexture1 =
                makeTexture(device, width, height, mask1, @"mask1");
            id<MTLTexture> output0 = makeTexture(
                device, width, height, {}, @"output0");
            id<MTLTexture> output1 = makeTexture(
                device, width, height, {}, @"output1");

            // Reflection 显示 fragment buffer 0 至少包含 tex_size/padding，
            // buffer 1 是 track_order；多分配并清零可避免越界读取。
            std::array<std::uint8_t, 256> control{};
            reinterpret_cast<std::int32_t*>(control.data())[0] =
                static_cast<std::int32_t>(height);
            reinterpret_cast<std::int32_t*>(control.data())[1] = 0;
            const std::int32_t trackOrder = 1;
            id<MTLBuffer> controlBuffer = [device
                newBufferWithBytes:control.data()
                            length:control.size()
                           options:MTLResourceStorageModeShared];
            id<MTLBuffer> trackBuffer = [device
                newBufferWithBytes:&trackOrder
                            length:sizeof(trackOrder)
                           options:MTLResourceStorageModeShared];

            MTLRenderPassDescriptor* pass =
                [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = output0;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.colorAttachments[1].texture = output1;
            pass.colorAttachments[1].loadAction = MTLLoadActionClear;
            pass.colorAttachments[1].storeAction = MTLStoreActionStore;
            id<MTLCommandQueue> queue = [device newCommandQueue];
            id<MTLCommandBuffer> command = [queue commandBuffer];
            id<MTLRenderCommandEncoder> encoder =
                [command renderCommandEncoderWithDescriptor:pass];
            [encoder setRenderPipelineState:pipeline];
            [encoder setVertexBuffer:positionBuffer offset:0 atIndex:0];
            [encoder setVertexBuffer:uv0Buffer offset:0 atIndex:1];
            [encoder setVertexBuffer:uv1Buffer offset:0 atIndex:2];
            [encoder setVertexBuffer:overlapBuffer offset:0 atIndex:3];
            [encoder setFragmentTexture:rawTexture0 atIndex:0];
            [encoder setFragmentTexture:rawTexture1 atIndex:1];
            [encoder setFragmentTexture:maskTexture0 atIndex:2];
            [encoder setFragmentTexture:maskTexture1 atIndex:3];
            [encoder setFragmentBuffer:controlBuffer offset:0 atIndex:0];
            [encoder setFragmentBuffer:trackBuffer offset:0 atIndex:1];
            [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip
                                indexCount:indices.size()
                                 indexType:MTLIndexTypeUInt32
                               indexBuffer:indexBuffer
                         indexBufferOffset:0];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.error != nil) {
                throw std::runtime_error(
                    command.error.localizedDescription.UTF8String);
            }
            printTexture("output0", width, height, readTexture(output0));
            printTexture("output1", width, height, readTexture(output1));
            return EXIT_SUCCESS;
        } catch (const std::exception& error) {
            std::cerr << "错误: " << error.what() << '\n';
            return EXIT_FAILURE;
        }
    }
}
