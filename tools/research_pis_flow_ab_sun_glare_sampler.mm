// PISFlowAB antiAliasingDownsample 的单像素采样/累加探针。
// 默认检查首个已知分歧点：480x60 输出的 (12,0) 像素。

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kSourceWidth = 128;
constexpr int kSourceHeight = 16;
constexpr int kTargetWidth = 480;
constexpr int kTargetHeight = 60;

constexpr std::array<std::array<float, 5>, 5> kKernel{{
    {{0.0144195556640625F, 0.0280914306640625F, 0.035064697265625F,
      0.0280914306640625F, 0.0144195556640625F}},
    {{0.0280914306640625F, 0.0546875F, 0.06829833984375F,
      0.0546875F, 0.0280914306640625F}},
    {{0.035064697265625F, 0.06829833984375F, 0.0853271484375F,
      0.06829833984375F, 0.035064697265625F}},
    {{0.0280914306640625F, 0.0546875F, 0.06829833984375F,
      0.0546875F, 0.0280914306640625F}},
    {{0.0144195556640625F, 0.0280914306640625F, 0.035064697265625F,
      0.0280914306640625F, 0.0144195556640625F}},
}};

std::vector<std::uint8_t> makeInput(bool lower) {
    std::vector<std::uint8_t> bytes(kSourceWidth * kSourceHeight * 4U);
    for (int y = 0; y < kSourceHeight; ++y) {
        for (int x = 0; x < kSourceWidth; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * kSourceWidth + x) * 4U;
            if (!lower) {
                bytes[offset] = static_cast<std::uint8_t>(
                    std::min(255, 168 + (x * 17 + y * 5) % 83));
                bytes[offset + 1] = static_cast<std::uint8_t>(
                    72 + (x * 3 + y * 11) % 91);
                bytes[offset + 2] = static_cast<std::uint8_t>(
                    35 + (x * 7 + y * 2) % 67);
            } else {
                bytes[offset] = static_cast<std::uint8_t>(
                    24 + (x * 5 + y * 3) % 61);
                bytes[offset + 1] = static_cast<std::uint8_t>(
                    96 + (x * 2 + y * 13) % 77);
                bytes[offset + 2] = static_cast<std::uint8_t>(
                    171 + (x * 11 + y * 7) % 79);
            }
            bytes[offset + 3] = 255;
        }
    }
    return bytes;
}

std::uint32_t floatBits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

std::array<float, 4> cpuSample(const std::vector<std::uint8_t>& source,
                               float source_x,
                               float source_y) {
    const float floor_x = std::floor(source_x);
    const float floor_y = std::floor(source_y);
    const int raw_x0 = static_cast<int>(floor_x);
    const int raw_y0 = static_cast<int>(floor_y);
    const int x0 = std::clamp(raw_x0, 0, kSourceWidth - 1);
    const int x1 = std::clamp(raw_x0 + 1, 0, kSourceWidth - 1);
    const int y0 = std::clamp(raw_y0, 0, kSourceHeight - 1);
    const int y1 = std::clamp(raw_y0 + 1, 0, kSourceHeight - 1);
    const auto weight = [](float value) {
        return std::floor(value * 256.0F + 0.5F) * (1.0F / 256.0F);
    };
    const float tx = weight(source_x - floor_x);
    const float ty = weight(source_y - floor_y);
    const auto read = [&](int x, int y, int channel) {
        return static_cast<float>(
                   source[(static_cast<std::size_t>(y) * kSourceWidth + x) *
                              4U +
                          static_cast<std::size_t>(channel)]) /
               255.0F;
    };
    std::array<float, 4> output{};
    for (int channel = 0; channel < 4; ++channel) {
        const float top = std::fma(tx,
                                   read(x1, y0, channel) -
                                       read(x0, y0, channel),
                                   read(x0, y0, channel));
        const float bottom = std::fma(tx,
                                      read(x1, y1, channel) -
                                          read(x0, y1, channel),
                                      read(x0, y1, channel));
        const float filtered = std::fma(ty, bottom - top, top);
        constexpr float denominator = 255.0F * 16.0F;
        const float numerator =
            std::floor(filtered * denominator + 0.5F);
        output[static_cast<std::size_t>(channel)] =
            numerator / denominator;
    }
    return output;
}

}  // 匿名命名空间

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (device == nil) {
                throw std::runtime_error("没有可用 Metal device");
            }
            static NSString* const source = [NSString stringWithUTF8String:R"metal(
#include <metal_stdlib>
using namespace metal;

constant float kernel5[5][5] = {
    {0.0144195556640625, 0.0280914306640625, 0.035064697265625,
     0.0280914306640625, 0.0144195556640625},
    {0.0280914306640625, 0.0546875, 0.06829833984375,
     0.0546875, 0.0280914306640625},
    {0.035064697265625, 0.06829833984375, 0.0853271484375,
     0.06829833984375, 0.035064697265625},
    {0.0280914306640625, 0.0546875, 0.06829833984375,
     0.0546875, 0.0280914306640625},
    {0.0144195556640625, 0.0280914306640625, 0.035064697265625,
     0.0280914306640625, 0.0144195556640625},
};

kernel void traceGaussian(texture2d<float, access::sample> input [[texture(0)]],
                          device float4* samples [[buffer(0)]],
                          device float4* accumulations [[buffer(1)]],
                          constant uint2& pixelValue [[buffer(2)]]) {
    constexpr sampler linearSampler(coord::normalized,
                                    address::clamp_to_edge,
                                    filter::linear);
    const float2 targetSize(480.0, 60.0);
    const float2 pixel(float(pixelValue.x), float(pixelValue.y));
    const float2 uv = (pixel + 0.5) / targetSize;
    const float2 sourceSize(float(input.get_width()),
                            float(input.get_height()));
    float4 sum = 0.0;
    uint index = 0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            const float4 value = input.sample(
                linearSampler, uv + float2(x, y) / sourceSize);
            samples[index] = value;
            sum.rgb += value.rgb * kernel5[y + 2][x + 2];
            accumulations[index] = sum;
            ++index;
        }
    }
}
)metal"];
            NSError* error = nil;
            id<MTLLibrary> library =
                [device newLibraryWithSource:source options:nil error:&error];
            if (library == nil) {
                throw std::runtime_error(error.localizedDescription.UTF8String);
            }
            id<MTLFunction> function = [library newFunctionWithName:@"traceGaussian"];
            id<MTLComputePipelineState> pipeline =
                [device newComputePipelineStateWithFunction:function error:&error];
            if (pipeline == nil) {
                throw std::runtime_error(error.localizedDescription.UTF8String);
            }

            const bool lower = argc >= 2 && std::string(argv[1]) == "lower";
            const std::uint32_t pixel_x =
                argc >= 3 ? static_cast<std::uint32_t>(std::stoul(argv[2]))
                          : 12U;
            const std::uint32_t pixel_y =
                argc >= 4 ? static_cast<std::uint32_t>(std::stoul(argv[3]))
                          : 0U;
            if (pixel_x >= kTargetWidth || pixel_y >= kTargetHeight) {
                throw std::runtime_error("目标像素越界");
            }
            const auto source_bytes = makeInput(lower);
            MTLTextureDescriptor* descriptor =
                [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                  width:kSourceWidth
                                                 height:kSourceHeight
                                              mipmapped:NO];
            descriptor.usage = MTLTextureUsageShaderRead;
            descriptor.storageMode = MTLStorageModeShared;
            id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
            [texture replaceRegion:MTLRegionMake2D(
                                       0, 0, kSourceWidth, kSourceHeight)
                       mipmapLevel:0
                         withBytes:source_bytes.data()
                       bytesPerRow:kSourceWidth * 4U];
            id<MTLBuffer> samples = [device newBufferWithLength:25U * 16U
                                                        options:
                MTLResourceStorageModeShared];
            id<MTLBuffer> accumulations =
                [device newBufferWithLength:25U * 16U
                                    options:MTLResourceStorageModeShared];
            id<MTLCommandQueue> queue = [device newCommandQueue];
            id<MTLCommandBuffer> command = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder =
                [command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setTexture:texture atIndex:0];
            [encoder setBuffer:samples offset:0 atIndex:0];
            [encoder setBuffer:accumulations offset:0 atIndex:1];
            const std::uint32_t pixel_value[] = {pixel_x, pixel_y};
            [encoder setBytes:pixel_value length:sizeof(pixel_value) atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.status == MTLCommandBufferStatusError) {
                throw std::runtime_error(
                    command.error.localizedDescription.UTF8String);
            }

            const auto* gpu_samples =
                static_cast<const float*>(samples.contents);
            const auto* gpu_accum =
                static_cast<const float*>(accumulations.contents);
            const float texture_x =
                (static_cast<float>(pixel_x) + 0.5F) / kTargetWidth;
            const float texture_y =
                (static_cast<float>(pixel_y) + 0.5F) / kTargetHeight;
            std::array<float, 3> cpu_accum{};
            std::cout << std::hex << std::setfill('0');
            int index = 0;
            for (int ky = -2; ky <= 2; ++ky) {
                for (int kx = -2; kx <= 2; ++kx, ++index) {
                    const float sample_x =
                        (static_cast<float>(kx) / kSourceWidth + texture_x) *
                            kSourceWidth -
                        0.5F;
                    const float sample_y =
                        (static_cast<float>(ky) / kSourceHeight + texture_y) *
                            kSourceHeight -
                        0.5F;
                    const auto cpu = cpuSample(source_bytes, sample_x, sample_y);
                    for (int channel = 0; channel < 3; ++channel) {
                        cpu_accum[static_cast<std::size_t>(channel)] = std::fma(
                            cpu[static_cast<std::size_t>(channel)],
                            kKernel[static_cast<std::size_t>(ky + 2)]
                                   [static_cast<std::size_t>(kx + 2)],
                            cpu_accum[static_cast<std::size_t>(channel)]);
                    }
                    std::cout << std::dec << "tap=" << index
                              << " offset=" << kx << ',' << ky << std::hex
                              << " sample_gpu_bits="
                              << std::setw(8) << floatBits(gpu_samples[index * 4])
                              << ',' << std::setw(8)
                              << floatBits(gpu_samples[index * 4 + 1]) << ','
                              << std::setw(8)
                              << floatBits(gpu_samples[index * 4 + 2])
                              << " cpu_bits=" << std::setw(8)
                              << floatBits(cpu[0]) << ',' << std::setw(8)
                              << floatBits(cpu[1]) << ',' << std::setw(8)
                              << floatBits(cpu[2])
                              << " accum_gpu=" << std::setw(8)
                              << floatBits(gpu_accum[index * 4]) << ','
                              << std::setw(8)
                              << floatBits(gpu_accum[index * 4 + 1]) << ','
                              << std::setw(8)
                              << floatBits(gpu_accum[index * 4 + 2])
                              << " cpu=" << std::setw(8)
                              << floatBits(cpu_accum[0]) << ',' << std::setw(8)
                              << floatBits(cpu_accum[1]) << ',' << std::setw(8)
                              << floatBits(cpu_accum[2]) << '\n';
                }
            }
            std::cout << std::dec << std::setfill(' ')
                      << "final_gpu_rgb255=" << gpu_accum[24 * 4] * 255.0F
                      << ',' << gpu_accum[24 * 4 + 1] * 255.0F << ','
                      << gpu_accum[24 * 4 + 2] * 255.0F << '\n'
                      << "final_cpu_rgb255=" << cpu_accum[0] * 255.0F << ','
                      << cpu_accum[1] * 255.0F << ','
                      << cpu_accum[2] * 255.0F << '\n';
            return EXIT_SUCCESS;
        } catch (const std::exception& exception) {
            std::cerr << "错误: " << exception.what() << '\n';
            return EXIT_FAILURE;
        }
    }
}
