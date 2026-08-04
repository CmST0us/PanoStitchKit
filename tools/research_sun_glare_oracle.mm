// DJI Studio 1.1.45（build 26798）SunGlarePass 数值 oracle。
//
// 本文件只用于本机黑盒研究，不进入 PanoStitchKit 正式构建。它动态加载
// DJI Studio 自带的 DualStitcher.framework，以 runtime 已确认的 Objective-C
// ABI 创建 SunGlarePass，送入确定性的 RGBA8/BGRA8 seam，并打印输出摘要。
//
// 编译：
//   xcrun clang++ -std=c++17 -fobjc-arc \
//     tools/research_sun_glare_oracle.mm \
//     -framework Foundation -framework Metal \
//     -o /private/tmp/research_sun_glare_oracle
//
// 运行：
//   DYLD_FRAMEWORK_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
//   DYLD_LIBRARY_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
//     /private/tmp/research_sun_glare_oracle render
//
// 子命令：inspect 只分配并打印内部纹理；render 还执行完整 Metal 编码；
// probe-sampler 用特制浮点纹理判定 kernel_tar/updateI 的内嵌采样器。
// 可选参数：--width N --height N --low-width N --low-height N
//           --gamma-width N --gamma-height N --format rgba8|bgra8
//           --low-level --no-ai --print-all

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kDefaultFramework =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "DualStitcher.framework/Versions/A/DualStitcher";
constexpr const char* kDefaultMetallib =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "DualStitcher.framework/Versions/A/Resources/default.metallib";

struct Options {
    std::string operation = "render";
    int width = 512;
    int height = 320;
    int lowWidth = 128;
    int lowHeight = 64;
    int gammaWidth = 128;
    int gammaHeight = 64;
    MTLPixelFormat format = MTLPixelFormatRGBA8Unorm;
    bool lowLevel = false;
    bool useAi = true;
    bool printAll = false;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

int parsePositiveInt(const char* text, const char* name) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 ||
        value > std::numeric_limits<int>::max()) {
        fail(std::string("无效的 ") + name + ": " + text);
    }
    return static_cast<int>(value);
}

Options parseOptions(int argc, char** argv) {
    Options options;
    int index = 1;
    if (index < argc && argv[index][0] != '-') {
        options.operation = argv[index++];
    }
    while (index < argc) {
        const std::string argument = argv[index++];
        auto next = [&](const char* name) -> const char* {
            if (index >= argc) {
                fail(std::string(name) + " 缺少参数");
            }
            return argv[index++];
        };
        if (argument == "--width") {
            options.width = parsePositiveInt(next("--width"), "width");
        } else if (argument == "--height") {
            options.height = parsePositiveInt(next("--height"), "height");
        } else if (argument == "--low-width") {
            options.lowWidth = parsePositiveInt(next("--low-width"), "low-width");
        } else if (argument == "--low-height") {
            options.lowHeight = parsePositiveInt(next("--low-height"), "low-height");
        } else if (argument == "--gamma-width") {
            options.gammaWidth =
                parsePositiveInt(next("--gamma-width"), "gamma-width");
        } else if (argument == "--gamma-height") {
            options.gammaHeight =
                parsePositiveInt(next("--gamma-height"), "gamma-height");
        } else if (argument == "--format") {
            const std::string format = next("--format");
            if (format == "rgba8") {
                options.format = MTLPixelFormatRGBA8Unorm;
            } else if (format == "bgra8") {
                options.format = MTLPixelFormatBGRA8Unorm;
            } else {
                fail("--format 只支持 rgba8 或 bgra8");
            }
        } else if (argument == "--low-level") {
            options.lowLevel = true;
        } else if (argument == "--no-ai") {
            options.useAi = false;
        } else if (argument == "--print-all") {
            options.printAll = true;
        } else {
            fail("未知参数: " + argument);
        }
    }
    if (options.operation != "inspect" && options.operation != "render" &&
        options.operation != "probe-sampler") {
        fail("子命令只支持 inspect、render 或 probe-sampler");
    }
    return options;
}

std::uint64_t fnv1a64(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const std::uint8_t value : bytes) {
        hash ^= value;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::vector<std::uint8_t> makePattern(int width, int height, int variant) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            if (variant == 0) {
                bytes[offset + 0] = static_cast<std::uint8_t>((17 * x + 3 * y + 19) & 255);
                bytes[offset + 1] = static_cast<std::uint8_t>((5 * x + 11 * y + 47) & 255);
                bytes[offset + 2] = static_cast<std::uint8_t>((13 * x + 7 * y + 83) & 255);
                bytes[offset + 3] = static_cast<std::uint8_t>((9 * x + 15 * y + 131) & 255);
            } else if (variant == 1) {
                bytes[offset + 0] = static_cast<std::uint8_t>((23 * x + 7 * y + 211) & 255);
                bytes[offset + 1] = static_cast<std::uint8_t>((3 * x + 17 * y + 157) & 255);
                bytes[offset + 2] = static_cast<std::uint8_t>((19 * x + 5 * y + 101) & 255);
                bytes[offset + 3] = static_cast<std::uint8_t>((15 * x + 9 * y + 29) & 255);
            } else {
                bytes[offset + 0] = 0x31;
                bytes[offset + 1] = 0x73;
                bytes[offset + 2] = 0xb5;
                bytes[offset + 3] = 0xf7;
            }
        }
    }
    return bytes;
}

id<MTLTexture> makeTexture(id<MTLDevice> device,
                           int width,
                           int height,
                           MTLPixelFormat format,
                           const std::vector<std::uint8_t>& bytes,
                           NSString* label) {
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    if (texture == nil) {
        fail("无法创建 Metal 纹理");
    }
    texture.label = label;
    [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0
                 withBytes:bytes.data()
               bytesPerRow:static_cast<NSUInteger>(width) * 4U];
    return texture;
}

id<MTLTexture> makeFloatTexture(id<MTLDevice> device,
                                int width,
                                int height,
                                const std::vector<float>& values,
                                NSString* label) {
    const std::size_t expected =
        static_cast<std::size_t>(width) * height * 4U;
    if (values.size() != expected) {
        fail("浮点纹理数据长度与尺寸不匹配");
    }
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    if (texture == nil) {
        fail("无法创建浮点 Metal 纹理");
    }
    texture.label = label;
    [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0
                 withBytes:values.data()
               bytesPerRow:static_cast<NSUInteger>(width) * 4U * sizeof(float)];
    return texture;
}

id allocateObject(Class objectClass) {
    using Message = id (*)(id, SEL);
    return reinterpret_cast<Message>(objc_msgSend)(
        reinterpret_cast<id>(objectClass), sel_registerName("alloc"));
}

id initializePass(Class objectClass,
                  id<MTLDevice> device,
                  id<MTLLibrary> library,
                  id<MTLCommandQueue> queue,
                  const Options& options) {
    using Message = id (*)(id, SEL, id<MTLDevice>, id<MTLLibrary>,
                           id<MTLCommandQueue>, float, float, int, int, int,
                           int, int, int, NSUInteger);
    id allocated = allocateObject(objectClass);
    // 常量来自 PISFlowAiAB/PISFlowAiAB_Sep 的两个唯一创建点。
    return reinterpret_cast<Message>(objc_msgSend)(
        allocated,
        sel_registerName("initWithDevice:library:commandQueue:ssim_eps:ssim_c:"
                         "kernel_min:kernel_max:sg_on:use_ai:resolution_w:"
                         "resolution_h:pixelFormat:"),
        device, library, queue, 1.0F, 0.001F, 5,
        options.lowLevel ? 7 : 8, 1, options.useAi ? 1 : 0,
        options.width, options.height,
        static_cast<NSUInteger>(options.format));
}

void ensureResources(id pass,
                     id<MTLTexture> up,
                     id<MTLTexture> down,
                     id<MTLTexture> upLow,
                     id<MTLTexture> downLow,
                     id<MTLTexture> gamma) {
    using Message = void (*)(id, SEL, id<MTLTexture>, id<MTLTexture>,
                             id<MTLTexture>, id<MTLTexture>, id<MTLTexture>);
    reinterpret_cast<Message>(objc_msgSend)(
        pass,
        sel_registerName("ensureScaleResourcesForUp:down:upLowTex:"
                         "downLowTex:gammaTex:"),
        up, down, upLow, downLow, gamma);
}

void render(id pass,
            id<MTLTexture> up,
            id<MTLTexture> down,
            id<MTLTexture> upLow,
            id<MTLTexture> downLow,
            id<MTLTexture> gamma,
            id<MTLCommandBuffer> commandBuffer) {
    using Message = void (*)(id, SEL, id<MTLTexture>, id<MTLTexture>,
                             id<MTLTexture>, id<MTLTexture>, id<MTLTexture>,
                             id<MTLCommandBuffer>);
    reinterpret_cast<Message>(objc_msgSend)(
        pass,
        sel_registerName("renderWithUp:down:upLowTex:downLowTex:gammaVTex:"
                         "cmdBuf:"),
        up, down, upLow, downLow, gamma, commandBuffer);
}

id<MTLTexture> textureProperty(id pass, const char* name) {
    using Message = id<MTLTexture> (*)(id, SEL);
    return reinterpret_cast<Message>(objc_msgSend)(
        pass, sel_registerName(name));
}

id<MTLComputePipelineState> pipelineProperty(id pass, const char* name) {
    using Message = id<MTLComputePipelineState> (*)(id, SEL);
    return reinterpret_cast<Message>(objc_msgSend)(
        pass, sel_registerName(name));
}

void dispatchSmall2D(id<MTLComputeCommandEncoder> encoder,
                     id<MTLComputePipelineState> pipeline,
                     NSUInteger width,
                     NSUInteger height) {
    [encoder setComputePipelineState:pipeline];
    const NSUInteger groupWidth =
        std::min<NSUInteger>(width, pipeline.threadExecutionWidth);
    const NSUInteger groupHeight = std::max<NSUInteger>(
        1, std::min<NSUInteger>(height,
            pipeline.maxTotalThreadsPerThreadgroup / groupWidth));
    [encoder dispatchThreads:MTLSizeMake(width, height, 1)
       threadsPerThreadgroup:MTLSizeMake(groupWidth, groupHeight, 1)];
}

std::vector<float> readRgba32Float(id<MTLTexture> texture) {
    std::vector<float> values(texture.width * texture.height * 4U);
    [texture getBytes:values.data()
          bytesPerRow:texture.width * 4U * sizeof(float)
           fromRegion:MTLRegionMake2D(0, 0, texture.width, texture.height)
          mipmapLevel:0];
    return values;
}

void printFirstChannel(const char* name, id<MTLTexture> texture,
                       float multiplier) {
    const std::vector<float> values = readRgba32Float(texture);
    std::cout << name << ':';
    for (NSUInteger x = 0; x < texture.width; ++x) {
        std::cout << ' ' << std::fixed << std::setprecision(6)
                  << values[x * 4U] * multiplier;
    }
    std::cout << '\n';
}

void probeEmbeddedSamplers(id pass,
                           id<MTLDevice> device,
                           id<MTLCommandQueue> queue) {
    // 2 列源纹理在 4 列目标的归一化像素中心上采样。
    // 线性结果为 [0, 0.25, 0.75, 1]，最近邻结果为 [0, 0, 1, 1]。
    std::vector<float> ramp(2U * 4U, 0.0F);
    ramp[4] = 1.0F;
    ramp[7] = 1.0F;
    std::vector<float> zero4(4U * 4U, 0.0F);
    std::vector<float> alpha4(4U * 4U, 0.0F);
    for (std::size_t index = 3; index < alpha4.size(); index += 4) {
        alpha4[index] = 1.0F;
    }

    id<MTLTexture> rampTex =
        makeFloatTexture(device, 2, 1, ramp, @"oracle.sampler.ramp");
    id<MTLTexture> zeroA =
        makeFloatTexture(device, 4, 1, zero4, @"oracle.sampler.zeroA");
    id<MTLTexture> zeroB =
        makeFloatTexture(device, 4, 1, zero4, @"oracle.sampler.zeroB");
    id<MTLTexture> zeroC =
        makeFloatTexture(device, 4, 1, zero4, @"oracle.sampler.zeroC");
    id<MTLTexture> zeroD =
        makeFloatTexture(device, 4, 1, zero4, @"oracle.sampler.zeroD");
    id<MTLTexture> alpha =
        makeFloatTexture(device, 4, 1, alpha4, @"oracle.sampler.alpha");
    id<MTLTexture> tarOut =
        makeFloatTexture(device, 4, 1, zero4, @"oracle.sampler.tarOut");
    id<MTLTexture> upOut =
        makeFloatTexture(device, 4, 1, zero4, @"oracle.sampler.upOut");
    id<MTLTexture> downOut =
        makeFloatTexture(device, 4, 1, zero4, @"oracle.sampler.downOut");

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder =
        [commandBuffer computeCommandEncoder];
    id<MTLComputePipelineState> tarPipeline =
        pipelineProperty(pass, "pkernel_tar");
    if (tarPipeline == nil) {
        fail("无法获取 kernel_tar pipeline");
    }
    [encoder setTexture:zeroA atIndex:0];
    [encoder setTexture:zeroB atIndex:1];
    [encoder setTexture:rampTex atIndex:2];
    [encoder setTexture:zeroC atIndex:3];
    [encoder setTexture:zeroD atIndex:4];
    [encoder setTexture:tarOut atIndex:5];
    dispatchSmall2D(encoder, tarPipeline, 4, 1);
    [encoder endEncoding];

    encoder = [commandBuffer computeCommandEncoder];
    id<MTLComputePipelineState> updatePipeline =
        pipelineProperty(pass, "pUpdateI");
    if (updatePipeline == nil) {
        fail("无法获取 updateI pipeline");
    }
    std::uint32_t invert = 0;
    [encoder setTexture:rampTex atIndex:0];
    [encoder setTexture:zeroA atIndex:1];
    [encoder setTexture:zeroB atIndex:2];
    [encoder setBytes:&invert length:sizeof(invert) atIndex:0];
    [encoder setTexture:alpha atIndex:3];
    [encoder setTexture:upOut atIndex:4];
    [encoder setTexture:downOut atIndex:5];
    dispatchSmall2D(encoder, updatePipeline, 4, 1);
    [encoder endEncoding];

    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    if (commandBuffer.status == MTLCommandBufferStatusError) {
        fail("Metal 采样器探针执行失败: " + std::string(
            commandBuffer.error.localizedDescription.UTF8String));
    }

    std::cout << "== 内嵌采样器探针 ==\n";
    // kernel_tar 输出是负的采样值，因此乘以 -1 恢复采样值。
    printFirstChannel("kernel_tar", tarOut, -1.0F);
    // updateI 的 upOut 是采样值的 0.5 倍，因此乘以 2。
    printFirstChannel("updateI", upOut, 2.0F);
}

void printInternalTextures(id pass) {
    constexpr std::array<const char*, 77> names = {
        "upDS", "dnDS", "alphaDs", "upCanvas", "dnCanvas", "alphaTex",
        "upTexdownsample", "lowTexdownsample", "ITex", "I_res_Tex", "wTex",
        "deltaTex", "GTex", "tempTex", "meanNumTex", "meanNumClipTex",
        "wS1Tex", "wS2Tex", "meanWUpTex", "meanWUpATex", "meanWDnTex",
        "meanWDnATex", "varS1Tex", "meanVarS1Tex", "meanVarS1ATex",
        "varS2Tex", "meanVarS2Tex", "meanVarS2ATex", "covTex", "covOutTex",
        "meanCovTex", "meanCovATex", "simTex", "tarTex", "gammaTex",
        "wSDTex", "meanWSDTex", "wwDDTex", "wDDCTex", "meanWwDDTex",
        "gammaTmpTex", "meanGammaTmpTex", "gammaCpTex", "gammaCp2Tex",
        "gamma_low_whole", "gamma_low_stripe", "gamma_low_whole_hd4_Tex",
        "ai_cutTex", "up_stripe", "down_stripe", "alpha_stripe", "w_stripe",
        "up_mask_stripe", "down_mask_stripe", "up_update_out", "dn_update_out",
        "up_stripe_low", "down_stripe_low", "alpha_stripe_low", "w_stripe_low",
        "up_mask_stripe_low", "down_mask_stripe_low", "I_stripe_low",
        "wrapTexStripeR", "horIntegralTexStripeR", "integralTexStripeR",
        "wrapTexStripeRGBA", "horIntegralTexStripeRGBA", "integralTexStripeRGBA",
        "stripeTmpH", "stripeTmpHRGBA", "stripeTmpHRG", "wholed4TmpH",
        "wholed4TmpHRGBA", "wrapTexWholeRGBA", "horIntegralTexWholeRGBA",
        "integralTexWholeRGBA"};
    std::cout << "\n== SunGlarePass 内部纹理 ==\n";
    for (const char* name : names) {
        id<MTLTexture> texture = textureProperty(pass, name);
        if (texture == nil) {
            std::cout << std::left << std::setw(28) << name << " nil\n";
            continue;
        }
        std::cout << std::left << std::setw(28) << name << std::right
                  << texture.width << 'x' << texture.height
                  << " fmt=" << texture.pixelFormat
                  << " storage=" << texture.storageMode
                  << " usage=0x" << std::hex << texture.usage << std::dec << '\n';
    }
}

id integerProperty(id pass, const char* name) {
    using Message = NSInteger (*)(id, SEL);
    return @(reinterpret_cast<Message>(objc_msgSend)(pass, sel_registerName(name)));
}

void printKernelSequences(id pass, NSUInteger canvasHeight,
                          NSUInteger lowStripeHeight) {
    using Message = id (*)(id, SEL, NSUInteger, NSUInteger);
    const auto invoke = [&](const char* selector) -> NSArray<NSNumber*>* {
        return reinterpret_cast<Message>(objc_msgSend)(
            pass, sel_registerName(selector), canvasHeight, lowStripeHeight);
    };
    const auto print = [](const char* name, NSArray<NSNumber*>* values) {
        std::cout << name << ':';
        for (NSNumber* value in values) {
            std::cout << " 0x" << std::hex << std::setw(16)
                      << std::setfill('0') << value.unsignedLongLongValue
                      << std::dec << std::setfill(' ')
                      << "(int=" << value.intValue << ')';
        }
        std::cout << '\n';
    };

    std::cout << "\n== 多尺度核序列 ==\n"
              << "kernel_min=" << [integerProperty(pass, "kernel_min") intValue]
              << " kernel_max=" << [integerProperty(pass, "kernel_max") intValue]
              << " canvasHeight=" << canvasHeight
              << " lowStripeHeight=" << lowStripeHeight << '\n';
    print("正序", invoke("kSeqForCanvas:low_stripe_height:"));
    print("逆序", invoke("kSeqForCanvasInverse:low_stripe_height:"));
}

std::vector<std::uint8_t> readRgba8(id<MTLTexture> texture) {
    std::vector<std::uint8_t> bytes(texture.width * texture.height * 4U);
    [texture getBytes:bytes.data()
          bytesPerRow:texture.width * 4U
           fromRegion:MTLRegionMake2D(0, 0, texture.width, texture.height)
          mipmapLevel:0];
    return bytes;
}

void printOutput(id<MTLTexture> texture, bool printAll) {
    const std::vector<std::uint8_t> bytes = readRgba8(texture);
    std::array<unsigned, 4> minimum = {255, 255, 255, 255};
    std::array<unsigned, 4> maximum = {0, 0, 0, 0};
    std::array<std::uint64_t, 4> sum = {};
    for (std::size_t index = 0; index < bytes.size(); index += 4) {
        for (int channel = 0; channel < 4; ++channel) {
            const unsigned value = bytes[index + channel];
            minimum[channel] = std::min(minimum[channel], value);
            maximum[channel] = std::max(maximum[channel], value);
            sum[channel] += value;
        }
    }
    const std::size_t pixels = texture.width * texture.height;
    std::cout << "\n== gammaVTex 输出 ==\n"
              << "size=" << texture.width << 'x' << texture.height
              << " fmt=" << texture.pixelFormat << " fnv1a64=0x"
              << std::hex << std::setw(16) << std::setfill('0') << fnv1a64(bytes)
              << std::dec << std::setfill(' ') << '\n';
    for (int channel = 0; channel < 4; ++channel) {
        std::cout << "channel" << channel << " min=" << minimum[channel]
                  << " max=" << maximum[channel] << " mean=" << std::fixed
                  << std::setprecision(9)
                  << static_cast<double>(sum[channel]) / pixels << '\n';
    }
    const NSUInteger rows = printAll ? texture.height : std::min<NSUInteger>(4, texture.height);
    const NSUInteger columns = printAll ? texture.width : std::min<NSUInteger>(12, texture.width);
    for (NSUInteger y = 0; y < rows; ++y) {
        std::cout << "row " << y << ':';
        for (NSUInteger x = 0; x < columns; ++x) {
            const std::size_t offset = (y * texture.width + x) * 4U;
            std::cout << " [" << static_cast<unsigned>(bytes[offset]) << ','
                      << static_cast<unsigned>(bytes[offset + 1]) << ','
                      << static_cast<unsigned>(bytes[offset + 2]) << ','
                      << static_cast<unsigned>(bytes[offset + 3]) << ']';
        }
        std::cout << '\n';
    }
}

}  // 匿名命名空间

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
        @try {
            const Options options = parseOptions(argc, argv);
            void* image = dlopen(kDefaultFramework, RTLD_NOW | RTLD_LOCAL);
            if (image == nullptr) {
                fail(std::string("无法加载 DualStitcher: ") + dlerror());
            }
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (device == nil) {
                fail("当前机器没有可用的 Metal device");
            }
            NSError* error = nil;
            NSURL* metallibUrl =
                [NSURL fileURLWithPath:@(kDefaultMetallib) isDirectory:NO];
            id<MTLLibrary> library =
                [device newLibraryWithURL:metallibUrl error:&error];
            if (library == nil) {
                fail("无法加载 default.metallib: " +
                     std::string(error.localizedDescription.UTF8String));
            }
            id<MTLCommandQueue> queue = [device newCommandQueue];
            Class passClass = objc_getClass("SunGlarePass");
            if (passClass == Nil) {
                fail("runtime 中没有 SunGlarePass");
            }

            id pass = initializePass(passClass, device, library, queue, options);
            if (pass == nil) {
                fail("SunGlarePass 初始化失败");
            }
            if (options.operation == "probe-sampler") {
                probeEmbeddedSamplers(pass, device, queue);
                dlclose(image);
                return EXIT_SUCCESS;
            }
            id<MTLTexture> up = makeTexture(
                device, options.width, options.height, options.format,
                makePattern(options.width, options.height, 0), @"oracle.up");
            id<MTLTexture> down = makeTexture(
                device, options.width, options.height, options.format,
                makePattern(options.width, options.height, 1), @"oracle.down");
            id<MTLTexture> upLow = makeTexture(
                device, options.lowWidth, options.lowHeight, options.format,
                makePattern(options.lowWidth, options.lowHeight, 0), @"oracle.upLow");
            id<MTLTexture> downLow = makeTexture(
                device, options.lowWidth, options.lowHeight, options.format,
                makePattern(options.lowWidth, options.lowHeight, 1), @"oracle.downLow");
            id<MTLTexture> gamma = makeTexture(
                device, options.gammaWidth, options.gammaHeight, options.format,
                makePattern(options.gammaWidth, options.gammaHeight, 2), @"oracle.gamma");

            ensureResources(pass, up, down, upLow, downLow, gamma);
            printInternalTextures(pass);
            printKernelSequences(pass, up.height, upLow.height);
            if (options.operation == "render") {
                id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
                render(pass, up, down, upLow, downLow, gamma, commandBuffer);
                [commandBuffer commit];
                [commandBuffer waitUntilCompleted];
                if (commandBuffer.status == MTLCommandBufferStatusError) {
                    fail("Metal 执行失败: " + std::string(
                        commandBuffer.error.localizedDescription.UTF8String));
                }
                printOutput(gamma, options.printAll);
            }
            dlclose(image);
            return EXIT_SUCCESS;
          } @catch (NSException* exception) {
            std::cerr << "Objective-C 异常: " << exception.name.UTF8String
                      << ": " << exception.reason.UTF8String << '\n';
            return EXIT_FAILURE;
          }
        } catch (const std::exception& exception) {
            std::cerr << "错误: " << exception.what() << '\n';
            return EXIT_FAILURE;
        }
    }
}
