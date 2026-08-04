// DJI Studio 1.1.45（build 26798）非并行 traditional dynamic / 普通 AI
// 完整补偿 selector 的数值 oracle。
//
// 编译示例：
//   clang++ -std=c++17 -fobjc-arc -Wall -Wextra -Wpedantic -Werror \
//     -framework Foundation -framework Metal \
//     tools/research_traditional_compensation_oracle.mm \
//     -o /private/tmp/research_traditional_compensation_oracle
//
// 参数：method(0/1) product width height compensate useLSC lowColorAdjust
//       lowColorBlend frame cropTop cropBottom。

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <dlfcn.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kFrameworks =
    "/Applications/DJI Studio.app/Contents/Frameworks";
constexpr const char* kDualStitcher =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "DualStitcher.framework/Versions/A/DualStitcher";
constexpr const char* kModelRoot =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "DualStitcher.framework/Versions/A/Resources/"
    "Stitcher-Mac.bundle/case_00/ai_stitcher_model";

struct StitcherSetupInfo {
    __unsafe_unretained id<MTLDevice> device;
    __unsafe_unretained id<MTLCommandQueue> command_queue;
    std::uint64_t pixel_format;
    std::int64_t stitch_method;
    __unsafe_unretained NSString* mask_0_path;
    __unsafe_unretained NSString* mask_1_path;
    __unsafe_unretained NSString* resource_directory;
    __unsafe_unretained NSString* field_38;
    __unsafe_unretained NSString* field_40;
    std::int32_t seam_height_wide;
    std::int32_t seam_width;
    std::int32_t single_fisheye_size;
    std::int32_t double_fisheye_size;
    std::int32_t field_58;
    std::int32_t field_5c;
    float crop_ratio_top;
    float crop_ratio_bottom;
    std::int32_t field_68;
    std::int32_t padding_6c;
    __unsafe_unretained NSString* product;
    bool field_78;
    bool sun_glare_low_level;
    bool use_dinfer;
    bool low_level_color_adjust;
    std::int32_t backend_type;
};

static_assert(sizeof(StitcherSetupInfo) == 128U);
static_assert(offsetof(StitcherSetupInfo, seam_height_wide) == 0x48U);
static_assert(offsetof(StitcherSetupInfo, product) == 0x70U);
static_assert(offsetof(StitcherSetupInfo, low_level_color_adjust) == 0x7bU);

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

int parseInt(const char* text, const char* label, int minimum) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < minimum ||
        value > std::numeric_limits<std::int32_t>::max()) {
        fail(std::string("无效的 ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

bool parseBool(const char* text) {
    return std::string(text) == "1" || std::string(text) == "true";
}

float parseRatio(const char* text, const char* label) {
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(value) ||
        value < 1.0F) {
        fail(std::string("无效的 ") + label + ": " + text);
    }
    return value;
}

void load(const std::string& path) {
    if (dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL) == nullptr) {
        const char* error = dlerror();
        fail("dlopen " + path + ": " +
             (error != nullptr ? error : "未知错误"));
    }
}

std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t size) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (std::size_t index = 0; index < size; ++index) {
        hash ^= data[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

template <typename Value>
Value readRaw(const void* object, std::size_t offset) {
    Value value{};
    std::memcpy(&value,
                static_cast<const std::uint8_t*>(object) + offset,
                sizeof(value));
    return value;
}

std::vector<std::uint8_t> makeInput(int width,
                                    int height,
                                    bool lower,
                                    int frame) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            const int shifted_x = x + (lower ? 11 : 0);
            int blue = 17 + (shifted_x * 13 + y * 7 + frame * 5) % 211;
            int green = 23 + (shifted_x * 5 + y * 17 + frame * 11) % 199;
            int red = 31 + (shifted_x * 19 + y * 3 + frame * 7) % 191;
            if (lower) {
                blue = blue / 2 + 57;
                green = green / 3 + 83;
                red = red * 2 / 3 + 41;
            }
            bytes[offset] = static_cast<std::uint8_t>(blue);
            bytes[offset + 1U] = static_cast<std::uint8_t>(green);
            bytes[offset + 2U] = static_cast<std::uint8_t>(red);
            // 中央重叠区有效，外侧各保留一段透明区，便于观察边界刷新。
            const bool valid = lower ? y >= height / 5 : y < height * 4 / 5;
            bytes[offset + 3U] = valid ? 255U : 0U;
        }
    }
    return bytes;
}

id<MTLTexture> makeTexture(id<MTLDevice> device,
                           int width,
                           int height,
                           const std::vector<std::uint8_t>& bytes,
                           NSString* label) {
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:
                                  MTLPixelFormatBGRA8Unorm
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                       MTLTextureUsageRenderTarget;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    if (texture == nil) fail("无法创建输入纹理");
    texture.label = label;
    [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0
                 withBytes:bytes.data()
               bytesPerRow:static_cast<NSUInteger>(width) * 4U];
    return texture;
}

int deviceType(const std::string& product) {
    if (product == "10.2.0") return 4;
    if (product == "53.0.0") return 3;
    return 2;
}

void waitQueue(id<MTLCommandQueue> queue) {
    id<MTLCommandBuffer> buffer = [queue commandBuffer];
    [buffer commit];
    [buffer waitUntilCompleted];
    if (buffer.status == MTLCommandBufferStatusError) {
        fail("Metal 命令失败: " +
             std::string(buffer.error.localizedDescription.UTF8String));
    }
}

}  // 匿名命名空间

int main(int argc, char** argv) {
    try {
        @autoreleasepool {
            @try {
                const int method = argc > 1 ? parseInt(argv[1], "method", 0) : 0;
                const std::string product = argc > 2 ? argv[2] : "10.1.0";
                const int width = argc > 3 ? parseInt(argv[3], "width", 1) : 960;
                const int height = argc > 4 ? parseInt(argv[4], "height", 1) : 96;
                const bool compensate = argc > 5 && parseBool(argv[5]);
                const bool use_lsc = argc > 6 && parseBool(argv[6]);
                const bool low_adjust = argc > 7 && parseBool(argv[7]);
                const bool low_blend = argc > 8 && parseBool(argv[8]);
                const int frame = argc > 9 ? parseInt(argv[9], "frame", 0) : 0;
                const float crop_top =
                    argc > 10 ? parseRatio(argv[10], "cropTop") : 1.0F;
                const float crop_bottom =
                    argc > 11 ? parseRatio(argv[11], "cropBottom") : crop_top;
                if (method != 0 && method != 1) fail("method 只允许 0 或 1");

                load(std::string(kFrameworks) + "/libdInfer.dylib");
                load(std::string(kFrameworks) + "/libMNN.3.1.2.dylib");
                load(std::string(kFrameworks) +
                     "/openmcv2.framework/openmcv2");
                load(std::string(kFrameworks) + "/ml_fis.framework/ml_fis");
                load(kDualStitcher);

                id<MTLDevice> device = MTLCreateSystemDefaultDevice();
                id<MTLCommandQueue> queue = [device newCommandQueue];
                if (device == nil || queue == nil) fail("当前没有可用 Metal 队列");

                StitcherSetupInfo setup{};
                setup.device = device;
                setup.command_queue = queue;
                setup.pixel_format = MTLPixelFormatBGRA8Unorm;
                setup.stitch_method = method;
                if (method == 1 || low_adjust) {
                    setup.resource_directory =
                        [NSString stringWithUTF8String:kModelRoot];
                }
                setup.seam_height_wide = height;
                setup.seam_width = width;
                // DJIStudio 正式 non-parallel dynamic/ordinary-AI setup 先整块
                // 清零，且不写 +0x50/+0x54/+0x58/+0x5c；oracle 固定保留零。
                setup.crop_ratio_top = crop_top;
                setup.crop_ratio_bottom = crop_bottom;
                setup.product =
                    [NSString stringWithUTF8String:product.c_str()];
                setup.use_dinfer = false;
                // +0x7b 决定初始化时是否创建并启用 NNColor 路由；公开属性
                // +0x2e9 是另一份帧级开关。正式应用会把两者设为同一值。
                setup.low_level_color_adjust = low_adjust;

                Class stitcher_class = objc_getClass("Stitcher");
                using Init = id (*)(id, SEL, StitcherSetupInfo*);
                id allocated = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(
                    reinterpret_cast<id>(stitcher_class), sel_registerName("alloc"));
                id stitcher = reinterpret_cast<Init>(objc_msgSend)(
                    allocated, sel_registerName("initWithStitcherInfo:"), &setup);
                if (stitcher == nil) fail("initWithStitcherInfo: 返回 nil");

                const void* stitcher_object = (__bridge const void*)stitcher;
                const void* shared_context =
                    readRaw<const void*>(stitcher_object, 0x8U);
                if (shared_context == nullptr) fail("Stitcher shared context 为空");
                const std::uint32_t context_core_height =
                    readRaw<std::uint32_t>(shared_context, 0x40U);
                const std::uint32_t context_width =
                    readRaw<std::uint32_t>(shared_context, 0x44U);
                const std::uint32_t context_wide_height =
                    readRaw<std::uint32_t>(shared_context, 0x48U);

                using SetBool = void (*)(id, SEL, BOOL);
                reinterpret_cast<SetBool>(objc_msgSend)(
                    stitcher, sel_registerName("setLowLevelColorAdjust:"),
                    low_adjust ? YES : NO);
                reinterpret_cast<SetBool>(objc_msgSend)(
                    stitcher, sel_registerName("setLowLevelColorBlend:"),
                    low_blend ? YES : NO);

                using GetStatus = std::uint64_t (*)(id, SEL);
                using GetBool = BOOL (*)(id, SEL);
                const std::uint64_t init_status =
                    reinterpret_cast<GetStatus>(objc_msgSend)(
                        stitcher, sel_registerName("getStitchStatus"));
                const BOOL all_allocated = reinterpret_cast<GetBool>(objc_msgSend)(
                    stitcher, sel_registerName("isAllAllocated"));

                const auto upper_bytes = makeInput(width, height, false, frame);
                const auto lower_bytes = makeInput(width, height, true, frame);
                id<MTLTexture> upper = makeTexture(
                    device, width, height, upper_bytes, @"traditional-upper");
                id<MTLTexture> lower = makeTexture(
                    device, width, height, lower_bytes, @"traditional-lower");

                id<MTLTexture> output = nil;
                if (method == 0) {
                    using Flow = id<MTLTexture> (*)(
                        id, SEL, id<MTLTexture>, id<MTLTexture>, BOOL, BOOL,
                        BOOL, int, BOOL, id<MTLTexture>);
                    output = reinterpret_cast<Flow>(objc_msgSend)(
                        stitcher,
                        sel_registerName(
                            "FlowStitchSeams:seam1:isDynamic:isCompensate:"
                            "useLSC:deviceType:enableSunGlare:sgGammaTex:"),
                        upper, lower, YES, compensate ? YES : NO,
                        use_lsc ? YES : NO, deviceType(product), NO, nil);
                } else {
                    using Ai = id<MTLTexture> (*)(
                        id, SEL, id<MTLTexture>, id<MTLTexture>, BOOL, BOOL,
                        BOOL, id<MTLTexture>);
                    output = reinterpret_cast<Ai>(objc_msgSend)(
                        stitcher,
                        sel_registerName(
                            "aiStitchSeams:seam1:isCompensate:useLSC:"
                            "enableSunGlare:sgGammaTex:"),
                        upper, lower, compensate ? YES : NO,
                        use_lsc ? YES : NO, NO, nil);
                }
                if (output == nil) fail("完整 selector 返回 nil");
                waitQueue(queue);

                const std::size_t output_width = output.width;
                const std::size_t output_height = output.height;
                if (output.pixelFormat != MTLPixelFormatBGRA8Unorm) {
                    fail("完整 selector 返回了非 BGRA8 纹理");
                }
                std::vector<std::uint8_t> bytes(
                    output_width * output_height * 4U);
                [output getBytes:bytes.data()
                    bytesPerRow:output_width * 4U
                     fromRegion:MTLRegionMake2D(
                                    0, 0, output_width, output_height)
                    mipmapLevel:0];
                const std::uint64_t status =
                    reinterpret_cast<GetStatus>(objc_msgSend)(
                        stitcher, sel_registerName("getStitchStatus"));

                std::cout << "method=" << method << " product=" << product
                          << " size=" << width << 'x' << height
                          << " compensate=" << compensate
                          << " use_lsc=" << use_lsc
                          << " low_adjust=" << low_adjust
                          << " low_blend=" << low_blend
                          << " crop=" << crop_top << '/' << crop_bottom
                          << " context=" << context_width << 'x'
                          << context_wide_height << "->"
                          << context_core_height
                          << " allocated=" << (all_allocated ? "YES" : "NO")
                          << " init_status=0x" << std::hex << init_status
                          << " status=0x" << status << std::dec
                          << " output=" << output_width << 'x' << output_height
                          << " fnv1a64=0x" << std::hex << std::setw(16)
                          << std::setfill('0')
                          << fnv1a64(bytes.data(), bytes.size()) << std::dec
                          << std::setfill(' ') << '\n';
            } @catch (NSException* exception) {
                fail(std::string(exception.name.UTF8String) + ": " +
                     exception.reason.UTF8String);
            }
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "research_traditional_compensation_oracle: "
                  << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
