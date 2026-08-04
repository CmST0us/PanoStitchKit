// DJI Studio 1.1.45（build 26798）RawStitcher 四 seam 数值 oracle。
//
// 编译示例：
//   clang++ -std=c++17 -fobjc-arc -framework Foundation -framework Metal \
//     tools/research_raw_stitcher_oracle.mm \
//     -o /private/tmp/research_raw_stitcher_oracle
//
// 参数依次为：sRGB 宽、高、RAW 宽、高、产品、compensate、useLSC、帧号、
// 可选模型目录、可选模式。模式支持 single、repeat、toggle-lsc、
// toggle-comp、bad-srgb-format；ev_diff/w_div/h_div 使用 app 默认值 0/20/2。
// 本工具只研究已提取 seam 到产品 RawStitcher 输出的职责边界，不负责从
// 双鱼眼原图生成四张 seam。

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr const char* kFrameworks =
    "/Applications/DJI Studio.app/Contents/Frameworks";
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
    std::int32_t seam_height;
    std::int32_t seam_width;
    std::int32_t field_50;
    std::int32_t field_54;
    std::int32_t raw_height;
    std::int32_t raw_width;
    float crop_ratio_top;
    float crop_ratio_bottom;
    std::int32_t field_68;
    std::int32_t padding_6c;
    __unsafe_unretained NSString* product;
    bool field_78;
    bool sun_glare_low_level;
    bool use_dinfer;
    bool allow_list;
    std::int32_t backend_type;
};

static_assert(sizeof(StitcherSetupInfo) == 128U);
static_assert(offsetof(StitcherSetupInfo, seam_height) == 0x48U);
static_assert(offsetof(StitcherSetupInfo, raw_height) == 0x58U);
static_assert(offsetof(StitcherSetupInfo, product) == 0x70U);

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

int parsePositive(const char* text, const char* label) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 ||
        value > std::numeric_limits<std::int32_t>::max()) {
        fail(std::string("无效的 ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

bool parseBool(const char* text) {
    return std::string(text) == "1" || std::string(text) == "true";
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

std::vector<std::uint8_t> makeSrgb(int width,
                                   int height,
                                   bool lower,
                                   int frame) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            const int shift = lower ? 7 : 0;
            bytes[offset] = static_cast<std::uint8_t>(
                19 + ((x + shift) * 13 + y * 3 + frame * 11) % 211);
            bytes[offset + 1U] = static_cast<std::uint8_t>(
                23 + ((x + shift) * 5 + y * 17 + frame * 7) % 199);
            bytes[offset + 2U] = static_cast<std::uint8_t>(
                29 + ((x + shift) * 19 + y * 7 + frame * 5) % 191);
            bytes[offset + 3U] = 255U;
        }
    }
    return bytes;
}

std::vector<std::uint16_t> makeRaw(int width,
                                   int height,
                                   bool lower,
                                   int frame,
                                   bool biased) {
    std::vector<std::uint16_t> words(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            const std::uint32_t shift = lower ? 7U : 0U;
            std::uint32_t red =
                1000U + ((static_cast<std::uint32_t>(x) + shift) * 223U +
                         static_cast<std::uint32_t>(y) * 71U + frame * 101U) %
                            56000U;
            std::uint32_t green =
                2000U + ((static_cast<std::uint32_t>(x) + shift) * 137U +
                         static_cast<std::uint32_t>(y) * 191U + frame * 59U) %
                            54000U;
            std::uint32_t blue =
                3000U + ((static_cast<std::uint32_t>(x) + shift) * 89U +
                         static_cast<std::uint32_t>(y) * 251U + frame * 43U) %
                            52000U;
            if (lower && biased) {
                red = red / 2U + 9000U;
                green = green / 3U + 12000U;
                blue = blue / 2U + 7000U;
            }
            words[offset] = static_cast<std::uint16_t>(red);
            words[offset + 1U] = static_cast<std::uint16_t>(green);
            words[offset + 2U] = static_cast<std::uint16_t>(blue);
            words[offset + 3U] = 65535U;
        }
    }
    return words;
}

id<MTLTexture> makeTexture(id<MTLDevice> device,
                           MTLPixelFormat format,
                           int width,
                           int height,
                           const void* data,
                           std::size_t bytes_per_row,
                           NSString* label) {
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                       MTLTextureUsageRenderTarget;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    if (texture == nil) fail("无法创建 Metal 纹理");
    texture.label = label;
    [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0
                 withBytes:data
               bytesPerRow:bytes_per_row];
    return texture;
}

id initialize(Class stitcher_class, StitcherSetupInfo* setup) {
    using Init = id (*)(id, SEL, StitcherSetupInfo*);
    id allocated = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(
        reinterpret_cast<id>(stitcher_class), sel_registerName("alloc"));
    return reinterpret_cast<Init>(objc_msgSend)(
        allocated, sel_registerName("initWithRawStitcherInfo:"), setup);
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
                const int seam_width =
                    argc > 1 ? parsePositive(argv[1], "seam_width") : 960;
                const int seam_height =
                    argc > 2 ? parsePositive(argv[2], "seam_height") : 192;
                const int raw_width =
                    argc > 3 ? parsePositive(argv[3], "raw_width") : 960;
                const int raw_height =
                    argc > 4 ? parsePositive(argv[4], "raw_height") : 96;
                const std::string product = argc > 5 ? argv[5] : "10.1.0";
                const bool compensate = argc > 6 && parseBool(argv[6]);
                const bool use_lsc = argc > 7 && parseBool(argv[7]);
                const int frame = argc > 8 ? std::atoi(argv[8]) : 0;
                const char* model_root = argc > 9 ? argv[9] : kModelRoot;
                const std::string mode = argc > 10 ? argv[10] : "single";

                std::vector<std::pair<bool, bool>> calls;
                if (mode == "single" || mode == "bad-srgb-format") {
                    calls.emplace_back(compensate, use_lsc);
                } else if (mode == "repeat") {
                    calls.emplace_back(compensate, use_lsc);
                    calls.emplace_back(compensate, use_lsc);
                } else if (mode == "toggle-lsc") {
                    calls.emplace_back(compensate, false);
                    calls.emplace_back(compensate, true);
                    calls.emplace_back(compensate, false);
                } else if (mode == "toggle-comp") {
                    calls.emplace_back(false, use_lsc);
                    calls.emplace_back(true, use_lsc);
                    calls.emplace_back(false, use_lsc);
                } else {
                    fail("未知模式: " + mode);
                }

                load(std::string(kFrameworks) + "/libdInfer.dylib");
                load(std::string(kFrameworks) + "/libMNN.3.1.2.dylib");
                load(std::string(kFrameworks) +
                     "/openmcv2.framework/openmcv2");
                load(std::string(kFrameworks) + "/ml_fis.framework/ml_fis");
                load(std::string(kFrameworks) +
                     "/DualStitcher.framework/Versions/A/DualStitcher");

                id<MTLDevice> device = MTLCreateSystemDefaultDevice();
                id<MTLCommandQueue> queue = [device newCommandQueue];
                if (device == nil || queue == nil) fail("当前没有可用 Metal 队列");

                StitcherSetupInfo setup{};
                setup.device = device;
                setup.command_queue = queue;
                setup.pixel_format = MTLPixelFormatBGRA8Unorm;
                setup.stitch_method = 2;
                setup.resource_directory =
                    [NSString stringWithUTF8String:model_root];
                setup.seam_height = seam_height;
                setup.seam_width = seam_width;
                setup.raw_height = raw_height;
                setup.raw_width = raw_width;
                setup.crop_ratio_top = 1.645F;
                setup.crop_ratio_bottom = 1.645F;
                setup.product = [NSString stringWithUTF8String:product.c_str()];
                setup.use_dinfer = false;

                id stitcher = initialize(objc_getClass("Stitcher"), &setup);
                if (stitcher == nil) fail("initWithRawStitcherInfo: 返回 nil");
                using GetStatus = std::uint64_t (*)(id, SEL);
                using GetBool = BOOL (*)(id, SEL);
                const std::uint64_t init_status =
                    reinterpret_cast<GetStatus>(objc_msgSend)(
                        stitcher, sel_registerName("getStitchStatus"));
                const BOOL allocated = reinterpret_cast<GetBool>(objc_msgSend)(
                    stitcher, sel_registerName("isAllAllocated"));

                for (std::size_t call = 0; call < calls.size(); ++call) {
                    const bool call_compensate = calls[call].first;
                    const bool call_use_lsc = calls[call].second;
                    const auto srgb_up =
                        makeSrgb(seam_width, seam_height, false, frame);
                    const auto srgb_down =
                        makeSrgb(seam_width, seam_height, true, frame);
                    const auto raw_up = makeRaw(
                        raw_width, raw_height, false, frame, call_compensate);
                    const auto raw_down = makeRaw(
                        raw_width, raw_height, true, frame, call_compensate);
                    const MTLPixelFormat first_format =
                        mode == "bad-srgb-format" ? MTLPixelFormatRGBA8Unorm
                                                  : MTLPixelFormatBGRA8Unorm;
                    id<MTLTexture> texture0 = makeTexture(
                        device, first_format, seam_width, seam_height,
                        srgb_up.data(),
                        static_cast<std::size_t>(seam_width) * 4U,
                        @"raw-oracle-srgb-up");
                    id<MTLTexture> texture1 = makeTexture(
                        device, MTLPixelFormatBGRA8Unorm, seam_width,
                        seam_height, srgb_down.data(),
                        static_cast<std::size_t>(seam_width) * 4U,
                        @"raw-oracle-srgb-down");
                    id<MTLTexture> texture2 = makeTexture(
                        device, MTLPixelFormatRGBA16Uint, raw_width,
                        raw_height, raw_up.data(),
                        static_cast<std::size_t>(raw_width) * 8U,
                        @"raw-oracle-linear-up");
                    id<MTLTexture> texture3 = makeTexture(
                        device, MTLPixelFormatRGBA16Uint, raw_width,
                        raw_height, raw_down.data(),
                        static_cast<std::size_t>(raw_width) * 8U,
                        @"raw-oracle-linear-down");

                    using Stitch = id (*)(id, SEL, id, id, id, id, float,
                                          int, int, BOOL, BOOL);
                    id<MTLTexture> output =
                        reinterpret_cast<Stitch>(objc_msgSend)(
                            stitcher,
                            sel_registerName(
                                "rawStitchSeams:seam1:seam2:seam3:ev_diff:"
                                "w_div:h_div:isCompensate:useLSC:"),
                            texture0, texture1, texture2, texture3, 0.0F, 20,
                            2, call_compensate ? YES : NO,
                            call_use_lsc ? YES : NO);
                    if (output == nil) fail("rawStitchSeams 返回 nil");
                    waitQueue(queue);
                    const std::uint64_t status =
                        reinterpret_cast<GetStatus>(objc_msgSend)(
                            stitcher, sel_registerName("getStitchStatus"));
                    const std::size_t output_width = output.width;
                    const std::size_t output_height = output.height;
                    const MTLPixelFormat output_format = output.pixelFormat;
                    std::vector<std::uint8_t> bytes(
                        output_width * output_height * 8U);
                    [output getBytes:bytes.data()
                        bytesPerRow:output_width * 8U
                         fromRegion:MTLRegionMake2D(0, 0, output_width,
                                                    output_height)
                        mipmapLevel:0];
                    std::cout
                        << "mode=" << mode << " call=" << call
                        << " product=" << product << " low=" << seam_width
                        << 'x' << seam_height << " raw=" << raw_width << 'x'
                        << raw_height << " compensate=" << call_compensate
                        << " use_lsc=" << call_use_lsc
                        << " allocated=" << (allocated ? "YES" : "NO")
                        << " init_status=0x" << std::hex << init_status
                        << " status=0x" << status << std::dec
                        << " output=" << output_width << 'x' << output_height
                        << " format="
                        << static_cast<unsigned>(output_format)
                        << " fnv1a64=0x" << std::hex << std::setw(16)
                        << std::setfill('0')
                        << fnv1a64(bytes.data(), bytes.size()) << std::dec
                        << std::setfill(' ') << '\n';
                }
            } @catch (NSException* exception) {
                fail(std::string(exception.name.UTF8String) + ": " +
                     exception.reason.UTF8String);
            }
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "research_raw_stitcher_oracle: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
