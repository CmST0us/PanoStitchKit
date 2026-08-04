// DJI Studio 1.1.45（build 26798）PISFlowAi_Sep 两阶段数值 oracle。
//
// 本工具只动态加载本机产品 framework，不进入正式 SDK 构建。它复现应用普通
// 并行 AI（method=1）路径，查询产品报告的 flow 尺寸，并分别调用 CalcFlow 与
// WarpFusion。固定输入用于核对产品、物理像素格式、首帧/次帧和 reset 行为。
//
// 研究时也允许显式传入 53.0.0，以探测 framework 内部保留、但 DJI Studio
// 主程序正式路由不可达的 PISFlowAiAB_Sep。该模式只用于逆向核验，不能作为
// “主程序会启用 53.0.0 并行 AI”的证据。

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kFramework =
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
    std::int32_t seam_height;
    std::int32_t seam_width;
    std::int32_t field_50;
    std::int32_t field_54;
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
    std::int32_t field_7c;
};

static_assert(sizeof(StitcherSetupInfo) == 128U);

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

int parseDimension(const char* text, const char* label) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 ||
        value > std::numeric_limits<std::int32_t>::max()) {
        fail(std::string("无效的 ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parseRatio(const char* text) {
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(value) ||
        value < 1.0F ||
        static_cast<double>(value) >
            static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
        fail(std::string("无效的 crop ratio: ") + text);
    }
    return value;
}

std::uint64_t fnv1a64(const std::uint8_t* data, std::size_t size) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (std::size_t index = 0; index < size; ++index) {
        hash ^= data[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::vector<std::uint8_t> makeFixture(int width,
                                      int height,
                                      bool upper,
                                      int frame) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            if (upper) {
                bytes[offset] = static_cast<std::uint8_t>(
                    17 + (x * 13 + y * 3 + frame * 7) % 181);
                bytes[offset + 1U] = static_cast<std::uint8_t>(
                    29 + (x * 5 + y * 11 + frame * 3) % 173);
                bytes[offset + 2U] = static_cast<std::uint8_t>(
                    41 + (x * 7 + y * 17 + frame * 5) % 157);
            } else {
                bytes[offset] = static_cast<std::uint8_t>(
                    231 - (x * 3 + y * 19 + frame * 5) % 181);
                bytes[offset + 1U] = static_cast<std::uint8_t>(
                    219 - (x * 17 + y * 5 + frame * 7) % 173);
                bytes[offset + 2U] = static_cast<std::uint8_t>(
                    207 - (x * 11 + y * 7 + frame * 3) % 157);
            }
            bytes[offset + 3U] = 255U;
        }
    }
    return bytes;
}

id<MTLTexture> makeByteTexture(id<MTLDevice> device,
                               MTLPixelFormat format,
                               int width,
                               int height,
                               const std::vector<std::uint8_t>* bytes,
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
    if (texture == nil) fail("无法创建字节纹理");
    texture.label = label;
    if (bytes != nullptr) {
        [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
                   mipmapLevel:0
                     withBytes:bytes->data()
                   bytesPerRow:static_cast<NSUInteger>(width) * 4U];
    }
    return texture;
}

id<MTLTexture> makeFlowTexture(id<MTLDevice> device,
                               int width,
                               int height) {
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:
                                  MTLPixelFormatRGBA32Float
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                       MTLTextureUsageRenderTarget;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    if (texture == nil) fail("无法创建 RGBA32Float flow 纹理");
    texture.label = @"PISFlowAi-Sep-oracle-flow";
    return texture;
}

std::vector<std::uint8_t> makeGammaFixture() {
    constexpr std::size_t kGammaWidth = 789U;
    constexpr std::size_t kGammaHeight = 394U;
    std::vector<std::uint8_t> bytes(kGammaWidth * kGammaHeight * 8U);
    for (std::size_t index = 0; index < bytes.size(); ++index) {
        bytes[index] = static_cast<std::uint8_t>((index * 37U + 0x55U) & 0xffU);
    }
    return bytes;
}

id<MTLTexture> makeGammaTexture(
    id<MTLDevice> device,
    const std::vector<std::uint8_t>& bytes) {
    constexpr NSUInteger kGammaWidth = 789U;
    constexpr NSUInteger kGammaHeight = 394U;
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:
                                  MTLPixelFormatRGBA16Float
                                                           width:kGammaWidth
                                                          height:kGammaHeight
                                                       mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                       MTLTextureUsageRenderTarget;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    if (texture == nil) fail("无法创建 789x394 RGBA16Float gamma 纹理");
    texture.label = @"PISFlowAi-Sep-oracle-gamma";
    [texture replaceRegion:MTLRegionMake2D(0, 0, kGammaWidth, kGammaHeight)
               mipmapLevel:0
                 withBytes:bytes.data()
               bytesPerRow:kGammaWidth * 8U];
    return texture;
}

void waitQueue(id<MTLCommandQueue> queue) {
    id<MTLCommandBuffer> completion = [queue commandBuffer];
    [completion commit];
    [completion waitUntilCompleted];
    if (completion.status == MTLCommandBufferStatusError) {
        fail("Metal 队列失败: " +
             std::string(completion.error.localizedDescription.UTF8String));
    }
}

std::vector<std::uint8_t> readBytes(id<MTLTexture> texture,
                                    id<MTLCommandQueue> queue,
                                    std::size_t bytes_per_pixel) {
    waitQueue(queue);
    std::vector<std::uint8_t> bytes(
        texture.width * texture.height * bytes_per_pixel);
    [texture getBytes:bytes.data()
          bytesPerRow:texture.width * bytes_per_pixel
           fromRegion:MTLRegionMake2D(0, 0, texture.width, texture.height)
          mipmapLevel:0];
    return bytes;
}

id initializeStitcher(Class stitcher_class, StitcherSetupInfo* setup) {
    using Message = id (*)(id, SEL, StitcherSetupInfo*);
    id allocated = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(
        reinterpret_cast<id>(stitcher_class), sel_registerName("alloc"));
    return reinterpret_cast<Message>(objc_msgSend)(
        allocated, sel_registerName("initWithStitcherInfoSep:"), setup);
}

std::uint64_t runFrame(id stitcher,
                       id<MTLDevice> device,
                       id<MTLCommandQueue> queue,
                       MTLPixelFormat format,
                       int width,
                       int input_height,
                       int output_height,
                       int flow_width,
                       int flow_height,
                       int frame,
                       bool enable_sg,
                       bool provide_gamma,
                       bool compensate,
                       bool use_lsc,
                       bool expect_gamma_unchanged) {
    const std::vector<std::uint8_t> upper_bytes =
        makeFixture(width, input_height, true, frame);
    const std::vector<std::uint8_t> lower_bytes =
        makeFixture(width, input_height, false, frame);
    id<MTLTexture> upper = makeByteTexture(
        device, format, width, input_height, &upper_bytes, @"AiSep-upper");
    id<MTLTexture> lower = makeByteTexture(
        device, format, width, input_height, &lower_bytes, @"AiSep-lower");
    id<MTLTexture> flow = makeFlowTexture(device, flow_width, flow_height);
    id<MTLTexture> output = makeByteTexture(
        device, format, width, output_height, nullptr, @"AiSep-output");
    const std::vector<std::uint8_t> gamma_fixture = makeGammaFixture();
    id<MTLTexture> gamma =
        provide_gamma ? makeGammaTexture(device, gamma_fixture) : nil;
    id<MTLFence> fence = [device newFence];
    if (fence == nil) fail("无法创建两阶段 MTLFence");

    using Calc = void (*)(id, SEL, id, id, BOOL, id, id, id);
    reinterpret_cast<Calc>(objc_msgSend)(
        stitcher,
        sel_registerName(
            "aiStitchCalcFlow:seam1:enableSG:sgGammaTex:flowLr:fence:"),
        upper,
        lower,
        enable_sg ? YES : NO,
        gamma,
        flow,
        fence);
    using GetStatus = std::uint64_t (*)(id, SEL);
    const std::uint64_t calc_status =
        reinterpret_cast<GetStatus>(objc_msgSend)(
            stitcher, sel_registerName("getStitchStatus"));

    using Warp = void (*)(id, SEL, id, id, id, id, id, BOOL, BOOL);
    reinterpret_cast<Warp>(objc_msgSend)(
        stitcher,
        sel_registerName(
            "aiStitchWarpFusion:seam1:flowLr:blended_out:fence:"
            "isCompensate:useLSC:"),
        upper,
        lower,
        flow,
        output,
        fence,
        compensate ? YES : NO,
        use_lsc ? YES : NO);
    const std::uint64_t warp_status =
        reinterpret_cast<GetStatus>(objc_msgSend)(
            stitcher, sel_registerName("getStitchStatus"));

    const std::vector<std::uint8_t> flow_bytes = readBytes(flow, queue, 16U);
    const std::vector<std::uint8_t> output_bytes = readBytes(output, queue, 4U);
    if (gamma != nil) {
        const std::vector<std::uint8_t> gamma_output =
            readBytes(gamma, queue, 8U);
        const std::uint64_t before_hash =
            fnv1a64(gamma_fixture.data(), gamma_fixture.size());
        const std::uint64_t after_hash =
            fnv1a64(gamma_output.data(), gamma_output.size());
        std::cout << "frame=" << frame << " gamma_hash=0x" << std::hex
                  << std::setw(16) << std::setfill('0') << after_hash
                  << std::dec << std::setfill(' ') << '\n';
        if (expect_gamma_unchanged && before_hash != after_hash) {
            fail("普通 PISFlowAi_Sep 意外改写了 gamma");
        }
    }
    const std::uint64_t output_hash =
        fnv1a64(output_bytes.data(), output_bytes.size());
    std::cout << "frame=" << frame << " flow_hash=0x" << std::hex
              << std::setw(16) << std::setfill('0')
              << fnv1a64(flow_bytes.data(), flow_bytes.size())
              << " output_hash=0x" << std::setw(16) << output_hash
              << " calc_status=0x" << calc_status
              << " warp_status=0x" << warp_status
              << std::dec << std::setfill(' ') << '\n';
    return output_hash;
}

}  // 命名空间

int main(int argc, char** argv) {
    try {
        @autoreleasepool {
            @try {
                const std::string product = argc > 1 ? argv[1] : "10.1.0";
                const int width = argc > 2 ? parseDimension(argv[2], "width") : 960;
                const int height = argc > 3 ? parseDimension(argv[3], "height") : 96;
                const bool bgra = argc <= 4 || std::string(argv[4]) != "rgba";
                const bool use_dinfer = argc <= 5 || std::string(argv[5]) != "mnn";
                const float crop_ratio_top = argc > 6 ? parseRatio(argv[6]) : 1.0F;
                const float crop_ratio_bottom =
                    argc > 7 ? parseRatio(argv[7]) : crop_ratio_top;
                const std::string sg_mode = argc > 8 ? argv[8] : "00";
                if (sg_mode != "00" && sg_mode != "01" &&
                    sg_mode != "10" && sg_mode != "11") {
                    fail("SG 组合必须是 00/01/10/11（enable/gamma）");
                }
                const bool enable_sg = sg_mode[0] == '1';
                const bool provide_gamma = sg_mode[1] == '1';
                const bool compensate = argc > 9 && std::string(argv[9]) == "1";
                const bool use_lsc = argc > 10 && std::string(argv[10]) == "1";
                const bool low_level_color_adjust =
                    argc > 11 && std::string(argv[11]) == "1";
                const bool low_level_color_blend =
                    argc > 12 && std::string(argv[12]) == "1";
                const bool private_ai_ab_sep = product == "53.0.0";
                const MTLPixelFormat format =
                    bgra ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatRGBA8Unorm;

                void* image = dlopen(kFramework, RTLD_NOW | RTLD_LOCAL);
                if (image == nullptr) fail(std::string("dlopen: ") + dlerror());
                id<MTLDevice> device = MTLCreateSystemDefaultDevice();
                id<MTLCommandQueue> queue = [device newCommandQueue];
                if (device == nil || queue == nil) fail("当前无可用 Metal 队列");

                StitcherSetupInfo setup{};
                setup.device = device;
                setup.command_queue = queue;
                setup.pixel_format = format;
                setup.stitch_method = 1;
                setup.resource_directory =
                    [NSString stringWithUTF8String:kModelRoot];
                setup.seam_height = height;
                setup.seam_width = width;
                setup.crop_ratio_top = crop_ratio_top;
                setup.crop_ratio_bottom = crop_ratio_bottom;
                setup.product = [NSString stringWithUTF8String:product.c_str()];
                setup.use_dinfer = use_dinfer;
                setup.low_level_color_adjust = low_level_color_adjust;

                Class stitcher_class = objc_getClass("Stitcher");
                id stitcher = initializeStitcher(stitcher_class, &setup);
                if (stitcher == nil) fail("initWithStitcherInfoSep: 返回 nil");
                using SetBool = void (*)(id, SEL, BOOL);
                reinterpret_cast<SetBool>(objc_msgSend)(
                    stitcher,
                    sel_registerName("setLowLevelColorAdjust:"),
                    low_level_color_adjust ? YES : NO);
                reinterpret_cast<SetBool>(objc_msgSend)(
                    stitcher,
                    sel_registerName("setLowLevelColorBlend:"),
                    low_level_color_blend ? YES : NO);
                using GetBool = BOOL (*)(id, SEL);
                using GetStatus = std::uint64_t (*)(id, SEL);
                using GetSize = void (*)(id, SEL, int*, int*);
                const BOOL allocated = reinterpret_cast<GetBool>(objc_msgSend)(
                    stitcher, sel_registerName("isAllAllocated"));
                const std::uint64_t status =
                    reinterpret_cast<GetStatus>(objc_msgSend)(
                        stitcher, sel_registerName("getStitchStatus"));
                int flow_height = 0;
                int flow_width = 0;
                reinterpret_cast<GetSize>(objc_msgSend)(
                    stitcher,
                    sel_registerName("getAiFlowLrSize:flow_w:"),
                    &flow_height,
                    &flow_width);
                const float core_factor =
                    2.0F * std::min(crop_ratio_top, crop_ratio_bottom) /
                    (crop_ratio_top + crop_ratio_bottom);
                int core_height = static_cast<int>(
                    std::round(core_factor * static_cast<float>(height)));
                // SharedContext 先以 float 求差，再提升为 double 比较。
                if (static_cast<double>(std::fabs(core_factor - 1.0F)) >
                    1.0e-6) {
                    core_height &= ~1;
                }
                // 私有 AiAB_Sep 的外部 flow 纹理由 PISFlowAiAB_Sep 自己按
                // Hwide 创建；即使 active crop 改变 coreH，产品查询仍使用
                // floor(width*48/Hwide)。普通 AiSep 则按 coreH。
                const int formula_width =
                    width * 48 /
                    (private_ai_ab_sep ? height : core_height);
                std::cout << "product=" << product << " seam=" << width << 'x'
                          << height << " format=" << (bgra ? "BGRA8" : "RGBA8")
                          << " backend=" << (use_dinfer ? "dInfer" : "MNN")
                          << " crop=" << crop_ratio_top << '/'
                          << crop_ratio_bottom
                          << " sg=" << sg_mode
                          << " compensate=" << (compensate ? 1 : 0)
                          << " use_lsc=" << (use_lsc ? 1 : 0)
                          << " low_adjust=" << (low_level_color_adjust ? 1 : 0)
                          << " low_blend=" << (low_level_color_blend ? 1 : 0)
                          << " allocated=" << (allocated ? "YES" : "NO")
                          << " status=0x" << std::hex << status << std::dec
                          << " core_height=" << core_height
                          << " reported_flow=" << flow_width << 'x' << flow_height
                          << " formula_flow=" << formula_width << "x48\n";
                if (!allocated || flow_width <= 0 || flow_height <= 0) {
                    fail("产品没有完成 PISFlowAi_Sep 初始化");
                }
                if (flow_height != 48 || flow_width != formula_width) {
                    fail("产品报告的 AI flow 尺寸与反汇编公式不一致");
                }

                const std::uint64_t first = runFrame(
                    stitcher, device, queue, format, width, height,
                    core_height, flow_width, flow_height, 0, enable_sg,
                    provide_gamma, compensate, use_lsc,
                    !private_ai_ab_sep);
                const std::uint64_t second = runFrame(
                    stitcher, device, queue, format, width, height,
                    core_height, flow_width, flow_height, 1, enable_sg,
                    provide_gamma, compensate, use_lsc,
                    !private_ai_ab_sep);
                reinterpret_cast<void (*)(id, SEL)>(objc_msgSend)(
                    stitcher, sel_registerName("resetTemporalState"));
                const std::uint64_t reset_first = runFrame(
                    stitcher, device, queue, format, width, height,
                    core_height, flow_width, flow_height, 0, enable_sg,
                    provide_gamma, compensate, use_lsc,
                    !private_ai_ab_sep);
                std::cout << "first=0x" << std::hex << std::setw(16)
                          << std::setfill('0') << first << " second=0x"
                          << std::setw(16) << second << " reset_first=0x"
                          << std::setw(16) << reset_first << std::dec
                          << std::setfill(' ') << '\n';
                // build 26798 的 resetTemporalState 没有触及普通
                // PISFlowAi_Sep 实例；这里故意把“未恢复”锁为产品边界。
                if (!private_ai_ab_sep && first == reset_first) {
                    fail("resetTemporalState 意外恢复了 PISFlowAi_Sep 首帧");
                }
                dlclose(image);
            } @catch (NSException* exception) {
                fail(std::string(exception.name.UTF8String) + ": " +
                     exception.reason.UTF8String);
            }
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "research_pis_flow_ai_sep_oracle: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
