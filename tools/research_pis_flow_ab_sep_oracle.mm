// DJI Studio 1.1.45（build 26798）PISFlowAB_Sep 两阶段数值 oracle。
//
// 本工具只动态加载本机已安装的产品 framework，不进入正式构建。它复现应用
// 并行 dynamic method=0 路由：CalcFlow 写 RGBA32Float 小流图，WarpFusion 再写最终
// seam。固定输入可用于锁定 00.1.0、10.1.0 与 10.2.0 的首帧、
// 次帧、reset、格式与功能开关行为。工具还直接检查 Stitcher 中的两个
// shared_ptr ivar，避免把 00.1.0 误标成二进制中保留但未命中的 PISFlow_Sep。

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <dlfcn.h>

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

static_assert(sizeof(StitcherSetupInfo) == 128);
static_assert(offsetof(StitcherSetupInfo, low_level_color_adjust) == 0x7b);

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

void load(const std::string& path) {
    if (dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL) == nullptr) {
        const char* error = dlerror();
        fail("dlopen " + path + ": " +
             (error != nullptr ? error : "未知错误"));
    }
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
            // 全覆盖可避开两路 alpha 同时无效时未定义的 render target 内容。
            bytes[offset + 3U] = 255U;
        }
    }
    return bytes;
}

struct FrameHashes {
    std::uint64_t flow = 0;
    std::uint64_t output = 0;
    std::uint64_t gamma = 0;
    bool has_gamma = false;
};

void* sharedPointerObject(id stitcher,
                          const char* ivar_name,
                          std::ptrdiff_t expected_offset) {
    Ivar ivar = class_getInstanceVariable(object_getClass(stitcher), ivar_name);
    if (ivar == nullptr) {
        fail(std::string("Stitcher 缺少 ivar: ") + ivar_name);
    }
    const std::ptrdiff_t offset = ivar_getOffset(ivar);
    if (offset != expected_offset) {
        fail(std::string("Stitcher ivar 偏移与 build 26798 不一致: ") +
             ivar_name);
    }
    const auto* bytes = static_cast<const std::uint8_t*>(
        (__bridge const void*)stitcher);
    void* pointee = nullptr;
    std::memcpy(&pointee, bytes + offset, sizeof(pointee));
    return pointee;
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
    // 应用通过 getOpticalFlowSizeWithStitcherType 分配的外部 flow 带 usage=7。
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                       MTLTextureUsageRenderTarget;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    if (texture == nil) fail("无法创建 RGBA32Float flow 纹理");
    texture.label = @"PISFlowAB-Sep-oracle-flow";
    return texture;
}

void waitQueue(id<MTLCommandQueue> queue) {
    id<MTLCommandBuffer> fence = [queue commandBuffer];
    [fence commit];
    [fence waitUntilCompleted];
    if (fence.status == MTLCommandBufferStatusError) {
        fail("Metal 队列失败: " +
             std::string(fence.error.localizedDescription.UTF8String));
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

FrameHashes runFrame(id stitcher,
                     id<MTLDevice> device,
                     id<MTLCommandQueue> queue,
                     MTLPixelFormat format,
                     int width,
                     int height,
                     int flow_width,
                     int flow_height,
                     int frame,
                     bool enable_sun_glare,
                     bool provide_gamma,
                     bool compensate,
                     bool use_lsc) {
    const std::vector<std::uint8_t> upper_bytes =
        makeFixture(width, height, true, frame);
    const std::vector<std::uint8_t> lower_bytes =
        makeFixture(width, height, false, frame);
    id<MTLTexture> upper = makeByteTexture(
        device, format, width, height, &upper_bytes, @"Sep-upper");
    id<MTLTexture> lower = makeByteTexture(
        device, format, width, height, &lower_bytes, @"Sep-lower");

    id<MTLTexture> flow = makeFlowTexture(device, flow_width, flow_height);
    id<MTLTexture> output = makeByteTexture(
        device, format, width, height, nullptr, @"Sep-output");
    constexpr int kGammaWidth = 128;
    constexpr int kGammaHeight = 64;
    const std::vector<std::uint8_t> gamma_bytes =
        makeFixture(kGammaWidth, kGammaHeight, true, frame + 9);
    id<MTLTexture> gamma = provide_gamma
        ? makeByteTexture(device,
                          format,
                          kGammaWidth,
                          kGammaHeight,
                          &gamma_bytes,
                          @"Sep-gamma")
        : nil;
    id<MTLFence> fence = [device newFence];
    if (fence == nil) fail("无法创建两阶段 MTLFence");

    using Calc = void (*)(id, SEL, id, id, BOOL, id, id, id);
    reinterpret_cast<Calc>(objc_msgSend)(
        stitcher,
        sel_registerName(
            "dynamicStitchCalcFlow:seam1:enableSG:sgGammaTex:bidir_flow:fence:"),
        upper,
        lower,
        enable_sun_glare ? YES : NO,
        gamma,
        flow,
        fence);

    using Warp = void (*)(id, SEL, id, id, id, id, id, BOOL, BOOL);
    reinterpret_cast<Warp>(objc_msgSend)(
        stitcher,
        sel_registerName(
            "dynamicStitchWarpFusion:seam1:bidir_flow:blended_out:fence:"
            "isCompensate:useLSC:"),
        upper,
        lower,
        flow,
        output,
        fence,
        compensate ? YES : NO,
        use_lsc ? YES : NO);

    const std::vector<std::uint8_t> flow_bytes = readBytes(flow, queue, 16U);
    const std::vector<std::uint8_t> output_bytes = readBytes(output, queue, 4U);
    FrameHashes hashes;
    hashes.flow = fnv1a64(flow_bytes.data(), flow_bytes.size());
    hashes.output = fnv1a64(output_bytes.data(), output_bytes.size());
    std::cout << "frame=" << frame << " flow=" << flow_width << 'x'
              << flow_height << " flow_hash=0x" << std::hex
              << std::setw(16) << std::setfill('0')
              << hashes.flow
              << " output_hash=0x" << std::setw(16)
              << hashes.output
              << std::dec << std::setfill(' ');
    if (gamma != nil) {
        const std::vector<std::uint8_t> gamma_output =
            readBytes(gamma, queue, 4U);
        hashes.gamma = fnv1a64(gamma_output.data(), gamma_output.size());
        hashes.has_gamma = true;
        std::cout << " gamma_hash=0x" << std::hex << std::setw(16)
                  << std::setfill('0')
                  << hashes.gamma
                  << std::dec << std::setfill(' ');
    }
    std::cout << '\n';
    return hashes;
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
                bool enable_sun_glare = false;
                bool provide_gamma = false;
                bool sun_glare_low_level = false;
                bool compensate = false;
                bool use_lsc = false;
                bool low_level_color_adjust = false;
                bool low_level_color_blend = false;
                for (int index = 5; index < argc; ++index) {
                    const std::string option = argv[index];
                    if (option == "sg") {
                        enable_sun_glare = true;
                        provide_gamma = true;
                    } else if (option == "sg-nil") {
                        enable_sun_glare = true;
                    } else if (option == "gamma-only") {
                        provide_gamma = true;
                    } else if (option == "sg-low") {
                        enable_sun_glare = true;
                        provide_gamma = true;
                        sun_glare_low_level = true;
                    } else if (option == "compensate") {
                        compensate = true;
                    } else if (option == "lsc") {
                        use_lsc = true;
                    } else if (option == "color-adjust") {
                        low_level_color_adjust = true;
                    } else if (option == "color-blend") {
                        low_level_color_blend = true;
                    } else {
                        fail("未知 oracle 选项: " + option);
                    }
                }
                const MTLPixelFormat format =
                    bgra ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatRGBA8Unorm;

                // 正式 DJI Studio 进程已由主可执行文件装入这些 @rpath 依赖；
                // 独立 oracle 必须显式复制加载顺序。
                load(std::string(kFrameworks) + "/libdInfer.dylib");
                load(std::string(kFrameworks) + "/libMNN.3.1.2.dylib");
                load(std::string(kFrameworks) +
                     "/openmcv2.framework/openmcv2");
                load(std::string(kFrameworks) + "/ml_fis.framework/ml_fis");
                load(kFramework);
                id<MTLDevice> device = MTLCreateSystemDefaultDevice();
                id<MTLCommandQueue> queue = [device newCommandQueue];
                if (device == nil || queue == nil) fail("当前无可用 Metal 队列");

                StitcherSetupInfo setup{};
                setup.device = device;
                setup.command_queue = queue;
                setup.pixel_format = format;
                setup.stitch_method = 0;
                if (low_level_color_adjust) {
                    setup.resource_directory =
                        [NSString stringWithUTF8String:kModelRoot];
                }
                setup.seam_height = height;
                setup.seam_width = width;
                // 应用的 method=0 分支保持 +0x50..+0x5c 为零；它们属于其他
                // 拼接方法的 fisheye 几何，不能为了“看起来有效”写成 seam 尺寸。
                setup.crop_ratio_top = 1.0F;
                setup.crop_ratio_bottom = 1.0F;
                setup.product = [NSString stringWithUTF8String:product.c_str()];
                setup.sun_glare_low_level = sun_glare_low_level;
                // NNColor 的正式分支位来自 setup +0x7b；setter 还会同步另一个
                // 运行时属性，oracle 必须像应用一样同时写入两处。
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

                void* ab_sep = sharedPointerObject(
                    stitcher, "_pis_flow_ab_sep", 88);
                void* plain_sep = sharedPointerObject(
                    stitcher, "_pis_flow_sep", 104);
                if (ab_sep == nullptr || plain_sep != nullptr) {
                    fail("并行 dynamic 未命中预期的 PISFlowAB_Sep ivar");
                }

                int flow_height = -1;
                int flow_width = -1;
                using GetFlowSize = void (*)(id, SEL, int*, int*);
                reinterpret_cast<GetFlowSize>(objc_msgSend)(
                    stitcher,
                    sel_registerName("getFlowSize:flow_w:"),
                    &flow_height,
                    &flow_width);
                constexpr int kExpectedFlowHeight = 30;
                const std::int64_t expected_width =
                    static_cast<std::int64_t>(width) * kExpectedFlowHeight /
                    height;
                if (flow_height != kExpectedFlowHeight ||
                    flow_width != expected_width) {
                    fail("getFlowSize 与 scale=1 无边框几何公式不一致");
                }

                std::cout << "product=" << product << " seam=" << width << 'x'
                          << height << " format=" << (bgra ? "BGRA8" : "RGBA8")
                          << " backend=PISFlowAB_Sep"
                          << " compensate=" << (compensate ? 1 : 0)
                          << " use_lsc=" << (use_lsc ? 1 : 0)
                          << " sg=" << (enable_sun_glare ? 1 : 0)
                          << " gamma=" << (provide_gamma ? 1 : 0)
                          << " sg_low=" << (sun_glare_low_level ? 1 : 0)
                          << " color_adjust="
                          << (low_level_color_adjust ? 1 : 0)
                          << " color_blend="
                          << (low_level_color_blend ? 1 : 0)
                          << '\n';
                const FrameHashes first = runFrame(stitcher,
                                                   device,
                                                   queue,
                                                   format,
                                                   width,
                                                   height,
                                                   flow_width,
                                                   flow_height,
                                                   0,
                                                   enable_sun_glare,
                                                   provide_gamma,
                                                   compensate,
                                                   use_lsc);
                (void)runFrame(stitcher,
                               device,
                               queue,
                               format,
                               width,
                               height,
                               flow_width,
                               flow_height,
                               1,
                               enable_sun_glare,
                               provide_gamma,
                               compensate,
                               use_lsc);
                using ResetTemporal = void (*)(id, SEL);
                reinterpret_cast<ResetTemporal>(objc_msgSend)(
                    stitcher, sel_registerName("resetTemporalState"));
                const FrameHashes after_reset = runFrame(stitcher,
                                                         device,
                                                         queue,
                                                         format,
                                                         width,
                                                         height,
                                                         flow_width,
                                                         flow_height,
                                                         0,
                                                         enable_sun_glare,
                                                         provide_gamma,
                                                         compensate,
                                                         use_lsc);
                // 产品 selector 只保证重置 PIS EMA 与补偿器的新帧标志。
                // 实测 compensate=true 的 GPU 归约在 reset 后存在两个合法
                // output 哈希，但 flow 总是精确恢复；不得把产品本身的这个
                // 非确定性伪装成 Host 的字节级承诺。
                if (first.flow != after_reset.flow ||
                    (!compensate && first.output != after_reset.output) ||
                    first.has_gamma != after_reset.has_gamma ||
                    first.gamma != after_reset.gamma) {
                    fail("resetTemporalState 后首帧哈希未恢复");
                }
                return EXIT_SUCCESS;
            } @catch (NSException* exception) {
                std::cerr << "Objective-C 异常: " << exception.name.UTF8String
                          << ": " << exception.reason.UTF8String << '\n';
                return EXIT_FAILURE;
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "错误: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
