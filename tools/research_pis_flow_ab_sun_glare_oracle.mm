// DJI Studio 1.1.45（build 26798）传统 PISFlow/PISFlowAB SunGlare 路由 oracle。
//
// 该工具不进入正式构建。它动态加载 DualStitcher，拦截 SunGlarePass 的
// enableSG/render 调用，并记录 simple/FlowStitch 对输入 seam 与 gamma 的副作用。
//
// 编译：
//   xcrun clang++ -std=c++17 -fobjc-arc \
//     tools/research_pis_flow_ab_sun_glare_oracle.mm \
//     -framework Foundation -framework Metal \
//     -o /private/tmp/research_pis_flow_ab_sun_glare_oracle
//
// 运行：
//   DYLD_FRAMEWORK_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
//   DYLD_LIBRARY_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
//     /private/tmp/research_pis_flow_ab_sun_glare_oracle \
//       simple --enable 1 --gamma present

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cstddef>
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

constexpr const char* kFramework =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "DualStitcher.framework/Versions/A/DualStitcher";

struct StitcherSetupInfo {
    __unsafe_unretained id<MTLDevice> device;
    __unsafe_unretained id<MTLCommandQueue> command_queue;
    std::uint64_t pixel_format;
    std::int64_t stitch_method;
    __unsafe_unretained NSString* mask00_path;
    __unsafe_unretained NSString* mask01_path;
    __unsafe_unretained NSString* resource_directory;
    __unsafe_unretained NSString* field38;
    __unsafe_unretained NSString* field40;
    std::int32_t seam_height;
    std::int32_t seam_width;
    std::int32_t field50;
    std::int32_t field54;
    std::int32_t field58;
    std::int32_t field5c;
    float crop_ratio_top;
    float crop_ratio_bottom;
    std::int32_t field68;
    std::int32_t padding6c;
    __unsafe_unretained NSString* product;
    bool field78;
    bool sun_glare_low_level;
    bool field7a;
    bool allow_list;
    std::int32_t field7c;
};

static_assert(sizeof(StitcherSetupInfo) == 128);

struct Options {
    std::string operation = "simple";
    int width = 128;
    int height = 32;
    int gamma_width = 128;
    int gamma_height = 64;
    int enable = 1;
    int device_type = 2;
    int stitch_method = 4;
    bool gamma_present = true;
    bool low_level = false;
    bool bgra = false;
    bool use_sep_initializer = true;
    std::string product = "53.0.0";
    std::string dump_prefix;
};

using RenderImp = void (*)(id, SEL, id<MTLTexture>, id<MTLTexture>,
                           id<MTLTexture>, id<MTLTexture>, id<MTLTexture>,
                           id<MTLCommandBuffer>);
using EnableImp = void (*)(id, SEL, BOOL);

RenderImp g_render_imp = nullptr;
EnableImp g_enable_imp = nullptr;
int g_render_count = 0;
int g_enable_count = 0;
int g_last_enable = -1;
id<MTLBuffer> g_upper_low_capture = nil;
id<MTLBuffer> g_lower_low_capture = nil;
NSUInteger g_low_width = 0;
NSUInteger g_low_height = 0;
NSUInteger g_low_bytes_per_row = 0;

struct StageCapture {
    std::string name;
    __strong id<MTLBuffer> buffer = nil;
    NSUInteger width = 0;
    NSUInteger height = 0;
    NSUInteger bytes_per_pixel = 0;
    NSUInteger bytes_per_row = 0;
};

std::vector<StageCapture> g_stage_captures;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

int parseInt(const char* text, const char* name, int minimum) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < minimum ||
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
            options.width = parseInt(next("--width"), "width", 1);
        } else if (argument == "--height") {
            options.height = parseInt(next("--height"), "height", 1);
        } else if (argument == "--gamma-width") {
            options.gamma_width =
                parseInt(next("--gamma-width"), "gamma-width", 1);
        } else if (argument == "--gamma-height") {
            options.gamma_height =
                parseInt(next("--gamma-height"), "gamma-height", 1);
        } else if (argument == "--enable") {
            options.enable = parseInt(next("--enable"), "enable", 0);
        } else if (argument == "--device") {
            options.device_type = parseInt(next("--device"), "device", 0);
        } else if (argument == "--method") {
            options.stitch_method = parseInt(next("--method"), "method", 0);
        } else if (argument == "--gamma") {
            const std::string value = next("--gamma");
            if (value == "present") {
                options.gamma_present = true;
            } else if (value == "nil") {
                options.gamma_present = false;
            } else {
                fail("--gamma 只能是 present 或 nil");
            }
        } else if (argument == "--low-level") {
            options.low_level = parseInt(next("--low-level"),
                                         "low-level", 0) != 0;
        } else if (argument == "--format") {
            const std::string value = next("--format");
            if (value == "rgba8") {
                options.bgra = false;
            } else if (value == "bgra8") {
                options.bgra = true;
            } else {
                fail("--format 只能是 rgba8 或 bgra8");
            }
        } else if (argument == "--initializer") {
            const std::string value = next("--initializer");
            if (value != "sep" && value != "normal") {
                fail("--initializer 只能是 sep 或 normal");
            }
            options.use_sep_initializer = value == "sep";
        } else if (argument == "--product") {
            options.product = next("--product");
        } else if (argument == "--dump-prefix") {
            options.dump_prefix = next("--dump-prefix");
        } else {
            fail("未知参数: " + argument);
        }
    }
    if (options.operation != "simple" && options.operation != "flow") {
        fail("操作只能是 simple 或 flow");
    }
    return options;
}

std::uint64_t fnv1a64(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (std::uint8_t value : bytes) {
        hash ^= value;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::vector<std::uint8_t> makeSeam(int width, int height, bool upper) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            if (upper) {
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

std::vector<std::uint8_t> makeGamma(int width, int height) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            bytes[offset] = static_cast<std::uint8_t>(17 + (x + y) % 13);
            bytes[offset + 1] = static_cast<std::uint8_t>(33 + (3 * x + y) % 17);
            bytes[offset + 2] = static_cast<std::uint8_t>(49 + (x + 5 * y) % 19);
            bytes[offset + 3] = 91;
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
    descriptor.usage = MTLTextureUsageShaderRead |
                       MTLTextureUsageShaderWrite |
                       MTLTextureUsageRenderTarget;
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

void waitQueue(id<MTLCommandQueue> queue) {
    id<MTLCommandBuffer> fence = [queue commandBuffer];
    [fence commit];
    [fence waitUntilCompleted];
    if (fence.status == MTLCommandBufferStatusError) {
        fail("Metal 队列失败: " + std::string(
            fence.error.localizedDescription.UTF8String));
    }
}

std::vector<std::uint8_t> readTexture(id<MTLTexture> texture,
                                      id<MTLCommandQueue> queue) {
    waitQueue(queue);
    std::vector<std::uint8_t> bytes(texture.width * texture.height * 4U);
    [texture getBytes:bytes.data()
          bytesPerRow:texture.width * 4U
           fromRegion:MTLRegionMake2D(0, 0, texture.width, texture.height)
          mipmapLevel:0];
    return bytes;
}

std::string hashString(const std::vector<std::uint8_t>& bytes) {
    std::ostringstream stream;
    stream << "0x" << std::hex << std::setw(16) << std::setfill('0')
           << fnv1a64(bytes);
    return stream.str();
}

std::string bytePrefix(const std::vector<std::uint8_t>& bytes,
                       std::size_t count = 32U) {
    std::ostringstream stream;
    stream << std::hex << std::setfill('0');
    for (std::size_t i = 0; i < std::min(count, bytes.size()); ++i) {
        if (i != 0U) {
            stream << ',';
        }
        stream << std::setw(2) << static_cast<unsigned>(bytes[i]);
    }
    return stream.str();
}

void interceptedEnable(id object, SEL selector, BOOL enabled) {
    ++g_enable_count;
    g_last_enable = enabled ? 1 : 0;
    g_enable_imp(object, selector, enabled);
}

void interceptedRender(id object,
                       SEL selector,
                       id<MTLTexture> upper,
                       id<MTLTexture> lower,
                       id<MTLTexture> upper_low,
                       id<MTLTexture> lower_low,
                       id<MTLTexture> gamma,
                       id<MTLCommandBuffer> command_buffer) {
    ++g_render_count;
    const auto read_int = [&](const char* name) {
        Ivar ivar = class_getInstanceVariable(object_getClass(object), name);
        int value = 0;
        if (ivar != nullptr) {
            std::memcpy(&value,
                        reinterpret_cast<const std::uint8_t*>(
                            (__bridge const void*)object) +
                            ivar_getOffset(ivar),
                        sizeof(value));
        }
        return value;
    };
    std::cout << "render_call=" << g_render_count
              << " upper=" << upper.width << 'x' << upper.height
              << " lower=" << lower.width << 'x' << lower.height
              << " upper_low=" << upper_low.width << 'x' << upper_low.height
              << " lower_low=" << lower_low.width << 'x' << lower_low.height
              << " gamma=" << gamma.width << 'x' << gamma.height
              << " format=" << upper.pixelFormat
              << " use_ai=" << read_int("_use_ai")
              << " kernel_min=" << read_int("_kernel_min")
              << " kernel_max=" << read_int("_kernel_max")
              << " resolution=" << read_int("_resolution_w") << 'x'
              << read_int("_resolution_h") << '\n';

    // low 纹理是 PISFlowAB 私有资源，通常不能直接 getBytes。先在同一 command
    // buffer 中把它们复制到 shared buffer，主流程等待队列后再计算哈希。
    g_low_width = upper_low.width;
    g_low_height = upper_low.height;
    g_low_bytes_per_row = (g_low_width * 4U + 255U) & ~NSUInteger{255U};
    const NSUInteger capture_size = g_low_bytes_per_row * g_low_height;
    id<MTLDevice> device = upper_low.device;
    g_upper_low_capture = [device newBufferWithLength:capture_size
                                              options:MTLResourceStorageModeShared];
    g_lower_low_capture = [device newBufferWithLength:capture_size
                                              options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
    [blit copyFromTexture:upper_low
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(g_low_width, g_low_height, 1)
                 toBuffer:g_upper_low_capture
        destinationOffset:0
   destinationBytesPerRow:g_low_bytes_per_row
 destinationBytesPerImage:capture_size];
    [blit copyFromTexture:lower_low
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(g_low_width, g_low_height, 1)
                 toBuffer:g_lower_low_capture
        destinationOffset:0
   destinationBytesPerRow:g_low_bytes_per_row
 destinationBytesPerImage:capture_size];
    [blit endEncoding];
    g_render_imp(object, selector, upper, lower, upper_low, lower_low,
                 gamma, command_buffer);

    // 原始 render 返回时所有 kernel 已编码、command buffer 尚未提交；在尾部
    // 追加 blit 可定位传统 use_ai=0 链的首个数值分歧。
    const std::array<const char*, 16> stage_names{{
        "alphaTex", "wTex", "upDS", "dnDS",
        "alpha_stripe_low", "w_stripe_low", "I_stripe_low",
        "deltaTex", "wwDDTex", "wS1Tex", "wS2Tex",
        "gammaCpTex", "gamma_low_whole", "gamma_low_stripe",
        "up_update_out", "dn_update_out",
    }};
    g_stage_captures.clear();
    id<MTLBlitCommandEncoder> post_blit = [command_buffer blitCommandEncoder];
    using TextureGetter = id<MTLTexture> (*)(id, SEL);
    for (const char* name : stage_names) {
        id<MTLTexture> texture = reinterpret_cast<TextureGetter>(objc_msgSend)(
            object, sel_registerName(name));
        if (texture == nil) {
            continue;
        }
        NSUInteger bytes_per_pixel = 0;
        switch (texture.pixelFormat) {
            case MTLPixelFormatR16Float:
                bytes_per_pixel = 2U;
                break;
            case MTLPixelFormatRG16Float:
            case MTLPixelFormatRGBA8Unorm:
            case MTLPixelFormatBGRA8Unorm:
                bytes_per_pixel = 4U;
                break;
            case MTLPixelFormatRGBA16Float:
                bytes_per_pixel = 8U;
                break;
            default:
                continue;
        }
        StageCapture capture;
        capture.name = name;
        capture.width = texture.width;
        capture.height = texture.height;
        capture.bytes_per_pixel = bytes_per_pixel;
        capture.bytes_per_row =
            (capture.width * bytes_per_pixel + 255U) & ~NSUInteger{255U};
        const NSUInteger size = capture.bytes_per_row * capture.height;
        capture.buffer = [texture.device newBufferWithLength:size
                                                     options:
            MTLResourceStorageModeShared];
        [post_blit copyFromTexture:texture
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(
                            capture.width, capture.height, 1)
                          toBuffer:capture.buffer
                 destinationOffset:0
            destinationBytesPerRow:capture.bytes_per_row
          destinationBytesPerImage:size];
        g_stage_captures.push_back(std::move(capture));
    }
    [post_blit endEncoding];
}

std::vector<std::uint8_t> packedCapture(id<MTLBuffer> buffer) {
    std::vector<std::uint8_t> bytes(g_low_width * g_low_height * 4U);
    const auto* source = static_cast<const std::uint8_t*>(buffer.contents);
    for (NSUInteger y = 0; y < g_low_height; ++y) {
        std::copy_n(source + y * g_low_bytes_per_row, g_low_width * 4U,
                    bytes.data() + y * g_low_width * 4U);
    }
    return bytes;
}

std::vector<std::uint8_t> packedCapture(const StageCapture& capture) {
    const NSUInteger packed_row =
        capture.width * capture.bytes_per_pixel;
    std::vector<std::uint8_t> bytes(packed_row * capture.height);
    const auto* source =
        static_cast<const std::uint8_t*>(capture.buffer.contents);
    for (NSUInteger y = 0; y < capture.height; ++y) {
        std::copy_n(source + y * capture.bytes_per_row, packed_row,
                    bytes.data() + y * packed_row);
    }
    return bytes;
}

void installInterceptors(Class pass_class) {
    Method enable = class_getInstanceMethod(pass_class,
                                             sel_registerName("enableSG:"));
    Method render = class_getInstanceMethod(
        pass_class,
        sel_registerName(
            "renderWithUp:down:upLowTex:downLowTex:gammaVTex:cmdBuf:"));
    if (enable == nullptr || render == nullptr) {
        fail("找不到 SunGlarePass 的目标方法");
    }
    g_enable_imp = reinterpret_cast<EnableImp>(method_getImplementation(enable));
    g_render_imp = reinterpret_cast<RenderImp>(method_getImplementation(render));
    method_setImplementation(enable,
                             reinterpret_cast<IMP>(interceptedEnable));
    method_setImplementation(render,
                             reinterpret_cast<IMP>(interceptedRender));
}

id initializeStitcher(Class stitcher_class,
                      StitcherSetupInfo* setup,
                      bool use_sep_initializer) {
    using Alloc = id (*)(id, SEL);
    using Init = id (*)(id, SEL, StitcherSetupInfo*);
    id allocated = reinterpret_cast<Alloc>(objc_msgSend)(
        reinterpret_cast<id>(stitcher_class), sel_registerName("alloc"));
    return reinterpret_cast<Init>(objc_msgSend)(
        allocated,
        sel_registerName(use_sep_initializer
                             ? "initWithStitcherInfoSep:"
                             : "initWithStitcherInfo:"),
        setup);
}

id<MTLTexture> callSimple(id stitcher,
                          id<MTLTexture> upper,
                          id<MTLTexture> lower,
                          BOOL enabled,
                          id<MTLTexture> gamma) {
    using Message = id<MTLTexture> (*)(id, SEL, id<MTLTexture>,
                                      id<MTLTexture>, BOOL, BOOL,
                                      id<MTLTexture>);
    return reinterpret_cast<Message>(objc_msgSend)(
        stitcher,
        sel_registerName(
            "simpleStitchSeams:seam1:isCompensate:enableSunGlare:sgGammaTex:"),
        upper, lower, NO, enabled, gamma);
}

id<MTLTexture> callFlow(id stitcher,
                        id<MTLTexture> upper,
                        id<MTLTexture> lower,
                        int device_type,
                        BOOL enabled,
                        id<MTLTexture> gamma) {
    using Message = id<MTLTexture> (*)(id, SEL, id<MTLTexture>,
                                      id<MTLTexture>, BOOL, BOOL, BOOL,
                                      int, BOOL, id<MTLTexture>);
    return reinterpret_cast<Message>(objc_msgSend)(
        stitcher,
        sel_registerName(
            "FlowStitchSeams:seam1:isDynamic:isCompensate:useLSC:"
            "deviceType:enableSunGlare:sgGammaTex:"),
        upper, lower, YES, NO, NO, device_type, enabled, gamma);
}

}  // 匿名命名空间

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            @try {
                const Options options = parseOptions(argc, argv);
                void* image = dlopen(kFramework, RTLD_NOW | RTLD_LOCAL);
                if (image == nullptr) {
                    fail(std::string("无法加载 DualStitcher: ") + dlerror());
                }
                Class stitcher_class = objc_getClass("Stitcher");
                Class pass_class = objc_getClass("SunGlarePass");
                if (stitcher_class == Nil || pass_class == Nil) {
                    fail("目标 Objective-C 类不存在");
                }
                installInterceptors(pass_class);

                id<MTLDevice> device = MTLCreateSystemDefaultDevice();
                id<MTLCommandQueue> queue = [device newCommandQueue];
                const MTLPixelFormat format = options.bgra
                    ? MTLPixelFormatBGRA8Unorm
                    : MTLPixelFormatRGBA8Unorm;
                StitcherSetupInfo setup{};
                setup.device = device;
                setup.command_queue = queue;
                setup.pixel_format = format;
                setup.stitch_method = options.stitch_method;
                setup.seam_height = options.height;
                setup.seam_width = options.width;
                setup.field50 = options.height;
                setup.field54 = options.width;
                setup.field58 = options.height;
                setup.field5c = options.width;
                setup.crop_ratio_top = 1.0F;
                setup.crop_ratio_bottom = 1.0F;
                setup.product = [NSString
                    stringWithUTF8String:options.product.c_str()];
                setup.sun_glare_low_level = options.low_level;

                id stitcher = initializeStitcher(
                    stitcher_class, &setup, options.use_sep_initializer);
                if (stitcher == nil) {
                    fail("Stitcher 初始化失败");
                }
                const auto upper_seed =
                    makeSeam(options.width, options.height, true);
                const auto lower_seed =
                    makeSeam(options.width, options.height, false);
                const auto gamma_seed =
                    makeGamma(options.gamma_width, options.gamma_height);
                id<MTLTexture> upper = makeTexture(
                    device, options.width, options.height, format,
                    upper_seed, @"traditional-sg.upper");
                id<MTLTexture> lower = makeTexture(
                    device, options.width, options.height, format,
                    lower_seed, @"traditional-sg.lower");
                id<MTLTexture> gamma = options.gamma_present
                    ? makeTexture(device, options.gamma_width,
                                  options.gamma_height, format, gamma_seed,
                                  @"traditional-sg.gamma")
                    : nil;

                id<MTLTexture> output = nil;
                if (options.operation == "simple") {
                    output = callSimple(stitcher, upper, lower,
                                        options.enable != 0, gamma);
                } else {
                    output = callFlow(stitcher, upper, lower,
                                      options.device_type,
                                      options.enable != 0, gamma);
                }
                if (output == nil) {
                    fail("产品拼接入口返回 nil");
                }

                const auto upper_after = readTexture(upper, queue);
                const auto lower_after = readTexture(lower, queue);
                const auto output_after = readTexture(output, queue);
                if (!options.dump_prefix.empty()) {
                    [[NSData dataWithBytes:upper_after.data()
                                   length:upper_after.size()]
                        writeToFile:[NSString stringWithUTF8String:
                            (options.dump_prefix + "-upper.bin").c_str()]
                          atomically:YES];
                    [[NSData dataWithBytes:lower_after.data()
                                   length:lower_after.size()]
                        writeToFile:[NSString stringWithUTF8String:
                            (options.dump_prefix + "-lower.bin").c_str()]
                          atomically:YES];
                }
                std::cout << "operation=" << options.operation
                          << " enable=" << options.enable
                          << " gamma_present=" << options.gamma_present
                          << " device=" << options.device_type
                          << " low_level=" << options.low_level
                          << " format=" << (options.bgra ? "bgra8" : "rgba8")
                          << " initializer="
                          << (options.use_sep_initializer ? "sep" : "normal")
                          << " product=" << options.product
                          << '\n'
                          << "enable_calls=" << g_enable_count
                          << " last_enable=" << g_last_enable
                          << " render_calls=" << g_render_count << '\n'
                          << "upper_before=" << hashString(upper_seed)
                          << " upper_after=" << hashString(upper_after)
                          << " changed=" << (upper_seed != upper_after) << '\n'
                          << "lower_before=" << hashString(lower_seed)
                          << " lower_after=" << hashString(lower_after)
                          << " changed=" << (lower_seed != lower_after) << '\n'
                          << "output=" << hashString(output_after) << '\n';
                if (gamma != nil) {
                    const auto gamma_after = readTexture(gamma, queue);
                    std::cout << "gamma_before=" << hashString(gamma_seed)
                              << " gamma_after=" << hashString(gamma_after)
                              << " changed=" << (gamma_seed != gamma_after)
                              << '\n';
                    if (!options.dump_prefix.empty()) {
                        [[NSData dataWithBytes:gamma_after.data()
                                       length:gamma_after.size()]
                            writeToFile:[NSString stringWithUTF8String:
                                (options.dump_prefix + "-gamma.bin").c_str()]
                              atomically:YES];
                    }
                }
                if (g_upper_low_capture != nil && g_lower_low_capture != nil) {
                    const auto upper_low = packedCapture(g_upper_low_capture);
                    const auto lower_low = packedCapture(g_lower_low_capture);
                    std::cout << "upper_low=" << hashString(upper_low)
                              << " lower_low=" << hashString(lower_low)
                              << '\n'
                              << "upper_low_prefix=" << bytePrefix(upper_low)
                              << '\n'
                              << "lower_low_prefix=" << bytePrefix(lower_low)
                              << '\n';
                    if (!options.dump_prefix.empty()) {
                        const std::string upper_path =
                            options.dump_prefix + "-upper-low.bin";
                        const std::string lower_path =
                            options.dump_prefix + "-lower-low.bin";
                        [[NSData dataWithBytes:upper_low.data()
                                       length:upper_low.size()]
                            writeToFile:[NSString stringWithUTF8String:
                                upper_path.c_str()]
                              atomically:YES];
                        [[NSData dataWithBytes:lower_low.data()
                                       length:lower_low.size()]
                            writeToFile:[NSString stringWithUTF8String:
                                lower_path.c_str()]
                              atomically:YES];
                    }
                }
                for (const StageCapture& capture : g_stage_captures) {
                    const auto bytes = packedCapture(capture);
                    std::cout << "stage_" << capture.name << '='
                              << capture.width << 'x' << capture.height
                              << " bpp=" << capture.bytes_per_pixel
                              << " hash=" << hashString(bytes) << '\n';
                    if (!options.dump_prefix.empty()) {
                        const std::string path = options.dump_prefix +
                            "-stage-" + capture.name + ".bin";
                        [[NSData dataWithBytes:bytes.data()
                                       length:bytes.size()]
                            writeToFile:[NSString stringWithUTF8String:
                                path.c_str()]
                              atomically:YES];
                    }
                }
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
