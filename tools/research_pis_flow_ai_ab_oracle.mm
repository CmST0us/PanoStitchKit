// DJI Studio 1.1.45（build 26798）PISFlowAiAB 端到端数值 oracle。
//
// 本工具只读取已安装应用的 framework 与模型，不进入正式构建，也不修改应用。
// 它固定选择 product=53.0.0、stitchMethod=1 和 MNN 后端，调用同步
// aiStitchSeams 入口，并打印确定性 BGRA8 输入/输出的哈希。
//
// 编译：
//   xcrun clang++ -std=c++17 -fobjc-arc \
//     tools/research_pis_flow_ai_ab_oracle.mm \
//     -framework Foundation -framework Metal \
//     -o /private/tmp/research_pis_flow_ai_ab_oracle
//
// 运行：
//   DYLD_FRAMEWORK_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
//   DYLD_LIBRARY_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
//     /private/tmp/research_pis_flow_ai_ab_oracle 960 96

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
    "DualStitcher.framework/Resources/Stitcher-Mac.bundle/case_00/"
    "ai_stitcher_model";

// runtime 编码：^{_StitcherSetupInfo=@@Qq@@@@@iiiiiiffi@BBBBi}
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
    bool allow_list;
    std::int32_t field_7c;
};

static_assert(sizeof(StitcherSetupInfo) == 128);
static_assert(offsetof(StitcherSetupInfo, seam_height_wide) == 0x48);
static_assert(offsetof(StitcherSetupInfo, product) == 0x70);
static_assert(offsetof(StitcherSetupInfo, use_dinfer) == 0x7a);

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

int parseDimension(const char* text, const char* name) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 ||
        value > std::numeric_limits<std::int32_t>::max()) {
        fail(std::string("无效的 ") + name + ": " + text);
    }
    return static_cast<int>(value);
}

std::uint64_t fnv1a64(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const std::uint8_t value : bytes) {
        hash ^= value;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::vector<std::uint8_t> makeFixture(int width, int height, bool upper) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            if (upper) {
                bytes[offset + 0] =
                    static_cast<std::uint8_t>(17 + (x * 13 + y * 3) % 181);
                bytes[offset + 1] =
                    static_cast<std::uint8_t>(29 + (x * 5 + y * 11) % 173);
                bytes[offset + 2] =
                    static_cast<std::uint8_t>(41 + (x * 7 + y * 17) % 157);
                // 正式哈希 fixture 全覆盖，避免把两个 mask 都无效时产品未定义的
                // render-target 内容误判成 MNN 非确定性。
                bytes[offset + 3] = 255;
            } else {
                bytes[offset + 0] =
                    static_cast<std::uint8_t>(231 - (x * 3 + y * 19) % 181);
                bytes[offset + 1] =
                    static_cast<std::uint8_t>(219 - (x * 17 + y * 5) % 173);
                bytes[offset + 2] =
                    static_cast<std::uint8_t>(207 - (x * 11 + y * 7) % 157);
                bytes[offset + 3] = 255;
            }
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
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    if (texture == nil) {
        fail("无法创建 BGRA8 输入纹理");
    }
    texture.label = label;
    [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0
                 withBytes:bytes.data()
               bytesPerRow:static_cast<NSUInteger>(width) * 4U];
    return texture;
}

void waitForQueue(id<MTLCommandQueue> queue) {
    id<MTLCommandBuffer> fence = [queue commandBuffer];
    if (fence == nil) {
        fail("无法创建 Metal 队列栅栏");
    }
    [fence commit];
    [fence waitUntilCompleted];
    if (fence.status == MTLCommandBufferStatusError) {
        fail("Metal 队列执行失败: " +
             std::string(fence.error.localizedDescription.UTF8String));
    }
}

std::vector<std::uint8_t> readTexture(id<MTLTexture> texture,
                                      id<MTLCommandQueue> queue) {
    if (texture == nil) {
        fail("aiStitchSeams 返回 nil");
    }
    waitForQueue(queue);
    if (texture.pixelFormat != MTLPixelFormatBGRA8Unorm) {
        fail("aiStitchSeams 返回了非 BGRA8 纹理");
    }
    std::vector<std::uint8_t> bytes(texture.width * texture.height * 4U);
    [texture getBytes:bytes.data()
          bytesPerRow:texture.width * 4U
           fromRegion:MTLRegionMake2D(0, 0, texture.width, texture.height)
          mipmapLevel:0];
    return bytes;
}

id initializeStitcher(Class stitcher_class, StitcherSetupInfo* setup) {
    using Alloc = id (*)(id, SEL);
    using Init = id (*)(id, SEL, StitcherSetupInfo*);
    id object = reinterpret_cast<Alloc>(objc_msgSend)(
        reinterpret_cast<id>(stitcher_class), sel_registerName("alloc"));
    return reinterpret_cast<Init>(objc_msgSend)(
        object, sel_registerName("initWithStitcherInfo:"), setup);
}

id<MTLTexture> callAi(id stitcher,
                      id<MTLTexture> upper,
                      id<MTLTexture> lower) {
    using Message = id<MTLTexture> (*)(id,
                                      SEL,
                                      id<MTLTexture>,
                                      id<MTLTexture>,
                                      BOOL,
                                      BOOL,
                                      id<MTLTexture>);
    return reinterpret_cast<Message>(objc_msgSend)(
        stitcher,
        sel_registerName(
            "aiStitchSeams:seam1:isCompensate:enableSunGlare:sgGammaTex:"),
        upper,
        lower,
        NO,
        NO,
        nil);
}

void printHash(const char* name, const std::vector<std::uint8_t>& bytes) {
    std::cout << name << "=0x" << std::hex << std::setw(16)
              << std::setfill('0') << fnv1a64(bytes) << std::dec
              << std::setfill(' ') << '\n';
}

}  // 命名空间

int main(int argc, char** argv) {
    try {
        @autoreleasepool {
            @try {
                const int width = argc > 1 ? parseDimension(argv[1], "width") : 960;
                const int height = argc > 2 ? parseDimension(argv[2], "height") : 96;
                void* image = dlopen(kFramework, RTLD_NOW | RTLD_LOCAL);
                if (image == nullptr) {
                    fail(std::string("无法加载 DualStitcher: ") + dlerror());
                }
                Class stitcher_class = objc_getClass("Stitcher");
                if (stitcher_class == Nil) {
                    fail("runtime 中没有 Stitcher 类");
                }
                id<MTLDevice> device = MTLCreateSystemDefaultDevice();
                id<MTLCommandQueue> queue = [device newCommandQueue];
                if (device == nil || queue == nil) {
                    fail("当前机器没有可用的 Metal device/queue");
                }

                NSString* model_root = [NSString stringWithUTF8String:kModelRoot];
                StitcherSetupInfo setup{};
                setup.device = device;
                setup.command_queue = queue;
                setup.pixel_format = MTLPixelFormatBGRA8Unorm;
                setup.stitch_method = 1;
                setup.resource_directory = model_root;
                setup.seam_height_wide = height;
                setup.seam_width = width;
                setup.field_50 = height;
                setup.field_54 = width;
                setup.field_58 = height;
                setup.field_5c = width;
                setup.crop_ratio_top = 1.0F;
                setup.crop_ratio_bottom = 1.0F;
                setup.product = @"53.0.0";
                setup.sun_glare_low_level = false;
                setup.use_dinfer = false;

                std::cout << "framework=" << kFramework << '\n'
                          << "model=" << kModelRoot
                          << "/abc323446689def0.bin\n"
                          << "device=" << device.name.UTF8String << '\n'
                          << "seam=" << width << 'x' << height
                          << " format=BGRA8 backend=MNN product=53.0.0\n";
                id stitcher = initializeStitcher(stitcher_class, &setup);
                if (stitcher == nil) {
                    fail("initWithStitcherInfo: 返回 nil");
                }
                using BoolMessage = BOOL (*)(id, SEL);
                const BOOL allocated = reinterpret_cast<BoolMessage>(objc_msgSend)(
                    stitcher, sel_registerName("isAllAllocated"));
                std::cout << "isAllAllocated=" << (allocated ? "YES" : "NO")
                          << '\n';

                const std::vector<std::uint8_t> upper_bytes =
                    makeFixture(width, height, true);
                const std::vector<std::uint8_t> lower_bytes =
                    makeFixture(width, height, false);
                id<MTLTexture> upper = makeTexture(
                    device, width, height, upper_bytes, @"AB-oracle-upper");
                id<MTLTexture> lower = makeTexture(
                    device, width, height, lower_bytes, @"AB-oracle-lower");
                id<MTLTexture> output = callAi(stitcher, upper, lower);
                const std::vector<std::uint8_t> output_bytes =
                    readTexture(output, queue);
                printHash("upper", upper_bytes);
                printHash("lower", lower_bytes);
                printHash("output", output_bytes);
                std::cout << "output_size=" << output.width << 'x'
                          << output.height << " status=";
                using StatusMessage = std::uint64_t (*)(id, SEL);
                std::cout << reinterpret_cast<StatusMessage>(objc_msgSend)(
                                 stitcher, sel_registerName("getStitchStatus"))
                          << '\n';
                (void)image;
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
