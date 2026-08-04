// DJI Studio 1.1.45（build 26798）HighPrecision 拼接数值 oracle。
//
// 本工具只做本机产品行为研究，不进入 PanoStitchKit 正式构建。它按目标二进制
// 的 128 字节 ABI 构造 StitcherSetupInfo，动态加载产品 framework，再把确定性
// BGRA8/RGBA8 seam 送入 highPrecisionStitchSeams 入口并读回逐像素摘要。
//
// 编译：
//   xcrun clang++ -std=c++17 -fobjc-arc \
//     tools/research_high_precision_oracle.mm \
//     -framework Foundation -framework Metal \
//     -o /private/tmp/research_high_precision_oracle
//
// 运行：
//   DYLD_FRAMEWORK_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
//   DYLD_LIBRARY_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
//     /private/tmp/research_high_precision_oracle
//
// 默认参数复现 arm64 产品资源布局和最小已发布 seam 档位：3840x384、BGRA8。
// `--rgba` 是刻意保留的负向用例：1.1.45 会在内部 BGRA8 目标纹理处触发
// ResizeTexture 断言，因此该进程预期以 SIGABRT 结束。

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

constexpr const char* kDefaultFramework =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "DualStitcher.framework/Versions/A/DualStitcher";
constexpr const char* kDefaultModelRoot =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "ml_fis.framework/Resources/model";
constexpr const char* kDefaultConfigRoot =
    "/Applications/DJI Studio.app/Contents/Frameworks/"
    "ml_fis.framework/Resources/cfg";

// 运行时类型编码：^{_StitcherSetupInfo=@@Qq@@@@@iiiiiiffi@BBBBi}
// HighPrecision 分支对三个 NSString 的实参顺序已经由 PISFlowHp 构造函数确认：
// +0x30 是模型根目录，+0x38 是配置根目录，+0x40 是日志根目录。
struct StitcherSetupInfo {
    __unsafe_unretained id<MTLDevice> device;             // +0x00
    __unsafe_unretained id<MTLCommandQueue> queue;        // +0x08
    std::uint64_t pixelFormat;                            // +0x10
    std::int64_t stitchMethod;                            // +0x18
    __unsafe_unretained NSString* mask00Path;             // +0x20
    __unsafe_unretained NSString* mask01Path;             // +0x28
    __unsafe_unretained NSString* hpModelRoot;            // +0x30
    __unsafe_unretained NSString* hpConfigRoot;           // +0x38
    __unsafe_unretained NSString* hpLogRoot;              // +0x40
    std::int32_t seamHeight;                              // +0x48
    std::int32_t seamWidth;                               // +0x4c
    std::int32_t singleFisheyeSize;                       // +0x50
    std::int32_t doubleFisheyeSize;                       // +0x54
    std::int32_t field58;                                 // +0x58
    std::int32_t field5c;                                 // +0x5c
    float cropRatioTop;                                   // +0x60
    float cropRatioBottom;                                // +0x64
    std::int32_t field68;                                 // +0x68
    std::int32_t padding6c;                               // +0x6c
    __unsafe_unretained NSString* product;                // +0x70
    bool field78;                                         // +0x78
    bool field79;                                         // +0x79
    bool field7a;                                         // +0x7a
    bool allowList;                                       // +0x7b
    std::int32_t backendType;                             // +0x7c
};

static_assert(sizeof(StitcherSetupInfo) == 128);
static_assert(offsetof(StitcherSetupInfo, hpModelRoot) == 0x30);
static_assert(offsetof(StitcherSetupInfo, hpConfigRoot) == 0x38);
static_assert(offsetof(StitcherSetupInfo, hpLogRoot) == 0x40);
static_assert(offsetof(StitcherSetupInfo, seamHeight) == 0x48);
static_assert(offsetof(StitcherSetupInfo, backendType) == 0x7c);

struct Options {
    std::string framework = kDefaultFramework;
    std::string modelRoot = kDefaultModelRoot;
    std::string configRoot = kDefaultConfigRoot;
    std::string logRoot;
    std::string product = "53.0.0";
    int width = 3840;
    int height = 384;
    bool rgba = false;
    bool compensate = false;
    bool useLSC = false;
    bool printGrid = false;
    bool initOnly = false;
    bool help = false;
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
    for (int index = 1; index < argc;) {
        const std::string argument = argv[index++];
        auto next = [&](const char* name) -> const char* {
            if (index >= argc) {
                fail(std::string(name) + " 缺少参数");
            }
            return argv[index++];
        };
        if (argument == "--framework") {
            options.framework = next("--framework");
        } else if (argument == "--model-root") {
            options.modelRoot = next("--model-root");
        } else if (argument == "--config-root") {
            options.configRoot = next("--config-root");
        } else if (argument == "--log-root") {
            options.logRoot = next("--log-root");
        } else if (argument == "--product") {
            options.product = next("--product");
        } else if (argument == "--width") {
            options.width = parsePositiveInt(next("--width"), "width");
        } else if (argument == "--height") {
            options.height = parsePositiveInt(next("--height"), "height");
        } else if (argument == "--rgba") {
            options.rgba = true;
        } else if (argument == "--compensate") {
            options.compensate = true;
        } else if (argument == "--use-lsc") {
            options.useLSC = true;
        } else if (argument == "--print-grid") {
            options.printGrid = true;
        } else if (argument == "--init-only") {
            options.initOnly = true;
        } else if (argument == "--help" || argument == "-h") {
            options.help = true;
        } else {
            fail("未知参数: " + argument);
        }
    }
    return options;
}

bool exists(NSString* path, bool directory) {
    BOOL isDirectory = NO;
    const BOOL found = [[NSFileManager defaultManager] fileExistsAtPath:path
                                                            isDirectory:&isDirectory];
    return found && (!directory || isDirectory);
}

NSString* makeLogRoot(const Options& options) {
    NSString* path = nil;
    if (!options.logRoot.empty()) {
        path = [NSString stringWithUTF8String:options.logRoot.c_str()];
    } else {
        path = [NSTemporaryDirectory()
            stringByAppendingPathComponent:@"dji-high-precision-oracle-log"];
    }
    NSError* error = nil;
    if (![[NSFileManager defaultManager] createDirectoryAtPath:path
                                   withIntermediateDirectories:YES
                                                    attributes:nil
                                                         error:&error]) {
        fail("无法创建日志目录: " +
             std::string(error.localizedDescription.UTF8String));
    }
    return path;
}

std::uint64_t fnv1a64(const std::vector<std::uint8_t>& bytes) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const auto value : bytes) {
        hash ^= value;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

// 两张输入保留相同的高频特征，但第二张做确定性平移和颜色偏置，便于同时观察
// 光流、warp 与 blend。raw 四字节顺序就是纹理的物理字节顺序；BGRA 模式下
// raw[0..2] 分别代表 B/G/R，RGBA 模式下分别代表 R/G/B。
std::vector<std::uint8_t> makeInput(int width, int height, bool second) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * height * 4U);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int sx = second ? (x + 7) % width : x;
            const int sy = second ? (y + 3) % height : y;
            const int checker = ((sx / 17) ^ (sy / 13)) & 1;
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            bytes[offset + 0] = static_cast<std::uint8_t>(
                (sx * 5 + sy * 3 + checker * 71 + (second ? 11 : 0)) & 255);
            bytes[offset + 1] = static_cast<std::uint8_t>(
                (sx * 2 + sy * 7 + checker * 43 + (second ? 19 : 0)) & 255);
            bytes[offset + 2] = static_cast<std::uint8_t>(
                (sx * 11 + sy + checker * 29 + (second ? 23 : 0)) & 255);
            bytes[offset + 3] = 255;
        }
    }
    return bytes;
}

id<MTLTexture> makeTexture(id<MTLDevice> device,
                           MTLPixelFormat format,
                           int width,
                           int height,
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
        fail("无法创建输入纹理");
    }
    texture.label = label;
    [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
               mipmapLevel:0
                 withBytes:bytes.data()
               bytesPerRow:static_cast<NSUInteger>(width) * 4U];
    return texture;
}

std::vector<std::uint8_t> readTexture(id<MTLTexture> texture,
                                      id<MTLCommandQueue> queue) {
    if (texture == nil) {
        fail("产品返回 nil 纹理");
    }
    const NSUInteger tightRow = texture.width * 4U;
    const NSUInteger alignedRow = (tightRow + 255U) & ~255U;
    id<MTLBuffer> buffer =
        [texture.device newBufferWithLength:alignedRow * texture.height
                                    options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
    [blit copyFromTexture:texture
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(texture.width, texture.height, 1)
                 toBuffer:buffer
        destinationOffset:0
   destinationBytesPerRow:alignedRow
 destinationBytesPerImage:alignedRow * texture.height];
    [blit endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status == MTLCommandBufferStatusError) {
        fail("Metal 读回失败: " +
             std::string(command.error.localizedDescription.UTF8String));
    }
    std::vector<std::uint8_t> bytes(tightRow * texture.height);
    const auto* source = static_cast<const std::uint8_t*>(buffer.contents);
    for (NSUInteger y = 0; y < texture.height; ++y) {
        std::memcpy(bytes.data() + y * tightRow,
                    source + y * alignedRow,
                    tightRow);
    }
    return bytes;
}

void printSummary(id<MTLTexture> texture,
                  const std::vector<std::uint8_t>& bytes,
                  bool printGrid) {
    std::array<std::uint8_t, 4> minimum = {255, 255, 255, 255};
    std::array<std::uint8_t, 4> maximum = {0, 0, 0, 0};
    std::array<std::uint64_t, 4> sum = {0, 0, 0, 0};
    std::uint64_t nonOpaque = 0;
    for (std::size_t i = 0; i < bytes.size(); i += 4) {
        for (int channel = 0; channel < 4; ++channel) {
            minimum[channel] = std::min(minimum[channel], bytes[i + channel]);
            maximum[channel] = std::max(maximum[channel], bytes[i + channel]);
            sum[channel] += bytes[i + channel];
        }
        nonOpaque += bytes[i + 3] != 255;
    }
    std::cout << "output=" << texture.width << 'x' << texture.height
              << " pixelFormat=" << texture.pixelFormat
              << " storageMode=" << texture.storageMode << " fnv1a64=0x"
              << std::hex << std::setw(16) << std::setfill('0') << fnv1a64(bytes)
              << std::dec << std::setfill(' ') << '\n';
    for (int channel = 0; channel < 4; ++channel) {
        std::cout << "channel[" << channel << "]: min="
                  << static_cast<unsigned>(minimum[channel]) << " max="
                  << static_cast<unsigned>(maximum[channel]) << " sum="
                  << sum[channel] << '\n';
    }
    std::cout << "alpha_non_opaque=" << nonOpaque << '\n';

    std::vector<std::pair<NSUInteger, NSUInteger>> samples = {
        {0, 0},
        {texture.width / 4, texture.height / 2},
        {texture.width / 2, texture.height / 2},
        {texture.width * 3 / 4, texture.height / 2},
        {texture.width - 1, texture.height - 1},
    };
    if (printGrid) {
        samples.clear();
        for (NSUInteger y = 0; y < texture.height; y += std::max<NSUInteger>(1, texture.height / 8)) {
            for (NSUInteger x = 0; x < texture.width; x += std::max<NSUInteger>(1, texture.width / 8)) {
                samples.emplace_back(x, y);
            }
        }
    }
    for (const auto [x, y] : samples) {
        const std::size_t offset = (y * texture.width + x) * 4U;
        std::cout << "pixel(" << x << ',' << y << ")=["
                  << static_cast<unsigned>(bytes[offset]) << ','
                  << static_cast<unsigned>(bytes[offset + 1]) << ','
                  << static_cast<unsigned>(bytes[offset + 2]) << ','
                  << static_cast<unsigned>(bytes[offset + 3]) << "]\n";
    }
}

id initializeStitcher(Class stitcherClass, StitcherSetupInfo* setup) {
    using Alloc = id (*)(id, SEL);
    using Init = id (*)(id, SEL, StitcherSetupInfo*);
    id allocated = reinterpret_cast<Alloc>(objc_msgSend)(
        reinterpret_cast<id>(stitcherClass), sel_registerName("alloc"));
    return reinterpret_cast<Init>(objc_msgSend)(
        allocated, sel_registerName("initWithStitcherInfoSep:"), setup);
}

id<MTLTexture> callHighPrecision(id stitcher,
                                 id<MTLTexture> first,
                                 id<MTLTexture> second,
                                 bool compensate,
                                 bool useLSC) {
    using Message = id<MTLTexture> (*)(id, SEL, id<MTLTexture>, id<MTLTexture>, BOOL, BOOL);
    return reinterpret_cast<Message>(objc_msgSend)(
        stitcher,
        sel_registerName("highPrecisionStitchSeams:seam1:isCompensate:useLSC:"),
        first,
        second,
        compensate ? YES : NO,
        useLSC ? YES : NO);
}

}  // 匿名命名空间

int main(int argc, char** argv) {
    try {
        @autoreleasepool {
            @try {
                const Options options = parseOptions(argc, argv);
                if (options.help) {
                    std::cout
                        << "用法: research_high_precision_oracle [选项]\n"
                        << "  --framework PATH    DualStitcher 二进制路径\n"
                        << "  --model-root PATH   ml_fis 模型根目录\n"
                        << "  --config-root PATH  ml_fis 配置根目录\n"
                        << "  --log-root PATH     可写日志目录\n"
                        << "  --product TEXT      产品标识，默认 53.0.0\n"
                        << "  --width N           seam 宽，默认 3840\n"
                        << "  --height N          seam 高，默认 384\n"
                        << "  --rgba              运行预期触发断言的 RGBA8 负向用例\n"
                        << "  --compensate        启用 AI 补偿\n"
                        << "  --use-lsc           向补偿阶段传入 useLSC=YES\n"
                        << "  --print-grid        输出更密集的像素采样\n"
                        << "  --init-only         仅初始化，供缺失资源负向探测使用\n";
                    return EXIT_SUCCESS;
                }
                NSString* framework =
                    [NSString stringWithUTF8String:options.framework.c_str()];
                NSString* modelRoot =
                    [NSString stringWithUTF8String:options.modelRoot.c_str()];
                NSString* configRoot =
                    [NSString stringWithUTF8String:options.configRoot.c_str()];
                if (!exists(framework, false)) {
                    fail("DualStitcher 不存在: " + options.framework);
                }
                if (!exists(modelRoot, true)) {
                    fail("模型根目录不存在: " + options.modelRoot);
                }
                if (!exists(configRoot, true)) {
                    fail("配置根目录不存在: " + options.configRoot);
                }
                NSString* logRoot = makeLogRoot(options);

                void* image = dlopen(options.framework.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (image == nullptr) {
                    fail(std::string("无法加载 DualStitcher: ") + dlerror());
                }
                Class stitcherClass = objc_getClass("Stitcher");
                if (stitcherClass == Nil) {
                    fail("未找到 Stitcher 类");
                }
                id<MTLDevice> device = MTLCreateSystemDefaultDevice();
                id<MTLCommandQueue> queue = [device newCommandQueue];
                if (device == nil || queue == nil) {
                    fail("当前机器无法创建 Metal device/queue");
                }
                const MTLPixelFormat format = options.rgba
                    ? MTLPixelFormatRGBA8Unorm
                    : MTLPixelFormatBGRA8Unorm;

                NSString* product =
                    [NSString stringWithUTF8String:options.product.c_str()];
                StitcherSetupInfo setup{};
                setup.device = device;
                setup.queue = queue;
                setup.pixelFormat = format;
                setup.stitchMethod = 3;
                setup.hpModelRoot = modelRoot;
                setup.hpConfigRoot = configRoot;
                setup.hpLogRoot = logRoot;
                setup.seamHeight = options.height;
                setup.seamWidth = options.width;
                setup.singleFisheyeSize = options.width / 2;
                setup.doubleFisheyeSize = options.width;
                setup.field58 = options.height;
                setup.field5c = options.width;
                setup.cropRatioTop = 1.0F;
                setup.cropRatioBottom = 1.0F;
                setup.product = product;

                std::cout << "framework=" << options.framework << '\n'
                          << "model_root=" << options.modelRoot << '\n'
                          << "config_root=" << options.configRoot << '\n'
                          << "log_root=" << logRoot.UTF8String << '\n'
                          << "device=" << device.name.UTF8String << '\n'
                          << "setup: seam=" << options.width << 'x' << options.height
                          << " pixelFormat=" << format
                          << " method=3 compensate=" << options.compensate
                          << " useLSC=" << options.useLSC << '\n';
                if (options.rgba) {
                    std::cout
                        << "negative_case=RGBA8；目标产品预期在内部 BGRA8 resize 处断言\n";
                }
                // 负向用例会由目标二进制直接 abort，先刷新以保留完整入参证据。
                std::cout << std::flush;

                id stitcher = initializeStitcher(stitcherClass, &setup);
                if (stitcher == nil) {
                    fail("initWithStitcherInfoSep: 返回 nil");
                }
                using BoolMessage = BOOL (*)(id, SEL);
                const BOOL allocated = reinterpret_cast<BoolMessage>(objc_msgSend)(
                    stitcher, sel_registerName("isAllAllocated"));
                std::cout << "Stitcher.isAllAllocated="
                          << (allocated ? "YES" : "NO") << '\n'
                          << std::flush;
                if (!allocated) {
                    fail("HighPrecision 资源初始化失败；为避免进入空模型状态，不调用拼接入口");
                }
                if (options.initOnly) {
                    std::cout
                        << "init_only=YES；注意 isAllAllocated 不覆盖 ml_fis 初始化状态\n";
                    return EXIT_SUCCESS;
                }

                const auto firstBytes =
                    makeInput(options.width, options.height, false);
                const auto secondBytes =
                    makeInput(options.width, options.height, true);
                id<MTLTexture> first = makeTexture(
                    device, format, options.width, options.height, firstBytes,
                    @"hp-oracle-seam-0");
                id<MTLTexture> second = makeTexture(
                    device, format, options.width, options.height, secondBytes,
                    @"hp-oracle-seam-1");
                id<MTLTexture> output = callHighPrecision(
                    stitcher, first, second, options.compensate, options.useLSC);
                const auto outputBytes = readTexture(output, queue);
                printSummary(output, outputBytes, options.printGrid);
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
