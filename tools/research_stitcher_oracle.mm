// DJI Studio 1.1.45（build 26798）DualStitcher 数值 oracle。
//
// 本文件只用于本机黑盒研究，不进入 PanoStitchKit 正式构建，也不修改或写入
// DJI Studio.app。它通过 Objective-C runtime 动态加载目标 framework，构造已由
// runtime type encoding 确认的 StitcherSetupInfo，然后把确定性 Metal 小纹理送入
// 产品的三种拼接入口并读回结果。
//
// 编译：
//   xcrun clang++ -std=c++17 -fobjc-arc \
//     tools/research_stitcher_oracle.mm \
//     -framework Foundation -framework Metal \
//     -o /private/tmp/research_stitcher_oracle
//
// 运行（framework 的依赖位于 DJI Studio 自带 Frameworks 目录）：
//   DYLD_FRAMEWORK_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
//   DYLD_LIBRARY_PATH='/Applications/DJI Studio.app/Contents/Frameworks' \
//     /private/tmp/research_stitcher_oracle all
//
// 可选参数：
//   equal | equal-mask | simple | all
//   --width N --height N --method N --product 53.0.0 --print-all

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

// runtime encoding：
//   ^{_StitcherSetupInfo=@@Qq@@@@@iiiiiiffi@BBBBi}
// 下列名字中，只有 device/queue/pixelFormat/stitchMethod、seam 尺寸和裁剪比例
// 已由反汇编的使用点确认；其余字段保留“field”命名，避免把推测写成事实。
struct StitcherSetupInfo {
    __unsafe_unretained id<MTLDevice> device;               // +0x00
    __unsafe_unretained id<MTLCommandQueue> commandQueue;   // +0x08
    std::uint64_t pixelFormat;                              // +0x10
    std::int64_t stitchMethod;                              // +0x18
    __unsafe_unretained NSString* mask00Path;               // +0x20
    __unsafe_unretained NSString* mask01Path;               // +0x28
    __unsafe_unretained NSString* resourceDirectory;        // +0x30
    __unsafe_unretained NSString* field38;                  // +0x38
    __unsafe_unretained NSString* field40;                  // +0x40
    std::int32_t seamHeight;                                // +0x48
    std::int32_t seamWidth;                                 // +0x4c
    std::int32_t field50;                                   // +0x50
    std::int32_t field54;                                   // +0x54
    std::int32_t field58;                                   // +0x58
    std::int32_t field5c;                                   // +0x5c
    float cropRatioTop;                                     // +0x60
    float cropRatioBottom;                                  // +0x64
    std::int32_t field68;                                   // +0x68
    std::int32_t padding6c;                                 // +0x6c
    __unsafe_unretained NSString* product;                  // +0x70
    bool field78;                                           // +0x78
    bool field79;                                           // +0x79
    bool field7a;                                           // +0x7a
    bool allowList;                                         // +0x7b
    std::int32_t field7c;                                   // +0x7c
};

static_assert(sizeof(StitcherSetupInfo) == 128,
              "StitcherSetupInfo 必须与 DJI ABI 的 128 字节布局一致");
static_assert(offsetof(StitcherSetupInfo, stitchMethod) == 0x18);
static_assert(offsetof(StitcherSetupInfo, seamHeight) == 0x48);
static_assert(offsetof(StitcherSetupInfo, cropRatioTop) == 0x60);
static_assert(offsetof(StitcherSetupInfo, product) == 0x70);
static_assert(offsetof(StitcherSetupInfo, field7c) == 0x7c);

struct Options {
    std::string operation = "all";
    int width = 128;
    int height = 16;
    // 0 是不依赖 AI 模型文件的传统方法。Compensator 按产品的横向 seam
    // 长条比例分配缓存，因此默认宽度需明显大于高度，不能使用方形测试纹理。
    int stitchMethod = 0;
    std::string product = "53.0.0";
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

int parseNonNegativeInt(const char* text, const char* name) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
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
        } else if (argument == "--method") {
            options.stitchMethod =
                parseNonNegativeInt(next("--method"), "method");
        } else if (argument == "--product") {
            options.product = next("--product");
        } else if (argument == "--print-all") {
            options.printAll = true;
        } else {
            fail("未知参数: " + argument);
        }
    }
    if (options.operation != "equal" && options.operation != "equal-mask" &&
        options.operation != "simple" && options.operation != "all") {
        fail("未知操作: " + options.operation);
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

id<MTLTexture> makeTexture(id<MTLDevice> device,
                           int width,
                           int height,
                           const std::vector<std::uint8_t>& bytes,
                           NSString* label) {
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    if (texture == nil) {
        fail("无法创建 Metal 输入纹理");
    }
    texture.label = label;
    const MTLRegion region = MTLRegionMake2D(0, 0, width, height);
    [texture replaceRegion:region
               mipmapLevel:0
                 withBytes:bytes.data()
               bytesPerRow:static_cast<NSUInteger>(width) * 4U];
    return texture;
}

std::vector<std::uint8_t> makeInputBytes(int width, int height, bool first) {
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U);
    constexpr std::array<std::uint8_t, 8> kAlpha0 =
        {0, 32, 64, 96, 160, 192, 224, 255};
    constexpr std::array<std::uint8_t, 8> kAlpha1 =
        {255, 224, 192, 160, 96, 64, 32, 0};
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t offset =
                (static_cast<std::size_t>(y) * width + x) * 4U;
            if (first) {
                bytes[offset + 0] = static_cast<std::uint8_t>(20 + (x * 7) % 80);
                bytes[offset + 1] = static_cast<std::uint8_t>(50 + (y * 9) % 80);
                bytes[offset + 2] = static_cast<std::uint8_t>(90 + (x + y) % 40);
                bytes[offset + 3] = kAlpha0[static_cast<std::size_t>(x) % 8U];
            } else {
                bytes[offset + 0] = static_cast<std::uint8_t>(220 - (x * 5) % 80);
                bytes[offset + 1] = static_cast<std::uint8_t>(180 - (y * 7) % 80);
                bytes[offset + 2] = static_cast<std::uint8_t>(140 - (x + y) % 40);
                bytes[offset + 3] = kAlpha1[static_cast<std::size_t>(x) % 8U];
            }
        }
    }
    return bytes;
}

void waitForProductQueue(id<MTLCommandQueue> queue) {
    // 产品把自己的 command buffer 提交到传入的 queue，并只等待 scheduled。
    // 在同一 queue 后追加一个空 buffer 并等待完成，可形成无侵入 FIFO 栅栏。
    id<MTLCommandBuffer> fence = [queue commandBuffer];
    if (fence == nil) {
        fail("无法创建 Metal 完成栅栏");
    }
    [fence commit];
    [fence waitUntilCompleted];
    if (fence.status == MTLCommandBufferStatusError) {
        const char* description = fence.error.localizedDescription.UTF8String;
        fail("Metal 栅栏失败: " +
             std::string(description != nullptr ? description : "未知错误"));
    }
}

std::vector<std::uint8_t> readTexture(id<MTLTexture> texture,
                                      id<MTLCommandQueue> queue) {
    if (texture == nil) {
        fail("产品入口返回 nil 纹理");
    }
    waitForProductQueue(queue);
    if (texture.pixelFormat != MTLPixelFormatRGBA8Unorm) {
        std::ostringstream stream;
        stream << "产品返回了未预期的 pixelFormat=" << texture.pixelFormat;
        fail(stream.str());
    }
    std::vector<std::uint8_t> bytes(texture.width * texture.height * 4U);
    const MTLRegion region = MTLRegionMake2D(0, 0, texture.width, texture.height);
    [texture getBytes:bytes.data()
          bytesPerRow:texture.width * 4U
           fromRegion:region
          mipmapLevel:0];
    return bytes;
}

void printTexture(const std::string& name,
                  id<MTLTexture> texture,
                  const std::vector<std::uint8_t>& bytes,
                  bool printAll) {
    std::cout << "\n== " << name << " ==\n"
              << "size=" << texture.width << 'x' << texture.height
              << " pixelFormat=" << texture.pixelFormat
              << " storageMode=" << texture.storageMode << " fnv1a64=0x"
              << std::hex << std::setw(16) << std::setfill('0') << fnv1a64(bytes)
              << std::dec << std::setfill(' ') << '\n';

    const NSUInteger rows = printAll ? texture.height : std::min<NSUInteger>(4, texture.height);
    const NSUInteger columns =
        printAll ? texture.width : std::min<NSUInteger>(8, texture.width);
    std::cout << "每个像素格式：raw=[u8,u8,u8,u8] norm=[float,float,float,float]\n";
    for (NSUInteger y = 0; y < rows; ++y) {
        std::cout << "row " << y << ":\n";
        for (NSUInteger x = 0; x < columns; ++x) {
            const std::size_t offset = (y * texture.width + x) * 4U;
            std::cout << "  (" << x << ',' << y << ") raw=[";
            for (int channel = 0; channel < 4; ++channel) {
                if (channel != 0) {
                    std::cout << ',';
                }
                std::cout << static_cast<unsigned>(bytes[offset + channel]);
            }
            std::cout << "] norm=[" << std::fixed << std::setprecision(9);
            for (int channel = 0; channel < 4; ++channel) {
                if (channel != 0) {
                    std::cout << ',';
                }
                std::cout << static_cast<float>(bytes[offset + channel]) / 255.0F;
            }
            std::cout << "]\n";
        }
    }
    if (!printAll && (texture.height > rows || texture.width > columns)) {
        std::cout << "（仅显示左上 " << columns << 'x' << rows
                  << "；传 --print-all 可显示全部像素。）\n";
    }
}

id allocateObject(Class objectClass) {
    using Message = id (*)(id, SEL);
    return reinterpret_cast<Message>(objc_msgSend)(
        reinterpret_cast<id>(objectClass), sel_registerName("alloc"));
}

id initializeStitcher(Class objectClass, StitcherSetupInfo* setup) {
    using Message = id (*)(id, SEL, StitcherSetupInfo*);
    id allocated = allocateObject(objectClass);
    return reinterpret_cast<Message>(objc_msgSend)(
        allocated, sel_registerName("initWithStitcherInfoSep:"), setup);
}

id<MTLTexture> callTwoTextureMethod(id stitcher,
                                    const char* selectorName,
                                    id<MTLTexture> first,
                                    id<MTLTexture> second) {
    using Message = id<MTLTexture> (*)(id, SEL, id<MTLTexture>, id<MTLTexture>);
    return reinterpret_cast<Message>(objc_msgSend)(
        stitcher, sel_registerName(selectorName), first, second);
}

id<MTLTexture> callSimple(id stitcher,
                          id<MTLTexture> first,
                          id<MTLTexture> second) {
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
            "simpleStitchSeams:seam1:isCompensate:enableSunGlare:sgGammaTex:"),
        first,
        second,
        NO,
        NO,
        nil);
}

void runOne(const std::string& name,
            id stitcher,
            id<MTLTexture> first,
            id<MTLTexture> second,
            id<MTLCommandQueue> queue,
            bool printAll) {
    id<MTLTexture> output = nil;
    if (name == "equal") {
        output = callTwoTextureMethod(
            stitcher, "equalWeightsStitchSeams:seam1:", first, second);
    } else if (name == "equal-mask") {
        output = callTwoTextureMethod(
            stitcher, "equalWeightsWithMaskStitchSeams:seam1:", first, second);
    } else if (name == "simple") {
        output = callSimple(stitcher, first, second);
    } else {
        fail("内部错误：未知操作 " + name);
    }
    const std::vector<std::uint8_t> bytes = readTexture(output, queue);
    printTexture(name, output, bytes, printAll);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        @autoreleasepool {
            @try {
            const Options options = parseOptions(argc, argv);
            void* image = dlopen(kDefaultFramework, RTLD_NOW | RTLD_LOCAL);
            if (image == nullptr) {
                fail(std::string("无法加载 DualStitcher: ") + dlerror());
            }

            Class stitcherClass = objc_getClass("Stitcher");
            if (stitcherClass == Nil) {
                fail("DualStitcher 中未找到 Stitcher 类");
            }
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (device == nil) {
                fail("当前机器没有可用的 Metal device");
            }
            id<MTLCommandQueue> queue = [device newCommandQueue];
            if (queue == nil) {
                fail("无法创建 Metal command queue");
            }

            NSString* product = [NSString stringWithUTF8String:options.product.c_str()];
            StitcherSetupInfo setup{};
            setup.device = device;
            setup.commandQueue = queue;
            setup.pixelFormat = MTLPixelFormatRGBA8Unorm;
            setup.stitchMethod = options.stitchMethod;
            setup.seamHeight = options.height;
            setup.seamWidth = options.width;
            // context 构造器只要求 seam_h/seam_w 非零；另外两维给同样的有效值，
            // 避免后续惰性模块拿到零尺寸。
            setup.field50 = options.height;
            setup.field54 = options.width;
            setup.field58 = options.height;
            setup.field5c = options.width;
            setup.cropRatioTop = 1.0F;
            setup.cropRatioBottom = 1.0F;
            setup.product = product;
            setup.field7c = 0;

            std::cout << "framework=" << kDefaultFramework << '\n'
                      << "device=" << device.name.UTF8String << '\n'
                      << "setup: size=" << sizeof(setup)
                      << " seam=" << setup.seamWidth << 'x' << setup.seamHeight
                      << " pixelFormat=" << setup.pixelFormat
                      << " stitchMethod=" << setup.stitchMethod
                      << " product=" << options.product << '\n';

            id stitcher = initializeStitcher(stitcherClass, &setup);
            if (stitcher == nil) {
                fail("initWithStitcherInfoSep: 返回 nil");
            }
            using BoolMessage = BOOL (*)(id, SEL);
            const BOOL allocated = reinterpret_cast<BoolMessage>(objc_msgSend)(
                stitcher, sel_registerName("isAllAllocated"));
            std::cout << "Stitcher.isAllAllocated=" << (allocated ? "YES" : "NO")
                      << '\n';

            const std::vector<std::uint8_t> firstBytes =
                makeInputBytes(options.width, options.height, true);
            const std::vector<std::uint8_t> secondBytes =
                makeInputBytes(options.width, options.height, false);
            id<MTLTexture> first = makeTexture(
                device, options.width, options.height, firstBytes, @"oracle-seam-0");
            id<MTLTexture> second = makeTexture(
                device, options.width, options.height, secondBytes, @"oracle-seam-1");

            if (options.operation == "all") {
                runOne("equal", stitcher, first, second, queue, options.printAll);
                runOne(
                    "equal-mask", stitcher, first, second, queue, options.printAll);
                runOne("simple", stitcher, first, second, queue, options.printAll);
            } else {
                runOne(options.operation,
                       stitcher,
                       first,
                       second,
                       queue,
                       options.printAll);
            }
            // 不 dlclose：ARC 对象会在 autoreleasepool 结束时析构，需保证其类实现
            // 仍已加载。进程退出后系统会安全回收映像。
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
