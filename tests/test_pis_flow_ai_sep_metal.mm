#include <Metal/Metal.h>
#include <objc/runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "panostitchkit/metal_bgra8_frame.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"

// 单 GPU Apple Silicon 无法取得第二个真实 MTLDevice。该最小测试替身只实现
// BGRA bridge 在前置校验中会读取的 selector，并在运行时声明 MTLTexture
// protocol；Host 必须在把它交给 DJI selector 前按原生 device identity 拒绝。
@interface PskMismatchedDevice : NSObject {
    std::uint64_t _registry_id;
}
- (instancetype)initWithRegistryID:(std::uint64_t)registryID;
- (std::uint64_t)registryID;
@end

@implementation PskMismatchedDevice
- (instancetype)initWithRegistryID:(std::uint64_t)registryID {
    self = [super init];
    if (self != nil) _registry_id = registryID;
    return self;
}
- (std::uint64_t)registryID { return _registry_id; }
@end

@interface PskMismatchedTexture : NSObject {
    id<MTLTexture> _backing;
    PskMismatchedDevice* _device;
}
- (instancetype)initWithBacking:(id<MTLTexture>)backing
                          device:(PskMismatchedDevice*)device;
- (id<MTLDevice>)device;
- (MTLTextureType)textureType;
- (MTLPixelFormat)pixelFormat;
- (NSUInteger)width;
- (NSUInteger)height;
- (NSUInteger)depth;
- (NSUInteger)arrayLength;
- (NSUInteger)sampleCount;
- (NSUInteger)mipmapLevelCount;
- (MTLTextureUsage)usage;
@end

@implementation PskMismatchedTexture
- (instancetype)initWithBacking:(id<MTLTexture>)backing
                          device:(PskMismatchedDevice*)device {
    self = [super init];
    if (self != nil) {
        _backing = [backing retain];
        _device = [device retain];
    }
    return self;
}
- (id<MTLDevice>)device { return (id<MTLDevice>)_device; }
- (MTLTextureType)textureType { return [_backing textureType]; }
- (MTLPixelFormat)pixelFormat { return [_backing pixelFormat]; }
- (NSUInteger)width { return [_backing width]; }
- (NSUInteger)height { return [_backing height]; }
- (NSUInteger)depth { return [_backing depth]; }
- (NSUInteger)arrayLength { return [_backing arrayLength]; }
- (NSUInteger)sampleCount { return [_backing sampleCount]; }
- (NSUInteger)mipmapLevelCount { return [_backing mipmapLevelCount]; }
- (MTLTextureUsage)usage { return [_backing usage]; }
- (void)dealloc {
    [_device release];
    [_backing release];
    [super dealloc];
}
@end

namespace {

using panostitchkit::DjiPisFlowAiSepHost;
using panostitchkit::DjiPisFlowAiSepOptions;
using panostitchkit::ErrorCode;
using panostitchkit::MetalBgra8UnormFrame;
using panostitchkit::MetalBgra8UnormFrameAppleBridge;

[[noreturn]] void fail(const std::string& message) {
    std::cerr << "pis_flow_ai_sep Metal test failed: " << message << '\n';
    std::exit(1);
}

void require(bool condition, const std::string& message) {
    if (!condition) fail(message);
}

template <typename T>
T take(panostitchkit::Result<T> result, const std::string& label) {
    if (!result) fail(label + "：" + result.status().message);
    return std::move(result).value();
}

id<MTLTexture> makeTexture(id<MTLDevice> device,
                           std::size_t width,
                           std::size_t height,
                           MTLTextureUsage usage,
                           std::uint8_t byte_value) {
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                         width:width
                                        height:height
                                     mipmapped:NO];
    [descriptor setUsage:usage];
    [descriptor setStorageMode:MTLStorageModeShared];
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    require(texture != nil, "无法创建 BGRA8 测试纹理");

    std::vector<std::uint8_t> bytes(width * height * 4U, byte_value);
    [texture replaceRegion:MTLRegionMake2D(0U, 0U, width, height)
               mipmapLevel:0U
                 withBytes:bytes.data()
               bytesPerRow:width * 4U];
    return texture;
}

MetalBgra8UnormFrame wrap(id<MTLTexture> texture) {
    return take(
        MetalBgra8UnormFrameAppleBridge::retainAppleTexture(
            (__bridge void*)texture, std::make_shared<int>(1)),
        "包装 BGRA8 Metal lease");
}

std::vector<std::uint8_t> readTexture(id<MTLTexture> texture) {
    const std::size_t width = [texture width];
    const std::size_t height = [texture height];
    std::vector<std::uint8_t> bytes(width * height * 4U);
    [texture getBytes:bytes.data()
          bytesPerRow:width * 4U
           fromRegion:MTLRegionMake2D(0U, 0U, width, height)
          mipmapLevel:0U];
    return bytes;
}

void requireRejectedWithoutWrite(
    const panostitchkit::Result<panostitchkit::DjiPisFlowAiSepMetalResult>&
        result,
    ErrorCode expected_code,
    id<MTLTexture> output,
    const std::vector<std::uint8_t>& sentinel,
    const std::string& label) {
    require(!result, label + " 没有被拒绝");
    require(result.status().code == expected_code,
            label + " 返回了错误的 ErrorCode");
    require(readTexture(output) == sentinel,
            label + " 在失败前修改了 output");
}

void testBridgeContracts(id<MTLDevice> device) {
    static_assert(!std::is_copy_constructible_v<MetalBgra8UnormFrame>);
    static_assert(!std::is_copy_assignable_v<MetalBgra8UnormFrame>);
    static_assert(std::is_nothrow_move_constructible_v<
                  MetalBgra8UnormFrame>);

    MetalBgra8UnormFrame empty;
    require(!empty.valid(), "默认 BGRA8 frame 应无效");

    id<MTLTexture> texture = makeTexture(
        device, 8U, 4U, MTLTextureUsageShaderRead, 0U);
    auto missing_owner =
        MetalBgra8UnormFrameAppleBridge::retainAppleTexture(
            (__bridge void*)texture, {});
    require(!missing_owner &&
                missing_owner.status().code == ErrorCode::invalid_argument,
            "Apple bridge 没有拒绝空 owner lease");

    MetalBgra8UnormFrame frame = wrap(texture);
    require(frame.valid() && frame.width() == 8U && frame.height() == 4U,
            "Apple bridge 没有保留几何");
    MetalBgra8UnormFrame moved = std::move(frame);
    require(!frame.valid() && moved.valid(), "BGRA8 frame move 语义错误");

#if !__has_feature(objc_arc)
    [texture release];
#endif
    require(moved.valid(), "原生创建者释放后 frame 没有独立 retain texture");
}

void testHostRejectsAndReinitializes(id<MTLDevice> device) {
    constexpr std::size_t width = 960U;
    constexpr std::size_t height = 96U;
    constexpr MTLTextureUsage usage =
        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
        MTLTextureUsageRenderTarget;

    DjiPisFlowAiSepOptions options;
    const std::filesystem::path frameworks =
        "/Applications/DJI Studio.app/Contents/Frameworks";
    const std::filesystem::path dual =
        frameworks / "DualStitcher.framework";
#if defined(PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT)
    const std::filesystem::path snapshot = std::filesystem::canonical(
        PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT);
#else
    const std::filesystem::path snapshot = std::filesystem::canonical(
        "/external/legacy-resource-root-must-be-configured");
#endif
    options.paths.dual_stitcher_library =
        (dual / "Versions/A/DualStitcher").string();
    options.paths.openmcv_library =
        (frameworks / "openmcv2.framework/openmcv2").string();
    options.paths.ml_fis_library =
        (frameworks / "ml_fis.framework/ml_fis").string();
    options.paths.mnn_library =
        (frameworks / "libMNN.3.1.2.dylib").string();
    options.paths.dinfer_library =
        (frameworks / "libdInfer.dylib").string();
    options.paths.default_metallib =
        (dual / "Versions/A/Resources/default.metallib").string();
    options.paths.model_root =
        (snapshot / "Stitcher-Mac.bundle/case_00/ai_stitcher_model")
            .string();
    options.product_version = "10.1.0";
    options.seam_width = width;
    options.seam_height_wide = height;
    options.cpst_source_height = 3840U;

    DjiPisFlowAiSepHost host;
    const auto initialized = host.initialize(options);
    require(initialized.ok(), "初始化产品 Host 失败：" + initialized.message);
    require(host.coreSeamHeight() == height,
            "non-crop core seam 高度与输入不一致");

    id<MTLTexture> upper_texture =
        makeTexture(device, width, height, usage, 0U);
    id<MTLTexture> lower_texture =
        makeTexture(device, width, height, usage, 0U);
    id<MTLTexture> output_texture =
        makeTexture(device, width, height, usage, 0xA5U);
    id<MTLTexture> wrong_geometry_texture =
        makeTexture(device, width - 1U, height, usage, 0U);
    id<MTLTexture> wrong_usage_texture = makeTexture(
        device, width, height, MTLTextureUsageShaderRead, 0U);

    MetalBgra8UnormFrame upper = wrap(upper_texture);
    MetalBgra8UnormFrame lower = wrap(lower_texture);
    MetalBgra8UnormFrame output = wrap(output_texture);
    MetalBgra8UnormFrame wrong_geometry = wrap(wrong_geometry_texture);
    MetalBgra8UnormFrame wrong_usage = wrap(wrong_usage_texture);
    MetalBgra8UnormFrame alias_output = wrap(upper_texture);
    const std::vector<std::uint8_t> sentinel = readTexture(output_texture);

    const std::uint64_t generation = host.configurationGeneration();
    requireRejectedWithoutWrite(
        host.stitchMetalAtConfigurationGeneration(
            upper, lower, output, generation - 1U),
        ErrorCode::invalid_argument,
        output_texture,
        sentinel,
        "stale generation");
    requireRejectedWithoutWrite(
        host.stitchMetal(wrong_geometry, lower, output),
        ErrorCode::invalid_format,
        output_texture,
        sentinel,
        "错误输入几何");
    requireRejectedWithoutWrite(
        host.stitchMetal(wrong_usage, lower, output),
        ErrorCode::invalid_format,
        output_texture,
        sentinel,
        "缺失 output-required usage");

    const auto alias = host.stitchMetal(upper, lower, alias_output);
    require(!alias && alias.status().code == ErrorCode::invalid_argument,
            "Host 没有拒绝 output 与输入纹理别名");
    require(host.frameCount() == 0U &&
                host.state() == panostitchkit::DjiPisFlowAiSepState::ready,
            "前置校验失败错误推进了产品时序或污染 Host 状态");

    require(class_addProtocol([PskMismatchedTexture class],
                              @protocol(MTLTexture)) ||
                class_conformsToProtocol([PskMismatchedTexture class],
                                         @protocol(MTLTexture)),
            "无法构造跨 device 前置校验替身");
    PskMismatchedDevice* mismatched_device =
        [[PskMismatchedDevice alloc]
            initWithRegistryID:[device registryID] + 1U];
    PskMismatchedTexture* mismatched_texture =
        [[PskMismatchedTexture alloc] initWithBacking:upper_texture
                                                device:mismatched_device];
    MetalBgra8UnormFrame mismatched = wrap(
        (id<MTLTexture>)mismatched_texture);
    requireRejectedWithoutWrite(
        host.stitchMetal(mismatched, lower, output),
        ErrorCode::invalid_argument,
        output_texture,
        sentinel,
        "跨 MTLDevice 输入");
    [mismatched_texture release];
    [mismatched_device release];

    auto first = host.stitchMetal(upper, lower, output);
    require(first.ok(), "首次 GPU 原生拼接失败：" + first.status().message);
    require(first.value().stitch_status & UINT64_C(0x10),
            "GPU 原生结果缺少产品 ready 状态位");
    require(std::isfinite(first.value().flow_min) &&
                std::isfinite(first.value().flow_max) &&
                first.value().flow_min <= first.value().flow_max,
            "GPU 原生 flow 摘要无效");
    require(!first.value().has_cylinder_cpst &&
                !first.value().cylinder_cpst.valid,
            "compensate=false 不应伪造 CPST");

    // reset 必须释放 Host 私有 flow/fence/runtime slot，但调用方 output lease
    // 仍归调用方所有。重新初始化并再次成功执行，锁定缓存可安全重建。
    host.reset();
    require(output.valid(), "Host reset 提前释放了调用方 output lease");
    require(host.initialize(options).ok(), "Host reset 后重新初始化失败");
    auto second = host.stitchMetal(upper, lower, output);
    require(second.ok(), "重建 flow/fence 后 GPU 拼接失败：" +
                           second.status().message);
    require(host.frameCount() == 1U,
            "reinitialize 后 frameCount 没有从新时序重新计数");
    host.reset();

#if !__has_feature(objc_arc)
    [wrong_usage_texture release];
    [wrong_geometry_texture release];
    [output_texture release];
    [lower_texture release];
    [upper_texture release];
#endif
}

}  // namespace

int main(int argc, char** argv) {
    const bool private_host = argc == 2 &&
        std::string(argv[1]) == "--private-host-1145";
    require(argc == 1 || private_host, "未知测试参数");
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        require(device != nil, "当前机器没有 Metal device");
        testBridgeContracts(device);
        if (private_host) testHostRejectsAndReinitializes(device);
#if !__has_feature(objc_arc)
        [device release];
#endif
    }
    std::cout << (private_host ? "pis_flow_ai_sep private Host 1.1.45 tests passed\n"
                              : "pis_flow_ai_sep source Metal bridge tests passed\n");
    return 0;
}
