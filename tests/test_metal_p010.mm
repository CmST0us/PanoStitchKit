#include <CoreFoundation/CoreFoundation.h>
#include <CoreVideo/CoreVideo.h>
#include <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "panostitchkit/image16.hpp"
#include "panostitchkit/metal_gpu.hpp"
#include "panostitchkit/metal_p010.hpp"
#include "panostitchkit/p010_bt709.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace {

using panostitchkit::ConstP010Bt709LimitedView;
using panostitchkit::ConstP010PlaneView;
using panostitchkit::ConstRgba16FloatBufferView;
using panostitchkit::ErrorCode;
using panostitchkit::P010Bt709LimitedView;
using panostitchkit::P010Frame;
using panostitchkit::P010PlaneView;
using panostitchkit::Rgba16FloatBufferView;
using panostitchkit::Rgba16FloatImage;
using panostitchkit::Status;
using panostitchkit::VideoToolboxEncoderConfig;
using panostitchkit::VideoToolboxHevcEncoder;
using panostitchkit::VideoToolboxPixelBuffer;

[[noreturn]] void fail(const std::string& message) {
    std::cerr << "metal_p010 test failed: " << message << '\n';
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

ConstP010Bt709LimitedView constP010View(const P010Frame& frame) {
    const std::size_t y_bytes =
        frame.y_plane.size() * sizeof(std::uint16_t);
    const std::size_t cbcr_bytes =
        frame.uv_plane.size() * sizeof(std::uint16_t);
    const std::size_t stride =
        static_cast<std::size_t>(frame.width) * sizeof(std::uint16_t);
    return {
        frame.width,
        frame.height,
        ConstP010PlaneView{frame.y_plane.data(), stride, y_bytes},
        ConstP010PlaneView{frame.uv_plane.data(), stride, cbcr_bytes},
    };
}

P010Bt709LimitedView mutableP010View(P010Frame& frame) {
    const std::size_t y_bytes =
        frame.y_plane.size() * sizeof(std::uint16_t);
    const std::size_t cbcr_bytes =
        frame.uv_plane.size() * sizeof(std::uint16_t);
    const std::size_t stride =
        static_cast<std::size_t>(frame.width) * sizeof(std::uint16_t);
    return {
        frame.width,
        frame.height,
        P010PlaneView{frame.y_plane.data(), stride, y_bytes},
        P010PlaneView{frame.uv_plane.data(), stride, cbcr_bytes},
    };
}

ConstRgba16FloatBufferView constRgbaView(const Rgba16FloatImage& image) {
    return {
        image.half_bits.data(),
        image.width,
        image.height,
        image.row_stride,
        image.half_bits.size() * sizeof(std::uint16_t),
    };
}

Rgba16FloatBufferView mutableRgbaView(Rgba16FloatImage& image) {
    return {
        image.half_bits.data(),
        image.width,
        image.height,
        image.row_stride,
        image.half_bits.size() * sizeof(std::uint16_t),
    };
}

P010Frame allocateP010(std::size_t width, std::size_t height) {
    P010Frame frame;
    frame.width = static_cast<std::uint32_t>(width);
    frame.height = static_cast<std::uint32_t>(height);
    frame.y_plane.resize(width * height);
    frame.uv_plane.resize(width * (height / 2U));
    return frame;
}

std::unique_ptr<VideoToolboxHevcEncoder> makeEncoder(
    std::size_t width,
    std::size_t height,
    panostitchkit::VideoColorInfo color = {}) {
    VideoToolboxEncoderConfig config;
    config.width = static_cast<std::uint32_t>(width);
    config.height = static_cast<std::uint32_t>(height);
    config.average_bitrate = 4'000'000U;
    config.keyframe_interval = 30U;
    config.color = color;
    // 测试关注 pixel-buffer pool 与 Metal 数值契约；允许没有硬编能力的
    // Apple 测试机创建 VideoToolbox session，但不会提交编码帧。
    config.require_hardware = false;
    return take(VideoToolboxHevcEncoder::create(config), "创建 P010 encoder pool");
}

Status copyToNative(const P010Frame& source,
                    const VideoToolboxPixelBuffer& destination) {
    auto buffer = static_cast<CVPixelBufferRef>(destination.nativeHandle());
    if (buffer == nullptr || source.width != destination.width() ||
        source.height != destination.height()) {
        return Status::error(ErrorCode::invalid_argument,
                             "CPU/native P010 尺寸不一致");
    }
    const CVReturn locked = CVPixelBufferLockBaseAddress(buffer, 0U);
    if (locked != kCVReturnSuccess) {
        return Status::error(ErrorCode::io_error,
                             "测试无法锁定 P010 CVPixelBuffer");
    }
    auto* y = static_cast<std::uint8_t*>(
        CVPixelBufferGetBaseAddressOfPlane(buffer, 0U));
    auto* cbcr = static_cast<std::uint8_t*>(
        CVPixelBufferGetBaseAddressOfPlane(buffer, 1U));
    const std::size_t y_stride =
        CVPixelBufferGetBytesPerRowOfPlane(buffer, 0U);
    const std::size_t cbcr_stride =
        CVPixelBufferGetBytesPerRowOfPlane(buffer, 1U);
    const std::size_t row_bytes =
        static_cast<std::size_t>(source.width) * sizeof(std::uint16_t);
    if (y == nullptr || cbcr == nullptr || y_stride < row_bytes ||
        cbcr_stride < row_bytes) {
        CVPixelBufferUnlockBaseAddress(buffer, 0U);
        return Status::error(ErrorCode::invalid_format,
                             "测试 P010 native plane 布局错误");
    }
    for (std::size_t row = 0U; row < source.height; ++row) {
        std::memcpy(y + row * y_stride,
                    source.y_plane.data() + row * source.width,
                    row_bytes);
    }
    for (std::size_t row = 0U; row < source.height / 2U; ++row) {
        std::memcpy(cbcr + row * cbcr_stride,
                    source.uv_plane.data() + row * source.width,
                    row_bytes);
    }
    CVPixelBufferUnlockBaseAddress(buffer, 0U);
    return Status::success();
}

Rgba16FloatImage cpuDecode(const P010Frame& input) {
    Rgba16FloatImage output = take(
        Rgba16FloatImage::allocate(input.width, input.height),
        "分配 CPU decode oracle");
    const Status status =
        panostitchkit::convertP010Bt709LimitedToRgba16Float(
            constP010View(input), mutableRgbaView(output));
    require(status.ok(), "CPU decode oracle 失败：" + status.message);
    return output;
}

P010Frame cpuEncode(const ConstRgba16FloatBufferView& input) {
    P010Frame output = allocateP010(input.width, input.height);
    const Status status =
        panostitchkit::convertRgba16FloatToP010Bt709Limited(
            input, mutableP010View(output));
    require(status.ok(), "CPU encode oracle 失败：" + status.message);
    return output;
}

void compareHalfExact(const Rgba16FloatImage& expected,
                      const Rgba16FloatImage& actual,
                      const std::string& label) {
    require(expected.width == actual.width && expected.height == actual.height,
            label + " 尺寸不一致");
    if (expected.half_bits != actual.half_bits) {
        for (std::size_t index = 0U; index < expected.half_bits.size();
             ++index) {
            if (expected.half_bits[index] != actual.half_bits[index]) {
                fail(label + " half 位型不一致，index=" +
                     std::to_string(index) + " CPU=" +
                     std::to_string(expected.half_bits[index]) + " Metal=" +
                     std::to_string(actual.half_bits[index]));
            }
        }
    }
}

void compareP010Exact(const P010Frame& expected,
                      const P010Frame& actual,
                      const std::string& label) {
    require(expected.width == actual.width && expected.height == actual.height,
            label + " 尺寸不一致");
    auto compare_plane = [&](const std::vector<std::uint16_t>& left,
                             const std::vector<std::uint16_t>& right,
                             const char* plane) {
        require(left.size() == right.size(), label + " plane 大小不一致");
        for (std::size_t index = 0U; index < left.size(); ++index) {
            if (left[index] != right[index]) {
                fail(label + " " + plane + " 不一致，index=" +
                     std::to_string(index) + " CPU=" +
                     std::to_string(left[index]) + " Metal=" +
                     std::to_string(right[index]));
            }
            require((right[index] & 0x3fU) == 0U,
                    label + " Metal 输出低 6 位没有清零");
        }
    };
    compare_plane(expected.y_plane, actual.y_plane, "Y");
    compare_plane(expected.uv_plane, actual.uv_plane, "CbCr");
}

void testLifecycleAndValidation(panostitchkit::MetalP010Session& session) {
    require(session.state() ==
                panostitchkit::MetalP010SessionState::uninitialized,
            "新会话状态错误");
    auto before = session.readP010Bt709LimitedToRgba16Float({});
    require(!before && before.status().code == ErrorCode::invalid_argument,
            "initialize 前没有 fail closed");
    const Status initialized = session.initialize();
    require(initialized.ok(), "Metal 初始化失败：" + initialized.message);
    require(session.state() == panostitchkit::MetalP010SessionState::ready,
            "Metal 初始化后状态错误");
    require(!session.deviceName().empty(), "Metal device name 为空");
    require(session.initialize().ok(), "重复 initialize 不幂等");

    auto encoder = makeEncoder(64U, 64U);
    auto invalid_view = take(Rgba16FloatImage::allocate(63U, 64U),
                             "分配 odd fixture");
    auto invalid_encode = session.convertRgba16FloatToEncoderP010(
        invalid_view.view(), *encoder);
    require(!invalid_encode &&
                invalid_encode.status().code == ErrorCode::invalid_argument,
            "odd RGBA16Float 没有被拒绝");
    require(session.state() == panostitchkit::MetalP010SessionState::ready,
            "参数错误不应毒化 Metal session");

    NSDictionary* attributes = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey : @YES,
    };
    CVPixelBufferRef raw = nullptr;
    const CVReturn created = CVPixelBufferCreate(
        kCFAllocatorDefault,
        64U,
        64U,
        kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
        (__bridge CFDictionaryRef)attributes,
        &raw);
    require(created == kCVReturnSuccess && raw != nullptr,
            "创建缺失色彩附件的 P010 fixture 失败");
    auto wrapped = VideoToolboxPixelBuffer::retainApplePixelBuffer(raw);
    CVPixelBufferRelease(raw);
    require(wrapped.ok(), "包装缺失附件的 P010 fixture 失败");
    auto missing_color = session.readP010Bt709LimitedToRgba16Float(
        wrapped.value());
    require(!missing_color &&
                missing_color.status().code == ErrorCode::invalid_format,
            "缺失 BT.709 附件的 native P010 没有被拒绝");

    auto bt2020 = panostitchkit::VideoColorInfo{};
    bt2020.primaries = panostitchkit::VideoColorPrimaries::bt2020;
    bt2020.matrix = panostitchkit::VideoYCbCrMatrix::bt2020;
    auto bt2020_encoder = makeEncoder(64U, 64U, bt2020);
    auto bt2020_buffer = take(bt2020_encoder->allocateInputPixelBuffer(),
                              "分配 BT.2020 P010 fixture");
    auto wrong_color = session.readP010Bt709LimitedToRgba16Float(
        bt2020_buffer);
    require(!wrong_color &&
                wrong_color.status().code == ErrorCode::invalid_format,
            "BT.2020 native P010 没有被拒绝");
}

void testExhaustiveDecode(panostitchkit::MetalP010Session& session) {
    constexpr std::size_t width = 512U;
    constexpr std::size_t height = 256U;
    P010Frame input = allocateP010(width, height);
    // Y 容量 131072：完整 16-bit storage word 空间覆盖两次；CbCr 容量
    // 恰好 65536，同时覆盖所有高 10 位码值与所有低 6 位脏位组合。
    for (std::size_t index = 0U; index < input.y_plane.size(); ++index) {
        input.y_plane[index] = static_cast<std::uint16_t>(index & 0xffffU);
    }
    for (std::size_t index = 0U; index < input.uv_plane.size(); ++index) {
        input.uv_plane[index] = static_cast<std::uint16_t>(index);
    }
    const Rgba16FloatImage oracle = cpuDecode(input);

    auto encoder = makeEncoder(width, height);
    auto native = take(encoder->allocateInputPixelBuffer(),
                       "分配 exhaustive decode P010 buffer");
    const Status copied = copyToNative(input, native);
    require(copied.ok(), "上传 exhaustive P010 失败：" + copied.message);
    const Rgba16FloatImage metal = take(
        session.readP010Bt709LimitedToRgba16Float(native),
        "Metal exhaustive decode");
    compareHalfExact(oracle, metal, "exhaustive P010 decode");
}

void testAdversarialRandomDecode(
    panostitchkit::MetalP010Session& session) {
    constexpr std::size_t width = 130U;
    constexpr std::size_t height = 66U;
    auto encoder = makeEncoder(width, height);
    std::mt19937 random(0xdec0709U);
    for (std::size_t fixture_index = 0U; fixture_index < 12U;
         ++fixture_index) {
        P010Frame input = allocateP010(width, height);
        for (std::uint16_t& word : input.y_plane) {
            word = static_cast<std::uint16_t>(random());
        }
        for (std::uint16_t& word : input.uv_plane) {
            word = static_cast<std::uint16_t>(random());
        }
        const Rgba16FloatImage oracle = cpuDecode(input);
        auto native = take(encoder->allocateInputPixelBuffer(),
                           "分配 random decode P010 buffer");
        const Status copied = copyToNative(input, native);
        require(copied.ok(), "上传 random P010 失败：" + copied.message);
        const Rgba16FloatImage metal = take(
            session.readP010Bt709LimitedToRgba16Float(native),
            "Metal random decode");
        compareHalfExact(
            oracle,
            metal,
            "random P010 decode fixture " +
                std::to_string(fixture_index));
    }
}

Rgba16FloatImage makeExhaustiveHalfFixture(std::size_t width,
                                           std::size_t height) {
    Rgba16FloatImage image = take(
        Rgba16FloatImage::allocate(width, height),
        "分配 exhaustive half fixture");
    const std::size_t pixels = width * height;
    for (std::size_t index = 0U; index < pixels; ++index) {
        std::uint16_t* pixel = image.half_bits.data() + index * 4U;
        pixel[0] = static_cast<std::uint16_t>(index & 0xffffU);
        pixel[1] = static_cast<std::uint16_t>((index + 21845U) & 0xffffU);
        pixel[2] = static_cast<std::uint16_t>((index + 43690U) & 0xffffU);
        pixel[3] = static_cast<std::uint16_t>((index * 40503U) & 0xffffU);
    }
    return image;
}

void testExhaustiveEncode(panostitchkit::MetalP010Session& session) {
    constexpr std::size_t width = 512U;
    constexpr std::size_t height = 256U;
    const Rgba16FloatImage input = makeExhaustiveHalfFixture(width, height);
    const P010Frame oracle = cpuEncode(constRgbaView(input));
    auto encoder = makeEncoder(width, height);
    const VideoToolboxPixelBuffer native = take(
        session.convertRgba16FloatToEncoderP010(input.view(), *encoder),
        "Metal exhaustive half encode");
    require(native.width() == width && native.height() == height,
            "Metal encode 没有返回 encoder pool 的目标尺寸");
    const P010Frame metal = take(native.copyToP010(),
                                 "readback Metal exhaustive encode");
    compareP010Exact(oracle, metal, "exhaustive half encode");
}

void testAdversarialPaddedEncode(
    panostitchkit::MetalP010Session& session) {
    constexpr std::size_t width = 130U;
    constexpr std::size_t height = 66U;
    constexpr std::size_t padding_words = 23U;
    const std::size_t stride_words = width * 4U + padding_words;
    std::vector<std::uint16_t> storage(stride_words * height, 0xa55aU);
    std::mt19937 random(0x709010U);
    for (std::size_t row = 0U; row < height; ++row) {
        for (std::size_t word = 0U; word < width * 4U; ++word) {
            storage[row * stride_words + word] =
                static_cast<std::uint16_t>(random());
        }
    }
    const ConstRgba16FloatBufferView oracle_view{
        storage.data(),
        width,
        height,
        stride_words * sizeof(std::uint16_t),
        storage.size() * sizeof(std::uint16_t),
    };
    const P010Frame oracle = cpuEncode(oracle_view);
    const panostitchkit::ConstRgba16FloatImageView metal_view{
        storage.data(), width, height,
        stride_words * sizeof(std::uint16_t)};
    auto encoder = makeEncoder(width, height);
    const auto native = take(
        session.convertRgba16FloatToEncoderP010(metal_view, *encoder),
        "Metal padded random encode");
    const P010Frame metal = take(native.copyToP010(),
                                 "readback padded random encode");
    compareP010Exact(oracle, metal, "padded random encode");
}

void testFusedGlobalRotationP010(
    panostitchkit::MetalP010Session& session) {
    constexpr std::size_t width = 132U;
    constexpr std::size_t height = 66U;
    P010Frame source = allocateP010(width, height);
    std::mt19937 random(0x610ba101U);
    std::uniform_int_distribution<std::uint16_t> y_code(64U, 940U);
    std::uniform_int_distribution<std::uint16_t> c_code(64U, 960U);
    std::uniform_int_distribution<std::uint16_t> dirty_low_bits(0U, 63U);
    for (std::uint16_t& word : source.y_plane) {
        word = static_cast<std::uint16_t>(
            (y_code(random) << 6U) | dirty_low_bits(random));
    }
    for (std::uint16_t& word : source.uv_plane) {
        word = static_cast<std::uint16_t>(
            (c_code(random) << 6U) | dirty_low_bits(random));
    }

    auto encoder = makeEncoder(width, height);
    auto native_source = take(encoder->allocateInputPixelBuffer(),
                              "分配 fused Global 输入 P010");
    const Status copied = copyToNative(source, native_source);
    require(copied.ok(), "上传 fused Global 输入失败：" + copied.message);
    auto gpu_input = take(
        session.convertP010Bt709LimitedToGpuRgba16Float(native_source),
        "构造 fused Global GPU 输入");
    const Rgba16FloatImage cpu_input = take(
        gpu_input.copyToCpu(), "读取 fused Global CPU oracle 输入");

    panostitchkit::MetalGpuSession global_session;
    require(global_session.initialize().ok(),
            "初始化 legacy Global Metal session 失败");
    const std::array<panostitchkit::DjiEisGlobalRotation3, 2U> rotations{{
        panostitchkit::DjiEisGlobalRotation3{},
        panostitchkit::DjiEisGlobalRotation3{{
            0.995196784359F, -0.057576006599F,  0.079172999604F,
            0.063764090487F,  0.994912907697F, -0.077990043358F,
           -0.074279883996F,  0.082663834673F,  0.993805408151F,
        }},
    }};
    std::array<P010Frame, 2U> fused_outputs;
    for (std::size_t index = 0U; index < rotations.size(); ++index) {
        const auto legacy_rgba = take(
            global_session.renderDjiOsmo360GlobalRotationRgba16Float(
                cpu_input.view(), rotations[index], width, height),
            "legacy Global RGBA oracle");
        const auto legacy = take(
            session.convertRgba16FloatToEncoderP010(
                legacy_rgba.view(), *encoder),
            "legacy Global RGBA→P010");
        const auto before = session.gpuInteropInfo();
        const auto fused = take(
            session.convertGlobalRotationGpuRgba16FloatToEncoderP010(
                gpu_input, rotations[index],
                index == 0U ? 0U : width,
                index == 0U ? 0U : height, *encoder),
            "fused Global→P010");
        require(legacy.nativeHandle() != fused.nativeHandle(),
                "fused 覆盖了仍存活的 legacy encoder target");
        const auto after = session.gpuInteropInfo();
        require(after.gpu_encode_count == before.gpu_encode_count + 1U &&
                    after.global_rotation_p010_encode_count ==
                        before.global_rotation_p010_encode_count + 1U &&
                    after.encoder_pixel_buffer_allocation_count ==
                        before.encoder_pixel_buffer_allocation_count + 1U &&
                    after.cpu_readback_count == before.cpu_readback_count &&
                    after.cpu_upload_count == before.cpu_upload_count,
                "fused Global→P010 的提交/分配/CPU 边界计数错误");
        const P010Frame legacy_output = take(
            legacy.copyToP010(), "读取 legacy Global P010");
        fused_outputs[index] = take(
            fused.copyToP010(), "读取 fused Global P010");
        compareP010Exact(legacy_output, fused_outputs[index],
                         "legacy/fused Global→P010");
    }
    require(fused_outputs[0].y_plane != fused_outputs[1].y_plane ||
                fused_outputs[0].uv_plane != fused_outputs[1].uv_plane,
            "Global 测试 fixture 没有观察到非单位旋转");

    // 上面的输入来自合法 P010，half 取值仍是离散子集。再让 RGB 三通道遍历
    // 全部 binary16 位型（含量化半格、subnormal、Inf/NaN），直接包装成 GPU
    // 纹理，锁定 AIR Global 光栅与 safe P010 算术在舍入边界上的逐码值一致。
    constexpr std::size_t adversarial_width = 258U;
    constexpr std::size_t adversarial_height = 256U;
    const Rgba16FloatImage adversarial_input = makeExhaustiveHalfFixture(
        adversarial_width, adversarial_height);
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    require(device != nil, "临界量化 fixture 没有 Metal device");
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                         width:adversarial_width
                                        height:adversarial_height
                                     mipmapped:NO];
    [descriptor setUsage:MTLTextureUsageShaderRead];
    [descriptor setStorageMode:MTLStorageModeShared];
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    require(texture != nil, "无法创建临界量化 RGBA16Float 纹理");
    [texture replaceRegion:MTLRegionMake2D(
                               0U, 0U,
                               adversarial_width, adversarial_height)
              mipmapLevel:0U
                withBytes:adversarial_input.half_bits.data()
              bytesPerRow:adversarial_input.row_stride];
    auto texture_owner = std::make_shared<int>(1);
    auto adversarial_gpu = take(
        panostitchkit::MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
            (__bridge void*)texture, texture_owner),
        "包装临界量化 GPU fixture");
    auto adversarial_encoder = makeEncoder(
        adversarial_width, adversarial_height);
    for (std::size_t index = 0U; index < rotations.size(); ++index) {
        const auto legacy_rgba = take(
            global_session.renderDjiOsmo360GlobalRotationRgba16Float(
                adversarial_input.view(), rotations[index],
                adversarial_width, adversarial_height),
            "临界量化 legacy Global RGBA");
        const auto legacy = take(
            session.convertRgba16FloatToEncoderP010(
                legacy_rgba.view(), *adversarial_encoder),
            "临界量化 legacy P010");
        const auto fused = take(
            session.convertGlobalRotationGpuRgba16FloatToEncoderP010(
                adversarial_gpu, rotations[index],
                adversarial_width, adversarial_height,
                *adversarial_encoder),
            "临界量化 fused P010");
        compareP010Exact(
            take(legacy.copyToP010(), "读取临界量化 legacy P010"),
            take(fused.copyToP010(), "读取临界量化 fused P010"),
            "临界量化 legacy/fused Global→P010");
    }
    adversarial_gpu = {};
#if !__has_feature(objc_arc)
    [texture release];
    [device release];
#endif

    auto invalid_rotation = rotations[0];
    invalid_rotation.values[0] =
        std::numeric_limits<float>::quiet_NaN();
    const auto before_invalid = session.gpuInteropInfo();
    auto rejected =
        session.convertGlobalRotationGpuRgba16FloatToEncoderP010(
            gpu_input, invalid_rotation, width, height, *encoder);
    const auto after_invalid = session.gpuInteropInfo();
    require(!rejected &&
                rejected.status().code == ErrorCode::invalid_argument &&
                after_invalid.gpu_encode_count ==
                    before_invalid.gpu_encode_count &&
                after_invalid.encoder_pixel_buffer_allocation_count ==
                    before_invalid.encoder_pixel_buffer_allocation_count,
            "退化 Global 矩阵没有在分配/提交前失败闭合");
}

void testGpuNativeFramePoolAndRoundTrip() {
    static_assert(
        !std::is_copy_constructible<
            panostitchkit::MetalRgba16FloatFrame>::value,
        "GPU frame 必须禁止复制");
    static_assert(
        !std::is_copy_assignable<
            panostitchkit::MetalRgba16FloatFrame>::value,
        "GPU frame 必须禁止复制赋值");
    static_assert(
        std::is_nothrow_move_constructible<
            panostitchkit::MetalRgba16FloatFrame>::value,
        "GPU frame 必须支持 noexcept move");

    constexpr std::size_t width = 130U;
    constexpr std::size_t height = 66U;
    panostitchkit::MetalP010Session session;
    require(session.initialize().ok(), "初始化 GPU-native P010 会话失败");
    auto source_encoder = makeEncoder(width, height);

    P010Frame first_source = allocateP010(width, height);
    P010Frame second_source = allocateP010(width, height);
    std::mt19937 first_random(0x0106f001U);
    std::mt19937 second_random(0x0106f002U);
    for (std::uint16_t& word : first_source.y_plane) {
        word = static_cast<std::uint16_t>(first_random());
    }
    for (std::uint16_t& word : first_source.uv_plane) {
        word = static_cast<std::uint16_t>(first_random());
    }
    for (std::uint16_t& word : second_source.y_plane) {
        word = static_cast<std::uint16_t>(second_random());
    }
    for (std::uint16_t& word : second_source.uv_plane) {
        word = static_cast<std::uint16_t>(second_random());
    }
    const Rgba16FloatImage first_oracle = cpuDecode(first_source);
    const Rgba16FloatImage second_oracle = cpuDecode(second_source);
    auto first_native = take(source_encoder->allocateInputPixelBuffer(),
                             "分配 GPU 首眼 P010");
    auto second_native = take(source_encoder->allocateInputPixelBuffer(),
                              "分配 GPU 次眼 P010");
    require(copyToNative(first_source, first_native).ok(),
            "上传 GPU 首眼 P010 失败");
    require(copyToNative(second_source, second_native).ok(),
            "上传 GPU 次眼 P010 失败");

    auto first = take(
        session.convertP010Bt709LimitedToGpuRgba16Float(first_native),
        "P010→GPU 首眼");
    auto second = take(
        session.convertP010Bt709LimitedToGpuRgba16Float(second_native),
        "P010→GPU 次眼");
    require(first.valid() && second.valid(), "双眼 GPU frame 无效");
    require(first.width() == width && first.height() == height &&
                first.pixelFormat() ==
                    panostitchkit::MetalRgba16FloatPixelFormat::rgba16_float,
            "GPU frame 尺寸或物理格式错误");
    require(first.deviceIdentity() != 0U &&
                first.deviceIdentity() == second.deviceIdentity(),
            "双眼 GPU frame device identity 不一致");
    require(panostitchkit::hasMetalRgba16FloatTextureUsage(
                first.usage(),
                panostitchkit::MetalRgba16FloatTextureUsage::shader_read |
                    panostitchkit::MetalRgba16FloatTextureUsage::shader_write |
                    panostitchkit::MetalRgba16FloatTextureUsage::render_target),
            "GPU decode texture usage 不完整");
    void* first_texture =
        panostitchkit::MetalRgba16FloatFrameAppleBridge::
            borrowedAppleTexture(first);
    void* second_texture =
        panostitchkit::MetalRgba16FloatFrameAppleBridge::
            borrowedAppleTexture(second);
    require(first_texture != nullptr && second_texture != nullptr &&
                first_texture != second_texture,
            "双眼复用了同一张仍在 lease 的 texture");

    auto third = take(
        session.convertP010Bt709LimitedToGpuRgba16Float(first_native),
        "P010→GPU 下一帧首眼");
    auto fourth = take(
        session.convertP010Bt709LimitedToGpuRgba16Float(second_native),
        "P010→GPU 下一帧次眼");
    void* third_texture =
        panostitchkit::MetalRgba16FloatFrameAppleBridge::
            borrowedAppleTexture(third);
    void* fourth_texture =
        panostitchkit::MetalRgba16FloatFrameAppleBridge::
            borrowedAppleTexture(fourth);
    require(third_texture != nullptr && fourth_texture != nullptr &&
                third_texture != fourth_texture &&
                third_texture != first_texture &&
                third_texture != second_texture &&
                fourth_texture != first_texture &&
                fourth_texture != second_texture,
            "双帧预取池复用了仍在 lease 的 texture");

    auto info = session.gpuInteropInfo();
    require(info.gpu_decode_pool_capacity == 4U &&
                info.gpu_decode_pool_allocated_slots == 4U &&
                info.gpu_decode_pool_leased_slots == 4U &&
                info.gpu_decode_pool_allocation_count == 4U &&
                info.gpu_decode_count == 4U,
            "GPU decode 双帧预取池统计错误");
    require(info.cpu_readback_count == 0U &&
                info.cpu_upload_count == 0U,
            "GPU-native decode 错误经过 CPU 物化");

    auto over_capacity =
        session.convertP010Bt709LimitedToGpuRgba16Float(first_native);
    require(!over_capacity &&
                over_capacity.status().code == ErrorCode::io_error,
            "四槽均在 lease 时额外输入没有 fail closed");
    require(session.state() == panostitchkit::MetalP010SessionState::ready,
            "资源池耗尽不应毒化 Metal session");

    // 第二眼写入后再读取第一眼，直接锁定“第二眼覆盖第一眼”的生产回归。
    compareHalfExact(first_oracle, take(first.copyToCpu(), "首眼 GPU readback"),
                     "GPU 双眼首眼保活");
    compareHalfExact(second_oracle,
                     take(second.copyToCpu(), "次眼 GPU readback"),
                     "GPU 双眼次眼位型");

    panostitchkit::MetalRgba16FloatFrame moved = std::move(first);
    require(!first.valid() && moved.valid(), "GPU frame move 生命周期错误");
    moved = {};
    info = session.gpuInteropInfo();
    require(info.gpu_decode_pool_leased_slots == 3U,
            "GPU frame 析构没有归还 pool lease");

    auto reused = take(
        session.convertP010Bt709LimitedToGpuRgba16Float(first_native),
        "GPU decode 槽复用");
    require(
        panostitchkit::MetalRgba16FloatFrameAppleBridge::
            borrowedAppleTexture(reused) == first_texture,
        "释放 lease 后没有复用原槽 texture");
    info = session.gpuInteropInfo();
    require(info.gpu_decode_pool_allocation_count == 4U &&
                info.gpu_decode_pool_leased_slots == 4U &&
                info.gpu_decode_count == 5U,
            "GPU 槽复用发生额外分配或计数错误");

    auto output_encoder = makeEncoder(width, height);
    const P010Frame round_trip_oracle = cpuEncode(constRgbaView(first_oracle));
    const auto encoded = take(
        session.convertGpuRgba16FloatToEncoderP010(reused, *output_encoder),
        "GPU RGBA16Float→encoder P010");
    compareP010Exact(round_trip_oracle,
                     take(encoded.copyToP010(), "GPU P010 oracle readback"),
                     "GPU-native P010 round-trip");
    info = session.gpuInteropInfo();
    require(info.gpu_encode_count == 1U &&
                info.encoder_pixel_buffer_allocation_count == 1U &&
                info.cpu_readback_count == 0U &&
                info.cpu_upload_count == 0U,
            "GPU-native encode 的提交/分配/CPU copy 统计错误");

    // pool 仍有 lease 时，尺寸切换必须拒绝，不能暗中再建另一组纹理。
    auto other_encoder = makeEncoder(64U, 68U);
    auto other_native = take(other_encoder->allocateInputPixelBuffer(),
                             "分配异尺寸 GPU P010");
    auto geometry_change =
        session.convertP010Bt709LimitedToGpuRgba16Float(other_native);
    require(!geometry_change &&
                geometry_change.status().code == ErrorCode::io_error,
            "存活 lease 下的 pool 尺寸切换没有 fail closed");
    require(session.gpuInteropInfo().gpu_decode_pool_allocation_count == 4U,
            "失败的尺寸切换错误分配了新 pool");

    reused = {};
    second = {};
    third = {};
    fourth = {};
    require(session.gpuInteropInfo().gpu_decode_pool_leased_slots == 0U,
            "释放双帧预取后仍残留 pool lease");
    auto resized = take(
        session.convertP010Bt709LimitedToGpuRgba16Float(other_native),
        "无 lease 后切换 GPU pool 尺寸");
    info = session.gpuInteropInfo();
    require(info.gpu_decode_pool_width == 64U &&
                info.gpu_decode_pool_height == 68U &&
                info.gpu_decode_pool_allocated_slots == 4U &&
                info.gpu_decode_pool_leased_slots == 1U &&
                info.gpu_decode_pool_allocation_count == 8U,
            "GPU pool 合法尺寸切换或累计分配计数错误");
    resized = {};

    session.reset();
    info = session.gpuInteropInfo();
    require(info.gpu_decode_pool_allocated_slots == 0U &&
                info.gpu_decode_pool_leased_slots == 0U &&
                info.gpu_decode_pool_allocation_count == 0U &&
                info.gpu_decode_count == 0U && info.gpu_encode_count == 0U &&
                info.cpu_readback_count == 0U &&
                info.cpu_upload_count == 0U,
            "reset 没有清空 GPU pool 与传输计数");

    // session/pool 可先销毁；frame 自己 retain texture 且 lease 持有旧 pool，
    // 其内容在 frame 析构前仍必须可读，不能悬垂或提前归还缓存槽。
    require(session.initialize().ok(), "重建 GPU frame 生命周期会话失败");
    auto survivor = take(
        session.convertP010Bt709LimitedToGpuRgba16Float(first_native),
        "创建跨 reset GPU frame");
    session.reset();
    require(survivor.valid(), "session reset 提前使 GPU frame 失效");
    compareHalfExact(first_oracle,
                     take(survivor.copyToCpu(), "跨 reset GPU frame readback"),
                     "GPU frame owner/lease 生命周期");
    survivor = {};

    require(!session.setGpuDecodePoolCapacity(5U), "不合法池容量没有拒绝");
    require(session.setGpuDecodePoolCapacity(6U).ok(), "配置三组双目输入池失败");
    require(session.initialize().ok(), "重建六槽 GPU 会话失败");
    std::vector<panostitchkit::MetalRgba16FloatFrame> held;
    for (std::size_t i = 0; i < 6U; ++i)
        held.push_back(take(session.convertP010Bt709LimitedToGpuRgba16Float(first_native), "租用六槽 GPU 池"));
    require(session.gpuInteropInfo().gpu_decode_pool_allocated_slots == 6U &&
                session.gpuInteropInfo().gpu_decode_pool_leased_slots == 6U,
            "六槽池分配或 lease 计数错误");
    require(!session.convertP010Bt709LimitedToGpuRgba16Float(first_native), "第七张纹理没有有界失败");
    require(!session.setGpuDecodePoolCapacity(4U), "已分配池被重新配置");
    session.reset();
    compareHalfExact(first_oracle, take(held.front().copyToCpu(), "六槽池跨 reset readback"), "六槽池生命周期");
    held.clear();
}

void testGpuNativeBridgeValidation() {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    require(device != nil, "测试设备没有 Metal device");
    auto owner = std::make_shared<int>(1);

    MTLTextureDescriptor* wrong_format_descriptor =
        [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                         width:64U
                                        height:64U
                                     mipmapped:NO];
    [wrong_format_descriptor setUsage:MTLTextureUsageShaderRead];
    id<MTLTexture> wrong_format =
        [device newTextureWithDescriptor:wrong_format_descriptor];
    require(wrong_format != nil, "无法创建错误格式测试纹理");
    auto rejected_format =
        panostitchkit::MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
            (__bridge void*)wrong_format, owner);
    require(!rejected_format &&
                rejected_format.status().code == ErrorCode::invalid_format,
            "Apple bridge 没有拒绝 RGBA8 纹理");

    MTLTextureDescriptor* valid_descriptor =
        [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                         width:64U
                                        height:64U
                                     mipmapped:NO];
    [valid_descriptor setUsage:MTLTextureUsageRenderTarget];
    id<MTLTexture> valid_texture =
        [device newTextureWithDescriptor:valid_descriptor];
    require(valid_texture != nil, "无法创建 bridge 合法测试纹理");
    auto missing_lease =
        panostitchkit::MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
            (__bridge void*)valid_texture, {});
    require(!missing_lease &&
                missing_lease.status().code == ErrorCode::invalid_argument,
            "Apple bridge 没有强制非空 owner lease");
    auto render_only = take(
        panostitchkit::MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
            (__bridge void*)valid_texture, owner),
        "包装 RenderTarget-only GPU frame");
    require(render_only.valid() &&
                panostitchkit::hasMetalRgba16FloatTextureUsage(
                    render_only.usage(),
                    panostitchkit::MetalRgba16FloatTextureUsage::render_target) &&
                !panostitchkit::hasMetalRgba16FloatTextureUsage(
                    render_only.usage(),
                    panostitchkit::MetalRgba16FloatTextureUsage::shader_read),
            "Apple bridge usage 映射错误");

    panostitchkit::MetalP010Session session;
    require(session.initialize().ok(), "初始化 bridge 校验会话失败");
    auto encoder = makeEncoder(64U, 64U);
    auto rejected_usage = session.convertGpuRgba16FloatToEncoderP010(
        render_only, *encoder);
    require(!rejected_usage &&
                rejected_usage.status().code == ErrorCode::invalid_format,
            "P010 encode 没有拒绝缺少 ShaderRead 的 GPU frame");

    [valid_descriptor setUsage:MTLTextureUsageShaderRead];
    id<MTLTexture> readable_texture =
        [device newTextureWithDescriptor:valid_descriptor];
    require(readable_texture != nil, "无法创建 ShaderRead 测试纹理");
    auto readable = take(
        panostitchkit::MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
            (__bridge void*)readable_texture, owner),
        "包装 ShaderRead GPU frame");
    auto wrong_size_encoder = makeEncoder(128U, 64U);
    auto rejected_size = session.convertGpuRgba16FloatToEncoderP010(
        readable, *wrong_size_encoder);
    require(!rejected_size &&
                rejected_size.status().code == ErrorCode::invalid_format,
            "P010 encode 没有拒绝 encoder-pool 尺寸失配");

    // 多 GPU 机器上额外锁定跨 device 拒绝；单 GPU Apple Silicon 上无可构造的
    // 第二设备，因此该分支自然跳过。
    NSArray<id<MTLDevice>>* all_devices = MTLCopyAllDevices();
    if ([all_devices count] > 1U) {
        id<MTLDevice> other_device = [all_devices objectAtIndex:1U];
        id<MTLTexture> other_texture =
            [other_device newTextureWithDescriptor:valid_descriptor];
        require(other_texture != nil, "无法创建跨设备测试纹理");
        auto other_frame = take(
            panostitchkit::MetalRgba16FloatFrameAppleBridge::
                retainAppleTexture((__bridge void*)other_texture, owner),
            "包装跨设备 GPU frame");
        auto rejected_device = session.convertGpuRgba16FloatToEncoderP010(
            other_frame, *encoder);
        require(!rejected_device &&
                    rejected_device.status().code == ErrorCode::invalid_format,
                "P010 encode 没有拒绝跨 MTLDevice GPU frame");
#if !__has_feature(objc_arc)
        [other_texture release];
#endif
    }

#if !__has_feature(objc_arc)
    [all_devices release];
    [readable_texture release];
    [valid_texture release];
    [wrong_format release];
    [device release];
#endif
}

void testDecodeEncodeStagingSlotsDoNotThrash() {
    constexpr std::size_t decode_width = 64U;
    constexpr std::size_t decode_height = 64U;
    constexpr std::size_t encode_width = 128U;
    constexpr std::size_t encode_height = 64U;

    panostitchkit::MetalP010Session session;
    require(session.initialize().ok(),
            "初始化 staging 分槽回归会话失败");
    auto decode_encoder = makeEncoder(decode_width, decode_height);
    auto decode_buffer = take(decode_encoder->allocateInputPixelBuffer(),
                              "分配 staging decode fixture");
    auto encode_encoder = makeEncoder(encode_width, encode_height);
    const Rgba16FloatImage encode_image = makeExhaustiveHalfFixture(
        encode_width, encode_height);

    for (std::size_t iteration = 0U; iteration < 4U; ++iteration) {
        auto first = session.readP010Bt709LimitedToRgba16Float(
            decode_buffer);
        require(first.ok(), "staging 首眼 decode 失败");
        auto second = session.readP010Bt709LimitedToRgba16Float(
            decode_buffer);
        require(second.ok(), "staging 次眼 decode 失败");
        auto encoded = session.convertRgba16FloatToEncoderP010(
            encode_image.view(), *encode_encoder);
        require(encoded.ok(), "staging output encode 失败");
    }

    const auto info = session.stagingCacheInfo();
    require(info.decode_width == decode_width &&
                info.decode_height == decode_height &&
                info.decode_bytes >= decode_width * decode_height * 8U,
            "decode staging 缓存尺寸错误");
    require(info.encode_width == encode_width &&
                info.encode_height == encode_height &&
                info.encode_bytes >= encode_width * encode_height * 8U,
            "encode staging 缓存尺寸错误");
    require(info.decode_allocation_count == 1U,
            "encode 尺寸切换导致 decode staging 被重复分配");
    require(info.encode_allocation_count == 1U,
            "decode 尺寸切换导致 encode staging 被重复分配");

    session.reset();
    const auto reset_info = session.stagingCacheInfo();
    require(reset_info.decode_bytes == 0U &&
                reset_info.encode_bytes == 0U &&
                reset_info.decode_allocation_count == 0U &&
                reset_info.encode_allocation_count == 0U,
            "reset 没有清空 staging 缓存与统计");
}

}  // namespace

int main() {
#if !defined(__APPLE__)
    panostitchkit::MetalP010Session session;
    const Status initialized = session.initialize();
    require(!initialized && initialized.code == ErrorCode::unsupported,
            "non-Apple stub 必须返回 unsupported");
    std::cout << "metal_p010 stub tests passed\n";
    return 0;
#else
    @autoreleasepool {
        panostitchkit::MetalP010Session session;
        testLifecycleAndValidation(session);
        testExhaustiveDecode(session);
        testAdversarialRandomDecode(session);
        testExhaustiveEncode(session);
        testAdversarialPaddedEncode(session);
        testFusedGlobalRotationP010(session);
        testGpuNativeFramePoolAndRoundTrip();
        testGpuNativeBridgeValidation();
        testDecodeEncodeStagingSlotsDoNotThrash();
        std::cout << "metal_p010 tests passed on "
                  << session.deviceName() << '\n';
    }
    return 0;
#endif
}
