#include "panostitchkit/metal_p010.hpp"

#include "panostitchkit/p010_bt709.hpp"

#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>

namespace panostitchkit {
namespace {

constexpr std::size_t kRgba16FloatBytesPerPixel =
    4U * sizeof(std::uint16_t);

static_assert(
    std::is_standard_layout<P010Bt709LimitedShaderParameters>::value,
    "P010 Metal 参数必须保持 standard-layout");
static_assert(
    std::is_trivially_copyable<P010Bt709LimitedShaderParameters>::value,
    "P010 Metal 参数必须可以直接复制到 constant buffer");
static_assert(sizeof(P010Bt709LimitedShaderParameters) == 160U,
              "P010 CPU/Metal 参数块 ABI 必须固定为 160 字节");

struct GlobalRotationP010Parameters {
    std::array<float, 4> row0{};
    std::array<float, 4> row1{};
    std::array<float, 4> row2{};
    std::uint32_t output_width = 0U;
    std::uint32_t output_height = 0U;
    std::uint32_t input_width = 0U;
    std::uint32_t input_height = 0U;
};

static_assert(sizeof(GlobalRotationP010Parameters) == 64U,
              "Global→P010 Metal 参数块 ABI 必须固定为 64 字节");

bool isFiniteNonDegenerate(
    const DjiEisGlobalRotation3& rotation) noexcept {
    for (const float value : rotation.values) {
        if (!std::isfinite(value)) return false;
    }
    const auto& m = rotation.values;
    const float determinant =
        m[0] * (m[4] * m[8] - m[5] * m[7]) -
        m[1] * (m[3] * m[8] - m[5] * m[6]) +
        m[2] * (m[3] * m[7] - m[4] * m[6]);
    return std::isfinite(determinant) &&
           std::abs(determinant) > 1.0e-8F;
}

// fastMath 在编译选项中关闭；shader 内部仍显式写出与 CPU oracle 相同的 FMA
// 嵌套和 2x2 pairwise average 顺序，防止编译器重排改变量化边界。
constexpr const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct P010Parameters {
    float4 ycbcr_to_r;
    float4 ycbcr_to_g;
    float4 ycbcr_to_b;
    float4 rgb_to_y;
    float4 rgb_to_cb;
    float4 rgb_to_cr;
    float4 decode_code;
    float4 encode_code;
    float4 code_limits;
    uint4 storage;
};

struct GlobalRotationParams {
    float4 row0;
    float4 row1;
    float4 row2;
    uint output_width;
    uint output_height;
    uint input_width;
    uint input_height;
};

inline float psk_dot3(float4 row, float first, float second, float third) {
    return fma(row.z, third, fma(row.y, second, row.x * first));
}

inline float psk_clip_unit(float value) {
    if (isnan(value) || value <= 0.0f) {
        return 0.0f;
    }
    if (value >= 1.0f) {
        return 1.0f;
    }
    return value;
}

inline uint psk_unpack_code(float normalized_word,
                            uint shift,
                            uint mask,
                            float minimum,
                            float maximum) {
    // R16Unorm/RG16Unorm read 返回 word/65535。先重建 16 位 word，再忽略
    // P010 低 6 位；+0.5 仅补偿 UNORM->float 的表示误差，不改变整数位型。
    float reconstructed = floor(fma(normalized_word, 65535.0f, 0.5f));
    uint word = uint(clamp(reconstructed, 0.0f, 65535.0f));
    uint code = (word >> shift) & mask;
    return uint(clamp(float(code), minimum, maximum));
}

inline uint psk_quantize_code(float value,
                              float offset,
                              float scale,
                              float minimum,
                              float maximum) {
    float code = clamp(fma(value, scale, offset), minimum, maximum);
    return uint(floor(code + 0.5f));
}

inline float psk_pack_unorm(uint code, uint shift, uint mask) {
    uint word = (code & mask) << shift;
    return float(word) * (1.0f / 65535.0f);
}

kernel void psk_p010_decode(
    texture2d<float, access::read> y_plane [[texture(0)]],
    texture2d<float, access::read> cbcr_plane [[texture(1)]],
    texture2d<half, access::write> rgba [[texture(2)]],
    constant P010Parameters& parameters [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= rgba.get_width() || gid.y >= rgba.get_height()) {
        return;
    }

    uint y_code = psk_unpack_code(
        y_plane.read(gid).r,
        parameters.storage.x,
        parameters.storage.y,
        parameters.code_limits.x,
        parameters.code_limits.y);
    float2 cbcr_word = cbcr_plane.read(gid / 2u).rg;
    uint cb_code = psk_unpack_code(
        cbcr_word.x,
        parameters.storage.x,
        parameters.storage.y,
        parameters.code_limits.z,
        parameters.code_limits.w);
    uint cr_code = psk_unpack_code(
        cbcr_word.y,
        parameters.storage.x,
        parameters.storage.y,
        parameters.code_limits.z,
        parameters.code_limits.w);

    float y = (float(y_code) - parameters.decode_code.x) *
        parameters.decode_code.y;
    float cb = (float(cb_code) - parameters.decode_code.z) *
        parameters.decode_code.w;
    float cr = (float(cr_code) - parameters.decode_code.z) *
        parameters.decode_code.w;
    float r = psk_clip_unit(psk_dot3(parameters.ycbcr_to_r, y, cb, cr));
    float g = psk_clip_unit(psk_dot3(parameters.ycbcr_to_g, y, cb, cr));
    float b = psk_clip_unit(psk_dot3(parameters.ycbcr_to_b, y, cb, cr));
    rgba.write(half4(half(r), half(g), half(b), half(1.0f)), gid);
}

inline float3 psk_read_rgb(
    texture2d<half, access::read> rgba,
    uint2 coordinate) {
    half4 value = rgba.read(coordinate);
    return float3(
        psk_clip_unit(float(value.r)),
        psk_clip_unit(float(value.g)),
        psk_clip_unit(float(value.b)));
}

inline float3 psk_y_cb_cr(float3 rgb,
                          constant P010Parameters& parameters) {
    return float3(
        psk_dot3(parameters.rgb_to_y, rgb.r, rgb.g, rgb.b),
        psk_dot3(parameters.rgb_to_cb, rgb.r, rgb.g, rgb.b),
        psk_dot3(parameters.rgb_to_cr, rgb.r, rgb.g, rgb.b));
}

kernel void psk_p010_encode(
    texture2d<half, access::read> rgba [[texture(0)]],
    texture2d<float, access::write> y_plane [[texture(1)]],
    texture2d<float, access::write> cbcr_plane [[texture(2)]],
    constant P010Parameters& parameters [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= cbcr_plane.get_width() ||
        gid.y >= cbcr_plane.get_height()) {
        return;
    }

    uint2 p00 = gid * 2u;
    uint2 p01 = p00 + uint2(1u, 0u);
    uint2 p10 = p00 + uint2(0u, 1u);
    uint2 p11 = p00 + uint2(1u, 1u);
    float3 c00 = psk_y_cb_cr(psk_read_rgb(rgba, p00), parameters);
    float3 c01 = psk_y_cb_cr(psk_read_rgb(rgba, p01), parameters);
    float3 c10 = psk_y_cb_cr(psk_read_rgb(rgba, p10), parameters);
    float3 c11 = psk_y_cb_cr(psk_read_rgb(rgba, p11), parameters);

    uint y00 = psk_quantize_code(
        c00.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    uint y01 = psk_quantize_code(
        c01.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    uint y10 = psk_quantize_code(
        c10.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    uint y11 = psk_quantize_code(
        c11.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    y_plane.write(float4(
        psk_pack_unorm(y00, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p00);
    y_plane.write(float4(
        psk_pack_unorm(y01, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p01);
    y_plane.write(float4(
        psk_pack_unorm(y10, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p10);
    y_plane.write(float4(
        psk_pack_unorm(y11, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p11);

    float cb_average =
        ((c00.y + c01.y) + (c10.y + c11.y)) * 0.25f;
    float cr_average =
        ((c00.z + c01.z) + (c10.z + c11.z)) * 0.25f;
    uint cb = psk_quantize_code(
        cb_average, parameters.encode_code.z, parameters.encode_code.w,
        parameters.code_limits.z, parameters.code_limits.w);
    uint cr = psk_quantize_code(
        cr_average, parameters.encode_code.z, parameters.encode_code.w,
        parameters.code_limits.z, parameters.code_limits.w);
    cbcr_plane.write(float4(
        psk_pack_unorm(cb, parameters.storage.x, parameters.storage.y),
        psk_pack_unorm(cr, parameters.storage.x, parameters.storage.y),
        0.0f, 1.0f), gid);
}

inline half4 psk_global_rotation_sample(
    texture2d<half, access::sample> input,
    float cos_longitude,
    float sin_longitude,
    float sin_theta,
    float cos_theta,
    constant GlobalRotationParams& params) {
    constexpr float pi = 3.14159265358979323846f;
    constexpr float two_pi = 2.0f * pi;
    const float3 direction = float3(
        cos_longitude * sin_theta,
        sin_longitude * sin_theta,
        cos_theta);

    float3 rotated = float3(
        dot(params.row0.xyz, direction),
        dot(params.row1.xyz, direction),
        dot(params.row2.xyz, direction));
    const float length_squared = dot(rotated, rotated);
    if (!(length_squared > 0.0f) || !all(isfinite(rotated))) {
        return half4(0.0h, 0.0h, 0.0h, 1.0h);
    }
    rotated *= rsqrt(length_squared);

    const float angle = atan2(rotated.y, rotated.x);
    const float shifted = angle + pi;
    float wrapped = shifted;
    if (shifted < 0.0f) {
        wrapped = angle + 3.0f * pi;
    } else if (shifted > two_pi) {
        wrapped = angle - pi;
    }
    const float2 source_uv = float2(
        wrapped / two_pi,
        acos(clamp(rotated.z, -1.0f, 1.0f)) / pi);
    if (!all(isfinite(source_uv)) ||
        any(source_uv < float2(0.0f)) ||
        any(source_uv > float2(1.0f))) {
        return half4(0.0h, 0.0h, 0.0h, 1.0h);
    }

    constexpr sampler linear_clamp_sampler(
        coord::normalized, address::clamp_to_edge, filter::linear);
    return input.sample(linear_clamp_sampler, source_uv);
}

inline float3 psk_global_rgb(
    texture2d<half, access::sample> input,
    float cos_longitude,
    float sin_longitude,
    float sin_theta,
    float cos_theta,
    constant GlobalRotationParams& global) {
    const half4 value = psk_global_rotation_sample(
        input, cos_longitude, sin_longitude, sin_theta, cos_theta, global);
    return float3(
        psk_clip_unit(float(value.r)),
        psk_clip_unit(float(value.g)),
        psk_clip_unit(float(value.b)));
}

kernel void psk_global_rotation_p010_encode(
    texture2d<half, access::sample> rgba [[texture(0)]],
    texture2d<float, access::write> y_plane [[texture(1)]],
    texture2d<float, access::write> cbcr_plane [[texture(2)]],
    constant P010Parameters& parameters [[buffer(0)]],
    constant GlobalRotationParams& global [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= cbcr_plane.get_width() ||
        gid.y >= cbcr_plane.get_height()) {
        return;
    }

    const uint2 p00 = gid * 2u;
    const uint2 p01 = p00 + uint2(1u, 0u);
    const uint2 p10 = p00 + uint2(0u, 1u);
    const uint2 p11 = p00 + uint2(1u, 1u);

    // 一个线程负责同一 2x2 色度块。经纬方向分别只有两个坐标，显式共享
    // sin/cos 可避免四个像素各自重复计算，且不改变逐像素采样公式。
    constexpr float pi = 3.14159265358979323846f;
    constexpr float two_pi = 2.0f * pi;
    const float output_width = float(global.output_width);
    const float output_height = float(global.output_height);
    const float longitude0 =
        two_pi - ((float(p00.x) + 0.5f) / output_width) * two_pi;
    const float longitude1 =
        two_pi - ((float(p01.x) + 0.5f) / output_width) * two_pi;
    const float half_width = output_width * 0.5f;
    const float vertical_offset =
        (half_width - output_height) * 0.5f;
    const float raster_v0 =
        1.0f - (float(p00.y) + 0.5f) / output_height;
    const float raster_v1 =
        1.0f - (float(p10.y) + 0.5f) / output_height;
    const float theta0 =
        ((vertical_offset + output_height * raster_v0) / half_width) * pi;
    const float theta1 =
        ((vertical_offset + output_height * raster_v1) / half_width) * pi;
    const float cos_longitude0 = cos(longitude0);
    const float sin_longitude0 = sin(longitude0);
    const float cos_longitude1 = cos(longitude1);
    const float sin_longitude1 = sin(longitude1);
    const float sin_theta0 = sin(theta0);
    const float cos_theta0 = cos(theta0);
    const float sin_theta1 = sin(theta1);
    const float cos_theta1 = cos(theta1);

    const float3 c00 = psk_y_cb_cr(psk_global_rgb(
        rgba, cos_longitude0, sin_longitude0, sin_theta0, cos_theta0,
        global), parameters);
    const float3 c01 = psk_y_cb_cr(psk_global_rgb(
        rgba, cos_longitude1, sin_longitude1, sin_theta0, cos_theta0,
        global), parameters);
    const float3 c10 = psk_y_cb_cr(psk_global_rgb(
        rgba, cos_longitude0, sin_longitude0, sin_theta1, cos_theta1,
        global), parameters);
    const float3 c11 = psk_y_cb_cr(psk_global_rgb(
        rgba, cos_longitude1, sin_longitude1, sin_theta1, cos_theta1,
        global), parameters);

    const uint y00 = psk_quantize_code(
        c00.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    const uint y01 = psk_quantize_code(
        c01.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    const uint y10 = psk_quantize_code(
        c10.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    const uint y11 = psk_quantize_code(
        c11.x, parameters.encode_code.x, parameters.encode_code.y,
        parameters.code_limits.x, parameters.code_limits.y);
    y_plane.write(float4(
        psk_pack_unorm(y00, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p00);
    y_plane.write(float4(
        psk_pack_unorm(y01, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p01);
    y_plane.write(float4(
        psk_pack_unorm(y10, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p10);
    y_plane.write(float4(
        psk_pack_unorm(y11, parameters.storage.x, parameters.storage.y),
        0.0f, 0.0f, 1.0f), p11);

    const float cb_average =
        ((c00.y + c01.y) + (c10.y + c11.y)) * 0.25f;
    const float cr_average =
        ((c00.z + c01.z) + (c10.z + c11.z)) * 0.25f;
    const uint cb = psk_quantize_code(
        cb_average, parameters.encode_code.z, parameters.encode_code.w,
        parameters.code_limits.z, parameters.code_limits.w);
    const uint cr = psk_quantize_code(
        cr_average, parameters.encode_code.z, parameters.encode_code.w,
        parameters.code_limits.z, parameters.code_limits.w);
    cbcr_plane.write(float4(
        psk_pack_unorm(cb, parameters.storage.x, parameters.storage.y),
        psk_pack_unorm(cr, parameters.storage.x, parameters.storage.y),
        0.0f, 1.0f), gid);
}
)METAL";

std::string utf8(NSString* value) {
    if (value == nil) return {};
    const char* bytes = [value UTF8String];
    return bytes == nullptr ? std::string{} : std::string(bytes);
}

std::string metalErrorMessage(const char* operation, NSError* error) {
    std::string message(operation);
    message += " 失败";
    if (error != nil) {
        const std::string detail = utf8([error localizedDescription]);
        if (!detail.empty()) {
            message += "：";
            message += detail;
        }
    }
    return message;
}

void releaseObject(id object) noexcept {
#if !__has_feature(objc_arc)
    [object release];
#else
    (void)object;
#endif
}

id retainObject(id object) noexcept {
#if !__has_feature(objc_arc)
    return [object retain];
#else
    return object;
#endif
}

template <typename T>
class CfRef {
public:
    CfRef() = default;
    explicit CfRef(T value) noexcept : value_(value) {}
    ~CfRef() { reset(); }

    CfRef(const CfRef&) = delete;
    CfRef& operator=(const CfRef&) = delete;
    CfRef(CfRef&& other) noexcept : value_(other.release()) {}
    CfRef& operator=(CfRef&& other) noexcept {
        if (this != &other) reset(other.release());
        return *this;
    }

    T get() const noexcept { return value_; }
    explicit operator bool() const noexcept { return value_ != nullptr; }

    T release() noexcept {
        T result = value_;
        value_ = nullptr;
        return result;
    }

    void reset(T value = nullptr) noexcept {
        if (value_ != nullptr) CFRelease(value_);
        value_ = value;
    }

private:
    T value_ = nullptr;
};

struct NativePlaneTextures {
    CfRef<CVMetalTextureRef> y_ref;
    CfRef<CVMetalTextureRef> cbcr_ref;
    id<MTLTexture> y = nil;
    id<MTLTexture> cbcr = nil;
};

bool attachmentEquals(CVPixelBufferRef buffer,
                      CFStringRef key,
                      CFStringRef expected) noexcept {
    CVAttachmentMode mode = kCVAttachmentMode_ShouldNotPropagate;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    // CVBufferGetAttachment 从 macOS 10.4 起可用；这里仅在同步比较期间借用，
    // 避免为了 CopyAttachment 把 SDK 最低运行时无谓抬到 macOS 12。
    CFTypeRef value = CVBufferGetAttachment(buffer, key, &mode);
#pragma clang diagnostic pop
    return value != nullptr && expected != nullptr &&
        CFGetTypeID(value) == CFStringGetTypeID() && CFEqual(value, expected);
}

Status validateNativeP010(CVPixelBufferRef buffer,
                          std::size_t expected_width,
                          std::size_t expected_height) {
    if (buffer == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "P010 CVPixelBuffer 为空");
    }
    if (CVPixelBufferGetPixelFormatType(buffer) !=
            kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange) {
        return Status::error(
            ErrorCode::invalid_format,
            "Metal P010 只接受 10-bit video-range 双平面格式");
    }
    const std::size_t width = CVPixelBufferGetWidth(buffer);
    const std::size_t height = CVPixelBufferGetHeight(buffer);
    if (width == 0U || height == 0U || (width & 1U) != 0U ||
        (height & 1U) != 0U ||
        (expected_width != 0U && width != expected_width) ||
        (expected_height != 0U && height != expected_height) ||
        CVPixelBufferGetPlaneCount(buffer) != 2U ||
        CVPixelBufferGetWidthOfPlane(buffer, 0U) != width ||
        CVPixelBufferGetHeightOfPlane(buffer, 0U) != height ||
        CVPixelBufferGetWidthOfPlane(buffer, 1U) != width / 2U ||
        CVPixelBufferGetHeightOfPlane(buffer, 1U) != height / 2U) {
        return Status::error(
            ErrorCode::invalid_format,
            "P010 CVPixelBuffer 的尺寸或 4:2:0 plane 几何不合法");
    }
    if (CVPixelBufferGetIOSurface(buffer) == nullptr) {
        return Status::error(
            ErrorCode::unsupported,
            "P010 CVPixelBuffer 没有 IOSurface，不能建立零拷贝 Metal plane");
    }
    if (!attachmentEquals(buffer,
                          kCVImageBufferColorPrimariesKey,
                          kCVImageBufferColorPrimaries_ITU_R_709_2) ||
        !attachmentEquals(buffer,
                          kCVImageBufferTransferFunctionKey,
                          kCVImageBufferTransferFunction_ITU_R_709_2) ||
        !attachmentEquals(buffer,
                          kCVImageBufferYCbCrMatrixKey,
                          kCVImageBufferYCbCrMatrix_ITU_R_709_2)) {
        return Status::error(
            ErrorCode::invalid_format,
            "P010 CVPixelBuffer 缺少完整 BT.709 primaries/transfer/matrix 附件");
    }
    return Status::success();
}

std::size_t alignUp(std::size_t value, std::size_t alignment) noexcept {
    if (alignment == 0U) return 0U;
    const std::size_t remainder = value % alignment;
    if (remainder == 0U) return value;
    const std::size_t delta = alignment - remainder;
    if (value > std::numeric_limits<std::size_t>::max() - delta) return 0U;
    return value + delta;
}

MTLSize threadgroupSize(id<MTLComputePipelineState> pipeline) noexcept {
    const NSUInteger maximum = [pipeline maxTotalThreadsPerThreadgroup];
    NSUInteger width = std::min<NSUInteger>(16U, maximum);
    if (width == 0U) width = 1U;
    NSUInteger height = std::min<NSUInteger>(16U, maximum / width);
    if (height == 0U) height = 1U;
    return MTLSizeMake(width, height, 1U);
}

}  // namespace

struct MetalRgba16FloatFrame::Impl {
    ~Impl() {
        releaseObject(texture);
        texture = nil;
    }

    id<MTLTexture> texture = nil;
    std::shared_ptr<void> owner_lease;
    std::size_t width = 0U;
    std::size_t height = 0U;
    MetalRgba16FloatTextureUsage usage =
        MetalRgba16FloatTextureUsage::none;
    std::uint64_t device_identity = 0U;
};

MetalRgba16FloatFrame::MetalRgba16FloatFrame() noexcept = default;
MetalRgba16FloatFrame::~MetalRgba16FloatFrame() = default;
MetalRgba16FloatFrame::MetalRgba16FloatFrame(
    MetalRgba16FloatFrame&&) noexcept = default;
MetalRgba16FloatFrame& MetalRgba16FloatFrame::operator=(
    MetalRgba16FloatFrame&&) noexcept = default;

MetalRgba16FloatFrame::MetalRgba16FloatFrame(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

bool MetalRgba16FloatFrame::valid() const noexcept {
    return impl_ != nullptr && impl_->texture != nil &&
        impl_->width != 0U && impl_->height != 0U &&
        impl_->usage != MetalRgba16FloatTextureUsage::none &&
        impl_->device_identity != 0U && impl_->owner_lease != nullptr;
}

std::size_t MetalRgba16FloatFrame::width() const noexcept {
    return valid() ? impl_->width : 0U;
}

std::size_t MetalRgba16FloatFrame::height() const noexcept {
    return valid() ? impl_->height : 0U;
}

MetalRgba16FloatPixelFormat
MetalRgba16FloatFrame::pixelFormat() const noexcept {
    return MetalRgba16FloatPixelFormat::rgba16_float;
}

MetalRgba16FloatTextureUsage
MetalRgba16FloatFrame::usage() const noexcept {
    return valid() ? impl_->usage : MetalRgba16FloatTextureUsage::none;
}

std::uint64_t MetalRgba16FloatFrame::deviceIdentity() const noexcept {
    return valid() ? impl_->device_identity : 0U;
}

Result<Rgba16FloatImage> MetalRgba16FloatFrame::copyToCpu() const {
    if (!valid()) {
        return Status::error(ErrorCode::invalid_argument,
                             "GPU RGBA16Float frame 为空或已被 move");
    }
    @autoreleasepool {
        id<MTLTexture> texture = impl_->texture;
        id<MTLDevice> device = [texture device];
        if (device == nil || [texture pixelFormat] !=
                MTLPixelFormatRGBA16Float ||
            [texture textureType] != MTLTextureType2D ||
            [texture width] != impl_->width ||
            [texture height] != impl_->height ||
            static_cast<std::uint64_t>([device registryID]) !=
                impl_->device_identity) {
            return Status::error(
                ErrorCode::invalid_format,
                "GPU RGBA16Float frame 的原生纹理元数据已失配");
        }
        if (impl_->width > std::numeric_limits<std::size_t>::max() /
                kRgba16FloatBytesPerPixel) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "GPU RGBA16Float readback 行宽溢出");
        }
        const std::size_t tight_stride =
            impl_->width * kRgba16FloatBytesPerPixel;
        const NSUInteger minimum_alignment =
            [device minimumLinearTextureAlignmentForPixelFormat:
                        MTLPixelFormatRGBA16Float];
        const std::size_t stride = alignUp(
            tight_stride, std::max<std::size_t>(1U, minimum_alignment));
        if (stride == 0U || impl_->height >
                std::numeric_limits<std::size_t>::max() / stride) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "GPU RGBA16Float readback 大小溢出");
        }
        const std::size_t bytes = stride * impl_->height;
        id<MTLBuffer> buffer = [device newBufferWithLength:bytes
                                                  options:
                                      MTLResourceStorageModeShared];
        if (buffer == nil || [buffer contents] == nullptr) {
            releaseObject(buffer);
            return Status::error(ErrorCode::io_error,
                                 "无法分配 GPU frame readback buffer");
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            releaseObject(buffer);
            return Status::error(ErrorCode::io_error,
                                 "无法创建 GPU frame readback command queue");
        }
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit =
            command == nil ? nil : [command blitCommandEncoder];
        if (command == nil || blit == nil) {
            releaseObject(queue);
            releaseObject(buffer);
            return Status::error(ErrorCode::io_error,
                                 "无法创建 GPU frame readback blit encoder");
        }
        [blit copyFromTexture:texture
                  sourceSlice:0U
                  sourceLevel:0U
                 sourceOrigin:MTLOriginMake(0U, 0U, 0U)
                   sourceSize:MTLSizeMake(
                                  impl_->width, impl_->height, 1U)
                     toBuffer:buffer
            destinationOffset:0U
       destinationBytesPerRow:stride
     destinationBytesPerImage:bytes];
        [blit endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if ([command status] != MTLCommandBufferStatusCompleted) {
            std::string message(
                "GPU RGBA16Float readback command buffer 未成功完成");
            NSError* error = [command error];
            if (error != nil) {
                const std::string detail = utf8([error localizedDescription]);
                if (!detail.empty()) message += "：" + detail;
            }
            releaseObject(queue);
            releaseObject(buffer);
            return Status::error(ErrorCode::io_error, std::move(message));
        }

        Result<Rgba16FloatImage> allocated = Status::error(
            ErrorCode::io_error, "GPU frame CPU readback 分配失败");
        try {
            allocated = Rgba16FloatImage::allocate(
                impl_->width, impl_->height);
        } catch (const std::bad_alloc&) {
            releaseObject(queue);
            releaseObject(buffer);
            return Status::error(
                ErrorCode::io_error,
                "GPU frame CPU readback 内存不足");
        }
        if (!allocated) {
            releaseObject(queue);
            releaseObject(buffer);
            return allocated.status();
        }
        Rgba16FloatImage output = std::move(allocated).value();
        const auto* source = static_cast<const std::uint8_t*>(
            [buffer contents]);
        auto* destination = reinterpret_cast<std::uint8_t*>(
            output.half_bits.data());
        for (std::size_t row = 0U; row < impl_->height; ++row) {
            std::memcpy(destination + row * output.row_stride,
                        source + row * stride,
                        tight_stride);
        }
        releaseObject(queue);
        releaseObject(buffer);
        return output;
    }
}

Result<MetalRgba16FloatFrame>
MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
    void* native_mtl_texture,
    std::shared_ptr<void> owner_lease) {
    if (native_mtl_texture == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "原生 MTLTexture 指针为空");
    }
    if (owner_lease == nullptr) {
        return Status::error(
            ErrorCode::invalid_argument,
            "GPU RGBA16Float frame 必须携带非空资源池 lease");
    }
    @autoreleasepool {
        id object = (__bridge id)native_mtl_texture;
        if (![object conformsToProtocol:@protocol(MTLTexture)]) {
            return Status::error(ErrorCode::invalid_format,
                                 "原生对象不符合 MTLTexture 协议");
        }
        id<MTLTexture> texture = (id<MTLTexture>)object;
        id<MTLDevice> device = [texture device];
        const NSUInteger width = [texture width];
        const NSUInteger height = [texture height];
        const MTLTextureUsage native_usage = [texture usage];
        if ([texture textureType] != MTLTextureType2D ||
            [texture pixelFormat] != MTLPixelFormatRGBA16Float ||
            width == 0U || height == 0U || [texture depth] != 1U ||
            [texture arrayLength] != 1U || [texture sampleCount] != 1U ||
            [texture mipmapLevelCount] != 1U || device == nil) {
            return Status::error(
                ErrorCode::invalid_format,
                "GPU frame 只接受非空单层单采样 2D RGBA16Float 纹理");
        }
        MetalRgba16FloatTextureUsage usage =
            MetalRgba16FloatTextureUsage::none;
        if ((native_usage & MTLTextureUsageShaderRead) != 0U) {
            usage = usage | MetalRgba16FloatTextureUsage::shader_read;
        }
        if ((native_usage & MTLTextureUsageShaderWrite) != 0U) {
            usage = usage | MetalRgba16FloatTextureUsage::shader_write;
        }
        if ((native_usage & MTLTextureUsageRenderTarget) != 0U) {
            usage = usage | MetalRgba16FloatTextureUsage::render_target;
        }
        const std::uint64_t device_identity =
            static_cast<std::uint64_t>([device registryID]);
        if (usage == MetalRgba16FloatTextureUsage::none ||
            device_identity == 0U) {
            return Status::error(
                ErrorCode::invalid_format,
                "GPU RGBA16Float 纹理缺少受支持 usage 或 device identity");
        }
        std::unique_ptr<MetalRgba16FloatFrame::Impl> impl(
            new (std::nothrow) MetalRgba16FloatFrame::Impl);
        if (impl == nullptr) {
            return Status::error(ErrorCode::io_error,
                                 "无法分配 GPU RGBA16Float frame 状态");
        }
        impl->texture = (id<MTLTexture>)retainObject(texture);
        if (impl->texture == nil) {
            return Status::error(ErrorCode::io_error,
                                 "无法 retain GPU RGBA16Float texture");
        }
        impl->owner_lease = std::move(owner_lease);
        impl->width = static_cast<std::size_t>(width);
        impl->height = static_cast<std::size_t>(height);
        impl->usage = usage;
        impl->device_identity = device_identity;
        return MetalRgba16FloatFrame(std::move(impl));
    }
}

void* MetalRgba16FloatFrameAppleBridge::borrowedAppleTexture(
    const MetalRgba16FloatFrame& frame) noexcept {
    return frame.valid() ? (__bridge void*)frame.impl_->texture : nullptr;
}

void* MetalRgba16FloatFrameAppleBridge::borrowedAppleDevice(
    const MetalRgba16FloatFrame& frame) noexcept {
    return frame.valid()
        ? (__bridge void*)[frame.impl_->texture device]
        : nullptr;
}

struct MetalP010Session::Impl {
    ~Impl() { clearResources(); }

    // 两组双目输入槽允许导出器在拼接当前帧时预取下一帧。池仍然严格有界，
    // 不会随视频长度增长。
    static constexpr std::size_t kGpuDecodePoolCapacity = 4U;

    struct Staging {
        id<MTLBuffer> buffer = nil;
        id<MTLTexture> texture = nil;
        std::size_t width = 0U;
        std::size_t height = 0U;
        std::size_t stride = 0U;
        std::size_t bytes = 0U;
        std::size_t allocation_count = 0U;
    };

    struct GpuDecodePool {
        struct Slot {
            id<MTLTexture> texture = nil;
            bool leased = false;
        };

        ~GpuDecodePool() {
            for (Slot& slot : slots) {
                releaseObject(slot.texture);
                slot.texture = nil;
                slot.leased = false;
            }
        }

        std::mutex mutex;
        std::array<Slot, kGpuDecodePoolCapacity> slots;
        std::size_t width = 0U;
        std::size_t height = 0U;
    };

    struct GpuDecodeLease {
        std::shared_ptr<GpuDecodePool> pool;
        std::size_t slot_index = kGpuDecodePoolCapacity;

        ~GpuDecodeLease() {
            if (pool == nullptr || slot_index >= pool->slots.size()) return;
            std::lock_guard<std::mutex> lock(pool->mutex);
            pool->slots[slot_index].leased = false;
        }
    };

    struct AcquiredGpuDecodeSlot {
        id<MTLTexture> texture = nil;
        std::shared_ptr<void> lease;
    };

    static void clearStaging(Staging* staging,
                             bool clear_statistics) noexcept {
        if (staging == nullptr) return;
        releaseObject(staging->texture);
        staging->texture = nil;
        releaseObject(staging->buffer);
        staging->buffer = nil;
        staging->width = 0U;
        staging->height = 0U;
        staging->stride = 0U;
        staging->bytes = 0U;
        if (clear_statistics) staging->allocation_count = 0U;
    }

    void clearResources() noexcept {
        gpu_decode_pool.reset();
        clearStaging(&decode_staging, true);
        clearStaging(&encode_staging, true);
        if (texture_cache != nullptr) {
            CVMetalTextureCacheFlush(texture_cache, 0U);
            CFRelease(texture_cache);
            texture_cache = nullptr;
        }
        releaseObject(encode_pipeline);
        encode_pipeline = nil;
        releaseObject(global_encode_pipeline);
        global_encode_pipeline = nil;
        releaseObject(decode_pipeline);
        decode_pipeline = nil;
        releaseObject(queue);
        queue = nil;
        releaseObject(device);
        device = nil;
        device_name.clear();
        gpu_decode_pool_allocation_count = 0U;
        gpu_decode_count = 0U;
        gpu_encode_count = 0U;
        global_rotation_p010_encode_count = 0U;
        encoder_pixel_buffer_allocation_count = 0U;
        cpu_readback_count = 0U;
        cpu_upload_count = 0U;
    }

    Status createPipeline(NSString* name,
                          id<MTLLibrary> library,
                          id<MTLComputePipelineState>* output) {
        id<MTLFunction> function = [library newFunctionWithName:name];
        if (function == nil) {
            return Status::error(
                ErrorCode::unsupported,
                "内嵌 Metal library 缺少函数 " + utf8(name));
        }
        NSError* error = nil;
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function
                                                   error:&error];
        releaseObject(function);
        if (pipeline == nil) {
            return Status::error(
                ErrorCode::unsupported,
                metalErrorMessage("创建 P010 compute pipeline", error));
        }
        *output = pipeline;
        return Status::success();
    }

    Status initializeLocked() {
        if (state.load(std::memory_order_acquire) ==
            MetalP010SessionState::ready) {
            return Status::success();
        }
        clearResources();
        state.store(MetalP010SessionState::uninitialized,
                    std::memory_order_release);

        device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            state.store(MetalP010SessionState::initialization_failed,
                        std::memory_order_release);
            return Status::error(ErrorCode::unsupported,
                                 "系统没有可用的 Metal device");
        }
        device_name = utf8([device name]);
        queue = [device newCommandQueue];
        if (queue == nil) {
            clearResources();
            state.store(MetalP010SessionState::initialization_failed,
                        std::memory_order_release);
            return Status::error(ErrorCode::unsupported,
                                 "无法创建 Metal command queue");
        }

        const CVReturn cache_result = CVMetalTextureCacheCreate(
            kCFAllocatorDefault, nullptr, device, nullptr, &texture_cache);
        if (cache_result != kCVReturnSuccess || texture_cache == nullptr) {
            std::ostringstream message;
            message << "创建 CVMetalTextureCache 失败，CVReturn="
                    << static_cast<long long>(cache_result);
            clearResources();
            state.store(MetalP010SessionState::initialization_failed,
                        std::memory_order_release);
            return Status::error(ErrorCode::unsupported, message.str());
        }

        NSString* source =
            [[NSString alloc] initWithUTF8String:kMetalSource];
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            [options setMathMode:MTLMathModeSafe];
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            [options setFastMathEnabled:NO];
#pragma clang diagnostic pop
        }
        NSError* library_error = nil;
        id<MTLLibrary> library =
            [device newLibraryWithSource:source
                                 options:options
                                   error:&library_error];
        releaseObject(options);
        releaseObject(source);
        if (library == nil) {
            const std::string message = metalErrorMessage(
                "编译 P010 Metal shader", library_error);
            clearResources();
            state.store(MetalP010SessionState::initialization_failed,
                        std::memory_order_release);
            return Status::error(ErrorCode::unsupported, message);
        }

        Status result = createPipeline(
            @"psk_p010_decode", library, &decode_pipeline);
        if (result) {
            result = createPipeline(
                @"psk_p010_encode", library, &encode_pipeline);
        }
        releaseObject(library);
        if (!result) {
            clearResources();
            state.store(MetalP010SessionState::initialization_failed,
                        std::memory_order_release);
            return result;
        }

        // Global 坐标链必须继续使用与 MetalGpuSession 相同的 fast-math；
        // 普通 P010 decode/encode 仍由上面的 safe-math library 承担。
        NSString* fast_source =
            [[NSString alloc] initWithUTF8String:kMetalSource];
        MTLCompileOptions* fast_options = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        [fast_options setFastMathEnabled:YES];
#pragma clang diagnostic pop
        NSError* fast_library_error = nil;
        id<MTLLibrary> fast_library =
            [device newLibraryWithSource:fast_source
                                 options:fast_options
                                   error:&fast_library_error];
        releaseObject(fast_options);
        releaseObject(fast_source);
        if (fast_library == nil) {
            const std::string message = metalErrorMessage(
                "编译 Global→P010 fast-math shader", fast_library_error);
            clearResources();
            state.store(MetalP010SessionState::initialization_failed,
                        std::memory_order_release);
            return Status::error(ErrorCode::unsupported, message);
        }
        result = createPipeline(
            @"psk_global_rotation_p010_encode", fast_library,
            &global_encode_pipeline);
        releaseObject(fast_library);
        if (!result) {
            clearResources();
            state.store(MetalP010SessionState::initialization_failed,
                        std::memory_order_release);
            return result;
        }
        state.store(MetalP010SessionState::ready,
                    std::memory_order_release);
        return Status::success();
    }

    Status requireReady() const {
        if (state.load(std::memory_order_acquire) !=
                MetalP010SessionState::ready ||
            device == nil || queue == nil || texture_cache == nullptr ||
            decode_pipeline == nil || encode_pipeline == nil ||
            global_encode_pipeline == nil) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Metal P010 会话尚未成功 initialize，或已因 GPU 错误失效");
        }
        return Status::success();
    }

    Status ensureStaging(Staging* staging,
                         std::size_t width,
                         std::size_t height) {
        if (staging == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "RGBA16Float staging 槽为空");
        }
        if (staging->texture != nil && staging->buffer != nil &&
            staging->width == width && staging->height == height) {
            return Status::success();
        }
        clearStaging(staging, false);
        if (width == 0U || height == 0U || (width & 1U) != 0U ||
            (height & 1U) != 0U ||
            width > std::numeric_limits<std::size_t>::max() /
                kRgba16FloatBytesPerPixel) {
            return Status::error(ErrorCode::invalid_argument,
                                 "RGBA16Float staging 尺寸无效");
        }
        const std::size_t tight_stride =
            width * kRgba16FloatBytesPerPixel;
        const NSUInteger minimum_alignment =
            [device minimumLinearTextureAlignmentForPixelFormat:
                        MTLPixelFormatRGBA16Float];
        const std::size_t stride = alignUp(
            tight_stride,
            std::max<std::size_t>(1U, minimum_alignment));
        if (stride == 0U ||
            height > std::numeric_limits<std::size_t>::max() / stride) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "RGBA16Float staging 大小溢出");
        }

        staging->buffer =
            [device newBufferWithLength:stride * height
                                options:MTLResourceStorageModeShared];
        if (staging->buffer == nil || [staging->buffer contents] == nullptr) {
            clearStaging(staging, false);
            return Status::error(ErrorCode::io_error,
                                 "无法分配共享 RGBA16Float Metal buffer");
        }
        MTLTextureDescriptor* descriptor =
            [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                             width:width
                                            height:height
                                         mipmapped:NO];
        [descriptor setStorageMode:MTLStorageModeShared];
        [descriptor setUsage:MTLTextureUsageShaderRead |
                             MTLTextureUsageShaderWrite];
        staging->texture =
            [staging->buffer newTextureWithDescriptor:descriptor
                                               offset:0U
                                          bytesPerRow:stride];
        if (staging->texture == nil) {
            clearStaging(staging, false);
            return Status::error(
                ErrorCode::unsupported,
                "设备不支持共享 buffer-backed RGBA16Float texture");
        }
        staging->width = width;
        staging->height = height;
        staging->stride = stride;
        staging->bytes = stride * height;
        ++staging->allocation_count;
        return Status::success();
    }

    Status ensureGpuDecodePool(std::size_t width,
                               std::size_t height) {
        if (width == 0U || height == 0U || (width & 1U) != 0U ||
            (height & 1U) != 0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "GPU RGBA16Float decode pool 要求非零偶数尺寸");
        }
        if (gpu_decode_pool != nullptr &&
            gpu_decode_pool->width == width &&
            gpu_decode_pool->height == height) {
            return Status::success();
        }
        if (gpu_decode_pool != nullptr) {
            std::lock_guard<std::mutex> pool_lock(gpu_decode_pool->mutex);
            for (const auto& slot : gpu_decode_pool->slots) {
                if (slot.leased) {
                    return Status::error(
                        ErrorCode::io_error,
                        "GPU decode pool 仍有存活 lease，不能切换尺寸");
                }
            }
        }

        std::shared_ptr<GpuDecodePool> replacement;
        try {
            replacement = std::make_shared<GpuDecodePool>();
        } catch (const std::bad_alloc&) {
            return Status::error(ErrorCode::io_error,
                                 "无法分配 GPU decode pool 状态");
        }
        replacement->width = width;
        replacement->height = height;
        MTLTextureDescriptor* descriptor =
            [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                             width:width
                                            height:height
                                         mipmapped:NO];
        [descriptor setTextureType:MTLTextureType2D];
        [descriptor setStorageMode:MTLStorageModePrivate];
        [descriptor setUsage:MTLTextureUsageShaderRead |
                             MTLTextureUsageShaderWrite |
                             MTLTextureUsageRenderTarget];
        for (std::size_t index = 0U; index < replacement->slots.size();
             ++index) {
            replacement->slots[index].texture =
                [device newTextureWithDescriptor:descriptor];
            if (replacement->slots[index].texture == nil) {
                return Status::error(
                    ErrorCode::io_error,
                    "无法分配双槽 GPU RGBA16Float decode texture");
            }
        }
        gpu_decode_pool = std::move(replacement);
        gpu_decode_pool_allocation_count += kGpuDecodePoolCapacity;
        return Status::success();
    }

    Result<AcquiredGpuDecodeSlot> acquireGpuDecodeSlot() {
        if (gpu_decode_pool == nullptr) {
            return Status::error(ErrorCode::invalid_argument,
                                 "GPU decode pool 尚未建立");
        }
        std::lock_guard<std::mutex> pool_lock(gpu_decode_pool->mutex);
        for (std::size_t index = 0U;
             index < gpu_decode_pool->slots.size(); ++index) {
            auto& slot = gpu_decode_pool->slots[index];
            if (slot.leased) continue;
            slot.leased = true;
            std::shared_ptr<GpuDecodeLease> lease;
            try {
                lease = std::make_shared<GpuDecodeLease>();
            } catch (const std::bad_alloc&) {
                slot.leased = false;
                return Status::error(ErrorCode::io_error,
                                     "无法分配 GPU decode pool lease");
            }
            lease->pool = gpu_decode_pool;
            lease->slot_index = index;
            return AcquiredGpuDecodeSlot{slot.texture, std::move(lease)};
        }
        return Status::error(
            ErrorCode::io_error,
            "GPU decode 双槽资源池已耗尽；必须先释放上一批 frame lease");
    }

    Result<NativePlaneTextures> makePlaneTextures(
        CVPixelBufferRef pixel_buffer) {
        NativePlaneTextures result;
        const std::size_t width = CVPixelBufferGetWidth(pixel_buffer);
        const std::size_t height = CVPixelBufferGetHeight(pixel_buffer);
        CVMetalTextureRef raw_y = nullptr;
        CVReturn status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            texture_cache,
            pixel_buffer,
            nullptr,
            MTLPixelFormatR16Unorm,
            width,
            height,
            0U,
            &raw_y);
        result.y_ref.reset(raw_y);
        if (status != kCVReturnSuccess || !result.y_ref) {
            std::ostringstream message;
            message << "建立 P010 Y/R16Unorm CVMetalTexture 失败，CVReturn="
                    << static_cast<long long>(status);
            return Status::error(ErrorCode::unsupported, message.str());
        }

        CVMetalTextureRef raw_cbcr = nullptr;
        status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            texture_cache,
            pixel_buffer,
            nullptr,
            MTLPixelFormatRG16Unorm,
            width / 2U,
            height / 2U,
            1U,
            &raw_cbcr);
        result.cbcr_ref.reset(raw_cbcr);
        if (status != kCVReturnSuccess || !result.cbcr_ref) {
            std::ostringstream message;
            message <<
                "建立 P010 CbCr/RG16Unorm CVMetalTexture 失败，CVReturn="
                    << static_cast<long long>(status);
            return Status::error(ErrorCode::unsupported, message.str());
        }
        result.y = CVMetalTextureGetTexture(result.y_ref.get());
        result.cbcr = CVMetalTextureGetTexture(result.cbcr_ref.get());
        if (result.y == nil || result.cbcr == nil ||
            [result.y pixelFormat] != MTLPixelFormatR16Unorm ||
            [result.cbcr pixelFormat] != MTLPixelFormatRG16Unorm ||
            [result.y width] != width || [result.y height] != height ||
            [result.cbcr width] != width / 2U ||
            [result.cbcr height] != height / 2U) {
            return Status::error(
                ErrorCode::invalid_format,
                "CVMetalTextureCache 返回的 P010 plane texture 格式或尺寸错误");
        }
        return result;
    }

    Status finishCommand(id<MTLCommandBuffer> command_buffer,
                         const char* operation) {
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if ([command_buffer status] != MTLCommandBufferStatusCompleted) {
            std::string message(operation);
            message += " 的 Metal command buffer 未成功完成";
            NSError* error = [command_buffer error];
            if (error != nil) {
                const std::string detail = utf8([error localizedDescription]);
                if (!detail.empty()) {
                    message += "：";
                    message += detail;
                }
            }
            state.store(MetalP010SessionState::execution_failed,
                        std::memory_order_release);
            return Status::error(ErrorCode::io_error, message);
        }
        return Status::success();
    }

    mutable std::mutex mutex;
    std::atomic<MetalP010SessionState> state{
        MetalP010SessionState::uninitialized};
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> decode_pipeline = nil;
    id<MTLComputePipelineState> encode_pipeline = nil;
    id<MTLComputePipelineState> global_encode_pipeline = nil;
    CVMetalTextureCacheRef texture_cache = nullptr;
    std::string device_name;

    Staging decode_staging;
    Staging encode_staging;
    std::shared_ptr<GpuDecodePool> gpu_decode_pool;
    std::size_t gpu_decode_pool_allocation_count = 0U;
    std::size_t gpu_decode_count = 0U;
    std::size_t gpu_encode_count = 0U;
    std::size_t global_rotation_p010_encode_count = 0U;
    std::size_t encoder_pixel_buffer_allocation_count = 0U;
    std::size_t cpu_readback_count = 0U;
    std::size_t cpu_upload_count = 0U;
};

MetalP010Session::MetalP010Session()
    : impl_(new Impl) {}

MetalP010Session::~MetalP010Session() = default;
MetalP010Session::MetalP010Session(MetalP010Session&&) noexcept = default;
MetalP010Session& MetalP010Session::operator=(MetalP010Session&&) noexcept =
    default;

Status MetalP010Session::initialize() {
    if (impl_ == nullptr) impl_.reset(new (std::nothrow) Impl);
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::io_error,
                             "无法分配 Metal P010 会话状态");
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        return impl_->initializeLocked();
    }
}

void MetalP010Session::reset() noexcept {
    if (impl_ == nullptr) return;
    @autoreleasepool {
        try {
            std::lock_guard<std::mutex> lock(impl_->mutex);
            impl_->clearResources();
            impl_->state.store(MetalP010SessionState::uninitialized,
                               std::memory_order_release);
        } catch (...) {
            // noexcept API：极端的 mutex 系统错误不能逃逸；资源仍由 Impl 析构兜底。
        }
    }
}

MetalP010SessionState MetalP010Session::state() const noexcept {
    return impl_ == nullptr
        ? MetalP010SessionState::uninitialized
        : impl_->state.load(std::memory_order_acquire);
}

std::string MetalP010Session::deviceName() const {
    if (impl_ == nullptr) return {};
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->device_name;
}

MetalP010StagingCacheInfo MetalP010Session::stagingCacheInfo() const {
    if (impl_ == nullptr) return {};
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto& decode = impl_->decode_staging;
    const auto& encode = impl_->encode_staging;
    return {
        decode.width,
        decode.height,
        decode.bytes,
        decode.allocation_count,
        encode.width,
        encode.height,
        encode.bytes,
        encode.allocation_count,
    };
}

MetalP010GpuInteropInfo MetalP010Session::gpuInteropInfo() const {
    if (impl_ == nullptr) return {};
    std::lock_guard<std::mutex> lock(impl_->mutex);
    MetalP010GpuInteropInfo info;
    info.gpu_decode_pool_capacity = Impl::kGpuDecodePoolCapacity;
    info.gpu_decode_pool_allocation_count =
        impl_->gpu_decode_pool_allocation_count;
    info.gpu_decode_count = impl_->gpu_decode_count;
    info.gpu_encode_count = impl_->gpu_encode_count;
    info.global_rotation_p010_encode_count =
        impl_->global_rotation_p010_encode_count;
    info.encoder_pixel_buffer_allocation_count =
        impl_->encoder_pixel_buffer_allocation_count;
    info.cpu_readback_count = impl_->cpu_readback_count;
    info.cpu_upload_count = impl_->cpu_upload_count;
    if (impl_->gpu_decode_pool != nullptr) {
        auto pool = impl_->gpu_decode_pool;
        std::lock_guard<std::mutex> pool_lock(pool->mutex);
        info.gpu_decode_pool_width = pool->width;
        info.gpu_decode_pool_height = pool->height;
        for (const auto& slot : pool->slots) {
            if (slot.texture != nil) {
                ++info.gpu_decode_pool_allocated_slots;
            }
            if (slot.leased) ++info.gpu_decode_pool_leased_slots;
        }
    }
    return info;
}

Result<MetalRgba16FloatFrame>
MetalP010Session::convertP010Bt709LimitedToGpuRgba16Float(
    const VideoToolboxPixelBuffer& input) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "Metal P010 会话已被 move");
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        Status status = impl_->requireReady();
        if (!status) return status;
        if (!input.valid()) {
            return Status::error(ErrorCode::invalid_argument,
                                 "P010 输入缓冲为空");
        }
        auto pixel_buffer =
            static_cast<CVPixelBufferRef>(input.nativeHandle());
        status = validateNativeP010(
            pixel_buffer, input.width(), input.height());
        if (!status) return status;
        status = impl_->ensureGpuDecodePool(input.width(), input.height());
        if (!status) return status;
        auto acquired_result = impl_->acquireGpuDecodeSlot();
        if (!acquired_result) return acquired_result.status();
        auto acquired = std::move(acquired_result).value();
        auto plane_textures = impl_->makePlaneTextures(pixel_buffer);
        if (!plane_textures) return plane_textures.status();

        id<MTLCommandBuffer> command_buffer = [impl_->queue commandBuffer];
        if (command_buffer == nil) {
            impl_->state.store(MetalP010SessionState::execution_failed,
                               std::memory_order_release);
            return Status::error(ErrorCode::io_error,
                                 "无法创建 GPU-native P010 decode command buffer");
        }
        id<MTLComputeCommandEncoder> compute =
            [command_buffer computeCommandEncoder];
        if (compute == nil) {
            impl_->state.store(MetalP010SessionState::execution_failed,
                               std::memory_order_release);
            return Status::error(ErrorCode::io_error,
                                 "无法创建 GPU-native P010 decode encoder");
        }
        NativePlaneTextures& planes = plane_textures.value();
        const auto& parameters = p010Bt709LimitedShaderParameters();
        [compute setComputePipelineState:impl_->decode_pipeline];
        [compute setTexture:planes.y atIndex:0U];
        [compute setTexture:planes.cbcr atIndex:1U];
        [compute setTexture:acquired.texture atIndex:2U];
        [compute setBytes:&parameters length:sizeof(parameters) atIndex:0U];
        [compute dispatchThreads:MTLSizeMake(
                                     input.width(), input.height(), 1U)
              threadsPerThreadgroup:threadgroupSize(impl_->decode_pipeline)];
        [compute endEncoding];
        status = impl_->finishCommand(command_buffer, "GPU-native P010 decode");
        if (!status) return status;

        auto wrapped = MetalRgba16FloatFrameAppleBridge::retainAppleTexture(
            (__bridge void*)acquired.texture, std::move(acquired.lease));
        if (!wrapped) return wrapped.status();
        ++impl_->gpu_decode_count;
        return std::move(wrapped).value();
    }
}

Result<VideoToolboxPixelBuffer>
MetalP010Session::convertGpuRgba16FloatToEncoderP010(
    const MetalRgba16FloatFrame& input,
    const VideoToolboxHevcEncoder& encoder) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "Metal P010 会话已被 move");
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        Status status = impl_->requireReady();
        if (!status) return status;
        if (!input.valid()) {
            return Status::error(ErrorCode::invalid_argument,
                                 "GPU RGBA16Float 输入 frame 为空");
        }
        if (!hasMetalRgba16FloatTextureUsage(
                input.usage(),
                MetalRgba16FloatTextureUsage::shader_read)) {
            return Status::error(
                ErrorCode::invalid_format,
                "GPU RGBA16Float 输入纹理缺少 ShaderRead usage");
        }
        if ((input.width() & 1U) != 0U ||
            (input.height() & 1U) != 0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "P010 4:2:0 编码要求 GPU RGBA16Float 宽高均为偶数");
        }
        id<MTLTexture> source = (__bridge id<MTLTexture>)
            MetalRgba16FloatFrameAppleBridge::borrowedAppleTexture(input);
        id<MTLDevice> source_device = (__bridge id<MTLDevice>)
            MetalRgba16FloatFrameAppleBridge::borrowedAppleDevice(input);
        const std::uint64_t session_identity =
            static_cast<std::uint64_t>([impl_->device registryID]);
        if (source == nil || source_device == nil ||
            source_device != impl_->device ||
            input.deviceIdentity() != session_identity ||
            [source device] != impl_->device ||
            [source textureType] != MTLTextureType2D ||
            [source pixelFormat] != MTLPixelFormatRGBA16Float ||
            [source width] != input.width() ||
            [source height] != input.height() ||
            [source sampleCount] != 1U ||
            [source mipmapLevelCount] != 1U) {
            return Status::error(
                ErrorCode::invalid_format,
                "GPU RGBA16Float 输入的 device/format/size 元数据不一致");
        }

        auto target = encoder.allocateInputPixelBuffer();
        if (!target) return target.status();
        ++impl_->encoder_pixel_buffer_allocation_count;
        VideoToolboxPixelBuffer output = std::move(target).value();
        auto pixel_buffer =
            static_cast<CVPixelBufferRef>(output.nativeHandle());
        status = validateNativeP010(
            pixel_buffer, input.width(), input.height());
        if (!status) return status;
        auto plane_textures = impl_->makePlaneTextures(pixel_buffer);
        if (!plane_textures) return plane_textures.status();

        id<MTLCommandBuffer> command_buffer = [impl_->queue commandBuffer];
        if (command_buffer == nil) {
            impl_->state.store(MetalP010SessionState::execution_failed,
                               std::memory_order_release);
            return Status::error(ErrorCode::io_error,
                                 "无法创建 GPU-native P010 encode command buffer");
        }
        id<MTLComputeCommandEncoder> compute =
            [command_buffer computeCommandEncoder];
        if (compute == nil) {
            impl_->state.store(MetalP010SessionState::execution_failed,
                               std::memory_order_release);
            return Status::error(ErrorCode::io_error,
                                 "无法创建 GPU-native P010 encode encoder");
        }
        NativePlaneTextures& planes = plane_textures.value();
        const auto& parameters = p010Bt709LimitedShaderParameters();
        [compute setComputePipelineState:impl_->encode_pipeline];
        [compute setTexture:source atIndex:0U];
        [compute setTexture:planes.y atIndex:1U];
        [compute setTexture:planes.cbcr atIndex:2U];
        [compute setBytes:&parameters length:sizeof(parameters) atIndex:0U];
        [compute dispatchThreads:MTLSizeMake(
                                     input.width() / 2U,
                                     input.height() / 2U,
                                     1U)
              threadsPerThreadgroup:threadgroupSize(impl_->encode_pipeline)];
        [compute endEncoding];
        status = impl_->finishCommand(command_buffer, "GPU-native P010 encode");
        if (!status) return status;
        ++impl_->gpu_encode_count;
        return output;
    }
}

Result<VideoToolboxPixelBuffer>
MetalP010Session::convertGlobalRotationGpuRgba16FloatToEncoderP010(
    const MetalRgba16FloatFrame& input,
    const DjiEisGlobalRotation3& row_major_rotation,
    std::size_t output_width,
    std::size_t output_height,
    const VideoToolboxHevcEncoder& encoder) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "Metal P010 会话已被 move");
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        Status status = impl_->requireReady();
        if (!status) return status;
        if (!input.valid() ||
            !hasMetalRgba16FloatTextureUsage(
                input.usage(),
                MetalRgba16FloatTextureUsage::shader_read)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Global→P010 输入必须是有效的 ShaderRead RGBA16Float frame");
        }
        if (!isFiniteNonDegenerate(row_major_rotation)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "Global→P010 旋转矩阵包含非有限值或已经退化");
        }
        if (output_width == 0U) output_width = input.width();
        if (output_height == 0U) output_height = input.height();
        constexpr std::size_t kMaximumDimension =
            static_cast<std::size_t>(
                std::numeric_limits<std::uint32_t>::max());
        if (input.width() == 0U || input.height() == 0U ||
            input.width() > kMaximumDimension ||
            input.height() > kMaximumDimension ||
            output_width > kMaximumDimension ||
            output_height > kMaximumDimension ||
            (output_width & 1U) != 0U ||
            (output_height & 1U) != 0U) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Global→P010 输入/输出尺寸必须是非零偶数且不超过 uint32");
        }

        id<MTLTexture> source = (__bridge id<MTLTexture>)
            MetalRgba16FloatFrameAppleBridge::borrowedAppleTexture(input);
        id<MTLDevice> source_device = (__bridge id<MTLDevice>)
            MetalRgba16FloatFrameAppleBridge::borrowedAppleDevice(input);
        const std::uint64_t session_identity =
            static_cast<std::uint64_t>([impl_->device registryID]);
        if (source == nil || source_device == nil ||
            source_device != impl_->device ||
            input.deviceIdentity() != session_identity ||
            [source device] != impl_->device ||
            [source textureType] != MTLTextureType2D ||
            [source pixelFormat] != MTLPixelFormatRGBA16Float ||
            [source width] != input.width() ||
            [source height] != input.height() ||
            [source sampleCount] != 1U ||
            [source mipmapLevelCount] != 1U) {
            return Status::error(
                ErrorCode::invalid_format,
                "Global→P010 输入的 device/format/size 元数据不一致");
        }

        auto target = encoder.allocateInputPixelBuffer();
        if (!target) return target.status();
        ++impl_->encoder_pixel_buffer_allocation_count;
        VideoToolboxPixelBuffer output = std::move(target).value();
        auto pixel_buffer =
            static_cast<CVPixelBufferRef>(output.nativeHandle());
        status = validateNativeP010(pixel_buffer, output_width, output_height);
        if (!status) return status;
        auto plane_textures = impl_->makePlaneTextures(pixel_buffer);
        if (!plane_textures) return plane_textures.status();

        GlobalRotationP010Parameters global{};
        global.row0 = {row_major_rotation.values[0],
                       row_major_rotation.values[1],
                       row_major_rotation.values[2], 0.0F};
        global.row1 = {row_major_rotation.values[3],
                       row_major_rotation.values[4],
                       row_major_rotation.values[5], 0.0F};
        global.row2 = {row_major_rotation.values[6],
                       row_major_rotation.values[7],
                       row_major_rotation.values[8], 0.0F};
        global.output_width = static_cast<std::uint32_t>(output_width);
        global.output_height = static_cast<std::uint32_t>(output_height);
        global.input_width = static_cast<std::uint32_t>(input.width());
        global.input_height = static_cast<std::uint32_t>(input.height());

        id<MTLCommandBuffer> command_buffer = [impl_->queue commandBuffer];
        if (command_buffer == nil) {
            impl_->state.store(MetalP010SessionState::execution_failed,
                               std::memory_order_release);
            return Status::error(
                ErrorCode::io_error,
                "无法创建 Global→P010 command buffer");
        }
        id<MTLComputeCommandEncoder> compute =
            [command_buffer computeCommandEncoder];
        if (compute == nil) {
            impl_->state.store(MetalP010SessionState::execution_failed,
                               std::memory_order_release);
            return Status::error(
                ErrorCode::io_error,
                "无法创建 Global→P010 compute encoder");
        }
        NativePlaneTextures& planes = plane_textures.value();
        const auto& parameters = p010Bt709LimitedShaderParameters();
        [compute setComputePipelineState:impl_->global_encode_pipeline];
        [compute setTexture:source atIndex:0U];
        [compute setTexture:planes.y atIndex:1U];
        [compute setTexture:planes.cbcr atIndex:2U];
        [compute setBytes:&parameters length:sizeof(parameters) atIndex:0U];
        [compute setBytes:&global length:sizeof(global) atIndex:1U];
        [compute dispatchThreads:MTLSizeMake(
                                     output_width / 2U,
                                     output_height / 2U,
                                     1U)
              // 四像素球面反变换寄存器压力较高；128-thread group 保留更多
              // 并发驻留空间，同时维持与原 16x16 相同的横向采样布局。
              threadsPerThreadgroup:MTLSizeMake(16U, 8U, 1U)];
        [compute endEncoding];
        status = impl_->finishCommand(
            command_buffer, "GPU-native Global→P010 encode");
        if (!status) return status;
        ++impl_->gpu_encode_count;
        ++impl_->global_rotation_p010_encode_count;
        return output;
    }
}

Result<Rgba16FloatImage>
MetalP010Session::readP010Bt709LimitedToRgba16Float(
    const VideoToolboxPixelBuffer& input) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "Metal P010 会话已被 move");
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        Status status = impl_->requireReady();
        if (!status) return status;
        if (!input.valid()) {
            return Status::error(ErrorCode::invalid_argument,
                                 "P010 输入缓冲为空");
        }
        auto pixel_buffer =
            static_cast<CVPixelBufferRef>(input.nativeHandle());
        status = validateNativeP010(pixel_buffer, input.width(), input.height());
        if (!status) return status;
        auto& staging = impl_->decode_staging;
        status = impl_->ensureStaging(
            &staging, input.width(), input.height());
        if (!status) return status;
        auto plane_textures = impl_->makePlaneTextures(pixel_buffer);
        if (!plane_textures) return plane_textures.status();

        id<MTLCommandBuffer> command_buffer = [impl_->queue commandBuffer];
        if (command_buffer == nil) {
            impl_->state.store(MetalP010SessionState::execution_failed,
                               std::memory_order_release);
            return Status::error(ErrorCode::io_error,
                                 "无法创建 P010 decode command buffer");
        }
        id<MTLComputeCommandEncoder> encoder =
            [command_buffer computeCommandEncoder];
        if (encoder == nil) {
            impl_->state.store(MetalP010SessionState::execution_failed,
                               std::memory_order_release);
            return Status::error(ErrorCode::io_error,
                                 "无法创建 P010 decode compute encoder");
        }
        NativePlaneTextures& planes = plane_textures.value();
        const auto& parameters = p010Bt709LimitedShaderParameters();
        [encoder setComputePipelineState:impl_->decode_pipeline];
        [encoder setTexture:planes.y atIndex:0U];
        [encoder setTexture:planes.cbcr atIndex:1U];
        [encoder setTexture:staging.texture atIndex:2U];
        [encoder setBytes:&parameters length:sizeof(parameters) atIndex:0U];
        [encoder dispatchThreads:MTLSizeMake(input.width(), input.height(), 1U)
              threadsPerThreadgroup:threadgroupSize(impl_->decode_pipeline)];
        [encoder endEncoding];
        status = impl_->finishCommand(command_buffer, "P010 decode");
        if (!status) return status;

        Result<Rgba16FloatImage> allocated = Status::error(
            ErrorCode::io_error, "RGBA16Float readback 分配失败");
        try {
            allocated = Rgba16FloatImage::allocate(input.width(), input.height());
        } catch (const std::bad_alloc&) {
            return Status::error(ErrorCode::io_error,
                                 "RGBA16Float readback 内存不足");
        }
        if (!allocated) return allocated.status();
        Rgba16FloatImage output = std::move(allocated).value();
        const auto* source = static_cast<const std::uint8_t*>(
            [staging.buffer contents]);
        auto* destination = reinterpret_cast<std::uint8_t*>(
            output.half_bits.data());
        const std::size_t row_bytes =
            static_cast<std::size_t>(input.width()) *
            kRgba16FloatBytesPerPixel;
        for (std::size_t row = 0U; row < input.height(); ++row) {
            std::memcpy(destination + row * output.row_stride,
                        source + row * staging.stride,
                        row_bytes);
        }
        ++impl_->cpu_readback_count;
        return output;
    }
}

Result<VideoToolboxPixelBuffer>
MetalP010Session::convertRgba16FloatToEncoderP010(
    ConstRgba16FloatImageView input,
    const VideoToolboxHevcEncoder& encoder) {
    if (impl_ == nullptr) {
        return Status::error(ErrorCode::invalid_argument,
                             "Metal P010 会话已被 move");
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        Status status = impl_->requireReady();
        if (!status) return status;
        status = input.validate();
        if (!status) return status;
        if ((input.width & 1U) != 0U || (input.height & 1U) != 0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "P010 4:2:0 编码要求 RGBA16Float 宽高均为偶数");
        }
        auto& staging = impl_->encode_staging;
        status = impl_->ensureStaging(
            &staging, input.width, input.height);
        if (!status) return status;

        const auto* source = reinterpret_cast<const std::uint8_t*>(input.data);
        auto* destination = static_cast<std::uint8_t*>(
            [staging.buffer contents]);
        const std::size_t row_bytes =
            input.width * kRgba16FloatBytesPerPixel;
        for (std::size_t row = 0U; row < input.height; ++row) {
            std::memcpy(destination + row * staging.stride,
                        source + row * input.row_stride,
                        row_bytes);
        }
        ++impl_->cpu_upload_count;

        auto target = encoder.allocateInputPixelBuffer();
        if (!target) return target.status();
        ++impl_->encoder_pixel_buffer_allocation_count;
        VideoToolboxPixelBuffer output = std::move(target).value();
        auto pixel_buffer =
            static_cast<CVPixelBufferRef>(output.nativeHandle());
        status = validateNativeP010(pixel_buffer, input.width, input.height);
        if (!status) return status;
        auto plane_textures = impl_->makePlaneTextures(pixel_buffer);
        if (!plane_textures) return plane_textures.status();

        id<MTLCommandBuffer> command_buffer = [impl_->queue commandBuffer];
        if (command_buffer == nil) {
            impl_->state.store(MetalP010SessionState::execution_failed,
                               std::memory_order_release);
            return Status::error(ErrorCode::io_error,
                                 "无法创建 P010 encode command buffer");
        }
        id<MTLComputeCommandEncoder> compute =
            [command_buffer computeCommandEncoder];
        if (compute == nil) {
            impl_->state.store(MetalP010SessionState::execution_failed,
                               std::memory_order_release);
            return Status::error(ErrorCode::io_error,
                                 "无法创建 P010 encode compute encoder");
        }
        NativePlaneTextures& planes = plane_textures.value();
        const auto& parameters = p010Bt709LimitedShaderParameters();
        [compute setComputePipelineState:impl_->encode_pipeline];
        [compute setTexture:staging.texture atIndex:0U];
        [compute setTexture:planes.y atIndex:1U];
        [compute setTexture:planes.cbcr atIndex:2U];
        [compute setBytes:&parameters length:sizeof(parameters) atIndex:0U];
        [compute dispatchThreads:MTLSizeMake(input.width / 2U,
                                             input.height / 2U,
                                             1U)
                threadsPerThreadgroup:threadgroupSize(impl_->encode_pipeline)];
        [compute endEncoding];
        status = impl_->finishCommand(command_buffer, "P010 encode");
        if (!status) return status;
        return output;
    }
}

}  // namespace panostitchkit
