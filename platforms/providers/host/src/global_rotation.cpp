#include "pano/platforms/host/global_rotation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#include "pano/core/half.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::platforms::host {
namespace {

using Matrix3Array = std::array<float, 9>;

float element(const Matrix3Array& matrix,
              std::size_t row,
              std::size_t column) noexcept {
    return matrix[row * 3U + column];
}

bool isFiniteNonDegenerate(const Matrix3Array& matrix) noexcept {
    for (float value : matrix) {
        if (!std::isfinite(value)) return false;
    }
    const float determinant =
        element(matrix, 0U, 0U) *
            (element(matrix, 1U, 1U) * element(matrix, 2U, 2U) -
             element(matrix, 1U, 2U) * element(matrix, 2U, 1U)) -
        element(matrix, 0U, 1U) *
            (element(matrix, 1U, 0U) * element(matrix, 2U, 2U) -
             element(matrix, 1U, 2U) * element(matrix, 2U, 0U)) +
        element(matrix, 0U, 2U) *
            (element(matrix, 1U, 0U) * element(matrix, 2U, 1U) -
             element(matrix, 1U, 1U) * element(matrix, 2U, 0U));
    return std::isfinite(determinant) && std::abs(determinant) > 1.0e-8F;
}

constexpr float kPi = 3.14159265358979323846F;
constexpr float kTwoPi = 2.0F * kPi;
constexpr float kUint16Maximum = 65535.0F;
constexpr float kUint16Normalization = 1.0F / kUint16Maximum;
// MLTEisCylinderNode 与 FisheyeToCylinderEisPipeline 在每帧后置球面旋转前
// 无条件构造的 GLKMatrix3。c 是产品 cosf(pi/2) 的精确 float 结果；矩阵按
// 数学行列解释为 Ry(-pi/2)，并位于 runtime 矩阵右侧。
constexpr float kDjiCylinderBaseCos = -4.371138828673793e-08F;
constexpr std::array<float, 9> kDjiCylinderBaseRotation{
    kDjiCylinderBaseCos, 0.0F, -1.0F,
    0.0F,                1.0F,  0.0F,
    1.0F,                0.0F,  kDjiCylinderBaseCos,
};


std::size_t clampPixelIndex(long long value, std::size_t limit) noexcept {
    if (value <= 0LL) return 0U;
    const auto converted = static_cast<std::size_t>(value);
    return std::min(converted, limit - 1U);
}

float appleLinearSamplerWeight(float fraction) noexcept {
    // 版本锁定 Apple GPU 的 Metal 探针：线性采样权重先量化到 8 位小数。
    return std::floor(fraction * 256.0F + 0.5F) * (1.0F / 256.0F);
}

float appleLinearSamplerMix(float first,
                            float second,
                            float weight) noexcept {
    if (weight <= 0.0F) return first;
    if (weight >= 1.0F) return second;
    return std::fma(weight, second - first, first);
}

std::uint16_t quantizeUnorm16(float value) noexcept {
    const float scaled = std::clamp(
        value * kUint16Maximum + 0.5F, 0.0F, kUint16Maximum);
    return static_cast<std::uint16_t>(scaled);
}

void sampleBilinear16(Rgba16Span input,
                      float u,
                      float v,
                      std::uint16_t* destination) noexcept {
    // Shader 对球面映射结果先做严格范围判断；这里不能把经度采样改成 wrap。
    if (u < 0.0F || u > 1.0F || v < 0.0F || v > 1.0F ||
        !std::isfinite(u) || !std::isfinite(v)) {
        destination[0] = 0U;
        destination[1] = 0U;
        destination[2] = 0U;
        destination[3] = std::numeric_limits<std::uint16_t>::max();
        return;
    }

    const float pixel_x = u * static_cast<float>(input.width) - 0.5F;
    const float pixel_y = v * static_cast<float>(input.height) - 0.5F;
    const float base_x_float = std::floor(pixel_x);
    const float base_y_float = std::floor(pixel_y);
    const auto base_x = static_cast<long long>(base_x_float);
    const auto base_y = static_cast<long long>(base_y_float);
    const float fraction_x = pixel_x - base_x_float;
    const float fraction_y = pixel_y - base_y_float;

    const std::size_t x0 = clampPixelIndex(base_x, input.width);
    const std::size_t x1 = clampPixelIndex(base_x + 1LL, input.width);
    const std::size_t y0 = clampPixelIndex(base_y, input.height);
    const std::size_t y1 = clampPixelIndex(base_y + 1LL, input.height);
    const std::size_t stride = input.rowStride / sizeof(std::uint16_t);
    const std::uint16_t* p00 = input.data + y0 * stride + x0 * 4U;
    const std::uint16_t* p10 = input.data + y0 * stride + x1 * 4U;
    const std::uint16_t* p01 = input.data + y1 * stride + x0 * 4U;
    const std::uint16_t* p11 = input.data + y1 * stride + x1 * 4U;

    for (std::size_t channel = 0U; channel < 4U; ++channel) {
        const float a = static_cast<float>(p00[channel]) *
                        kUint16Normalization;
        const float b = static_cast<float>(p10[channel]) *
                        kUint16Normalization;
        const float c = static_cast<float>(p01[channel]) *
                        kUint16Normalization;
        const float d = static_cast<float>(p11[channel]) *
                        kUint16Normalization;
        const float upper = a + (b - a) * fraction_x;
        const float lower = c + (d - c) * fraction_x;
        destination[channel] =
            quantizeUnorm16(upper + (lower - upper) * fraction_y);
    }
}

void sampleBilinear16Float(Rgba16FloatSpan input,
                           float u,
                           float v,
                           std::uint16_t* destination) noexcept {
    if (u < 0.0F || u > 1.0F || v < 0.0F || v > 1.0F ||
        !std::isfinite(u) || !std::isfinite(v)) {
        destination[0] = encodeBinary16(0.0F);
        destination[1] = encodeBinary16(0.0F);
        destination[2] = encodeBinary16(0.0F);
        destination[3] = encodeBinary16(1.0F);
        return;
    }

    const float pixel_x = u * static_cast<float>(input.width) - 0.5F;
    const float pixel_y = v * static_cast<float>(input.height) - 0.5F;
    const float base_x_float = std::floor(pixel_x);
    const float base_y_float = std::floor(pixel_y);
    const auto base_x = static_cast<long long>(base_x_float);
    const auto base_y = static_cast<long long>(base_y_float);
    const float fraction_x = appleLinearSamplerWeight(
        pixel_x - base_x_float);
    const float fraction_y = appleLinearSamplerWeight(
        pixel_y - base_y_float);

    const std::size_t x0 = clampPixelIndex(base_x, input.width);
    const std::size_t x1 = clampPixelIndex(base_x + 1LL, input.width);
    const std::size_t y0 = clampPixelIndex(base_y, input.height);
    const std::size_t y1 = clampPixelIndex(base_y + 1LL, input.height);
    const std::size_t stride = input.rowStride / sizeof(std::uint16_t);
    const std::uint16_t* p00 = input.data + y0 * stride + x0 * 4U;
    const std::uint16_t* p10 = input.data + y0 * stride + x1 * 4U;
    const std::uint16_t* p01 = input.data + y1 * stride + x0 * 4U;
    const std::uint16_t* p11 = input.data + y1 * stride + x1 * 4U;

    for (std::size_t channel = 0U; channel < 4U; ++channel) {
        const float a = decodeBinary16(p00[channel]);
        const float b = decodeBinary16(p10[channel]);
        const float c = decodeBinary16(p01[channel]);
        const float d = decodeBinary16(p11[channel]);
        const float upper = appleLinearSamplerMix(a, b, fraction_x);
        const float lower = appleLinearSamplerMix(c, d, fraction_x);
        // 本 shader 的直接 RGBA16Float Metal 对抗探针锁定：权重按 1/256
        // 量化后，最终 half 位型使用 RNE；不能外推 SunGlare 中间 kernel 的
        // RTZ 写回语义。
        destination[channel] = encodeBinary16(
            appleLinearSamplerMix(upper, lower, fraction_y));
    }
}

template <typename WritePixel>
void renderGlobalRotationCoordinates(
    std::size_t outputWidth,
    std::size_t outputHeight,
    const Matrix3Array& matrix,
    WritePixel&& write_pixel) {
    // 经度只依赖列；16UI 与 ordinary half 路径共用完全相同的几何表。
    std::vector<float> longitude_cos(outputWidth);
    std::vector<float> longitude_sin(outputWidth);
    for (std::size_t x = 0U; x < outputWidth; ++x) {
        const float u = (static_cast<float>(x) + 0.5F) /
                        static_cast<float>(outputWidth);
        const float longitude = kTwoPi - u * kTwoPi;
        longitude_cos[x] = std::cos(longitude);
        longitude_sin[x] = std::sin(longitude);
    }

    parallelForRows(outputHeight, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            // Metal 的整屏网格从 y=-1 到 y=+1，落到顶向下内存时 v 反向。
            const float raster_v =
                1.0F - (static_cast<float>(y) + 0.5F) /
                           static_cast<float>(outputHeight);
            const float half_width =
                static_cast<float>(outputWidth) * 0.5F;
            const float adjusted_v =
                (((half_width - static_cast<float>(outputHeight)) * 0.5F) +
                 static_cast<float>(outputHeight) * raster_v) /
                half_width;
            const float theta = adjusted_v * kPi;
            const float sin_theta = std::sin(theta);
            const float direction_z = std::cos(theta);

            for (std::size_t x = 0U; x < outputWidth; ++x) {
                const float direction_x = longitude_cos[x] * sin_theta;
                const float direction_y = longitude_sin[x] * sin_theta;
                float rotated_x = element(matrix, 0U, 0U) * direction_x +
                                  element(matrix, 0U, 1U) * direction_y +
                                  element(matrix, 0U, 2U) * direction_z;
                float rotated_y = element(matrix, 1U, 0U) * direction_x +
                                  element(matrix, 1U, 1U) * direction_y +
                                  element(matrix, 1U, 2U) * direction_z;
                float rotated_z = element(matrix, 2U, 0U) * direction_x +
                                  element(matrix, 2U, 1U) * direction_y +
                                  element(matrix, 2U, 2U) * direction_z;
                const float length = std::sqrt(
                    rotated_x * rotated_x + rotated_y * rotated_y +
                    rotated_z * rotated_z);
                rotated_x /= length;
                rotated_y /= length;
                rotated_z /= length;

                const float angle = std::atan2(rotated_y, rotated_x);
                const float shifted = angle + kPi;
                float wrapped = shifted;
                if (shifted < 0.0F) {
                    wrapped = angle + 3.0F * kPi;
                } else if (shifted > kTwoPi) {
                    wrapped = angle - kPi;
                }
                const float source_u = wrapped / kTwoPi;
                const float source_v =
                    std::acos(std::clamp(rotated_z, -1.0F, 1.0F)) / kPi;
                write_pixel(y, x, source_u, source_v);
            }
        }
    });
}


}  // namespace

Result<Rgba16Buffer> renderGlobalRotationRgba16(
    const Rgba16Span& input,
    const GlobalRotation3& rotation,
    std::size_t outputWidth,
    std::size_t outputHeight) {
    if (Status valid = input.validate(); !valid) return std::move(valid).error();
    if (!isFiniteNonDegenerate(rotation.values)) {
        return makeError(domain::platform, 
            ErrorCode::invalidArgument,
            "DJI 后置渲染要求有限且非退化的 row-major 3x3 矩阵");
    }
    if (input.width > std::numeric_limits<std::uint32_t>::max() ||
        input.height > std::numeric_limits<std::uint32_t>::max()) {
        return makeError(domain::platform, 
            ErrorCode::outOfBounds,
            "RGBA16 输入尺寸超出 DJI Metal texture2d 的 32 位范围");
    }
    if (outputWidth == 0U) outputWidth = input.width;
    if (outputHeight == 0U) outputHeight = input.height;
    if (outputWidth > std::numeric_limits<std::uint32_t>::max() ||
        outputHeight > std::numeric_limits<std::uint32_t>::max()) {
        return makeError(domain::platform, 
            ErrorCode::outOfBounds,
            "RGBA16 输出尺寸超出 DJI Metal viewport 的 32 位范围");
    }
    auto output_result = Rgba16Buffer::allocate(outputWidth, outputHeight);
    if (!output_result) return output_result.error();
    Rgba16Buffer output = std::move(output_result).value();

    const Matrix3Array matrix = rotation.values;
    const std::size_t output_stride =
        output.rowStride / sizeof(std::uint16_t);
    renderGlobalRotationCoordinates(
        outputWidth,
        outputHeight,
        matrix,
        [&](std::size_t y, std::size_t x, float u, float v) {
            std::uint16_t* destination = output.pixels.data() +
                y * output_stride + x * 4U;
            sampleBilinear16(input, u, v, destination);
    });
    return output;
}

Result<Rgba16FloatBuffer> renderGlobalRotationRgba16Float(
    const Rgba16FloatSpan& input,
    const GlobalRotation3& rotation,
    std::size_t outputWidth,
    std::size_t outputHeight) {
    if (Status valid = input.validate(); !valid) return std::move(valid).error();
    if (!isFiniteNonDegenerate(rotation.values)) {
        return makeError(domain::platform, 
            ErrorCode::invalidArgument,
            "DJI ordinary half 后置渲染要求有限且非退化的 row-major 3x3 矩阵");
    }
    if (input.width > std::numeric_limits<std::uint32_t>::max() ||
        input.height > std::numeric_limits<std::uint32_t>::max()) {
        return makeError(domain::platform, 
            ErrorCode::outOfBounds,
            "RGBA16Float 输入尺寸超出 DJI Metal texture2d 的 32 位范围");
    }
    if (outputWidth == 0U) outputWidth = input.width;
    if (outputHeight == 0U) outputHeight = input.height;
    if (outputWidth > std::numeric_limits<std::uint32_t>::max() ||
        outputHeight > std::numeric_limits<std::uint32_t>::max()) {
        return makeError(domain::platform, 
            ErrorCode::outOfBounds,
            "RGBA16Float 输出尺寸超出 DJI Metal viewport 的 32 位范围");
    }
    auto output_result = Rgba16FloatBuffer::allocate(
        outputWidth, outputHeight);
    if (!output_result) return output_result.error();
    Rgba16FloatBuffer output = std::move(output_result).value();

    const Matrix3Array matrix = rotation.values;
    const std::size_t output_stride =
        output.rowStride / sizeof(std::uint16_t);
    renderGlobalRotationCoordinates(
        outputWidth,
        outputHeight,
        matrix,
        [&](std::size_t y, std::size_t x, float u, float v) {
            std::uint16_t* destination = output.half_bits.data() +
                y * output_stride + x * 4U;
            sampleBilinear16Float(input, u, v, destination);
        });
    return output;
}


}  // namespace pano::platforms::host
