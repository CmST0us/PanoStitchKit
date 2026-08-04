#include "panostitchkit/eis_global_render.hpp"

#include "panostitchkit/dji_eis_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace panostitchkit {
namespace {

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

using Matrix3Array = std::array<float, 9>;

float element(const Matrix3Array& matrix,
              std::size_t row,
              std::size_t column) noexcept {
    return matrix[row * 3U + column];
}

Matrix3Array multiply(const Matrix3Array& left,
                      const Matrix3Array& right) noexcept {
    Matrix3Array result{};
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < 3U; ++column) {
            float value = 0.0F;
            for (std::size_t inner = 0U; inner < 3U; ++inner) {
                value += element(left, row, inner) *
                         element(right, inner, column);
            }
            result[row * 3U + column] = value;
        }
    }
    return result;
}

Matrix3Array multiplyStudioDAndE(const Matrix3Array& direction,
                                 const Matrix3Array& eis) noexcept {
    Matrix3Array result{};
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < 3U; ++column) {
            // EisWrapper 的 arm64 指令顺序是先独立计算 inner=1，
            // 再用两次 FMA 合入 inner=0/2；不能用通用的 0→1→2
            // 累加代替，否则真实 D/E 会出现数十 ULP 的低位差异。
            const float middle =
                element(direction, row, 1U) * element(eis, 1U, column);
            const float with_first = std::fma(
                element(direction, row, 0U),
                element(eis, 0U, column),
                middle);
            result[row * 3U + column] = std::fma(
                element(direction, row, 2U),
                element(eis, 2U, column),
                with_first);
        }
    }
    return result;
}

Matrix3Array transpose(const Matrix3Array& matrix) noexcept {
    Matrix3Array result{};
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < 3U; ++column) {
            result[row * 3U + column] =
                element(matrix, column, row);
        }
    }
    return result;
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

template <typename Function>
void parallelForRows(std::size_t row_count, Function&& function) {
    const unsigned available = std::thread::hardware_concurrency();
    const std::size_t worker_count = std::min<std::size_t>(
        row_count,
        std::max<std::size_t>(1U, static_cast<std::size_t>(available)));
    if (worker_count <= 1U || row_count < 8U) {
        function(0U, row_count);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (std::size_t worker = 0U; worker < worker_count; ++worker) {
        const std::size_t begin = row_count * worker / worker_count;
        const std::size_t end = row_count * (worker + 1U) / worker_count;
        workers.emplace_back(function, begin, end);
    }
    for (std::thread& worker : workers) worker.join();
}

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

void sampleBilinear16(ConstRgba16ImageView input,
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
    const std::size_t stride = input.row_stride / sizeof(std::uint16_t);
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

void sampleBilinear16Float(ConstRgba16FloatImageView input,
                           float u,
                           float v,
                           std::uint16_t* destination) noexcept {
    if (u < 0.0F || u > 1.0F || v < 0.0F || v > 1.0F ||
        !std::isfinite(u) || !std::isfinite(v)) {
        destination[0] = encodeIeee754Binary16(0.0F);
        destination[1] = encodeIeee754Binary16(0.0F);
        destination[2] = encodeIeee754Binary16(0.0F);
        destination[3] = encodeIeee754Binary16(1.0F);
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
    const std::size_t stride = input.row_stride / sizeof(std::uint16_t);
    const std::uint16_t* p00 = input.data + y0 * stride + x0 * 4U;
    const std::uint16_t* p10 = input.data + y0 * stride + x1 * 4U;
    const std::uint16_t* p01 = input.data + y1 * stride + x0 * 4U;
    const std::uint16_t* p11 = input.data + y1 * stride + x1 * 4U;

    for (std::size_t channel = 0U; channel < 4U; ++channel) {
        const float a = decodeIeee754Binary16(p00[channel]);
        const float b = decodeIeee754Binary16(p10[channel]);
        const float c = decodeIeee754Binary16(p01[channel]);
        const float d = decodeIeee754Binary16(p11[channel]);
        const float upper = appleLinearSamplerMix(a, b, fraction_x);
        const float lower = appleLinearSamplerMix(c, d, fraction_x);
        // 本 shader 的直接 RGBA16Float Metal 对抗探针锁定：权重按 1/256
        // 量化后，最终 half 位型使用 RNE；不能外推 SunGlare 中间 kernel 的
        // RTZ 写回语义。
        destination[channel] = encodeIeee754Binary16(
            appleLinearSamplerMix(upper, lower, fraction_y));
    }
}

template <typename WritePixel>
void renderGlobalRotationCoordinates(
    std::size_t output_width,
    std::size_t output_height,
    const Matrix3Array& matrix,
    WritePixel&& write_pixel) {
    // 经度只依赖列；16UI 与 ordinary half 路径共用完全相同的几何表。
    std::vector<float> longitude_cos(output_width);
    std::vector<float> longitude_sin(output_width);
    for (std::size_t x = 0U; x < output_width; ++x) {
        const float u = (static_cast<float>(x) + 0.5F) /
                        static_cast<float>(output_width);
        const float longitude = kTwoPi - u * kTwoPi;
        longitude_cos[x] = std::cos(longitude);
        longitude_sin[x] = std::sin(longitude);
    }

    parallelForRows(output_height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            // Metal 的整屏网格从 y=-1 到 y=+1，落到顶向下内存时 v 反向。
            const float raster_v =
                1.0F - (static_cast<float>(y) + 0.5F) /
                           static_cast<float>(output_height);
            const float half_width =
                static_cast<float>(output_width) * 0.5F;
            const float adjusted_v =
                (((half_width - static_cast<float>(output_height)) * 0.5F) +
                 static_cast<float>(output_height) * raster_v) /
                half_width;
            const float theta = adjusted_v * kPi;
            const float sin_theta = std::sin(theta);
            const float direction_z = std::cos(theta);

            for (std::size_t x = 0U; x < output_width; ++x) {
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

Result<DjiEisGlobalRotation3> composeDjiOsmo360GlobalRotation(
    const DjiEisMatrix4& direction_lock,
    const DjiEisMatrix4& eis_and_horizontal,
    const DjiEisGlobalRotation3& user_rotation) {
    Matrix3Array direction{};
    Matrix3Array eis{};
    for (std::size_t row = 0U; row < 3U; ++row) {
        for (std::size_t column = 0U; column < 3U; ++column) {
            direction[row * 3U + column] =
                direction_lock(static_cast<int>(row),
                               static_cast<int>(column));
            eis[row * 3U + column] =
                eis_and_horizontal(static_cast<int>(row),
                                   static_cast<int>(column));
        }
    }
    if (!isFiniteNonDegenerate(direction) ||
        !isFiniteNonDegenerate(eis) ||
        !isFiniteNonDegenerate(user_rotation.values)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI 全局旋转矩阵包含非有限值或已经退化");
    }

    constexpr Matrix3Array coordinate_change{
        0.0F, 0.0F, 1.0F,
        0.0F, -1.0F, 0.0F,
        1.0F, 0.0F, 0.0F,
    };
    // Cylinder wrapper 的 9 个连续 float 按行看是
    // C^T*(D*E)*C，但 Matrix_GLKMatrix3Tofloat3x3 把每三项
    // 原样作为 Metal 的一列，所以 shader 中 M*d 的数学矩阵
    // 是整体的转置。C 对称且 C^-1=C^T=C。
    const Matrix3Array product = multiplyStudioDAndE(direction, eis);
    const Matrix3Array converted = transpose(multiply(
        multiply(coordinate_change, product), coordinate_change));
    DjiEisGlobalRotation3 result;
    result.values = multiply(
        user_rotation.values,
        multiply(converted, kDjiCylinderBaseRotation));
    return result;
}

Result<DjiEisGlobalRotation3> makeDjiOsmo360GlobalRotation(
    const DjiEisRuntimeFrameMatrices& runtime,
    const DjiEisGlobalRotation3& user_rotation) {
    Matrix3Array studio{};
    for (std::size_t index = 0U; index < studio.size(); ++index) {
        const double value = runtime.studio_view.row_major[index];
        if (!std::isfinite(value) ||
            value > static_cast<double>(std::numeric_limits<float>::max()) ||
            value < -static_cast<double>(std::numeric_limits<float>::max())) {
            return Status::error(
                ErrorCode::invalid_argument,
                "DJI Runtime Host 的全局矩阵无法收窄为有限 float");
        }
        studio[index] = static_cast<float>(value);
    }
    if (!isFiniteNonDegenerate(studio) ||
        !isFiniteNonDegenerate(user_rotation.values)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI Runtime Host 或用户全局矩阵已经退化");
    }
    DjiEisGlobalRotation3 output;
    output.values = multiply(
        user_rotation.values,
        multiply(studio, kDjiCylinderBaseRotation));
    return output;
}

Result<Rgba16Image> renderDjiOsmo360GlobalRotationRgba16(
    ConstRgba16ImageView input,
    const DjiEisGlobalRotation3& row_major_rotation,
    std::size_t output_width,
    std::size_t output_height) {
    const Status input_status = input.validate();
    if (!input_status) return input_status;
    if (!isFiniteNonDegenerate(row_major_rotation.values)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI 后置渲染要求有限且非退化的 row-major 3x3 矩阵");
    }
    if (input.width > std::numeric_limits<std::uint32_t>::max() ||
        input.height > std::numeric_limits<std::uint32_t>::max()) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "RGBA16 输入尺寸超出 DJI Metal texture2d 的 32 位范围");
    }
    if (output_width == 0U) output_width = input.width;
    if (output_height == 0U) output_height = input.height;
    if (output_width > std::numeric_limits<std::uint32_t>::max() ||
        output_height > std::numeric_limits<std::uint32_t>::max()) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "RGBA16 输出尺寸超出 DJI Metal viewport 的 32 位范围");
    }
    auto output_result = Rgba16Image::allocate(output_width, output_height);
    if (!output_result) return output_result.status();
    Rgba16Image output = std::move(output_result).value();

    const Matrix3Array matrix = row_major_rotation.values;
    const std::size_t output_stride =
        output.row_stride / sizeof(std::uint16_t);
    renderGlobalRotationCoordinates(
        output_width,
        output_height,
        matrix,
        [&](std::size_t y, std::size_t x, float u, float v) {
            std::uint16_t* destination = output.pixels.data() +
                y * output_stride + x * 4U;
            sampleBilinear16(input, u, v, destination);
    });
    return output;
}

Result<Rgba16FloatImage> renderDjiOsmo360GlobalRotationRgba16Float(
    ConstRgba16FloatImageView input,
    const DjiEisGlobalRotation3& row_major_rotation,
    std::size_t output_width,
    std::size_t output_height) {
    const Status input_status = input.validate();
    if (!input_status) return input_status;
    if (!isFiniteNonDegenerate(row_major_rotation.values)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI ordinary half 后置渲染要求有限且非退化的 row-major 3x3 矩阵");
    }
    if (input.width > std::numeric_limits<std::uint32_t>::max() ||
        input.height > std::numeric_limits<std::uint32_t>::max()) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "RGBA16Float 输入尺寸超出 DJI Metal texture2d 的 32 位范围");
    }
    if (output_width == 0U) output_width = input.width;
    if (output_height == 0U) output_height = input.height;
    if (output_width > std::numeric_limits<std::uint32_t>::max() ||
        output_height > std::numeric_limits<std::uint32_t>::max()) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "RGBA16Float 输出尺寸超出 DJI Metal viewport 的 32 位范围");
    }
    auto output_result = Rgba16FloatImage::allocate(
        output_width, output_height);
    if (!output_result) return output_result.status();
    Rgba16FloatImage output = std::move(output_result).value();

    const Matrix3Array matrix = row_major_rotation.values;
    const std::size_t output_stride =
        output.row_stride / sizeof(std::uint16_t);
    renderGlobalRotationCoordinates(
        output_width,
        output_height,
        matrix,
        [&](std::size_t y, std::size_t x, float u, float v) {
            std::uint16_t* destination = output.half_bits.data() +
                y * output_stride + x * 4U;
            sampleBilinear16Float(input, u, v, destination);
        });
    return output;
}

}  // namespace panostitchkit
