#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "panostitchkit/status.hpp"

namespace panostitchkit {

// 把 binary32 按 IEEE 754 round-to-nearest-even 收窄为 binary16 位型。
// RGBA16Float CPU 路径显式保存位型而不依赖编译器私有的 __fp16，因此在
// arm64 和非 Apple 测试环境中具有相同的存储、NaN 和舍入语义。
inline std::uint16_t encodeIeee754Binary16(float value) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    const std::uint32_t mantissa = bits & 0x7fffffU;
    if (exponent == 0xffU) {
        // 保留无穷；NaN 统一为安静 NaN，避免 payload 在不同 CPU 上漂移。
        return static_cast<std::uint16_t>(
            sign | (mantissa == 0U ? 0x7c00U : 0x7e00U));
    }

    int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00U);
    }
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        const std::uint32_t significand = mantissa | 0x800000U;
        const unsigned shift = static_cast<unsigned>(14 - half_exponent);
        std::uint32_t rounded = significand >> shift;
        const std::uint32_t remainder =
            significand & ((1U << shift) - 1U);
        const std::uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway ||
            (remainder == halfway && (rounded & 1U) != 0U)) {
            ++rounded;
        }
        return static_cast<std::uint16_t>(sign | rounded);
    }

    std::uint32_t rounded_mantissa = mantissa >> 13U;
    const std::uint32_t remainder = mantissa & 0x1fffU;
    if (remainder > 0x1000U ||
        (remainder == 0x1000U && (rounded_mantissa & 1U) != 0U)) {
        ++rounded_mantissa;
        if (rounded_mantissa == 0x400U) {
            rounded_mantissa = 0U;
            ++half_exponent;
            if (half_exponent >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7c00U);
            }
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(half_exponent) << 10U) |
        rounded_mantissa);
}

inline float decodeIeee754Binary16(std::uint16_t value) noexcept {
    const std::uint32_t sign =
        static_cast<std::uint32_t>(value & 0x8000U) << 16U;
    std::uint32_t exponent =
        (static_cast<std::uint32_t>(value) >> 10U) & 0x1fU;
    std::uint32_t mantissa = static_cast<std::uint32_t>(value) & 0x3ffU;
    std::uint32_t bits = 0U;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            bits = sign;
        } else {
            int unbiased = -14;
            while ((mantissa & 0x400U) == 0U) {
                mantissa <<= 1U;
                --unbiased;
            }
            mantissa &= 0x3ffU;
            bits = sign |
                (static_cast<std::uint32_t>(unbiased + 127) << 23U) |
                (mantissa << 13U);
        }
    } else if (exponent == 0x1fU) {
        bits = sign | 0x7f800000U | (mantissa << 13U);
    } else {
        exponent = exponent - 15U + 127U;
        bits = sign | (exponent << 23U) | (mantissa << 13U);
    }
    float output = 0.0F;
    std::memcpy(&output, &bits, sizeof(output));
    return output;
}

inline float roundToIeee754Binary16(float value) noexcept {
    return decodeIeee754Binary16(encodeIeee754Binary16(value));
}

// 向零版 binary32→binary16 编码。已锁定的 PanoRect sRGB mask half 返回值
// 使用 RTZ；最小 float4 fragment 写 RGBA16Float attachment 也使用 RTZ。
// raw/global 的纹理采样 oracle 锁定的是 sampler 先返回的 half4；该值已经
// half-exact，不能据此反推 attachment 舍入。调用点必须按具体 pass 的直接
// oracle 选用本函数或上面的通用 RNE half 构造。
inline std::uint16_t encodeIeee754Binary16TowardZero(
    float value) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    std::uint32_t mantissa = bits & 0x7fffffU;
    if (exponent == 0xffU) {
        if (mantissa == 0U) {
            return static_cast<std::uint16_t>(sign | 0x7c00U);
        }
        return static_cast<std::uint16_t>(sign | 0x7e00U);
    }
    const int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7bffU);
    }
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mantissa |= 0x800000U;
        const unsigned shift = static_cast<unsigned>(14 - half_exponent);
        return static_cast<std::uint16_t>(sign | (mantissa >> shift));
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(half_exponent) << 10U) |
        (mantissa >> 13U));
}

inline float roundToIeee754Binary16TowardZero(float value) noexcept {
    return decodeIeee754Binary16(
        encodeIeee754Binary16TowardZero(value));
}

// MTLPixelFormatRGBA16Float 的可移植 CPU 视图。data 中每四个 uint16 依次是
// R/G/B/A 的 IEEE 754 binary16 位型，而不是 RGBA16Uint/UNORM 码值。
struct ConstRgba16FloatImageView {
    const std::uint16_t* data = nullptr;
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::size_t row_stride = 0U;

    Status validate() const {
        constexpr std::size_t kBytesPerPixel =
            4U * sizeof(std::uint16_t);
        if (data == nullptr || width == 0U || height == 0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16Float 图像视图没有数据或尺寸为空");
        }
        if (reinterpret_cast<std::uintptr_t>(data) %
                alignof(std::uint16_t) !=
            0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16Float 图像首地址未按 16 位对齐");
        }
        if (width >
            std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "RGBA16Float 图像紧密行宽计算溢出");
        }
        const std::size_t tight_row = width * kBytesPerPixel;
        if (row_stride < tight_row ||
            row_stride % alignof(std::uint16_t) != 0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16Float 图像行跨度不足或未按 16 位对齐");
        }
        if (height > 1U &&
            row_stride >
                (std::numeric_limits<std::size_t>::max() - tight_row) /
                    (height - 1U)) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "RGBA16Float 图像末行地址计算溢出");
        }
        return Status::success();
    }
};

struct Rgba16FloatImage {
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::size_t row_stride = 0U;
    // 名称刻意使用 half_bits，防止调用方把位型当作 uint16 颜色码值运算。
    std::vector<std::uint16_t> half_bits;

    ConstRgba16FloatImageView view() const noexcept {
        return {half_bits.data(), width, height, row_stride};
    }

    static Result<Rgba16FloatImage> allocate(std::size_t width,
                                              std::size_t height) {
        constexpr std::size_t kChannels = 4U;
        constexpr std::size_t kBytesPerPixel =
            kChannels * sizeof(std::uint16_t);
        if (width == 0U || height == 0U ||
            width >
                std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16Float 输出图像尺寸无效或行宽溢出");
        }
        const std::size_t stride = width * kBytesPerPixel;
        if (height > std::numeric_limits<std::size_t>::max() / stride) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "RGBA16Float 输出图像分配大小溢出");
        }
        const std::size_t byte_count = stride * height;
        Rgba16FloatImage output;
        output.width = width;
        output.height = height;
        output.row_stride = stride;
        output.half_bits.resize(byte_count / sizeof(std::uint16_t));
        return output;
    }
};

// 通用 RGBA16 整数图像。每像素依次保存 R/G/B/A 四个原生 uint16，行跨度以
// 字节计。颜色通道既可承载完整 16 位 UNORM，也可承载解码器输出的 10/12 位
// 码值；本类型和对应重映射/融合 API 不会先量化到 8 位。alpha 按 0..65535
// UNORM 解释，以便带掩码融合具有明确语义。
struct ConstRgba16ImageView {
    const std::uint16_t* data = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;

    Status validate() const {
        constexpr std::size_t kBytesPerPixel = 4U * sizeof(std::uint16_t);
        if (data == nullptr || width == 0 || height == 0) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16 图像视图没有数据或尺寸为空");
        }
        if (reinterpret_cast<std::uintptr_t>(data) %
                alignof(std::uint16_t) !=
            0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16 图像首地址未按 16 位对齐");
        }
        if (width >
            std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "RGBA16 图像紧密行宽计算溢出");
        }
        const std::size_t tight_row = width * kBytesPerPixel;
        if (row_stride < tight_row ||
            row_stride % alignof(std::uint16_t) != 0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16 图像行跨度不足或未按 16 位对齐");
        }
        if (height > 1U &&
            row_stride >
                (std::numeric_limits<std::size_t>::max() - tight_row) /
                    (height - 1U)) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "RGBA16 图像末行地址计算溢出");
        }
        return Status::success();
    }
};

struct Rgba16Image {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t row_stride = 0;
    std::vector<std::uint16_t> pixels;

    ConstRgba16ImageView view() const noexcept {
        return {pixels.data(), width, height, row_stride};
    }

    static Result<Rgba16Image> allocate(std::size_t width,
                                        std::size_t height) {
        constexpr std::size_t kChannels = 4U;
        constexpr std::size_t kBytesPerPixel =
            kChannels * sizeof(std::uint16_t);
        if (width == 0U || height == 0U ||
            width >
                std::numeric_limits<std::size_t>::max() / kBytesPerPixel) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16 输出图像尺寸无效或行宽溢出");
        }
        const std::size_t stride = width * kBytesPerPixel;
        if (height > std::numeric_limits<std::size_t>::max() / stride) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "RGBA16 输出图像分配大小溢出");
        }
        const std::size_t byte_count = stride * height;
        Rgba16Image output;
        output.width = width;
        output.height = height;
        output.row_stride = stride;
        output.pixels.resize(byte_count / sizeof(std::uint16_t));
        return output;
    }
};

// 两张同几何的 RGBA16 图像；remap 和 flow warp 都用该结构返回尚未融合的
// upper/imageL 与 lower/imageR，避免任何中间 8 位 Image。
struct Rgba16WarpedPair {
    Rgba16Image upper;
    Rgba16Image lower;
};

}  // namespace panostitchkit
