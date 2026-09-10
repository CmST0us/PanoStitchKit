#pragma once

// IEEE 754 binary16 与 UNORM16 的批量转换。
//
// 数值契约写在这里，不是"以实现为准"：
//
//   编码：round-to-nearest-even；无穷保留；NaN 统一为安静 NaN 0x7e00，
//         避免 payload 在不同 CPU 上漂移导致逐位对照失败。
//   UNORM16 → binary16：逐样本等价于 encodeBinary16(float(u) / 65535.0f)。
//   binary16 → UNORM16：NaN 或 value <= 0 输出 0；value >= 1 输出 65535；
//         其余输出 floor(value * 65535 + 0.5)。
//
// 这里只提供可移植的精确实现。SIMD 加速属于平台 provider 的职责，不应该在
// 任何人使用之前就先背上三条后端分支。

#include <bit>
#include <cstdint>
#include <span>

#include "pano/core/result.hpp"

namespace pano {

// float → binary16，round-to-nearest-even。
constexpr std::uint16_t encodeBinary16(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    const std::uint32_t mantissa = bits & 0x7fffffU;

    if (exponent == 0xffU) {
        // 无穷保留符号；NaN 一律安静化，payload 不跨平台传播。
        return static_cast<std::uint16_t>(
            sign | (mantissa == 0U ? 0x7c00U : 0x7e00U));
    }

    int halfExponent = static_cast<int>(exponent) - 127 + 15;
    if (halfExponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00U);
    }
    if (halfExponent <= 0) {
        if (halfExponent < -10) return static_cast<std::uint16_t>(sign);
        // 次正规：把隐含位补回来再按目标指数右移。
        const std::uint32_t significand = mantissa | 0x800000U;
        const unsigned shift = static_cast<unsigned>(14 - halfExponent);
        std::uint32_t rounded = significand >> shift;
        const std::uint32_t remainder = significand & ((1U << shift) - 1U);
        const std::uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway ||
            (remainder == halfway && (rounded & 1U) != 0U)) {
            ++rounded;
        }
        return static_cast<std::uint16_t>(sign | rounded);
    }

    std::uint32_t roundedMantissa = mantissa >> 13U;
    const std::uint32_t remainder = mantissa & 0x1fffU;
    if (remainder > 0x1000U ||
        (remainder == 0x1000U && (roundedMantissa & 1U) != 0U)) {
        ++roundedMantissa;
        if (roundedMantissa == 0x400U) {
            roundedMantissa = 0U;
            ++halfExponent;
            if (halfExponent >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7c00U);
            }
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(halfExponent) << 10U) |
        roundedMantissa);
}

// binary16 → float。所有 65536 个位型都有精确的 float 表示，因此无损。
constexpr float decodeBinary16(std::uint16_t value) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000U)
        << 16U;
    std::uint32_t exponent = (static_cast<std::uint32_t>(value) >> 10U) & 0x1fU;
    std::uint32_t mantissa = static_cast<std::uint32_t>(value) & 0x3ffU;
    std::uint32_t bits = 0U;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            bits = sign;
        } else {
            // 次正规：规格化到 float 的指数范围。
            int unbiased = -14;
            while ((mantissa & 0x400U) == 0U) {
                mantissa <<= 1U;
                --unbiased;
            }
            mantissa &= 0x3ffU;
            bits = sign | (static_cast<std::uint32_t>(unbiased + 127) << 23U) |
                (mantissa << 13U);
        }
    } else if (exponent == 0x1fU) {
        bits = sign | 0x7f800000U | (mantissa << 13U);
    } else {
        exponent = exponent - 15U + 127U;
        bits = sign | (exponent << 23U) | (mantissa << 13U);
    }
    return std::bit_cast<float>(bits);
}

// 批量转换。input 与 output 可以是同一段以执行原地转换；除此之外部分重叠
// 会被拒绝——静默处理重叠会得到依赖遍历顺序的结果。
Status convertUnorm16ToBinary16(std::span<const std::uint16_t> input,
                                std::span<std::uint16_t> output);
Status convertBinary16ToUnorm16(std::span<const std::uint16_t> input,
                                std::span<std::uint16_t> output);

}  // namespace pano
