#pragma once

// 16 bit 图像的可寻址视图与 binary16 的两种舍入。
//
// 这里同时提供**就近偶数**与**向零截断**两种 binary16 编码。它们不是可以
// 二选一的风格问题：Apple GPU 把 float 写回 half 纹理时截断尾数，而 CPU
// 侧计算用就近舍入——同一条管线里两处都要用到，用错一处就与 GPU 分叉。
//
// 就近舍入的编解码复用 modules/Core 的实现，不在这里再写一份。

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "pano/contracts/image16.hpp"
#include "pano/core/half.hpp"
#include "pano/core/result.hpp"

namespace pano::platforms::host {

// 把 binary32 按 IEEE 754 round-to-nearest-even 收窄为 binary16 位型。
// RGBA16Float CPU 路径显式保存位型而不依赖编译器私有的 __fp16，因此在
// arm64 和非 Apple 测试环境中具有相同的存储、NaN 和舍入语义。
// 就近偶数舍入的编解码来自 modules/Core：同一套规则不该有两份实现。
using pano::encodeBinary16;
using pano::decodeBinary16;

inline std::uint16_t encodeBinary16Local(float value) noexcept {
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

inline float decodeBinary16Local(std::uint16_t value) noexcept {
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

inline float roundToBinary16(float value) noexcept {
    return decodeBinary16Local(encodeBinary16Local(value));
}

// 向零版 binary32→binary16 编码。已锁定的 PanoRect sRGB mask half 返回值
// 使用 RTZ；最小 float4 fragment 写 RGBA16Float attachment 也使用 RTZ。
// raw/global 的纹理采样 oracle 锁定的是 sampler 先返回的 half4；该值已经
// half-exact，不能据此反推 attachment 舍入。调用点必须按具体 pass 的直接
// oracle 选用本函数或上面的通用 RNE half 构造。
inline std::uint16_t encodeBinary16TowardZero(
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

inline float roundToBinary16TowardZero(float value) noexcept {
    return decodeBinary16Local(
        encodeBinary16TowardZero(value));
}

// 这五个类型已提升到 modules/Contracts（`pano/contracts/image16.hpp`）：
// 它们是 host 内存布局契约，不止一个 provider 需要。这里用别名再导出，
// 既有调用方不受影响。
using pano::Rgba16FloatSpan;
using pano::Rgba16FloatBuffer;
using pano::Rgba16Span;
using pano::Rgba16Buffer;
using pano::Rgba16WarpedPair;

}  // namespace pano::platforms::host
