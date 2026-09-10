#pragma once

// 与 Metal 逐位一致的浮点运算。
//
// GPU 的 `fast::divide` 不是 IEEE 除法：它有自己的近似与舍入。CPU 路径想
// 和 Metal 路径给出同一张成片，就必须复现它，而不是用精确除法"更准一点"
// ——更准的那条路径会在接缝过渡带上与 GPU 结果错开一个量化级。
//
// 修正表是从实测 M1 Max 反推得到的资产，无法由公式重建
// （见 docs/validation/behavior-baseline.md 的"无法重建的资产"）。
// 它按 mantissa 索引、每个 mantissa 占 2 bit，只在实现文件里展开，
// 不通过本头文件泄漏给调用方。

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pano::platforms::host {

// 复现 Metal 的 fast reciprocal，适用于结果仍是正常数的正常输入。
//
// 指数缩放只在 2..252 验证过。范围之外返回 NaN 而不是外推：外推会给出
// 看起来合理、但与 GPU 不符的值，那种差异到成片上才会暴露。
// ±0 返回同号无穷，与 fast::divide 一致。
float metalFastReciprocal(float input);

// Metal 对整数分母求倒数时的实测结果。
//
// 着色器里写的是 `1.0 / float(n)`，快速数学下它不是 IEEE 除法。表覆盖
// 1..16384 的分母，逐个实测得到，无法由公式重建。分母超出范围返回 NaN。
float metalIntegerReciprocal(std::size_t denominator);

// Metal 对 float 纹理做双线性过滤时的整数参照。
//
// 采样器不是"四个乘加"：它先把四个权重化到一个共享指数上做整数累加，
// 最后一次性舍入。用浮点乘加逐个累加会在低位上与 GPU 分叉。
//
// values 是 2×2 邻域（左上、右上、左下、右下），fx/fy 是 0..256 的定点
// 权重。非有限或次正规输入、以及会落到非正常范围的结果都在验证域之外，
// 返回 false 而不是给一个近似值——近似值会一路传到成片上才暴露。
inline int highestSetBit(std::uint64_t value) noexcept {
    int bit = -1;
    while (value != 0) {
        value >>= 1;
        ++bit;
    }
    return bit;
}

inline bool sampleMetalBilinear(const std::array<float, 4>& values, unsigned fx,
                                unsigned fy, float& output) noexcept {
    if (fx > 256 || fy > 256) return false;
    const std::array<unsigned, 4> weights = {
        (256 - fx) * (256 - fy), fx * (256 - fy), (256 - fx) * fy, fx * fy};
    std::array<std::uint32_t, 4> bits{};
    std::array<int, 4> exponents{};
    int shared = -1024;
    for (unsigned index = 0; index < 4; ++index) {
        std::memcpy(&bits[index], &values[index], 4);
        const unsigned encoded = (bits[index] >> 23) & 255;
        if (encoded == 255 || (encoded == 0 && (bits[index] & 0x7fffff))) {
            return false;
        }
        exponents[index] = static_cast<int>(encoded) - 127;
        if ((bits[index] & 0x7fffffff) && weights[index] != 0) {
            shared = std::max(shared, exponents[index] +
                                          highestSetBit(weights[index]) - 15);
        }
    }
    if (shared == -1024) {
        output = 0;
        return true;
    }

    std::int64_t accumulator = 0;
    for (unsigned index = 0; index < 4; ++index) {
        if (!(bits[index] & 0x7fffffff) || weights[index] == 0) continue;
        std::uint64_t product =
            std::uint64_t((bits[index] & 0x7fffff) | 0x800000) * weights[index];
        const int shift = exponents[index] - shared;
        // 共享指数保证每个对齐后的量级都低于 2^41。
        if (shift >= 0) {
            product <<= shift;
        } else {
            product = (-shift >= 64) ? 0 : product >> (-shift);
        }
        accumulator += (bits[index] >> 31) ? -std::int64_t(product)
                                           : std::int64_t(product);
    }
    if (accumulator == 0) {
        output = 0;
        return true;
    }

    const bool negative = accumulator < 0;
    const std::uint64_t magnitude = negative
                                        ? std::uint64_t(-accumulator)
                                        : std::uint64_t(accumulator);
    const int highest = highestSetBit(magnitude);
    int exponent = highest + shared - 39;
    std::uint64_t significand = 0;
    if (highest <= 23) {
        significand = magnitude << (23 - highest);
    } else {
        const unsigned shift = static_cast<unsigned>(highest - 23);
        significand = (magnitude >> shift) + ((magnitude >> (shift - 1)) & 1);
    }
    if (significand == 0x1000000) {
        significand >>= 1;
        ++exponent;
    }
    if (exponent < -126 || exponent > 127) return false;
    const std::uint32_t result = (negative ? 0x80000000U : 0U) |
                                 (std::uint32_t(exponent + 127) << 23) |
                                 (std::uint32_t(significand) & 0x7fffff);
    std::memcpy(&output, &result, 4);
    return true;
}

}  // namespace pano::platforms::host
