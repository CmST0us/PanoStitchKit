#pragma once

// UNORM8 与 binary16 之间的精确掩码比较表。
//
// 判定"两路的这个字节是否相等到阈值以内"必须在 half 域里做，因为着色器
// 就是在 half 域里做的。逐像素现算三次 half 舍入加一次比较太慢，所以
// 预先对每个字节值二分出可接受的字节区间——区间端点是精确的，不是近似。

#include <cmath>
#include <cstdint>

#include "pano/core/half.hpp"

namespace pano::platforms::host {

inline float roundToHalf(float value) noexcept {
    return decodeBinary16(encodeBinary16(value));
}

struct EdgeMaskByteTables {
    float normalized[256];
    std::uint8_t lower[256];
    std::uint8_t upper[256];
    // 有效性阈值也要过一次 half：0.99f 的 half 近似不等于 0.99f。
    const float alpha = roundToHalf(0.99F);

    explicit EdgeMaskByteTables(float threshold) {
        for (unsigned index = 0; index < 256; ++index) {
            normalized[index] = roundToHalf(static_cast<float>(index) / 255.0F);
        }
        for (unsigned value = 0; value < 256; ++value) {
            unsigned low = 0;
            unsigned high = value;
            while (low < high) {
                const unsigned mid = (low + high) / 2;
                if (std::abs(roundToHalf(normalized[value] - normalized[mid])) <=
                    threshold) {
                    high = mid;
                } else {
                    low = mid + 1;
                }
            }
            lower[value] = static_cast<std::uint8_t>(low);
            low = value;
            high = 255;
            while (low < high) {
                const unsigned mid = (low + high + 1) / 2;
                if (std::abs(roundToHalf(normalized[value] - normalized[mid])) <=
                    threshold) {
                    low = mid;
                } else {
                    high = mid - 1;
                }
            }
            upper[value] = static_cast<std::uint8_t>(low);
        }
    }
};

}  // namespace pano::platforms::host
