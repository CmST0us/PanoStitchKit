#pragma once

// 逐像素路径共用的两件小事：归一化查表和回写量化。
//
// 它们不进公开头文件：调用方拿到的是整幅图像，不需要逐样本的量化规则。
// 但**同一份**规则必须被所有 CPU 核使用——两个核各写一遍就会在某一天
// 分叉，而分叉的表现只是成片上差一个量化级。

#include <algorithm>
#include <cstdint>

namespace pano::platforms::host {

// 逐像素做 x/255.f 会引入一次额外的除法舍入；查表则和着色器的常量表一致。
struct NormalizedByte {
    float values[256];
    NormalizedByte() noexcept {
        for (unsigned index = 0; index < 256; ++index) {
            values[index] = static_cast<float>(index) / 255.0F;
        }
    }
};

// 单位区间浮点量化回 8 bit：就近舍入，平局取偶。中间量用 double，
// 因为 float 下 0.5 的平局判定会被前一步的舍入吃掉。
inline std::uint8_t quantizeUnit(float value) noexcept {
    const double scaled =
        static_cast<double>(std::clamp(value, 0.0F, 1.0F)) * 255.0;
    const unsigned truncated = static_cast<unsigned>(scaled);
    const double fraction = scaled - truncated;
    return static_cast<std::uint8_t>(
        truncated +
        (fraction > 0.5 || (fraction == 0.5 && (truncated & 1) != 0)));
}

}  // namespace pano::platforms::host
