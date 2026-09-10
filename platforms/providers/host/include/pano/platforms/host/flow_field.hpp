#pragma once

// 光流场的可寻址视图。
//
// 每个采样点两个分量（x、y 位移，单位是源图像素）。行跨度以**分量**计，
// 不是像素——一行是 width * 2 个 float。这一点和图像视图不同，混淆会
// 让整个流场错位半行。

#include <cstddef>
#include <limits>
#include <vector>

#include "pano/core/result.hpp"

namespace pano::platforms::host {

struct FlowSpan {
    const float* values = nullptr;
    std::size_t width = 0;
    std::size_t height = 0;
    // 以 float 计的行跨度，至少 width * 2。
    std::size_t rowStride = 0;

    const float* row(std::size_t y) const noexcept {
        return values + y * rowStride;
    }
    float at(std::size_t x, std::size_t y, unsigned component) const noexcept {
        return row(y)[x * 2 + component];
    }

    Status validate() const;
};

struct FlowBuffer {
    std::vector<float> values;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t rowStride = 0;

    FlowSpan span() const noexcept {
        return FlowSpan{values.data(), width, height, rowStride};
    }
};

}  // namespace pano::platforms::host
