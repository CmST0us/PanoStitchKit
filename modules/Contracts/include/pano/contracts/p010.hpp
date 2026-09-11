#pragma once

// P010 在 host 内存里的 plane 视图。
//
// 与 `image16.hpp` 同一类：具体的 host 内存布局契约。CPU 转换与各家 GPU
// provider 的上传路径都要用它，所以它不属于某一个 provider。转换**实现**仍属
// 各自的 provider——这里只有布局与合法性。
//
// span 表达可访问范围，rowStrideBytes 是相邻行首的间距。显式给出范围是为了在
// 触碰 staging memory 之前就能验证最后一行不会越界。

#include <cstddef>
#include <cstdint>
#include <span>

#include "pano/core/result.hpp"

namespace pano {

struct ConstPlaneView {
    std::span<const std::uint16_t> data;
    std::size_t rowStrideBytes = 0;
};

struct PlaneView {
    std::span<std::uint16_t> data;
    std::size_t rowStrideBytes = 0;
};

// P010：高 10 位有效，低 6 位忽略。luma 为 width×height；chroma 为交错
// CbCr，每行 width 个 uint16_t、共 height/2 行，即每个 CbCr 对应一个 2×2
// luma block。宽高必须是非零偶数。
struct ConstP010Image {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    ConstPlaneView luma;
    ConstPlaneView chroma;

    Status validate() const;
};

struct P010Image {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    PlaneView luma;
    PlaneView chroma;

    Status validate() const;
};

}  // namespace pano
