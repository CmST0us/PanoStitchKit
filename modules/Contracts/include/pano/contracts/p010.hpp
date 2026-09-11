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
#include <vector>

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

// 自带存储的 P010 帧。
//
// 与 `image16.hpp` 的 `Rgba16FloatBuffer` 同一范式：视图不拥有内存，而解码器要
// 把像素交出去，总得有人持有。放在契约层而不是各个 provider 里——Rockchip MPP
// 与 Apple VideoToolbox 的解码器输出**是同一种东西**，各写一份只会让"同一种东西"
// 长出两个不兼容的类型。
//
// 两个平面都是紧密排布：luma 为 width×height，chroma 为交错 CbCr、
// width×(height/2)。行跨度因此恒为 `width * sizeof(uint16_t)`，不单独存——存了
// 就会有人填一个与实际分配不符的值。
struct P010Buffer {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint16_t> luma;
    std::vector<std::uint16_t> chroma;

    ConstP010Image view() const noexcept {
        const std::size_t rowStride = std::size_t(width) * sizeof(std::uint16_t);
        return ConstP010Image{width, height, {luma, rowStride}, {chroma, rowStride}};
    }

    static Result<P010Buffer> allocate(std::uint32_t width, std::uint32_t height);
};

}  // namespace pano
