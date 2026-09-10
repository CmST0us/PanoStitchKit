#pragma once

// BT.709 non-constant-luminance、video range 的 P010 ↔ RGBA16Float 转换。
//
// 参数块是 CPU 与 shader 的**唯一**来源。两边各自写一份"差不多的常量"是
// 这类代码最常见的偏差来源：矩阵系数差在小数第七位，成片上表现为整体轻微
// 偏色，任何单帧目视检查都发现不了。
//
// 本模块不执行 OETF/EOTF：矩阵作用于 BT.709 非线性 R'G'B' 信号值，
// 不把 RGBA16Float 当作 scene-linear RGB。逐行点积顺序固定为
// fma(row.z, z, fma(row.y, y, row.x * x))，以便 GPU 端用同样的 fma 顺序
// 得到相同结果。

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "pano/core/result.hpp"

namespace pano::platforms::host {

// 所有矩阵行主序，每行补齐到 float4，避免 CPU 与 Metal 端结构体对齐不同。
//
//   decodeCode = {Y offset, 1/Y range, C center, 1/C range}
//   encodeCode = {Y offset, Y range, C center, C range}
//   codeLimits = {Y min, Y max, C min, C max}
//   storage    = {有效位右移量, 有效位 mask, 0, 0}
struct alignas(16) Bt709LimitedParameters {
    std::array<float, 4> ycbcrToR;
    std::array<float, 4> ycbcrToG;
    std::array<float, 4> ycbcrToB;
    std::array<float, 4> rgbToY;
    std::array<float, 4> rgbToCb;
    std::array<float, 4> rgbToCr;
    std::array<float, 4> decodeCode;
    std::array<float, 4> encodeCode;
    std::array<float, 4> codeLimits;
    std::array<std::uint32_t, 4> storage;
};

const Bt709LimitedParameters& bt709LimitedParameters() noexcept;

// plane 视图。span 表达可访问范围，rowStrideBytes 是相邻行首的间距——
// 显式给出范围是为了在触碰 staging memory 之前验证最后一行不会越界。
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

// RGBA16Float：每像素四个 IEEE 754 binary16 位型。允许行尾 padding。
struct ConstRgba16FloatImage {
    std::span<const std::uint16_t> data;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::size_t rowStrideBytes = 0;

    Status validate() const;
};

struct Rgba16FloatImage {
    std::span<std::uint16_t> data;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::size_t rowStrideBytes = 0;

    Status validate() const;
};

// P010 → RGBA16Float 的数值契约：
//   1. 每个 uint16_t 右移 6 位；Y clamp 到 [64,940]，Cb/Cr clamp 到 [64,960]；
//   2. Y = (code-64)/876，Cb/Cr = (code-512)/896；
//   3. 每个交错 CbCr 对直接复制给对应 2×2 luma block，不做额外插值；
//      随后使用参数块中的 BT.709 NCL 矩阵；
//   4. RGB 分别 clamp 到 [0,1]，alpha 固定为 1，按 IEEE RNE 写 binary16。
//
// 输入两个 plane 与输出 buffer 彼此不能重叠。
Status convertP010ToRgba16Float(const ConstP010Image& input,
                                const Rgba16FloatImage& output);

// RGBA16Float → P010 的数值契约：
//   1. RGB half 精确提升到 float；NaN 与负数记 0，大于 1 记 1，alpha 忽略；
//   2. 每像素计算 BT.709 NCL 的 Y/Cb/Cr；Y 独立量化，Cb/Cr 在每个 2×2 block
//      内对**未量化值**按 ((c00+c01)+(c10+c11)) * 0.25 求平均后再量化——
//      先量化再平均会引入额外的量化噪声；
//   3. code clamp 到 legal range，按 floor(code+0.5) 的正数 half-up 量化；
//   4. 10-bit code 左移 6 位写入，低 6 位始终清零。
//
// 输入 buffer 与输出两个 plane 彼此不能重叠。
Status convertRgba16FloatToP010(const ConstRgba16FloatImage& input,
                                const P010Image& output);

}  // namespace pano::platforms::host
