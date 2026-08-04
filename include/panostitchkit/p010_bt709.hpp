#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "panostitchkit/status.hpp"

namespace panostitchkit {

// 可直接复制进 Metal constant buffer 的 BT.709 NCL / P010 video-range 参数。
// 所有矩阵均为行主序；每行补齐到 float4，避免 CPU/Metal 端出现不同的结构体
// 对齐。CPU oracle 与后续 shader 必须消费同一参数块，禁止各自重写近似常量。
// 矩阵作用于 BT.709 非线性 R'G'B' 信号值；本模块不执行 OETF/EOTF，也不把
// RGBA16Float 误解释为 scene-linear RGB。逐行点积顺序固定为
// fma(row.z, z, fma(row.y, y, row.x*x))，便于 Metal 使用相同 fma 顺序。
// 两个转换入口会在批处理期间临时使用 FE_TONEAREST，并在返回前恢复调用线程
// 原有舍入模式，避免宿主 fenv 改变 oracle 位型。
//
// decode_code = {Y offset, 1/Y range, C center, 1/C range}
// encode_code = {Y offset, Y range, C center, C range}
// code_limits = {Y min, Y max, C min, C max}
// storage     = {有效位右移量, 有效位 mask, 0, 0}
struct alignas(16) P010Bt709LimitedShaderParameters {
    std::array<float, 4> ycbcr_to_r;
    std::array<float, 4> ycbcr_to_g;
    std::array<float, 4> ycbcr_to_b;
    std::array<float, 4> rgb_to_y;
    std::array<float, 4> rgb_to_cb;
    std::array<float, 4> rgb_to_cr;
    std::array<float, 4> decode_code;
    std::array<float, 4> encode_code;
    std::array<float, 4> code_limits;
    std::array<std::uint32_t, 4> storage;
};

const P010Bt709LimitedShaderParameters&
p010Bt709LimitedShaderParameters() noexcept;

// 每个 plane 的 data 都指向第一个有效字节；row_stride_bytes 是相邻行首地址
// 的间距，size_bytes 是从 data 起调用方保证可访问的完整范围。显式 size 用于
// 在触碰 CVPixelBuffer/Metal staging memory 前验证最后一行不会越界。
struct ConstP010PlaneView {
    const std::uint16_t* data = nullptr;
    std::size_t row_stride_bytes = 0U;
    std::size_t size_bytes = 0U;
};

struct P010PlaneView {
    std::uint16_t* data = nullptr;
    std::size_t row_stride_bytes = 0U;
    std::size_t size_bytes = 0U;
};

// P010 高 10 位有效、低 6 位忽略。Y plane 是 width×height；cbcr plane 是
// 交错 CbCr，每行 width 个 uint16_t、共 height/2 行，即每个 CbCr 对应 2×2
// luma block。宽高必须是非零偶数。
struct ConstP010Bt709LimitedView {
    std::size_t width = 0U;
    std::size_t height = 0U;
    ConstP010PlaneView y;
    ConstP010PlaneView cbcr;

    Status validate() const;
};

struct P010Bt709LimitedView {
    std::size_t width = 0U;
    std::size_t height = 0U;
    P010PlaneView y;
    P010PlaneView cbcr;

    Status validate() const;
};

// RGBA16Float 每像素依次保存四个 IEEE 754 binary16 位型。stride 与 size 的
// 单位都是字节，允许行尾 padding；宽高必须与另一侧 P010 完全相同。
struct ConstRgba16FloatBufferView {
    const std::uint16_t* data = nullptr;
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::size_t row_stride_bytes = 0U;
    std::size_t size_bytes = 0U;

    Status validate() const;
};

struct Rgba16FloatBufferView {
    std::uint16_t* data = nullptr;
    std::size_t width = 0U;
    std::size_t height = 0U;
    std::size_t row_stride_bytes = 0U;
    std::size_t size_bytes = 0U;

    Status validate() const;
};

// P010 -> RGBA16Float 数值契约：
// 1. 每个 uint16_t 右移 6 位，Y clamp 到 [64,940]，Cb/Cr clamp 到 [64,960]；
// 2. Y=(code-64)/876，Cb/Cr=(code-512)/896；
// 3. 每个交错 CbCr 对直接复制给对应 2×2 luma block，不做额外插值；再使用
//    参数块中的 BT.709 non-constant-luminance 矩阵；
// 4. RGB 分别 clamp 到 [0,1]，alpha 固定为 1，再按 IEEE RNE 写 binary16。
//
// 输入两个 plane、输出 RGBA buffer 彼此不能重叠。
Status convertP010Bt709LimitedToRgba16Float(
    const ConstP010Bt709LimitedView& input,
    const Rgba16FloatBufferView& output);

// RGBA16Float -> P010 数值契约：
// 1. RGB half 精确提升到 float；NaN/负数输出 0，正无穷/大于 1 输出 1，alpha
//    忽略；
// 2. 每像素计算 BT.709 NCL Y/Cb/Cr；Y 独立量化，Cb/Cr 在每个 2×2 block
//    对未量化值按 ((c00+c01)+(c10+c11))*0.25 求平均后量化；
// 3. code clamp 到 legal range，使用 floor(code+0.5) 的正数 half-up 规则；
// 4. 10-bit code 左移 6 位写 P010，低 6 位始终清零。
//
// 输入 RGBA buffer、输出两个 plane 彼此不能重叠。
Status convertRgba16FloatToP010Bt709Limited(
    const ConstRgba16FloatBufferView& input,
    const P010Bt709LimitedView& output);

}  // namespace panostitchkit
