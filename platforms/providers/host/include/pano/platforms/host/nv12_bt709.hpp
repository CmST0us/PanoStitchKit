#pragma once

// RGBA16Float → NV12（BT.709、video range、8 bit）。
//
// ## 它为什么存在
//
// RK3588 的硬件 HEVC 编码器**只出 8 bit**：`h265:profile = 2` 配了也没用，MPP
// 交回来的仍然是 profileIdc 1 / bitDepth 8（板子实测）。所以那条产品路径上的
// 成片是 HEVC Main 8 bit，而不是 Main10——旧实现的 Linux CLI 正是先把全景转成
// NV12 再交给 `MppHevc8Encoder`。Apple 那条不同：VideoToolbox 收 P010，成片是
// Main10。**输出格式是平台事实，不是配方的选择。**
//
// ## 数值契约逐字取自旧实现
//
// 取自 `apps/cli/stitch_linux.cpp` 里那个 25 行的 `nv12()`：
//
//   1. half → float 走一张 65536 项的查表，NaN 记 0，其余 clamp 到 [0,1]；
//   2. 亮度系数是 **0.2126 / 0.7152 / 0.0722**（BT.709 的真值，不是 P010 那条
//      路上用的参数块里那一组——两处取值不同是旧实现的事实，不是笔误）；
//   3. `Y = 16 + 219*l`，clamp 到 [16,235]；
//   4. 色度：`cb = (b-l)/1.8556`、`cr = (r-l)/1.5748`，在每个 2×2 块内**求和**
//      （四项相加，不除以 4），再 `128 + 56*sum`，clamp 到 [16,240]——
//      56 = 224/4，所以那个"不除以 4"是把平均折进了系数里；
//   5. 量化是 `floor(x + 0.5)` 的正数 half-up，然后 clamp。
//
// 这些常量与 `p010_bt709.hpp` 那一组**不同**，两条路各自与自己那一侧的旧实现
// 对照。把它们统一会改掉其中一条的成片。

#include <cstddef>
#include <cstdint>
#include <span>

#include "pano/core/result.hpp"
#include "pano/platforms/host/p010_bt709.hpp"

namespace pano::platforms::host {

// NV12 的两个平面。亮度 W×H，色度 (W/2)×(H/2) 个交错的 (Cb,Cr) 对，
// 也就是每行 W 字节。行跨度可以带 padding。
struct Nv12Image {
    std::span<std::uint8_t> luma;
    std::span<std::uint8_t> chroma;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::size_t lumaRowStride = 0;
    std::size_t chromaRowStride = 0;

    Status validate() const;
};

// 宽高必须是偶数（4:2:0 的 2×2 块）。输入与两个输出平面彼此不能重叠。
Status convertRgba16FloatToNv12(const ConstRgba16FloatImage& input,
                                const Nv12Image& output);

}  // namespace pano::platforms::host
