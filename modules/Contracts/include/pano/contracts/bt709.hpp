#pragma once

// BT.709 non-constant-luminance、video range 的 P010 ↔ RGBA16Float 参数块。
//
// 这个结构体连同它的取值是**CPU 与 shader 的唯一来源**，所以它属于契约层。
// 两边各自写一份"差不多的常量"是这类代码最常见的偏差来源：矩阵系数差在小数
// 第七位，成片上表现为整体轻微偏色，任何单帧目视检查都发现不了。
//
// 原先长在 `platforms/providers/host/p010_bt709.hpp` 里。CPU 转换与 GLES /
// Metal 的着色器都要读它，留在某一个 provider 里就会让其他 provider 横向
// 依赖它。转换**实现**仍属各自的 provider，只有参数块上移。
//
// 这里不执行 OETF/EOTF：矩阵作用于 BT.709 非线性 R'G'B' 信号值，不把
// RGBA16Float 当作 scene-linear RGB。

#include <array>
#include <cstdint>

namespace pano {

// 所有矩阵行主序，每行补齐到 float4，避免 CPU 与 GPU 端结构体对齐不同。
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

inline constexpr Bt709LimitedParameters kBt709LimitedParameters{
    // [Y, Cb, Cr] → R/G/B。第四项只用于 float4 对齐。
    {{1.0F, 0.0F, 1.5748F, 0.0F}},
    {{1.0F, -0.1873242729306488F, -0.46812427293064884F, 0.0F}},
    {{1.0F, 1.8556F, 0.0F, 0.0F}},
    // [R, G, B] → Y/Cb/Cr。
    {{0.2126F, 0.7152F, 0.0722F, 0.0F}},
    {{-0.11457210605733996F, -0.38542789394266F, 0.5F, 0.0F}},
    {{0.5F, -0.45415290830581656F, -0.04584709169418339F, 0.0F}},
    {{64.0F, 1.0F / 876.0F, 512.0F, 1.0F / 896.0F}},
    {{64.0F, 876.0F, 512.0F, 896.0F}},
    {{64.0F, 940.0F, 64.0F, 960.0F}},
    {{6U, 0x3ffU, 0U, 0U}},
};

inline const Bt709LimitedParameters& bt709LimitedParameters() noexcept {
    return kBt709LimitedParameters;
}

}  // namespace pano
