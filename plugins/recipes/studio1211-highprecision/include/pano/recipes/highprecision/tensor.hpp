#pragma once

// HighPrecision 配方的张量打包与解包。
//
// 这是 P4 的第一块：证明「新增配方不需要修改导出主流程」。它与
// `studio1211`（ordinary）是**两个配方**，共用 Core / Contracts / host provider，
// 但各有各的 kernel 与数值链——不是同一条链的两个开关。
//
// ## 为什么这两个函数要逐字复刻
//
// 它们不是"把像素缩放到 [-1,1]"这么一句话。产品的实现里有三处会改变结果的细节，
// 而每一处都不会报错：
//
//   1. **缩放系数在浮点里先窄化。** 原生把 `2/255` 这个 double 交给 OpenCV 的
//      8u→32f 转换，那一步把它窄成 float 再参与运算。直接用 double 算再转 float
//      与先窄化再算，结果不同。
//   2. **像素数 ≥ 8 时走 SIMD 的 fma，更小时走分开的乘加。** 原生的 out-of-place
//      SIMD 循环会把最后八个值重算一遍，因此没有标量余数分支；而 fma 不做中间
//      舍入，与"先乘后加"差一个 ulp。
//   3. **解包是截断 + uint32 饱和，不是 clamp 到 [0,255]。** 原生是 FRINTZ /
//      FCVTZU / XTN / XTN：越界的值按 uint32 饱和之后**取低字节**，于是
//      300 不会变成 255。
//
// 这三条都写在实现里对应的位置上。

#include <cstddef>
#include <cstdint>
#include <vector>

#include "pano/core/result.hpp"
#include "pano/platforms/host/image_view.hpp"

namespace pano::recipes::highprecision {

// 打包成 planar `[1,3,H,W]`。
//
// `alphaMask` 为真时三个平面都是 alpha，归一到 [0,1]；否则是 RGB，归一到
// [-1,1]。RGBA/BGRA 说的是**这个转换器的通道顺序开关**，不代表完整的原生
// HighPrecision 入口接受 RGBA（那条用的是 BGRA）。
Result<std::vector<float>> packTensor(const platforms::host::ImageSpan& image,
                                      bool alphaMask = false);

// 从 planar RGB 解回不透明的 BGRA/RGBA。
//
// 像素数必须是 8 的倍数：原生的 SIMD 核没有有界的余数处理，不满 8 个的输入
// 在产品里根本不会出现——**如实拒绝**比补一个产品没有的余数分支诚实。
Result<platforms::host::ImageBuffer> unpackTensor(
    const std::vector<float>& tensor, std::size_t width, std::size_t height,
    ChannelOrder order = ChannelOrder::bgra);

}  // namespace pano::recipes::highprecision
