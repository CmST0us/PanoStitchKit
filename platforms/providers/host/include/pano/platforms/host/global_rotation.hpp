#pragma once

// 全景后置全局旋转的**可移植 CPU 实现**。
//
// 它是 Metal 与 GLES 两个 kernel 包的功能基线：那两条路径加速这个 stage，
// 这里必须仍然能跑出完整正确的结果。三条路径的输出**不保证逐位相同**——
// 采样器与光栅化规则各自不同，各自与自己那侧的旧实现对照。
//
// 两个入口的数值约定不同，不要混：
//
//   Rgba16     条件 16UI 实验路径，按 uint16 UNORM 读写，做 `/65535` 归一化
//              与整数写回；越界像素输出 (0,0,0,65535)。
//   Rgba16Float ordinary Main10 的正式格式。纹理采样返回 half4，fragment 只把
//              这个 half-exact 颜色提升为 float32 后原样返回，所以最终
//              attachment 不再发生可区分的二次舍入。这里锁定的是 **sampler 的
//              half 结果**，不能把它误当成 attachment 的 RNE 证据。
//
// 共用的约定：output 尺寸为 0 时沿用输入；保留像素中心、Metal 的纵向光栅方向、
// 以及非 2:1 输出的纵向 aspect 修正；球面反算得到的 UV 必须落在 [0,1] 内，
// 双线性四邻域**各自** clamp，水平方向在采样阶段**不** wrap。

#include "pano/contracts/global_rotation.hpp"
#include <array>
#include <cstddef>

#include "pano/contracts/image16.hpp"
#include "pano/core/result.hpp"

namespace pano::platforms::host {

// 行主序 3×3。与配方侧的 `GlobalRotation3` 取值相同，但 provider 不向上依赖
// 配方——调用方在边界上转换。
// 三个后端共用 contracts 里的同一个类型与同一套判据，见
// `pano/contracts/global_rotation.hpp`。此前三处各定义一遍，默认值还不一致。
using pano::GlobalRotation3;

Result<Rgba16Buffer> renderGlobalRotationRgba16(const Rgba16Span& input,
                                                const GlobalRotation3& rotation,
                                                std::size_t outputWidth = 0U,
                                                std::size_t outputHeight = 0U);

Result<Rgba16FloatBuffer> renderGlobalRotationRgba16Float(
    const Rgba16FloatSpan& input, const GlobalRotation3& rotation,
    std::size_t outputWidth = 0U, std::size_t outputHeight = 0U);

}  // namespace pano::platforms::host
