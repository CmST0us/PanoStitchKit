#pragma once

// 边缘补偿的逐列光度统计。
//
// 每一列按遮罩边界解出重叠区，把区内像素按位置 t 归到 8 个（重叠的）
// 区间里，累加 YCrCb 的和与计数，另外统计中段的亮度与 16 桶直方图。
// 这些量是边缘增益求解的输入。
//
// 累加**必须**逐次过 half：着色器在 half 精度上累加，用 float 累加再
// 一次性舍入会得到不同的和。因此列内的 y 顺序也是契约的一部分——
// 可以并行不同的列，不能并行同一列的行。

#include <array>
#include <cstdint>
#include <vector>

#include "pano/platforms/host/image_view.hpp"

namespace pano::platforms::host {

// half 舍入用哪一条路径。
//
// 这里是显式参数，不是全局开关。原实现用线程局部变量表达"当前这次渲染
// 允许走快路径"，那让同一个函数在不同调用方下给出不同结果，而结果是
// 数值契约的一部分。
enum class HalfRounding : std::uint8_t {
    // 软件实现，处处一致。
    portable,
    // ARM 的 __fp16。仅在 worker 的 FPCR 确实是 IEEE half + 就近偶数 +
    // 允许次正规时启用；不满足就退回 portable，而不是给出另一个结果。
    nativeFp16,
};

struct EdgeLightStatistics {
    // 正序与逆序的列亮度曲线，长度都等于图像宽度。
    std::array<std::vector<float>, 2> curves;
    // 64 块 × 16 桶。
    std::vector<std::int32_t> histogram;
    // Y / Cr / Cb / count，各 8 个区间 × 1920 列。列跨度固定 1920，
    // 与实际宽度无关——下游按这个跨度索引。
    std::vector<float> infos;
};

// mask 是 RGBA8，只采样红通道（第一路的有效性）。left/right 是每列两路
// 的有效像素计数，取值在 [0, height]。
Result<EdgeLightStatistics> collectEdgeLight(
    ImageSpan image, ImageSpan mask, const std::vector<std::int32_t>& left,
    const std::vector<std::int32_t>& right, unsigned eye,
    HalfRounding rounding = HalfRounding::portable);

struct EdgeMaskStatistics {
    // RGBA8：第一路有效、第二路有效、两路一致、零。
    ImageBuffer mask;
    // 上面三个通道各自的按列计数。
    std::array<std::vector<std::int32_t>, 3> columns;
};

// 物化掩码图像的版本。宽度至少 32——原生 dispatch 在更窄时会超出组上限，
// 这个下限跟着一起保留，否则两条路径在窄图上会有不同的可用性。
//
// 列和是精确整数：掩码只含 0 与 1，支持的高度远低于 binary32 的精确整数
// 范围，所以并行的分块合并不会引入舍入。
Result<EdgeMaskStatistics> collectEdgeMask(ImageSpan first, ImageSpan second,
                                           float threshold = 0.08F);

struct EdgeFrameInput {
    std::array<std::vector<float>, 4> curves;
    // 第一路有效、第二路有效、两路一致，各按列计数。
    std::array<std::vector<std::int32_t>, 3> columns;
    std::array<std::vector<std::int32_t>, 2> histogram;
    std::array<std::vector<float>, 2> lightInfos;
};

// 与"掩码 + 两次光度收集"等价，但不物化掩码图像。列计数在同一个 tile 内
// 先算完，然后两路的像素还在缓存里时一并消费。
Result<EdgeFrameInput> collectEdgeFrameInput(
    ImageSpan first, ImageSpan second, float threshold,
    HalfRounding rounding = HalfRounding::portable);

}  // namespace pano::platforms::host
