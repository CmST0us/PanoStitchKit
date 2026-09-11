#pragma once

// 逐列光度补偿因子：柱面渲染按它逐列调整颜色。
//
// 与 `warp_mesh.hpp` 同一类契约：这些表由**补偿求解**产生（属于配方），由
// **provider** 消费（上传成查表纹理）。两边都不该认识对方。
//
// 表的形状是 width×1 的 float 行。Metal 与 GLES 都把它们打包成 RGBA32F 纹理，
// 每个通道放一路——但**取值方式不同**：Metal 用线性采样器，GL ES 3.1 不保证
// float32 纹理可线性过滤（`GL_OES_texture_float_linear` 是扩展），所以 GLES
// 侧在着色器里用 texelFetch 手工复刻同一条插值规则。这个差别属于 provider，
// 不属于契约。
//
// `extAlphaHeight == 0` 表示这一路不参与：provider 仍要建一张占位纹理，否则
// 着色器的纹理绑定编号会错位。这一点看起来多余，实际不是——编号错位不会报错，
// 只会让某个 stage 采到别人的表。

#include <cstddef>
#include <cstdint>
#include <span>

#include "pano/core/result.hpp"

namespace pano {

// 一路的三通道因子。长度各为 factorWidth。
struct ColumnFactors {
    std::span<const float> luma;
    std::span<const float> chromaRed;
    std::span<const float> chromaBlue;
};

// 两路的 alpha。长度各为对应的 alpha 宽度。
struct ColumnAlphas {
    // camera 0 / master。
    std::span<const float> master;
    // camera 1 / slave。
    std::span<const float> slave;
};

struct ColumnCompensationView {
    std::size_t factorWidth = 0;
    // alpha 表的高度，同时也是它的样本数。0 表示主 alpha 不参与。
    std::int32_t extAlphaHeight = 0;
    // 边缘 alpha 的高度。0 表示整组边缘补偿都不参与。
    std::int32_t edgeExtAlphaHeight = 0;

    ColumnFactors master;
    ColumnFactors slave;
    ColumnAlphas alphas;
    ColumnFactors edgeMaster;
    ColumnFactors edgeSlave;
    ColumnAlphas edgeAlphas;
    // 两路的平均灰度。当前的柱面着色器**不使用**它（Metal 侧明确写了
    // `(void)mean_gray;`），但 Metal provider 仍然上传——绑定编号必须对齐，
    // 中间少一张纹理会让后面每一张都错位，而错位不报错。
    // 长度各为 factorWidth；留空表示调用方不提供，provider 建占位纹理。
    ColumnAlphas meanGray;

    // 主 alpha 是否参与。
    bool hasAlpha() const noexcept { return extAlphaHeight != 0; }
    // 边缘补偿是否参与。
    bool hasEdge() const noexcept { return edgeExtAlphaHeight != 0; }

    // 主 alpha 表的宽度；不参与时是占位纹理的 1。
    std::size_t alphaWidth() const noexcept;
    std::size_t edgeAlphaWidth() const noexcept;
    // 边缘因子表的宽度；边缘不参与时是占位纹理的 1。
    std::size_t edgeFactorWidth() const noexcept;

    Status validate() const;
};

}  // namespace pano
