#pragma once

#include <array>
#include <cstddef>

#include "panostitchkit/eis.hpp"
#include "panostitchkit/image16.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

struct DjiEisRuntimeFrameMatrices;

// DJI Studio 全景后置渲染使用的 3x3 单精度矩阵。这里故意规定为行主序：
// values[row * 3 + column]，从而避免 Metal 列向量布局和 GLKMatrix3 转置
// 约定泄漏到 SDK 调用方。渲染时按数学意义计算 direction = M * direction。
struct DjiEisGlobalRotation3 {
    std::array<float, 9> values{
        1.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 1.0F,
    };

    float operator()(std::size_t row, std::size_t column) const noexcept {
        return values[row * 3U + column];
    }
};

// 复现 PanoRenderer 的正式全局矩阵链：
//   A = DirectionLock * EisAndHorizontal
//   M = (C^T * A * C)^T
//   B = Ry(-pi/2)，其中 cos(pi/2) 保留产品 float 常量
//   result = user_rotation * M * B
// 其中 C = [[0,0,1],[0,-1,0],[1,0,0]]。两个 DjiEisMatrix4 虽以
// 列主序保存，但会先按其数学行列值读取；返回值始终是明确的行主序。
// B 是 MLTEisCylinderNode/FisheyeToCylinderEisPipeline 无条件传入后置
// sphereRotate 的固定 cylinder 坐标基，不是用户 Euler，也不能放到 M 左侧。
Result<DjiEisGlobalRotation3> composeDjiOsmo360GlobalRotation(
    const DjiEisMatrix4& direction_lock,
    const DjiEisMatrix4& eis_and_horizontal,
    const DjiEisGlobalRotation3& user_rotation = {});

// 把本地增稳器或研究 Runtime Host 算好的 double row-major
// (C^T*(D*E)*C)^T 收窄为正式 renderer 的 float 矩阵，再按产品顺序组成
// user_rotation * studio_view * Ry(-pi/2)。
Result<DjiEisGlobalRotation3> makeDjiOsmo360GlobalRotation(
    const DjiEisRuntimeFrameMatrices& runtime,
    const DjiEisGlobalRotation3& user_rotation = {});

// 条件 16UI 实验路径：使用 DJI Studio 1.1.45 的
// rectEisCylinderRotate16UISamplingShader 规则，对 uint16 全景做后置旋转。
//
// 约定与产品保持一致：
// - output_width/output_height 为 0 时沿用输入尺寸；8K 画面按输出行并行；
// - 像素中心、纵向 Metal 光栅方向、非 2:1 输出的纵向 aspect 修正均保留；
// - 经球面反算得到的 UV 必须在 [0,1] 内，双线性四邻域分别 clamp，水平方向
//   不在采样阶段 wrap；越界像素输出 (0,0,0,65535)；
// - 直接读取和写回 uint16 UNORM，不经过 8 位中间图，因此保留 10/12/16 位
//   低位。矩阵必须是有限且非退化的行主序 3x3 旋转。
Result<Rgba16Image> renderDjiOsmo360GlobalRotationRgba16(
    ConstRgba16ImageView input,
    const DjiEisGlobalRotation3& row_major_rotation,
    std::size_t output_width = 0U,
    std::size_t output_height = 0U);

// ordinary Main10 的正式数值格式：输入、输出都是 RGBA16Float。纹理采样先
// 返回 half4，fragment 只把该 half-exact 颜色提升为 float32 后原样返回；因此
// 最终 attachment 不再发生可区分的二次舍入。当前 CPU 实现锁定的是 sampler
// 的 half 结果，不把它误写成 attachment 的 RNE 证据。坐标、矩阵和并行分块
// 与上面的 16UI oracle 共用，但不会执行 uint16 UNORM 的 `/65535` 归一化或
// 整数写回。
Result<Rgba16FloatImage> renderDjiOsmo360GlobalRotationRgba16Float(
    ConstRgba16FloatImageView input,
    const DjiEisGlobalRotation3& row_major_rotation,
    std::size_t output_width = 0U,
    std::size_t output_height = 0U);

}  // namespace panostitchkit
