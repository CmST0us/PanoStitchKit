#pragma once

// EIS 运行时的两件事：**采样姿态**与**合成 Studio 视图矩阵**。
//
// 它们都不碰容器——时序与姿态由调用方先取出来（`EisSamplingFacts`），与 ViewHold
// 构造那次立的规矩一致。
//
// ## 两处数值顺序是契约，不是风格
//
//   * 合成视图矩阵时，`D * E` 先**收窄到 float** 再用 FMA 相乘；外面那两次乘以
//     基变换矩阵却是 double、从 +0 逐项累加。混用一种精度会在最低位上分叉，而
//     那个矩阵直接喂给 GPU 的 dispatch 参数。
//   * 采样位置的算式里，行时间在 **float** 上连乘三次、曝光在 double 上算、
//     周期与相位是整数除法。把它们统一成 double 会改变落到哪一对姿态之间。

#include <cstddef>
#include <cstdint>
#include <vector>

#include "pano/core/math.hpp"
#include "pano/core/result.hpp"
#include "pano/recipes/studio1211/eis_rotation.hpp"

namespace pano::recipes::studio1211 {

// 行主序的 double 3×3。与 `EisRotation3d` 分开是因为它是**交给 GPU 的那一份**：
// 已经做完基变换与转置，不再参与后续的旋转合成。
struct EisRuntimeMatrix3 {
    std::array<double, 9> rowMajor{{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    }};

    double operator()(int row, int column) const noexcept {
        return rowMajor[static_cast<std::size_t>(row * 3 + column)];
    }
};

// `(C^T · (D·E) · C)^T`，其中 `C = [[0,0,1],[0,-1,0],[1,0,0]]`。
//
// 末尾那次转置来自 wrapper：它把行主序的连续值原样当作 GPU 的**列**去解释。
// 去掉它不会报错，画面会绕着另一个轴转。
EisRuntimeMatrix3 composeStudioViewMatrix(const EisRotation3d& direction,
                                          const EisRotation3d& eis) noexcept;

// 采样一帧姿态所需的时序事实。调用方从元数据里取出来。
struct EisSamplingFacts {
    // 1..1000000 Hz。
    std::uint32_t imuSamplingRate = 0;
    // 已经过产品修正的 ITD。
    std::int32_t itdValue = 0;
    std::uint32_t lroValue = 0;
    std::uint32_t sensorHeight = 0;
    // 曝光时长的有理数表示，分母必须为正。
    std::int32_t exposureNumerator = 0;
    std::int32_t exposureDenominator = 0;
    // 0..7 的相位。
    std::uint32_t vsyncPosition = 0;
};

// 这条链对传感器尺寸有**硬要求**：必须是 3840×3840。
//
// 不是"建议值"——行时间的算式里写死了 959/1920 这个比例，换一个传感器尺寸算出的
// 采样位置没有意义。所以这里拒绝，而不是按比例缩放。
Status validateEisSamplingFacts(const EisSamplingFacts& facts,
                                std::uint32_t sensorWidth,
                                std::uint32_t sensorHeight);

// 在当前帧与上一帧的姿态序列之间取一个时刻。
//
// `previous` 为空时**复制当前组**——参考实现的 wrapper 就是这么做的，不是补零，
// 也不是把首个姿态向左延展。
Result<Quaternion> sampleOq101EisAttitude(
    const EisSamplingFacts& facts,
    const std::vector<Quaternion>& current,
    const std::vector<Quaternion>& previous);

}  // namespace pano::recipes::studio1211
