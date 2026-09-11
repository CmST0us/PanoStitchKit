#pragma once

// DJI 元数据里四元数的归一化约定。
//
// **与 `Quaternion::normalized()` 不逐位相同**，而且差别不止最后一位：
//
//   * 算式不同：这里是 `x * (1.0 / length)`（两次舍入），Core 是 `x / magnitude`
//     （一次）。实测 20 万组随机四元数里约 62% 逐位不同。
//   * **退化时的结果完全不同**：长度不超过 1e-15 或非有限时这里返回单位四元数；
//     Core 只在长度**恰为零**时返回单位四元数，长度是 1e-16 时它照除不误，
//     得到的是一个绕 X 轴 180° 的旋转。畸形元数据上这不是末位差异，是朝向反了。
//
// 出厂标定与 IMU 外参都必须走这条：它们的取值最终进入 ViewHold 与 EIS，
// 而那两条链上的每一步都按 DJI 的约定复刻。
//
// studio1211 配方里有一份等价实现（`normalizedForDjiViewHold`）。两份没有合并，
// 因为配方不依赖相机插件、相机插件也不依赖配方；合并就得把这段数值约定抬进
// Core，而 Core 是中立的，不该带任何厂商的舍入习惯。改动其中一份时**两边都要改**。

#include <cmath>

#include "pano/core/math.hpp"

namespace pano::cameras::dji {

inline Quaternion normalizedDjiCompatible(const Quaternion& q) noexcept {
    const double length =
        std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (!(length > 1.0e-15) || !std::isfinite(length)) {
        return Quaternion::identity();
    }
    const double scale = 1.0 / length;
    return Quaternion{q.x * scale, q.y * scale, q.z * scale, q.w * scale};
}

}  // namespace pano::cameras::dji
