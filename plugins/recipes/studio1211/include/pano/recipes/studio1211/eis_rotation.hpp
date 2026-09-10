#pragma once

// EIS 姿态矩阵运算。
//
// 全程使用原生 double，不经过 float 收窄。运算顺序、fma 位置与零的符号
// 都是数值契约：增稳的输出是每一帧的全景朝向，最低位的差异会在长序列上
// 累积成可见的缓慢漂移，而不是某一帧的明显错误。
//
// 特别地：`fma(-a, b, -c)` 与 `-fma(a, b, c)` 在零的符号上可能不同，
// 因此下面保留前者的写法，不做代数化简。

#include <array>
#include <vector>

#include "pano/core/math.hpp"
#include "pano/core/result.hpp"

namespace pano::recipes::studio1211 {

// 行主序 3×3。
// 上传给 GPU 的 4×4 变换。**列主序** float，与 EisRotation3d 的行主序
// double 不同——两者服务于不同的消费者，混用会得到转置的结果。
struct EisMatrix4 {
    std::array<float, 16> values{};

    float operator()(int row, int column) const noexcept {
        return values[static_cast<std::size_t>(row + 4 * column)];
    }
};

struct EisRotation3d {
    std::array<double, 9> values{{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    }};

    double operator()(int row, int column) const noexcept {
        return values[static_cast<std::size_t>(row * 3 + column)];
    }
};

// 保留参考实现的 middle product → fma(0) → fma(2) 顺序。
EisRotation3d multiplyEisRotations(const EisRotation3d& first,
                                   const EisRotation3d& second) noexcept;

// 求逆用伴随矩阵除以行列式，**不能**用旋转矩阵的转置替换——参考实现如此，
// 而且输入不保证是正交的。非有限、奇异或溢出时返回错误。
Result<EisRotation3d> invertEisRotation(const EisRotation3d& input);

// 保留四元数转矩阵的原生 double 运算顺序与数组方向。不归一化输入。
EisRotation3d quaternionToEisRotation3d(const Quaternion& input) noexcept;

// Ry(yaw) * (Rz(roll) * Rx(pitch))。保留每一次乘法与其中的零项，
// 不能用化简后的 Euler 展开式替换。
EisRotation3d threeAxisEisRotation(double pitchRadians, double yawRadians,
                                   double rollRadians) noexcept;

// 六个全局校准字段。这些值必须由已验证的初始化映射提供；
// 默认的单位值只是结构初值，不代表已经完成真实相机标定。
struct EisFineTuningParameters {
    EisRotation3d rotation0090;
    EisRotation3d rotation0120;
    EisRotation3d rotation0760;
    EisRotation3d rotation07a8;
    Quaternion quaternion0810{};
    Quaternion quaternion0850{};
};

// 缺省方向：读取所给融合姿态组的**最后一项**，保留双参考轴的 float 长度
// 比较——比较在 float 上做，用 double 比较会在两轴接近时选到另一根。
// 普通全景传入 frame0 的姿态组，后续帧重复使用这个方向；
// 本接口不是有状态的 DirectionLock。
Result<EisRotation3d> buildEisDefaultDirection(
    const std::vector<Quaternion>& anchorAttitudes,
    bool product53_0_0 = false);

// 完整的矩阵微调阶段，保留每一次乘法与求逆，不做代数约分。
Result<EisRotation3d> fineTuneEisRotation(
    const EisRotation3d& input, const EisFineTuningParameters& parameters);

// VideoMode=0 的采样后矩阵链。不含其他 VideoMode，也不是完整增稳入口。
Result<EisRotation3d> composeEisAndHorizontalRotation(
    const Quaternion& sampledAttitude,
    const EisFineTuningParameters& parameters);

// 从工厂标定重建 EIS 全局校准的六个字段。
//
// 两个机型的判据读的是**不同字段**：10.2.0 用相机-IMU 标定的布尔位，
// 10.1.0 用两颗镜头的标定温度是否 >=1。这不是可以统一的重复。
Result<EisFineTuningParameters> makeOq101EisFineTuning(
    const struct DualLensCalibration& calibration);
Result<EisFineTuningParameters> makeOq102EisFineTuning(
    const struct DualLensCalibration& calibration);

}  // namespace pano::recipes::studio1211
