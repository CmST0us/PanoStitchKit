#pragma once

#include <array>
#include <vector>

#include "panostitchkit/math.hpp"
#include "panostitchkit/status.hpp"

namespace panostitchkit {

struct PanoramaCalibration;

// EIS 原生 double 行主序矩阵；不经过 DjiEisMatrix4 的 float 收窄。
// 本模块不加载 DJI runtime，也不需要其模型、应用包或 bundle。
struct DjiEisRotation3d {
    std::array<double, 9> values{{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    }};

    double operator()(int row, int column) const noexcept {
        return values[static_cast<std::size_t>(row * 3 + column)];
    }
};

// 1.1.45 arm64 rotationMul 的 middle product -> FMA(0) -> FMA(2)。
DjiEisRotation3d multiplyDjiEisRotations(
    const DjiEisRotation3d& first,
    const DjiEisRotation3d& second) noexcept;

// 产品 rotationInv 是伴随矩阵/行列式，不能以旋转转置替换。
// 非有限、奇异或计算溢出的矩阵返回错误。
Result<DjiEisRotation3d> invertDjiEisRotation(
    const DjiEisRotation3d& input);

// 保留 quaternionToRotation 的原生 double 运算顺序及数组方向。
// 不归一化输入；输出按原生连续数组解释为行主序。
DjiEisRotation3d djiEisQuaternionToRotation3d(
    const Quaternion& input) noexcept;

// three_axis_rotation 的弧度入口，保留 Ry(yaw)*(Rz(roll)*Rx(pitch))
// 的每次乘法及零项。不能以化简后的 Euler 展开式替换。
DjiEisRotation3d djiEisThreeAxisRotation(
    double pitch_radians, double yaw_radians, double roll_radians) noexcept;

// EisGetMatrixForDirection 的缺省方向算法：读取所给融合姿态组最后一项，
// 保留双参考轴的 float 长度比较。普通全景必须传入 frame0 的姿态组，
// 后续帧重复使用这个 D；本接口不是有状态 DirectionLock。
// product_53_0_0 为 true 时第二参考轴改为 +Y 且强制选择该轴。
Result<DjiEisRotation3d> buildDjiEisDefaultDirection(
    const std::vector<Quaternion>& anchor_attitudes,
    bool product_53_0_0 = false);

// getFineTonedRotation 实际读取的六个校准状态字段。字段名以原始偏移
// 标识；OQ101 工厂标定由下方已验证的初始化函数映射到这些字段。
// 这些值必须由已验证的初始化映射提供；默认单位值只是结构初值，
// 不能据此声称已经完成真实相机标定或完整 EIS。
struct DjiEisFineTuningParameters {
    DjiEisRotation3d rotation_0090;
    DjiEisRotation3d rotation_0120;
    DjiEisRotation3d rotation_0760;
    DjiEisRotation3d rotation_07a8;
    Quaternion quaternion_0810{};
    Quaternion quaternion_0850{};
};

// 从 OQ101 工厂标定重建 EisInit 的六个全局校准字段（ExtrinsicType=0）。
// 使用 master 的 Euler 外参；10.1.0 特例按两颗镜头的标定温度 >=1
// 决定是否使用相机-IMU 四元数，不读取通用 camera_imu_calibration_enabled。
Result<DjiEisFineTuningParameters> makeDjiOq101EisFineTuning(
    const PanoramaCalibration& calibration);

// Studio 1.2.11 product 10.2.0 uses both camera-IMU enable flags.
Result<DjiEisFineTuningParameters> makeDjiOq102EisFineTuning(
    const PanoramaCalibration& calibration);

// 翻译 getFineTonedRotation 的完整矩阵阶段，保留每次乘法和求逆；
// 不做代数约分。input 是 getQuaternionForEisAndHorizontal 采样后的
// quaternionToRotation 输出；本函数不负责该上游采样或 EisInit。
Result<DjiEisRotation3d> fineTuneDjiEisRotation(
    const DjiEisRotation3d& input,
    const DjiEisFineTuningParameters& parameters);

// 翻译普通 VideoMode=0 的 getMatrixForEisAndHorizontal 采样后矩阵链。
// 不含其他 VideoMode（特别是 mode=4 的首帧缓存），也不是完整增稳入口。
Result<DjiEisRotation3d> composeDjiEisAndHorizontalRotation(
    const Quaternion& sampled_attitude,
    const DjiEisFineTuningParameters& parameters);

}  // namespace panostitchkit
