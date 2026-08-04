#pragma once

#include <array>

namespace panostitchkit {

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct Quaternion {
    // SDK 顺序；解析 DJI DNG 元数据时会从 wxyz 转换过来。
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
};

struct Mat3 {
    // 列主序：values[row + 3 * column]，与 DJI Studio Metal EIS 路径一致。
    std::array<double, 9> values{};

    double operator()(int row, int column) const {
        return values[static_cast<std::size_t>(row + 3 * column)];
    }
};

double dot(const Quaternion& a, const Quaternion& b) noexcept;
double norm(const Quaternion& q) noexcept;
Quaternion normalized(const Quaternion& q) noexcept;
Quaternion conjugate(const Quaternion& q) noexcept;
Quaternion inverse(const Quaternion& q) noexcept;
Quaternion multiply(const Quaternion& a, const Quaternion& b) noexcept;

// 复现已观察到的 Studio 插值：最短弧、0.999999 线性阈值、float 权重和归一化。
Quaternion slerpDjiCompatible(const Quaternion& a,
                              const Quaternion& b,
                              double t) noexcept;

Mat3 rotationMatrixColumnMajor(const Quaternion& q) noexcept;
Vec3 rotate(const Quaternion& q, const Vec3& v) noexcept;
Vec3 transform(const Mat3& matrix, const Vec3& v) noexcept;
Quaternion quaternionFromRotationMatrix(const Mat3& matrix) noexcept;

// DJI ExtrinsicType=0 路径把角度转为弧度并计算
// Ry(yaw) * Rz(roll) * Rx(pitch)；DNG innate 元数据选择该路径。
Mat3 djiExtrinsicRotation(double pitch_degrees,
                          double yaw_degrees,
                          double roll_degrees) noexcept;
Quaternion djiExtrinsicQuaternion(double pitch_degrees,
                                  double yaw_degrees,
                                  double roll_degrees) noexcept;

// 两个参数都把相机坐标映射到世界坐标。返回旋转把当前相机射线映射到参考相机
// 视图，是全景方向锁定的核心变换。
Quaternion viewHoldCorrection(const Quaternion& reference_camera_to_world,
                              const Quaternion& current_camera_to_world) noexcept;

}  // namespace panostitchkit
