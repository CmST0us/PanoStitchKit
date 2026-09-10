#pragma once

// 数学基元。
//
// 约定写在这里而不是散落在注释里，因为它们是正确性的一部分：
//
//   - 矩阵按 row-major 存储；
//   - 四元数分量顺序为 x/y/z/w；
//   - 旋转单位为弧度；
//   - 变换是列向量的主动变换（把点搬到新位置），不是坐标系的被动重标。
//
// 这些选择本身没有对错，但一旦不一致，产生的错误是"看起来差不多但接缝
// 对不上"，比崩溃难查得多。

#include <cmath>
#include <cstddef>
#include <string>

namespace pano {

// 弧度。带单位的类型，避免把角度值当弧度传进去。
class Radians {
public:
    constexpr Radians() noexcept = default;
    constexpr explicit Radians(double value) noexcept : value_(value) {}

    constexpr double value() const noexcept { return value_; }
    static Radians fromDegrees(double degrees) noexcept {
        return Radians{degrees * (3.14159265358979323846 / 180.0)};
    }
    double degrees() const noexcept {
        return value_ * (180.0 / 3.14159265358979323846);
    }

    friend constexpr Radians operator+(Radians a, Radians b) noexcept {
        return Radians{a.value_ + b.value_};
    }
    friend constexpr Radians operator-(Radians a, Radians b) noexcept {
        return Radians{a.value_ - b.value_};
    }
    friend constexpr bool operator==(Radians, Radians) noexcept = default;

private:
    double value_ = 0.0;
};

struct Vector2 {
    double x = 0.0;
    double y = 0.0;

    double length() const noexcept { return std::hypot(x, y); }
    friend bool operator==(const Vector2&, const Vector2&) noexcept = default;
    bool nearlyEquals(const Vector2& other, double tolerance = 1e-12) const
        noexcept;
};

struct Vector3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    double dot(const Vector3& other) const noexcept {
        return x * other.x + y * other.y + z * other.z;
    }
    Vector3 cross(const Vector3& other) const noexcept {
        return Vector3{y * other.z - z * other.y, z * other.x - x * other.z,
                       x * other.y - y * other.x};
    }
    double length() const noexcept { return std::sqrt(dot(*this)); }
    Vector3 normalized() const noexcept;

    friend Vector3 operator+(const Vector3& a, const Vector3& b) noexcept {
        return Vector3{a.x + b.x, a.y + b.y, a.z + b.z};
    }
    friend Vector3 operator-(const Vector3& a, const Vector3& b) noexcept {
        return Vector3{a.x - b.x, a.y - b.y, a.z - b.z};
    }
    friend Vector3 operator*(const Vector3& v, double scale) noexcept {
        return Vector3{v.x * scale, v.y * scale, v.z * scale};
    }
    friend bool operator==(const Vector3&, const Vector3&) noexcept = default;

    bool nearlyEquals(const Vector3& other, double tolerance = 1e-12) const
        noexcept;
    std::string describe() const;
};

// 3×3 矩阵，**row-major**：m[row][column]，元素 (r, c) 位于 rows[r][c]。
struct Matrix3 {
    // rows[0] 是第一行，不是第一列。
    double rows[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

    static constexpr Matrix3 identity() noexcept { return Matrix3{}; }

    // 列向量的主动变换：result = M · v。
    Vector3 apply(const Vector3& v) const noexcept {
        return Vector3{
            rows[0][0] * v.x + rows[0][1] * v.y + rows[0][2] * v.z,
            rows[1][0] * v.x + rows[1][1] * v.y + rows[1][2] * v.z,
            rows[2][0] * v.x + rows[2][1] * v.y + rows[2][2] * v.z};
    }
    Matrix3 transposed() const noexcept;
    // 仅对正交矩阵成立；旋转矩阵的逆就是转置。
    Matrix3 multiplied(const Matrix3& inner) const noexcept;

    bool nearlyEquals(const Matrix3& other, double tolerance = 1e-12) const
        noexcept;
};

// 单位四元数，分量顺序 **x, y, z, w**。
//
// 这个顺序必须显式写出来：不同库的默认顺序不同，w 在前还是在后弄反了会
// 得到一个"几乎正确"的旋转，症状是画面缓慢漂移而不是立刻出错。
struct Quaternion {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;

    static constexpr Quaternion identity() noexcept { return Quaternion{}; }
    // 绕单位轴旋转指定角度。
    static Quaternion fromAxisAngle(const Vector3& axis, Radians angle) noexcept;

    double norm() const noexcept {
        return std::sqrt(x * x + y * y + z * z + w * w);
    }
    Quaternion normalized() const noexcept;
    // 单位四元数的共轭即逆。
    Quaternion conjugate() const noexcept { return Quaternion{-x, -y, -z, w}; }
    Matrix3 toMatrix() const noexcept;
    Vector3 rotate(const Vector3& v) const noexcept;
    // 先施加 inner，再施加本四元数。
    Quaternion multiplied(const Quaternion& inner) const noexcept;

    bool nearlyEquals(const Quaternion& other, double tolerance = 1e-12) const
        noexcept;
    std::string describe() const;
};

}  // namespace pano
