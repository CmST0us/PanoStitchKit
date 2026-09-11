#include "pano/recipes/studio1211/quaternion_slerp.hpp"

#include <algorithm>
#include <cmath>

namespace pano::recipes::studio1211 {
namespace {

constexpr double kQuaternionEpsilon = 1.0e-15;

// **自带归一化，不用 `Quaternion::normalized()`。**
//
// 两者都合法，但不逐位相同：Core 那个算的是 `x / magnitude`（一次舍入），旧实现
// 算的是 `x * (1.0 / length)`（两次）。退化时的阈值也不同——Core 只在 magnitude
// 恰为零时退回单位元，旧实现的门槛是 1e-15，还额外挡住非有限值。
//
// 这个函数的职责是**复现**，所以归一化也要照搬。想要"更好"的那一版时应该调用
// Core 的，而不是把这里改宽。
Quaternion normalizedDjiCompatible(const Quaternion& q) noexcept {
    const double length = q.norm();
    if (!(length > kQuaternionEpsilon) || !std::isfinite(length)) {
        return Quaternion{0.0, 0.0, 0.0, 1.0};
    }
    const double scale = 1.0 / length;
    return Quaternion{q.x * scale, q.y * scale, q.z * scale, q.w * scale};
}

}  // namespace

Quaternion slerpDjiCompatible(const Quaternion& a, const Quaternion& b,
                              double t) noexcept {
    Quaternion first = normalizedDjiCompatible(a);
    Quaternion second = normalizedDjiCompatible(b);

    // 点积在 double 上算，但立刻落到 float——后面的 acos / sin 全在 float 上，
    // 这一步的精度决定了分支判断与角度。
    float cosine = static_cast<float>(first.x * second.x + first.y * second.y +
                                      first.z * second.z + first.w * second.w);
    if (cosine < 0.0F) {
        second = {-second.x, -second.y, -second.z, -second.w};
        cosine = -cosine;
    }
    cosine = std::min(cosine, 1.0F);

    float firstWeight = 0.0F;
    float secondWeight = 0.0F;
    const float interpolation = static_cast<float>(t);
    if (cosine > 0.999999F) {
        firstWeight = 1.0F - interpolation;
        secondWeight = interpolation;
    } else {
        const float angle = std::acos(cosine);
        const float inverseSine = 1.0F / std::sin(angle);
        firstWeight = std::sin((1.0F - interpolation) * angle) * inverseSine;
        secondWeight = std::sin(interpolation * angle) * inverseSine;
    }

    const Quaternion result{first.x * firstWeight + second.x * secondWeight,
                      first.y * firstWeight + second.y * secondWeight,
                      first.z * firstWeight + second.z * secondWeight,
                      first.w * firstWeight + second.w * secondWeight};
    return normalizedDjiCompatible(result);
}

Quaternion normalizedForDjiViewHold(const Quaternion& q) noexcept {
    return normalizedDjiCompatible(q);
}

Quaternion inverseForDjiViewHold(const Quaternion& q) noexcept {
    const double lengthSquared = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (!(lengthSquared > kQuaternionEpsilon) || !std::isfinite(lengthSquared)) {
        return Quaternion{0.0, 0.0, 0.0, 1.0};
    }
    const Quaternion c = q.conjugate();
    const double scale = 1.0 / lengthSquared;
    return Quaternion{c.x * scale, c.y * scale, c.z * scale, c.w * scale};
}


Quaternion quaternionFromRotationMatrix(const Matrix3& matrix) noexcept {
    Quaternion output;
    const double trace = matrix.rows[0][0] + matrix.rows[1][1] + matrix.rows[2][2];
    if (trace > 0.0) {
        const double scale = std::sqrt(trace + 1.0) * 2.0;
        output.w = 0.25 * scale;
        output.x = (matrix.rows[2][1] - matrix.rows[1][2]) / scale;
        output.y = (matrix.rows[0][2] - matrix.rows[2][0]) / scale;
        output.z = (matrix.rows[1][0] - matrix.rows[0][1]) / scale;
    } else if (matrix.rows[0][0] > matrix.rows[1][1] &&
               matrix.rows[0][0] > matrix.rows[2][2]) {
        const double scale =
            std::sqrt(1.0 + matrix.rows[0][0] - matrix.rows[1][1] -
                      matrix.rows[2][2]) *
            2.0;
        output.w = (matrix.rows[2][1] - matrix.rows[1][2]) / scale;
        output.x = 0.25 * scale;
        output.y = (matrix.rows[0][1] + matrix.rows[1][0]) / scale;
        output.z = (matrix.rows[0][2] + matrix.rows[2][0]) / scale;
    } else if (matrix.rows[1][1] > matrix.rows[2][2]) {
        const double scale =
            std::sqrt(1.0 + matrix.rows[1][1] - matrix.rows[0][0] -
                      matrix.rows[2][2]) *
            2.0;
        output.w = (matrix.rows[0][2] - matrix.rows[2][0]) / scale;
        output.x = (matrix.rows[0][1] + matrix.rows[1][0]) / scale;
        output.y = 0.25 * scale;
        output.z = (matrix.rows[1][2] + matrix.rows[2][1]) / scale;
    } else {
        const double scale =
            std::sqrt(1.0 + matrix.rows[2][2] - matrix.rows[0][0] -
                      matrix.rows[1][1]) *
            2.0;
        output.w = (matrix.rows[1][0] - matrix.rows[0][1]) / scale;
        output.x = (matrix.rows[0][2] + matrix.rows[2][0]) / scale;
        output.y = (matrix.rows[1][2] + matrix.rows[2][1]) / scale;
        output.z = 0.25 * scale;
    }
    return normalizedForDjiViewHold(output);
}


Matrix3 rotationMatrixDjiCompatible(const Quaternion& input) noexcept {
    const Quaternion q = normalizedForDjiViewHold(input);
    const double xx = q.x * q.x;
    const double yy = q.y * q.y;
    const double zz = q.z * q.z;
    const double xy = q.x * q.y;
    const double xz = q.x * q.z;
    const double yz = q.y * q.z;
    const double wx = q.w * q.x;
    const double wy = q.w * q.y;
    const double wz = q.w * q.z;

    Matrix3 matrix;
    // 对角线的 `1 - 2a - 2b` 不能合成 `1 - 2(a + b)`，见头文件。
    matrix.rows[0][0] = 1.0 - 2.0 * yy - 2.0 * zz;
    matrix.rows[0][1] = 2.0 * xy - 2.0 * wz;
    matrix.rows[0][2] = 2.0 * xz + 2.0 * wy;
    matrix.rows[1][0] = 2.0 * xy + 2.0 * wz;
    matrix.rows[1][1] = 1.0 - 2.0 * xx - 2.0 * zz;
    matrix.rows[1][2] = 2.0 * yz - 2.0 * wx;
    matrix.rows[2][0] = 2.0 * xz - 2.0 * wy;
    matrix.rows[2][1] = 2.0 * yz + 2.0 * wx;
    matrix.rows[2][2] = 1.0 - 2.0 * xx - 2.0 * yy;
    return matrix;
}

Vector3 rotateDjiCompatible(const Quaternion& q, const Vector3& v) noexcept {
    return rotationMatrixDjiCompatible(q).apply(v);
}

}  // namespace pano::recipes::studio1211
