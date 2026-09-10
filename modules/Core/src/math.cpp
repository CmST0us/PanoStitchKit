#include "pano/core/math.hpp"

#include <sstream>

namespace pano {

bool Vector2::nearlyEquals(const Vector2& other, double tolerance) const
    noexcept {
    return std::abs(x - other.x) <= tolerance &&
        std::abs(y - other.y) <= tolerance;
}

Vector3 Vector3::normalized() const noexcept {
    const double magnitude = length();
    if (magnitude == 0.0) return Vector3{};
    return Vector3{x / magnitude, y / magnitude, z / magnitude};
}

bool Vector3::nearlyEquals(const Vector3& other, double tolerance) const
    noexcept {
    return std::abs(x - other.x) <= tolerance &&
        std::abs(y - other.y) <= tolerance &&
        std::abs(z - other.z) <= tolerance;
}

std::string Vector3::describe() const {
    std::ostringstream out;
    out << '(' << x << ", " << y << ", " << z << ')';
    return out.str();
}

Matrix3 Matrix3::transposed() const noexcept {
    Matrix3 result;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            result.rows[row][column] = rows[column][row];
        }
    }
    return result;
}

Matrix3 Matrix3::multiplied(const Matrix3& inner) const noexcept {
    Matrix3 result;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (std::size_t k = 0; k < 3; ++k) {
                sum += rows[row][k] * inner.rows[k][column];
            }
            result.rows[row][column] = sum;
        }
    }
    return result;
}

bool Matrix3::nearlyEquals(const Matrix3& other, double tolerance) const
    noexcept {
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            if (std::abs(rows[row][column] - other.rows[row][column]) >
                tolerance) {
                return false;
            }
        }
    }
    return true;
}

Quaternion Quaternion::fromAxisAngle(const Vector3& axis,
                                     Radians angle) noexcept {
    const Vector3 unit = axis.normalized();
    const double half = angle.value() * 0.5;
    const double sine = std::sin(half);
    return Quaternion{unit.x * sine, unit.y * sine, unit.z * sine,
                      std::cos(half)};
}

Quaternion Quaternion::normalized() const noexcept {
    const double magnitude = norm();
    if (magnitude == 0.0) return Quaternion::identity();
    return Quaternion{x / magnitude, y / magnitude, z / magnitude,
                      w / magnitude};
}

Matrix3 Quaternion::toMatrix() const noexcept {
    const double xx = x * x;
    const double yy = y * y;
    const double zz = z * z;
    const double xy = x * y;
    const double xz = x * z;
    const double yz = y * z;
    const double wx = w * x;
    const double wy = w * y;
    const double wz = w * z;

    Matrix3 result;
    result.rows[0][0] = 1.0 - 2.0 * (yy + zz);
    result.rows[0][1] = 2.0 * (xy - wz);
    result.rows[0][2] = 2.0 * (xz + wy);
    result.rows[1][0] = 2.0 * (xy + wz);
    result.rows[1][1] = 1.0 - 2.0 * (xx + zz);
    result.rows[1][2] = 2.0 * (yz - wx);
    result.rows[2][0] = 2.0 * (xz - wy);
    result.rows[2][1] = 2.0 * (yz + wx);
    result.rows[2][2] = 1.0 - 2.0 * (xx + yy);
    return result;
}

Vector3 Quaternion::rotate(const Vector3& v) const noexcept {
    return toMatrix().apply(v);
}

Quaternion Quaternion::multiplied(const Quaternion& inner) const noexcept {
    return Quaternion{
        w * inner.x + x * inner.w + y * inner.z - z * inner.y,
        w * inner.y - x * inner.z + y * inner.w + z * inner.x,
        w * inner.z + x * inner.y - y * inner.x + z * inner.w,
        w * inner.w - x * inner.x - y * inner.y - z * inner.z};
}

bool Quaternion::nearlyEquals(const Quaternion& other, double tolerance) const
    noexcept {
    return std::abs(x - other.x) <= tolerance &&
        std::abs(y - other.y) <= tolerance &&
        std::abs(z - other.z) <= tolerance &&
        std::abs(w - other.w) <= tolerance;
}

std::string Quaternion::describe() const {
    std::ostringstream out;
    out << "(x=" << x << ", y=" << y << ", z=" << z << ", w=" << w << ')';
    return out.str();
}

}  // namespace pano
