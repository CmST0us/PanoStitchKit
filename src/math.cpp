#include "panostitchkit/math.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace panostitchkit {
namespace {

constexpr double kQuaternionEpsilon = 1.0e-15;

}  // namespace

double dot(const Quaternion& a, const Quaternion& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

double norm(const Quaternion& q) noexcept {
    return std::sqrt(dot(q, q));
}

Quaternion normalized(const Quaternion& q) noexcept {
    const double length = norm(q);
    if (!(length > kQuaternionEpsilon) || !std::isfinite(length)) {
        return {};
    }
    const double scale = 1.0 / length;
    return {q.x * scale, q.y * scale, q.z * scale, q.w * scale};
}

Quaternion conjugate(const Quaternion& q) noexcept {
    return {-q.x, -q.y, -q.z, q.w};
}

Quaternion inverse(const Quaternion& q) noexcept {
    const double length_squared = dot(q, q);
    if (!(length_squared > kQuaternionEpsilon) ||
        !std::isfinite(length_squared)) {
        return {};
    }
    const Quaternion c = conjugate(q);
    const double scale = 1.0 / length_squared;
    return {c.x * scale, c.y * scale, c.z * scale, c.w * scale};
}

Quaternion multiply(const Quaternion& a, const Quaternion& b) noexcept {
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    };
}

Quaternion slerpDjiCompatible(const Quaternion& a,
                              const Quaternion& b,
                              double t) noexcept {
    Quaternion first = normalized(a);
    Quaternion second = normalized(b);

    float cosine = static_cast<float>(dot(first, second));
    if (cosine < 0.0F) {
        second = {-second.x, -second.y, -second.z, -second.w};
        cosine = -cosine;
    }
    cosine = std::min(cosine, 1.0F);

    float first_weight = 0.0F;
    float second_weight = 0.0F;
    const float interpolation = static_cast<float>(t);
    if (cosine > 0.999999F) {
        first_weight = 1.0F - interpolation;
        second_weight = interpolation;
    } else {
        const float angle = std::acos(cosine);
        const float inverse_sine = 1.0F / std::sin(angle);
        first_weight = std::sin((1.0F - interpolation) * angle) * inverse_sine;
        second_weight = std::sin(interpolation * angle) * inverse_sine;
    }

    return normalized({
        first.x * first_weight + second.x * second_weight,
        first.y * first_weight + second.y * second_weight,
        first.z * first_weight + second.z * second_weight,
        first.w * first_weight + second.w * second_weight,
    });
}

Mat3 rotationMatrixColumnMajor(const Quaternion& input) noexcept {
    const Quaternion q = normalized(input);
    const double xx = q.x * q.x;
    const double yy = q.y * q.y;
    const double zz = q.z * q.z;
    const double xy = q.x * q.y;
    const double xz = q.x * q.z;
    const double yz = q.y * q.z;
    const double wx = q.w * q.x;
    const double wy = q.w * q.y;
    const double wz = q.w * q.z;

    Mat3 matrix;
    matrix.values = {
        1.0 - 2.0 * yy - 2.0 * zz,
        2.0 * xy + 2.0 * wz,
        2.0 * xz - 2.0 * wy,

        2.0 * xy - 2.0 * wz,
        1.0 - 2.0 * xx - 2.0 * zz,
        2.0 * yz + 2.0 * wx,

        2.0 * xz + 2.0 * wy,
        2.0 * yz - 2.0 * wx,
        1.0 - 2.0 * xx - 2.0 * yy,
    };
    return matrix;
}

Vec3 rotate(const Quaternion& q, const Vec3& v) noexcept {
    const Mat3 matrix = rotationMatrixColumnMajor(q);
    return transform(matrix, v);
}

Vec3 transform(const Mat3& matrix, const Vec3& v) noexcept {
    return {
        matrix(0, 0) * v.x + matrix(0, 1) * v.y + matrix(0, 2) * v.z,
        matrix(1, 0) * v.x + matrix(1, 1) * v.y + matrix(1, 2) * v.z,
        matrix(2, 0) * v.x + matrix(2, 1) * v.y + matrix(2, 2) * v.z,
    };
}

Quaternion quaternionFromRotationMatrix(const Mat3& matrix) noexcept {
    Quaternion output;
    const double trace = matrix(0, 0) + matrix(1, 1) + matrix(2, 2);
    if (trace > 0.0) {
        const double scale = std::sqrt(trace + 1.0) * 2.0;
        output.w = 0.25 * scale;
        output.x = (matrix(2, 1) - matrix(1, 2)) / scale;
        output.y = (matrix(0, 2) - matrix(2, 0)) / scale;
        output.z = (matrix(1, 0) - matrix(0, 1)) / scale;
    } else if (matrix(0, 0) > matrix(1, 1) &&
               matrix(0, 0) > matrix(2, 2)) {
        const double scale =
            std::sqrt(1.0 + matrix(0, 0) - matrix(1, 1) - matrix(2, 2)) * 2.0;
        output.w = (matrix(2, 1) - matrix(1, 2)) / scale;
        output.x = 0.25 * scale;
        output.y = (matrix(0, 1) + matrix(1, 0)) / scale;
        output.z = (matrix(0, 2) + matrix(2, 0)) / scale;
    } else if (matrix(1, 1) > matrix(2, 2)) {
        const double scale =
            std::sqrt(1.0 + matrix(1, 1) - matrix(0, 0) - matrix(2, 2)) * 2.0;
        output.w = (matrix(0, 2) - matrix(2, 0)) / scale;
        output.x = (matrix(0, 1) + matrix(1, 0)) / scale;
        output.y = 0.25 * scale;
        output.z = (matrix(1, 2) + matrix(2, 1)) / scale;
    } else {
        const double scale =
            std::sqrt(1.0 + matrix(2, 2) - matrix(0, 0) - matrix(1, 1)) * 2.0;
        output.w = (matrix(1, 0) - matrix(0, 1)) / scale;
        output.x = (matrix(0, 2) + matrix(2, 0)) / scale;
        output.y = (matrix(1, 2) + matrix(2, 1)) / scale;
        output.z = 0.25 * scale;
    }
    return normalized(output);
}

Mat3 djiExtrinsicRotation(double pitch_degrees,
                          double yaw_degrees,
                          double roll_degrees) noexcept {
    constexpr double kDegreesToRadians =
        3.14159265358979323846264338327950288 / 180.0;
    const double pitch = pitch_degrees * kDegreesToRadians;
    const double yaw = yaw_degrees * kDegreesToRadians;
    const double roll = roll_degrees * kDegreesToRadians;
    const double cp = std::cos(pitch);
    const double sp = std::sin(pitch);
    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);
    const double cr = std::cos(roll);
    const double sr = std::sin(roll);

    Mat3 output;
    auto set = [&](int row, int column, double value) {
        output.values[static_cast<std::size_t>(row + 3 * column)] = value;
    };
    set(0, 0, cy * cr);
    set(0, 1, sy * sp - cy * sr * cp);
    set(0, 2, cy * sr * sp + sy * cp);
    set(1, 0, sr);
    set(1, 1, cr * cp);
    set(1, 2, -cr * sp);
    set(2, 0, -sy * cr);
    set(2, 1, sy * sr * cp + cy * sp);
    set(2, 2, -sy * sr * sp + cy * cp);
    return output;
}

Quaternion djiExtrinsicQuaternion(double pitch_degrees,
                                  double yaw_degrees,
                                  double roll_degrees) noexcept {
    return quaternionFromRotationMatrix(
        djiExtrinsicRotation(pitch_degrees, yaw_degrees, roll_degrees));
}

Quaternion viewHoldCorrection(const Quaternion& reference_camera_to_world,
                              const Quaternion& current_camera_to_world) noexcept {
    return normalized(multiply(inverse(reference_camera_to_world),
                               current_camera_to_world));
}

}  // namespace panostitchkit
