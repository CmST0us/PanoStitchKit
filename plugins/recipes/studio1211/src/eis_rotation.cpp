#include "pano/recipes/studio1211/eis_rotation.hpp"

#include "pano/recipes/studio1211/heading_math.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

// 只允许下面显式 std::fma 对应的融合；其余 fmul/fadd/fsub 保留各自舍入。
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace pano::recipes::studio1211 {
namespace {

bool finite(const EisRotation3d& matrix) noexcept {
    return std::all_of(matrix.values.begin(), matrix.values.end(),
                       [](double value) { return std::isfinite(value); });
}

Result<EisRotation3d> checked(EisRotation3d matrix) {
    if (!finite(matrix)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "EIS double 矩阵包含非有限值或运算溢出");
    }
    return matrix;
}

EisRotation3d calibrationBasis(
    const EisFineTuningParameters& parameters) noexcept {
    const auto inner = multiplyEisRotations(
        parameters.rotation0120, parameters.rotation0760);
    const auto middle = multiplyEisRotations(
        parameters.rotation0090, inner);
    return multiplyEisRotations(parameters.rotation07a8, middle);
}

std::array<double, 3> multiplyVector(
    const EisRotation3d& matrix, const std::array<double, 3>& vector) {
    std::array<double, 3> output{};
    for (int row = 0; row < 3; ++row) {
        const double middle = matrix(row, 1) * vector[1];
        const double head = std::fma(matrix(row, 0), vector[0], middle);
        output[static_cast<std::size_t>(row)] =
            std::fma(matrix(row, 2), vector[2], head);
    }
    return output;
}

Quaternion headingFromAxis(const std::array<double, 3>& axis) {
    // calculateAngle(x,z,0,1)，保留 FMA 对负零的行为。
    const double dot = std::fma(axis[0], 0.0, axis[2] * 1.0);
    const double cross = std::fma(axis[0], 1.0, -(0.0 * axis[2]));
    double angle = headingAtan2(cross, dot);
    // genQuaternion(0, angle, 0) 是旋转向量入口，并非 Euler 入口。
    const double norm = std::sqrt(std::fma(0.0, 0.0,
        std::fma(0.0, 0.0, angle * angle)));
    if (norm > 1.0e-9) angle /= norm;
    const double sine = headingHalfAngleSin(norm * 0.5);
    const double cosine = std::cos(norm * 0.5);
    // Camera -> Gimbal：(x,y,z,w) -> (z,x,y,w)。
    return {sine * 0.0, sine * 0.0, sine * angle, cosine};
}

}  // namespace

EisRotation3d multiplyEisRotations(
    const EisRotation3d& first,
    const EisRotation3d& second) noexcept {
    EisRotation3d output;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            const double middle = first(row, 1) * second(1, column);
            const double head = std::fma(first(row, 0), second(0, column),
                                         middle);
            output.values[static_cast<std::size_t>(row * 3 + column)] =
                std::fma(first(row, 2), second(2, column), head);
        }
    }
    return output;
}

Result<EisRotation3d> invertEisRotation(
    const EisRotation3d& input) {
    if (!finite(input)) return checked(input);
    const auto& m = input.values;
    // 0x1001782ac：包括 fnmul 的独立舍入与 fnmadd 的负乘积/负加数。
    // fnmadd 必须用 fma(-a,b,-c)，而非 -fma(a,b,c)：二者的零符号可不同。
    const double c20 = std::fma(m[3], m[7], -(m[4] * m[6]));
    const double negativeGb = -(m[6] * m[1]);
    const double ahMinusGb = std::fma(m[0], m[7], negativeGb);
    const double c21 = std::fma(-m[0], m[7], -negativeGb);
    const double partial = std::fma(m[2], c20, -(ahMinusGb * m[5]));
    const double c22 = std::fma(m[4], m[0], -(m[3] * m[1]));
    const double determinant = std::fma(m[8], c22, partial);
    if (!std::isfinite(determinant) || determinant == 0.0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "EIS double 矩阵不可逆或行列式溢出");
    }
    EisRotation3d output;
    output.values = {{
        std::fma(m[4], m[8], -(m[5] * m[7])) / determinant,
        std::fma(-m[1], m[8], m[2] * m[7]) / determinant,
        std::fma(m[1], m[5], -(m[4] * m[2])) / determinant,
        std::fma(m[5], m[6], -(m[3] * m[8])) / determinant,
        std::fma(-m[2], m[6], m[0] * m[8]) / determinant,
        std::fma(m[2], m[3], -(m[5] * m[0])) / determinant,
        c20 / determinant, c21 / determinant, c22 / determinant,
    }};
    return checked(output);
}

EisRotation3d quaternionToEisRotation3d(
    const Quaternion& q) noexcept {
    const double x2 = q.x + q.x;
    const double y2 = q.y + q.y;
    const double z2 = q.z + q.z;
    const double xx = q.x * x2;
    const double yy = q.y * y2;
    const double zz = q.z * z2;
    const double xy = q.y * x2;
    const double wz = q.w * z2;
    const double xz = q.z * x2;
    const double wy = q.w * y2;
    const double yz = q.z * y2;
    const double wx = q.w * x2;
    EisRotation3d output;
    output.values = {{
        (1.0 - yy) - zz, xy + wz, xz - wy,
        xy - wz, (1.0 - xx) - zz, yz + wx,
        xz + wy, yz - wx, (1.0 - xx) - yy,
    }};
    return output;
}

EisRotation3d threeAxisEisRotation(
    double pitch, double yaw, double roll) noexcept {
    const double sp = std::sin(pitch), cp = std::cos(pitch);
    const double sy = std::sin(yaw), cy = std::cos(yaw);
    const double sr = std::sin(roll), cr = std::cos(roll);
    EisRotation3d x, y, z;
    x.values = {{1.0, 0.0, 0.0, 0.0, cp, -sp, 0.0, sp, cp}};
    y.values = {{cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy}};
    z.values = {{cr, -sr, 0.0, sr, cr, 0.0, 0.0, 0.0, 1.0}};
    return multiplyEisRotations(y, multiplyEisRotations(z, x));
}

Result<EisRotation3d> buildEisDefaultDirection(
    const std::vector<Quaternion>& anchorAttitudes,
    bool product53_0_0) {
    if (anchorAttitudes.empty() || anchorAttitudes.size() >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "默认 EIS 方向需要非空且不超过 int32 的姿态组");
    }
    const auto& q = anchorAttitudes.back();
    // 原函数 Gimbal -> Camera 后只共轭 xyz，不执行归一化或 quaternionInverse。
    const auto rotation = quaternionToEisRotation3d(
        {-q.y, -q.z, -q.x, q.w});
    if (!finite(rotation)) return checked(rotation);
    const auto primary = multiplyVector(rotation, {{0.0, 0.0, 1.0}});
    const auto secondary = multiplyVector(
        rotation, {{0.0, product53_0_0 ? 1.0 : -1.0, 0.0}});
    const float primaryLength = static_cast<float>(std::sqrt(
        std::fma(primary[0], primary[0], primary[2] * primary[2])));
    const float secondaryLength = static_cast<float>(std::sqrt(
        std::fma(secondary[0], secondary[0], secondary[2] * secondary[2])));
    const auto& selected = product53_0_0 || secondaryLength > primaryLength
        ? secondary : primary;
    return checked(quaternionToEisRotation3d(headingFromAxis(selected)));
}

Result<EisRotation3d> fineTuneEisRotation(
    const EisRotation3d& input,
    const EisFineTuningParameters& parameters) {
    const auto basis = calibrationBasis(parameters);
    auto inverseBasis = invertEisRotation(basis);
    if (!inverseBasis) return std::move(inverseBasis).error();
    const auto q0 = quaternionToEisRotation3d(parameters.quaternion0810);
    const auto q1 = quaternionToEisRotation3d(parameters.quaternion0850);
    const auto right = multiplyEisRotations(input, q0);
    const auto left = multiplyEisRotations(q1, right);
    const auto transformed = multiplyEisRotations(left, inverseBasis.value());
    return checked(multiplyEisRotations(basis, transformed));
}

Result<EisRotation3d> composeEisAndHorizontalRotation(
    const Quaternion& sampledAttitude,
    const EisFineTuningParameters& parameters) {
    auto tuned = fineTuneEisRotation(
        quaternionToEisRotation3d(sampledAttitude), parameters);
    if (!tuned) return std::move(tuned).error();
    auto inverseTuned = invertEisRotation(tuned.value());
    if (!inverseTuned) return std::move(inverseTuned).error();
    // 原函数重新计算 basis，不能用符号化简消去任何校准乘法。
    auto inverseBasis = invertEisRotation(calibrationBasis(parameters));
    if (!inverseBasis) return std::move(inverseBasis).error();
    const auto q0 = quaternionToEisRotation3d(parameters.quaternion0810);
    const auto right = multiplyEisRotations(q0, inverseBasis.value());
    return checked(multiplyEisRotations(right, inverseTuned.value()));
}

}  // namespace pano::recipes::studio1211
