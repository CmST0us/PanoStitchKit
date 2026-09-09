#include "panostitchkit/eis_rotation.hpp"
#include "panostitchkit/dng_metadata.hpp"
#include "internal/eis_half_angle_math.hpp"
#include "internal/eis_heading_atan2.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

// 只允许下面显式 std::fma 对应的融合；其余 fmul/fadd/fsub 保留各自舍入。
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace panostitchkit {
namespace {

bool finite(const DjiEisRotation3d& matrix) noexcept {
    return std::all_of(matrix.values.begin(), matrix.values.end(),
                       [](double value) { return std::isfinite(value); });
}

Result<DjiEisRotation3d> checked(DjiEisRotation3d matrix) {
    if (!finite(matrix)) {
        return Status::error(ErrorCode::invalid_argument,
                             "EIS double 矩阵包含非有限值或运算溢出");
    }
    return matrix;
}

DjiEisRotation3d calibrationBasis(
    const DjiEisFineTuningParameters& parameters) noexcept {
    const auto inner = multiplyDjiEisRotations(
        parameters.rotation_0120, parameters.rotation_0760);
    const auto middle = multiplyDjiEisRotations(
        parameters.rotation_0090, inner);
    return multiplyDjiEisRotations(parameters.rotation_07a8, middle);
}

std::array<double, 3> multiplyVector(
    const DjiEisRotation3d& matrix, const std::array<double, 3>& vector) {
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
    double angle = internal::eisHeadingAtan2(cross, dot);
    // genQuaternion(0, angle, 0) 是旋转向量入口，并非 Euler 入口。
    const double norm = std::sqrt(std::fma(0.0, 0.0,
        std::fma(0.0, 0.0, angle * angle)));
    if (norm > 1.0e-9) angle /= norm;
    const double sine = internal::eisHeadingHalfAngleSin(norm * 0.5);
    const double cosine = std::cos(norm * 0.5);
    // Camera -> Gimbal：(x,y,z,w) -> (z,x,y,w)。
    return {sine * 0.0, sine * 0.0, sine * angle, cosine};
}

}  // namespace

DjiEisRotation3d multiplyDjiEisRotations(
    const DjiEisRotation3d& first,
    const DjiEisRotation3d& second) noexcept {
    DjiEisRotation3d output;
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

Result<DjiEisRotation3d> invertDjiEisRotation(
    const DjiEisRotation3d& input) {
    if (!finite(input)) return checked(input);
    const auto& m = input.values;
    // 0x1001782ac：包括 fnmul 的独立舍入与 fnmadd 的负乘积/负加数。
    // fnmadd 必须用 fma(-a,b,-c)，而非 -fma(a,b,c)：二者的零符号可不同。
    const double c20 = std::fma(m[3], m[7], -(m[4] * m[6]));
    const double negative_gb = -(m[6] * m[1]);
    const double ah_minus_gb = std::fma(m[0], m[7], negative_gb);
    const double c21 = std::fma(-m[0], m[7], -negative_gb);
    const double partial = std::fma(m[2], c20, -(ah_minus_gb * m[5]));
    const double c22 = std::fma(m[4], m[0], -(m[3] * m[1]));
    const double determinant = std::fma(m[8], c22, partial);
    if (!std::isfinite(determinant) || determinant == 0.0) {
        return Status::error(ErrorCode::invalid_argument,
                             "EIS double 矩阵不可逆或行列式溢出");
    }
    DjiEisRotation3d output;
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

DjiEisRotation3d djiEisQuaternionToRotation3d(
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
    DjiEisRotation3d output;
    output.values = {{
        (1.0 - yy) - zz, xy + wz, xz - wy,
        xy - wz, (1.0 - xx) - zz, yz + wx,
        xz + wy, yz - wx, (1.0 - xx) - yy,
    }};
    return output;
}

DjiEisRotation3d djiEisThreeAxisRotation(
    double pitch, double yaw, double roll) noexcept {
    const double sp = std::sin(pitch), cp = std::cos(pitch);
    const double sy = std::sin(yaw), cy = std::cos(yaw);
    const double sr = std::sin(roll), cr = std::cos(roll);
    DjiEisRotation3d x, y, z;
    x.values = {{1.0, 0.0, 0.0, 0.0, cp, -sp, 0.0, sp, cp}};
    y.values = {{cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy}};
    z.values = {{cr, -sr, 0.0, sr, cr, 0.0, 0.0, 0.0, 1.0}};
    return multiplyDjiEisRotations(y, multiplyDjiEisRotations(z, x));
}

static Result<DjiEisFineTuningParameters> makeDjiPanoEisFineTuning(
    const PanoramaCalibration& calibration, bool oq102) {
    const auto& master = calibration.master;
    const auto& slave = calibration.slave;
    for (const auto* lens : {&master, &slave}) {
        if (!std::isfinite(lens->fx) || lens->fx <= 0.0 ||
            !std::isfinite(lens->fy) || lens->fy <= 0.0 ||
            !std::isfinite(lens->pitch) || !std::isfinite(lens->yaw) ||
            !std::isfinite(lens->roll)) {
            return Status::error(ErrorCode::invalid_format,
                                 "OQ101 EIS 初始化需要有效工厂内外参");
        }
    }
    DjiEisFineTuningParameters output;
    // 原构造器使用 3.141592653，不是系统 M_PI；先 /180，再乘此常量。
    constexpr double pi = 0x1.921fb542fe938p+1;
    const auto master_rotation = djiEisThreeAxisRotation(
        (master.pitch / 180.0) * pi, (master.yaw / 180.0) * pi,
        (master.roll / 180.0) * pi);
    auto inverse_master = invertDjiEisRotation(master_rotation);
    if (!inverse_master) return inverse_master.status();
    output.rotation_0120 = inverse_master.value();
    output.rotation_0090 = djiEisThreeAxisRotation(pi * 0.5, 0.0, 0.0);
    output.rotation_0760.values = {{0, 1, 0, 0, 0, 1, 1, 0, 0}};
    output.rotation_07a8.values = {{0, 0, 1, 1, 0, 0, 0, 1, 0}};
    // 10.1.0 是构造器特例：两个原始 calibration temperature 都 >=1 时
    // 保持 d98=1，否则置零；10.2.0 使用两颗镜头的 camera_imu bool。
    if (oq102 ? (master.camera_imu_calibration_enabled && slave.camera_imu_calibration_enabled)
              : (master.calibration_temperature >= 1 && slave.calibration_temperature >= 1)) {
        output.quaternion_0850 = master.camera_imu_extrinsic;
    }
    const auto& q = output.quaternion_0850;
    const double length = std::sqrt(std::fma(q.w, q.w,
        std::fma(q.z, q.z, std::fma(q.x, q.x, q.y * q.y))));
    if (!std::isfinite(length) || length == 0.0) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 EIS 相机-IMU 校准四元数无效");
    }
    output.quaternion_0810 = {-q.x / length, -q.y / length,
                             -q.z / length, q.w / length};
    return output;
}

Result<DjiEisFineTuningParameters> makeDjiOq101EisFineTuning(
    const PanoramaCalibration& calibration) {
    return makeDjiPanoEisFineTuning(calibration, false);
}

Result<DjiEisFineTuningParameters> makeDjiOq102EisFineTuning(
    const PanoramaCalibration& calibration) {
    return makeDjiPanoEisFineTuning(calibration, true);
}

Result<DjiEisRotation3d> buildDjiEisDefaultDirection(
    const std::vector<Quaternion>& anchor_attitudes,
    bool product_53_0_0) {
    if (anchor_attitudes.empty() || anchor_attitudes.size() >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return Status::error(ErrorCode::invalid_argument,
                             "默认 EIS 方向需要非空且不超过 int32 的姿态组");
    }
    const auto& q = anchor_attitudes.back();
    // 原函数 Gimbal -> Camera 后只共轭 xyz，不执行归一化或 quaternionInverse。
    const auto rotation = djiEisQuaternionToRotation3d(
        {-q.y, -q.z, -q.x, q.w});
    if (!finite(rotation)) return checked(rotation);
    const auto primary = multiplyVector(rotation, {{0.0, 0.0, 1.0}});
    const auto secondary = multiplyVector(
        rotation, {{0.0, product_53_0_0 ? 1.0 : -1.0, 0.0}});
    const float primary_length = static_cast<float>(std::sqrt(
        std::fma(primary[0], primary[0], primary[2] * primary[2])));
    const float secondary_length = static_cast<float>(std::sqrt(
        std::fma(secondary[0], secondary[0], secondary[2] * secondary[2])));
    const auto& selected = product_53_0_0 || secondary_length > primary_length
        ? secondary : primary;
    return checked(djiEisQuaternionToRotation3d(headingFromAxis(selected)));
}

Result<DjiEisRotation3d> fineTuneDjiEisRotation(
    const DjiEisRotation3d& input,
    const DjiEisFineTuningParameters& parameters) {
    const auto basis = calibrationBasis(parameters);
    auto inverse_basis = invertDjiEisRotation(basis);
    if (!inverse_basis) return inverse_basis.status();
    const auto q0 = djiEisQuaternionToRotation3d(parameters.quaternion_0810);
    const auto q1 = djiEisQuaternionToRotation3d(parameters.quaternion_0850);
    const auto right = multiplyDjiEisRotations(input, q0);
    const auto left = multiplyDjiEisRotations(q1, right);
    const auto transformed = multiplyDjiEisRotations(left, inverse_basis.value());
    return checked(multiplyDjiEisRotations(basis, transformed));
}

Result<DjiEisRotation3d> composeDjiEisAndHorizontalRotation(
    const Quaternion& sampled_attitude,
    const DjiEisFineTuningParameters& parameters) {
    auto tuned = fineTuneDjiEisRotation(
        djiEisQuaternionToRotation3d(sampled_attitude), parameters);
    if (!tuned) return tuned.status();
    auto inverse_tuned = invertDjiEisRotation(tuned.value());
    if (!inverse_tuned) return inverse_tuned.status();
    // 原函数重新计算 basis，不能用符号化简消去任何校准乘法。
    auto inverse_basis = invertDjiEisRotation(calibrationBasis(parameters));
    if (!inverse_basis) return inverse_basis.status();
    const auto q0 = djiEisQuaternionToRotation3d(parameters.quaternion_0810);
    const auto right = multiplyDjiEisRotations(q0, inverse_basis.value());
    return checked(multiplyDjiEisRotations(right, inverse_tuned.value()));
}

}  // namespace panostitchkit
