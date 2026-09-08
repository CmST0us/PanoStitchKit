#include "panostitchkit/eis.hpp"

#include "panostitchkit/video_metadata.hpp"
#include "panostitchkit/eis_rotation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace panostitchkit {
namespace {

constexpr double kDjiEisQuaternionLengthThreshold = 1.0e-5;
constexpr double kDjiEisSlerpLinearThreshold = 0.999999;

double squaredLength(const Quaternion& value) noexcept {
    return value.x * value.x + value.y * value.y + value.z * value.z +
           value.w * value.w;
}

bool isFiniteNonZero(const Quaternion& value) noexcept {
    const double length_squared = squaredLength(value);
    return std::isfinite(length_squared) && length_squared > 0.0;
}

double quaternionDot(const Quaternion& first,
                     const Quaternion& second) noexcept {
    return first.x * second.x + first.y * second.y +
           first.z * second.z + first.w * second.w;
}

Quaternion hamiltonProduct(const Quaternion& first,
                           const Quaternion& second) noexcept {
    return {
        first.w * second.x + first.x * second.w +
            first.y * second.z - first.z * second.y,
        first.w * second.y - first.x * second.z +
            first.y * second.w + first.z * second.x,
        first.w * second.z + first.x * second.y -
            first.y * second.x + first.z * second.w,
        first.w * second.w - first.x * second.x -
            first.y * second.y - first.z * second.z,
    };
}

Quaternion normalizeWithoutFallback(const Quaternion& value) noexcept {
    const double length = std::sqrt(squaredLength(value));
    return {
        value.x / length,
        value.y / length,
        value.z / length,
        value.w / length,
    };
}

Quaternion negated(const Quaternion& value) noexcept {
    return {-value.x, -value.y, -value.z, -value.w};
}

void alignSign(Quaternion& value,
               const Quaternion& reference) noexcept {
    if (quaternionDot(value, reference) < 0.0) {
        value = negated(value);
    }
}

void makeQuaternionSequenceContinuous(
    std::vector<Quaternion>& front,
    Quaternion& current,
    std::vector<Quaternion>& back,
    Quaternion& stored_current) noexcept {
    alignSign(current, stored_current);
    for (std::size_t index = front.size(); index > 0; --index) {
        Quaternion& value = front[index - 1U];
        const Quaternion& reference = index == front.size()
            ? current
            : front[index];
        alignSign(value, reference);
    }
    for (std::size_t index = 0; index < back.size(); ++index) {
        const Quaternion& reference = index == 0
            ? current
            : back[index - 1U];
        alignSign(back[index], reference);
    }
    stored_current = current;
}

Quaternion filteredAnchor(
    std::int32_t target_frame,
    std::int32_t current_frame,
    const std::vector<Quaternion>& front,
    const Quaternion& current,
    const std::vector<Quaternion>& back,
    std::int32_t radius) {
    std::vector<Quaternion> combined;
    combined.reserve(front.size() + 1U + back.size());
    combined.insert(combined.end(), front.begin(), front.end());
    combined.push_back(current);
    combined.insert(combined.end(), back.begin(), back.end());

    const std::int64_t center =
        static_cast<std::int64_t>(front.size()) +
        static_cast<std::int64_t>(target_frame) - current_frame;
    const std::int64_t last =
        static_cast<std::int64_t>(combined.size() - 1U);
    const std::int64_t left_begin = std::max<std::int64_t>(
        center - radius, 0);
    const std::int64_t left_end = std::min<std::int64_t>(
        center - 1, last);
    const std::int64_t right_begin =
        std::max<std::int64_t>(center, -1) + 1;
    const std::int64_t right_end = std::min<std::int64_t>(
        center + radius, last);

    Quaternion sum{0.0, 0.0, 0.0, 0.0};
    std::int32_t count = 0;
    for (std::int64_t index = left_begin; index < left_end; ++index) {
        const Quaternion& value = combined[static_cast<std::size_t>(index)];
        sum.x += value.x;
        sum.y += value.y;
        sum.z += value.z;
        sum.w += value.w;
        ++count;
    }
    for (std::int64_t index = right_begin; index < right_end; ++index) {
        const Quaternion& value = combined[static_cast<std::size_t>(index)];
        sum.x += value.x;
        sum.y += value.y;
        sum.z += value.z;
        sum.w += value.w;
        ++count;
    }
    if (count == 0) {
        const std::int64_t clamped = std::clamp<std::int64_t>(center, 0, last);
        return combined[static_cast<std::size_t>(clamped)];
    }

    const double divisor = static_cast<double>(count);
    return normalizeWithoutFallback({
        sum.x / divisor,
        sum.y / divisor,
        sum.z / divisor,
        sum.w / divisor,
    });
}

struct HorizontalAxes {
    Vec3 primary;
    Vec3 secondary;
    double primary_projection = 0.0;
    double secondary_projection = 0.0;
};

HorizontalAxes horizontalAxes(const Quaternion& input,
                              bool product_53_0_0) noexcept {
    const Quaternion camera = djiEisGimbalToCamera(
        normalizeWithoutFallback(input));
    HorizontalAxes axes;
    axes.primary = rotate(camera, {0.0, 0.0, 1.0});
    axes.secondary = rotate(
        camera, {0.0, product_53_0_0 ? 1.0 : -1.0, 0.0});
    axes.primary_projection = std::hypot(
        axes.primary.x, axes.primary.z);
    axes.secondary_projection = std::hypot(
        axes.secondary.x, axes.secondary.z);
    return axes;
}

Vec3 crossProduct(const Vec3& first, const Vec3& second) noexcept {
    return {
        first.y * second.z - first.z * second.y,
        first.z * second.x - first.x * second.z,
        first.x * second.y - first.y * second.x,
    };
}

Quaternion headingQuaternion(const Vec3& direction) noexcept {
    const double heading = std::atan2(direction.x, direction.z);
    const double half = heading * 0.5;
    return {0.0, 0.0, std::sin(half), std::cos(half)};
}

Quaternion panoramicHorizontalQuaternion(
    const Quaternion& input,
    std::int32_t& selected_axis,
    bool product_53_0_0) noexcept {
    const HorizontalAxes axes = horizontalAxes(input, product_53_0_0);
    constexpr double kProjectionSwitchThreshold = 0.5;
    if (selected_axis == 1) {
        if (axes.secondary_projection > kProjectionSwitchThreshold) {
            return headingQuaternion(axes.secondary);
        }
        selected_axis = 0;
        return headingQuaternion(axes.primary);
    }
    if (axes.primary_projection > kProjectionSwitchThreshold) {
        return headingQuaternion(axes.primary);
    }
    selected_axis = 1;
    return headingQuaternion(axes.secondary);
}

Quaternion hyperlapseHorizontalQuaternion(
    const Quaternion& input,
    std::int32_t& fallback_axis,
    bool product_53_0_0) noexcept {
    const HorizontalAxes axes = horizontalAxes(input, product_53_0_0);
    const Vec3 normal = crossProduct(axes.primary, axes.secondary);
    const Vec3 projected = crossProduct(normal, {0.0, 1.0, 0.0});
    const double projected_length = std::sqrt(
        projected.x * projected.x + projected.y * projected.y +
        projected.z * projected.z);
    constexpr double kEnterFallbackThreshold = 0.5;
    constexpr double kLeaveFallbackThreshold = 0.8660254037844386;
    const double threshold = fallback_axis == 0
        ? kEnterFallbackThreshold
        : kLeaveFallbackThreshold;
    if (projected_length < threshold) {
        fallback_axis = 1;
        return headingQuaternion(axes.primary);
    }
    fallback_axis = 0;
    return headingQuaternion(projected);
}

Quaternion quaternionLogForControlPoint(
    const Quaternion& input) noexcept {
    const double angle = std::acos(std::clamp(input.w, -1.0, 1.0));
    const double sine = std::sin(angle);
    if (std::abs(sine) < 1.0e-5) {
        return {};
    }
    const double scale = angle / sine;
    return {input.x * scale, input.y * scale,
            input.z * scale, 1.0};
}

Quaternion quaternionExpForControlPoint(
    const Quaternion& input) noexcept {
    const double length = std::sqrt(
        input.x * input.x + input.y * input.y + input.z * input.z);
    if (length < 1.0e-5) {
        return {};
    }
    const double scale = std::sin(length) / length;
    return {input.x * scale, input.y * scale,
            input.z * scale, std::cos(length)};
}

Quaternion controlPoint(const Quaternion& previous,
                        const Quaternion& current,
                        const Quaternion& next) noexcept {
    const Quaternion inverse_current = djiEisQuaternionInverse(current);
    const Quaternion previous_delta = djiEisQuaternionMultiply(
        inverse_current, previous);
    const Quaternion next_delta = djiEisQuaternionMultiply(
        inverse_current, next);
    const Quaternion previous_log =
        quaternionLogForControlPoint(previous_delta);
    const Quaternion next_log =
        quaternionLogForControlPoint(next_delta);
    const Quaternion tangent{
        -0.25 * (previous_log.x + next_log.x),
        -0.25 * (previous_log.y + next_log.y),
        -0.25 * (previous_log.z + next_log.z),
        1.0,
    };
    return djiEisQuaternionMultiply(
        current, quaternionExpForControlPoint(tangent));
}

Quaternion squad(const std::array<Quaternion, 4>& knots,
                 const std::array<std::int32_t, 4>& frames,
                 std::int32_t frame_index) noexcept {
    const std::int32_t denominator = frames[2] - frames[1];
    if (denominator == 0) {
        return knots[1];
    }
    const float interpolation_float =
        static_cast<float>(frame_index - frames[1]) /
        static_cast<float>(denominator);
    const double interpolation =
        static_cast<double>(interpolation_float);
    const Quaternion first_control =
        controlPoint(knots[0], knots[1], knots[2]);
    const Quaternion second_control =
        controlPoint(knots[1], knots[2], knots[3]);
    const Quaternion direct = djiEisQuaternionSlerp(
        knots[1], knots[2], interpolation);
    const Quaternion controls = djiEisQuaternionSlerp(
        first_control, second_control, interpolation);
    return djiEisQuaternionSlerp(
        direct, controls,
        2.0 * interpolation * (1.0 - interpolation));
}

Quaternion quaternionFtr(std::vector<Quaternion> front,
                         std::vector<Quaternion> back,
                         Quaternion current) noexcept {
    for (std::size_t index = 1; index < front.size(); ++index) {
        alignSign(front[index], front[index - 1U]);
    }
    if (!front.empty()) {
        alignSign(current, front.back());
    }
    for (std::size_t index = 0; index < back.size(); ++index) {
        const Quaternion& reference = index == 0
            ? current
            : back[index - 1U];
        alignSign(back[index], reference);
    }

    Quaternion sum = current;
    std::int32_t count = 1;
    if (!front.empty()) {
        const std::int32_t size = static_cast<std::int32_t>(front.size());
        const std::int32_t selected = static_cast<std::int32_t>(
            static_cast<float>(size) * 0.25F);
        const std::int32_t begin = std::clamp(
            size - selected, 0, size - 1);
        const std::int32_t end = size - 1;
        for (std::int32_t index = begin; index < end; ++index) {
            const Quaternion& value = front[static_cast<std::size_t>(index)];
            sum.x += value.x;
            sum.y += value.y;
            sum.z += value.z;
            sum.w += value.w;
            ++count;
        }
    }
    if (!back.empty()) {
        const std::int32_t size = static_cast<std::int32_t>(back.size());
        const std::int32_t selected = static_cast<std::int32_t>(
            static_cast<float>(size) * 0.25F);
        const std::int32_t end = std::clamp(selected, 0, size - 1);
        for (std::int32_t index = 0; index < end; ++index) {
            const Quaternion& value = back[static_cast<std::size_t>(index)];
            sum.x += value.x;
            sum.y += value.y;
            sum.z += value.z;
            sum.w += value.w;
            ++count;
        }
    }

    const double divisor = static_cast<double>(count);
    return normalizeWithoutFallback({
        sum.x / divisor,
        sum.y / divisor,
        sum.z / divisor,
        sum.w / divisor,
    });
}

bool validVideoMode(DjiDirectionLockVideoMode mode) noexcept {
    return mode == DjiDirectionLockVideoMode::panoramic ||
           mode == DjiDirectionLockVideoMode::hyperlapse;
}

Status validateQuaternionVector(const std::vector<Quaternion>& values,
                                const char* message) {
    for (const Quaternion& value : values) {
        if (!isFiniteNonZero(value)) {
            return Status::error(ErrorCode::invalid_argument, message);
        }
    }
    return Status::success();
}

DjiEisMatrix4 finishDirectionLockUpdate(
    DjiDirectionLockState& state,
    const Quaternion& horizontal,
    std::int32_t frame_index) noexcept {
    state.anchor = horizontal;
    state.heading_radians =
        2.0 * std::atan2(horizontal.z, horizontal.w);
    state.last_frame_index = frame_index;
    state.initialized = true;
    ++state.update_count;
    return djiEisQuaternionToMatrix(horizontal);
}

}  // namespace

Quaternion djiEisCameraToGimbal(const Quaternion& camera) noexcept {
    return {camera.z, camera.x, camera.y, camera.w};
}

Quaternion djiEisGimbalToCamera(const Quaternion& gimbal) noexcept {
    return {gimbal.y, gimbal.z, gimbal.x, gimbal.w};
}

Quaternion djiEisQuaternionMultiply(const Quaternion& first,
                                    const Quaternion& second) noexcept {
    const Quaternion product = hamiltonProduct(first, second);
    const double length = std::sqrt(squaredLength(product));
    if (length < kDjiEisQuaternionLengthThreshold) {
        return {};
    }
    return {
        product.x / length,
        product.y / length,
        product.z / length,
        product.w / length,
    };
}

Quaternion djiEisQuaternionInverse(const Quaternion& input) noexcept {
    const double length = std::sqrt(squaredLength(input));
    return {
        -input.x / length,
        -input.y / length,
        -input.z / length,
        input.w / length,
    };
}

Quaternion djiEisQuaternionSlerp(const Quaternion& first,
                                 const Quaternion& second,
                                 double interpolation) noexcept {
    Quaternion adjusted_second = second;
    // 1.1.45 arm64: y product -> FMA(x) -> FMA(z) -> FMA(w)。
    // 显式保留顺序，不能依赖编译器自行选择乘加融合。
    float cosine = static_cast<float>(std::fma(first.w, second.w,
        std::fma(first.z, second.z,
            std::fma(first.x, second.x, first.y * second.y))));
    if (cosine < 0.0F) {
        adjusted_second = {
            -second.x, -second.y, -second.z, -second.w};
        cosine = -cosine;
    }

    double first_weight = 0.0;
    double second_weight = 0.0;
    if (static_cast<double>(cosine) > kDjiEisSlerpLinearThreshold) {
        first_weight = 1.0 - interpolation;
        second_weight = interpolation;
    } else {
        const float sine = static_cast<float>(std::sqrt(
            1.0 - static_cast<double>(cosine * cosine)));
        const float angle = std::atan2(sine, cosine);
        first_weight =
            std::sin((1.0 - interpolation) * static_cast<double>(angle)) /
            static_cast<double>(sine);
        second_weight =
            std::sin(interpolation * static_cast<double>(angle)) /
            static_cast<double>(sine);
    }

    const float first_weight_float = static_cast<float>(first_weight);
    const float second_weight_float = static_cast<float>(second_weight);
    const Quaternion result{
        std::fma(first.x, first_weight_float, adjusted_second.x * second_weight_float),
        std::fma(first.y, first_weight_float, adjusted_second.y * second_weight_float),
        std::fma(first.z, first_weight_float, adjusted_second.z * second_weight_float),
        std::fma(first.w, first_weight_float, adjusted_second.w * second_weight_float),
    };
    const double length = std::sqrt(std::fma(result.w, result.w,
        std::fma(result.z, result.z,
            std::fma(result.x, result.x, result.y * result.y))));
    return {result.x / length, result.y / length,
            result.z / length, result.w / length};
}

DjiEisMatrix4 djiEisQuaternionToMatrix(const Quaternion& input) noexcept {
    const double xx2 = 2.0 * input.x * input.x;
    const double yy2 = 2.0 * input.y * input.y;
    const double zz2 = 2.0 * input.z * input.z;
    const double xy2 = 2.0 * input.x * input.y;
    const double xz2 = 2.0 * input.x * input.z;
    const double yz2 = 2.0 * input.y * input.z;
    const double wx2 = 2.0 * input.w * input.x;
    const double wy2 = 2.0 * input.w * input.y;
    const double wz2 = 2.0 * input.w * input.z;

    DjiEisMatrix4 matrix;
    matrix.values = {
        static_cast<float>(1.0 - yy2 - zz2),
        static_cast<float>(xy2 + wz2),
        static_cast<float>(xz2 - wy2),
        0.0F,

        static_cast<float>(xy2 - wz2),
        static_cast<float>(1.0 - xx2 - zz2),
        static_cast<float>(yz2 + wx2),
        0.0F,

        static_cast<float>(xz2 + wy2),
        static_cast<float>(yz2 - wx2),
        static_cast<float>(1.0 - xx2 - yy2),
        0.0F,

        0.0F,
        0.0F,
        0.0F,
        1.0F,
    };
    return matrix;
}

namespace {
// Studio 1.2.11 quaternionMul uses the reversed Hamilton product. Keep its
// explicit FMA sequence here: the generic quaternion API has Hamilton semantics.
Quaternion sliceQuaternionProduct(const Quaternion& a, const Quaternion& b) {
    const Quaternion p{
        std::fma(-a.y, b.z, std::fma(a.z, b.y,
            std::fma(a.w, b.x, a.x * b.w))),
        std::fma(-a.z, b.x, std::fma(a.x, b.z,
            std::fma(a.w, b.y, a.y * b.w))),
        std::fma(-a.x, b.y, std::fma(a.y, b.x,
            std::fma(a.w, b.z, a.z * b.w))),
        std::fma(-a.z, b.z, std::fma(-a.y, b.y,
            std::fma(a.w, b.w, -(b.x * a.x))))};
    const double length = std::sqrt(std::fma(p.w, p.w,
        std::fma(p.z, p.z, std::fma(p.x, p.x, p.y * p.y))));
    if (length < kDjiEisQuaternionLengthThreshold) return {};
    return {p.x / length, p.y / length, p.z / length, p.w / length};
}
Quaternion sliceQuaternionInverse(const Quaternion& q) {
    const double length = std::sqrt(std::fma(q.w, q.w,
        std::fma(q.z, q.z, std::fma(q.x, q.x, q.y * q.y))));
    return {-q.x / length, -q.y / length, -q.z / length, q.w / length};
}
// 1.2.11 rotationToQuaternion: conjugated result, no normalization.
Quaternion sliceRotationQuaternion(const DjiEisRotation3d& rotation) {
    const auto& m = rotation.values;
    Quaternion q;
    const double trace = (m[0] + m[4]) + m[8];
    if (trace > 0.0) {
        const double scale = 0.5 / std::sqrt(trace + 1.0);
        q = {scale * (m[7] - m[5]), scale * (m[2] - m[6]),
             scale * (m[3] - m[1]), 0.25 / scale};
    } else if (m[0] > m[4] && m[0] > m[8]) {
        const double root = std::sqrt(((m[0] + 1.0) - m[4]) - m[8]);
        const double scale = root + root;
        q = {scale * 0.25, (m[1] + m[3]) / scale,
             (m[2] + m[6]) / scale, (m[7] - m[5]) / scale};
    } else if (m[4] > m[8]) {
        const double root = std::sqrt(((m[4] + 1.0) - m[0]) - m[8]);
        const double scale = root + root;
        q = {(m[1] + m[3]) / scale, scale * 0.25,
             (m[5] + m[7]) / scale, (m[2] - m[6]) / scale};
    } else {
        const double root = std::sqrt(((m[8] + 1.0) - m[0]) - m[4]);
        const double scale = root + root;
        q = {(m[2] + m[6]) / scale, (m[5] + m[7]) / scale,
             scale * 0.25, (m[3] - m[1]) / scale};
    }
    return {-q.x, -q.y, -q.z, q.w};
}
}  // namespace

static Result<DjiEisVideoPanoRollingOptions> makeDjiPanoRollingOptions(
    const PanoramaCalibration& calibration, bool oq102) {
    auto tuning = oq102 ? makeDjiOq102EisFineTuning(calibration)
                        : makeDjiOq101EisFineTuning(calibration);
    if (!tuning) return tuning.status();
    DjiEisVideoPanoRollingOptions output;
    output.master_post_rotation_0 = tuning.value().quaternion_0810;
    output.master_post_rotation_1 = tuning.value().quaternion_0850;
    const auto& master = calibration.master;
    const auto& slave = calibration.slave;
    if (oq102 ? (master.camera_imu_calibration_enabled && slave.camera_imu_calibration_enabled)
              : (master.calibration_temperature >= 1 && slave.calibration_temperature >= 1)) {
        output.slave_post_rotation_1 = slave.camera_imu_extrinsic;
    } else {
        constexpr double pi = 0x1.921fb542fe938p+1;
        const auto lensQuaternion = [&](const FactoryLensCalibration& lens) {
            return sliceRotationQuaternion(djiEisThreeAxisRotation(
                (lens.pitch / 180.0) * pi, (lens.yaw / 180.0) * pi,
                (lens.roll / 180.0) * pi));
        };
        const auto q_slave = lensQuaternion(slave);
        const auto q_master = lensQuaternion(master);
        const auto q_7a8 = sliceRotationQuaternion(tuning.value().rotation_07a8);
        const auto q_760 = sliceRotationQuaternion(tuning.value().rotation_0760);
        auto q = sliceQuaternionProduct(sliceQuaternionInverse(q_master), q_760);
        q = sliceQuaternionProduct(q_slave, q);
        output.slave_post_rotation_1 = sliceQuaternionProduct(q_7a8, q);
    }
    if (!isFiniteNonZero(output.slave_post_rotation_1)) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 rolling camera-IMU quaternion is invalid");
    }
    output.slave_post_rotation_0 = sliceQuaternionInverse(output.slave_post_rotation_1);
    return output;
}

Result<DjiEisVideoPanoRollingOptions> makeDjiOq101PanoRollingOptions(
    const PanoramaCalibration& calibration) {
    return makeDjiPanoRollingOptions(calibration, false);
}

Result<DjiEisVideoPanoRollingOptions> makeDjiOq102PanoRollingOptions(
    const PanoramaCalibration& calibration) {
    return makeDjiPanoRollingOptions(calibration, true);
}

Result<std::vector<DjiEisMatrix4>> buildDjiEisSliceRotations(
    const std::vector<Quaternion>& samples,
    const DjiEisSliceRotationOptions& options) {
    if (samples.empty()) {
        return Status::error(ErrorCode::invalid_argument,
                             "EIS 切片姿态样本不能为空");
    }
    if (options.reference_index >= samples.size()) {
        return Status::error(ErrorCode::out_of_bounds,
                             "EIS 参考样本索引越界");
    }
    if (!isFiniteNonZero(samples[options.reference_index])) {
        return Status::error(ErrorCode::invalid_argument,
                             "EIS 参考姿态必须为有限非零四元数");
    }

    const Quaternion inverse_reference =
        sliceQuaternionInverse(samples[options.reference_index]);
    std::vector<DjiEisMatrix4> matrices;
    matrices.reserve(samples.size());
    for (const Quaternion& sample : samples) {
        if (!isFiniteNonZero(sample)) {
            return Status::error(ErrorCode::invalid_argument,
                                 "EIS 切片姿态必须为有限非零四元数");
        }
        Quaternion rotation =
            sliceQuaternionProduct(sample, inverse_reference);
        rotation = sliceQuaternionProduct(
            rotation, options.post_rotation_0);
        rotation = sliceQuaternionProduct(
            options.post_rotation_1, rotation);
        rotation = djiEisGimbalToCamera(rotation);
        matrices.push_back(djiEisQuaternionToMatrix(rotation));
    }
    return matrices;
}

Result<std::vector<DjiEisMatrix4>>
buildDjiEisSliceRotationsWithExternalReference(
    const std::vector<Quaternion>& samples,
    const Quaternion& external_reference,
    const Quaternion& post_rotation_0,
    const Quaternion& post_rotation_1) {
    if (samples.empty()) {
        return Status::error(ErrorCode::invalid_argument,
                             "EIS 切片姿态样本不能为空");
    }
    if (!isFiniteNonZero(external_reference)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "EIS 外部参考姿态必须为有限非零四元数");
    }
    const Quaternion inverse_reference =
        djiEisQuaternionInverse(external_reference);
    std::vector<DjiEisMatrix4> matrices;
    matrices.reserve(samples.size());
    for (const Quaternion& sample : samples) {
        if (!isFiniteNonZero(sample)) {
            return Status::error(ErrorCode::invalid_argument,
                                 "EIS 切片姿态必须为有限非零四元数");
        }
        Quaternion rotation = djiEisQuaternionMultiply(
            sample, inverse_reference);
        rotation = djiEisQuaternionMultiply(rotation, post_rotation_0);
        rotation = djiEisQuaternionMultiply(rotation, post_rotation_1);
        rotation = djiEisGimbalToCamera(rotation);
        matrices.push_back(djiEisQuaternionToMatrix(rotation));
    }
    return matrices;
}

Result<DjiEisDualCameraSliceRotations> buildDjiEisDualCameraSliceRotations(
    const std::vector<Quaternion>& master_samples,
    const DjiEisSliceRotationOptions& master_options,
    const std::vector<Quaternion>& slave_samples,
    const DjiEisSliceRotationOptions& slave_options) {
    auto master = buildDjiEisSliceRotations(master_samples, master_options);
    if (!master) {
        return master.status();
    }
    auto slave = buildDjiEisSliceRotations(slave_samples, slave_options);
    if (!slave) {
        return slave.status();
    }

    DjiEisDualCameraSliceRotations output;
    output.master = std::move(master).value();
    output.slave = std::move(slave).value();
    return output;
}

Result<DjiEisDualCameraSliceRotations>
buildDjiEisVideoPanoRollingRotations(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const DjiEisVideoPanoRollingOptions& options,
    const VideoImuFrame* previous_frame,
    const VideoImuFrame* next_frame) {
    const VideoSliceTiming timing = djiPanoRollingSliceTiming(
        options.calculation_mode, options.video_mode);
    auto samples = sampleVideoSliceAttitudes(
        metadata, current_frame, timing, previous_frame, next_frame);
    if (!samples) {
        return samples.status();
    }

    DjiEisSliceRotationOptions master;
    master.reference_index = kDjiPanoRollingReferenceIndex;
    master.post_rotation_0 = options.master_post_rotation_0;
    master.post_rotation_1 = options.master_post_rotation_1;
    DjiEisSliceRotationOptions slave;
    slave.reference_index = kDjiPanoRollingReferenceIndex;
    slave.post_rotation_0 = options.slave_post_rotation_0;
    slave.post_rotation_1 = options.slave_post_rotation_1;
    return buildDjiEisDualCameraSliceRotations(
        samples.value(), master, samples.value(), slave);
}

Result<DjiEisDualCameraSliceRotations>
buildDjiEisVideoPanoStabilizedRollingRotations(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const Quaternion& clip_reference_imu_to_world,
    const DjiEisVideoPanoRollingOptions& options,
    const VideoImuFrame* previous_frame,
    const VideoImuFrame* next_frame) {
    const VideoSliceTiming timing = djiPanoRollingSliceTiming(
        options.calculation_mode, options.video_mode);
    auto samples = sampleVideoSliceAttitudes(
        metadata, current_frame, timing, previous_frame, next_frame);
    if (!samples) return samples.status();

    auto master = buildDjiEisSliceRotationsWithExternalReference(
        samples.value(),
        clip_reference_imu_to_world,
        options.master_post_rotation_0,
        options.master_post_rotation_1);
    if (!master) return master.status();
    auto slave = buildDjiEisSliceRotationsWithExternalReference(
        samples.value(),
        clip_reference_imu_to_world,
        options.slave_post_rotation_0,
        options.slave_post_rotation_1);
    if (!slave) return slave.status();
    return DjiEisDualCameraSliceRotations{
        std::move(master).value(), std::move(slave).value()};
}

void resetDjiDirectionLock(DjiDirectionLockState& state) noexcept {
    state.initialized = false;
    state.heading_radians = 0.0;
    state.anchor = {};
    state.update_count = 0;
    state.panoramic_knot_frames = {};
    state.panoramic_knots = {};
    state.continuity_anchor = {};
    state.hyperlapse_filtered_anchor = {};
    state.last_frame_index = 0;
    state.hyperlapse_initialized = false;
    state.panoramic_horizontal_axis = 0;
    state.hyperlapse_horizontal_axis = 0;
}

Result<DjiEisMatrix4> updateDjiDirectionLock(
    DjiDirectionLockState& state,
    const DjiDirectionLockFrame& frame,
    std::vector<Quaternion>& first_physical_front,
    std::vector<Quaternion>& first_physical_back) {
    if (!validVideoMode(state.video_mode)) {
        return Status::error(
            ErrorCode::unsupported,
            "不支持该 DJI DirectionLock VideoMode");
    }
    if (!std::isfinite(state.output_frame_rate) ||
        state.output_frame_rate <= 0.0F) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DirectionLock 输出帧率必须为有限正数");
    }
    if (first_physical_front.size() >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        first_physical_back.size() >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "DirectionLock 锚点向量超出 Studio 的 32 位范围");
    }
    const Status front_status = validateQuaternionVector(
        first_physical_front,
        "DirectionLock 前向锚点包含无效四元数");
    if (!front_status) {
        return front_status;
    }
    const Status back_status = validateQuaternionVector(
        first_physical_back,
        "DirectionLock 后向锚点包含无效四元数");
    if (!back_status) {
        return back_status;
    }

    if (state.video_mode == DjiDirectionLockVideoMode::panoramic) {
        if (frame.current_attitudes.empty()) {
            return Status::error(
                ErrorCode::invalid_argument,
                "panoramic DirectionLock 缺少当前姿态");
        }
        if (!isFiniteNonZero(frame.current_attitudes.front())) {
            return Status::error(
                ErrorCode::invalid_argument,
                "panoramic 当前姿态必须为有限非零四元数");
        }

        Quaternion current = frame.current_attitudes.front();
        makeQuaternionSequenceContinuous(
            first_physical_front, current, first_physical_back,
            state.continuity_anchor);
        if (!state.initialized) {
            if (frame.product_53_0_0) {
                state.panoramic_horizontal_axis = 1;
            } else {
                const HorizontalAxes current_axes = horizontalAxes(
                    current, false);
                state.panoramic_horizontal_axis =
                    current_axes.primary_projection <=
                            current_axes.secondary_projection
                        ? 1
                        : 0;
            }
        }

        const double interval_double =
            static_cast<double>(state.output_frame_rate) * 1.5;
        if (interval_double < 1.0 ||
            interval_double >
                static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "DirectionLock 帧率产生了无效锚点间隔");
        }
        const std::int32_t interval =
            static_cast<std::int32_t>(interval_double);
        const float doubled_rate =
            state.output_frame_rate + state.output_frame_rate;
        if (!std::isfinite(doubled_rate) ||
            doubled_rate < 0.0F ||
            doubled_rate >
                static_cast<float>(std::numeric_limits<std::int32_t>::max())) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "DirectionLock 帧率产生了无效滤波半径");
        }
        const std::int32_t radius =
            static_cast<std::int32_t>(doubled_rate);

        const std::int64_t frame64 = frame.frame_index;
        const std::int64_t minimum = frame64 -
            static_cast<std::int64_t>(first_physical_front.size());
        const std::int64_t maximum = frame64 +
            static_cast<std::int64_t>(first_physical_back.size());
        const auto clampedFrame = [minimum, maximum](
                                      std::int64_t value) noexcept {
            return static_cast<std::int32_t>(
                std::clamp(value, minimum, maximum));
        };

        bool initialize_window = !state.initialized;
        if (!initialize_window) {
            initialize_window =
                frame.frame_index < state.panoramic_knot_frames[1] ||
                frame.frame_index >= state.panoramic_knot_frames[3];
        }
        if (initialize_window) {
            state.panoramic_knot_frames = {
                clampedFrame(frame64 - interval),
                clampedFrame(frame64),
                clampedFrame(frame64 + interval),
                clampedFrame(frame64 + 2LL * interval),
            };
            for (std::size_t index = 0; index < 4U; ++index) {
                state.panoramic_knots[index] =
                    panoramicHorizontalQuaternion(
                        filteredAnchor(
                            state.panoramic_knot_frames[index],
                            frame.frame_index,
                            first_physical_front,
                            current,
                            first_physical_back,
                            radius),
                        state.panoramic_horizontal_axis,
                        frame.product_53_0_0);
            }
            alignSign(state.panoramic_knots[0],
                      state.panoramic_knots[1]);
            alignSign(state.panoramic_knots[2],
                      state.panoramic_knots[1]);
            alignSign(state.panoramic_knots[3],
                      state.panoramic_knots[2]);
        } else if (frame.frame_index >=
                   state.panoramic_knot_frames[2]) {
            state.panoramic_knot_frames[0] =
                state.panoramic_knot_frames[1];
            state.panoramic_knot_frames[1] =
                state.panoramic_knot_frames[2];
            state.panoramic_knot_frames[2] =
                state.panoramic_knot_frames[3];
            state.panoramic_knots[0] = state.panoramic_knots[1];
            state.panoramic_knots[1] = state.panoramic_knots[2];
            state.panoramic_knots[2] = state.panoramic_knots[3];
            state.panoramic_knot_frames[3] = clampedFrame(
                static_cast<std::int64_t>(
                    state.panoramic_knot_frames[2]) + interval);
            state.panoramic_knots[3] =
                panoramicHorizontalQuaternion(
                    filteredAnchor(
                        state.panoramic_knot_frames[3],
                        frame.frame_index,
                        first_physical_front,
                        current,
                        first_physical_back,
                        radius),
                    state.panoramic_horizontal_axis,
                    frame.product_53_0_0);
            alignSign(state.panoramic_knots[3],
                      state.panoramic_knots[2]);
        }

        const Quaternion output = squad(
            state.panoramic_knots,
            state.panoramic_knot_frames,
            frame.frame_index);
        return finishDirectionLockUpdate(
            state, output, frame.frame_index);
    }

    if (!isFiniteNonZero(frame.sampled_attitude)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "hyperlapse 采样姿态必须为有限非零四元数");
    }
    const Quaternion ftr = quaternionFtr(
        first_physical_front, first_physical_back,
        frame.sampled_attitude);
    const Quaternion current_horizontal =
        hyperlapseHorizontalQuaternion(
            ftr, state.hyperlapse_horizontal_axis,
            frame.product_53_0_0);
    const std::size_t maximum_anchor_count = std::max(
        first_physical_front.size(), first_physical_back.size());
    const std::int32_t temporal_window = std::min<std::int32_t>(
        static_cast<std::int32_t>(
            static_cast<double>(maximum_anchor_count) * 0.25),
        24);

    if (!state.hyperlapse_initialized) {
        state.hyperlapse_filtered_anchor = current_horizontal;
        state.hyperlapse_initialized = true;
    } else if (state.last_frame_index != frame.frame_index) {
        const std::uint64_t distance = state.last_frame_index < frame.frame_index
            ? static_cast<std::uint64_t>(frame.frame_index) -
                  static_cast<std::uint64_t>(state.last_frame_index)
            : static_cast<std::uint64_t>(state.last_frame_index) -
                  static_cast<std::uint64_t>(frame.frame_index);
        const double limited_distance = static_cast<double>(
            std::min<std::uint64_t>(distance, 10U));
        const float distance_factor = static_cast<float>(
            1.0 - limited_distance / 10.0);
        const double alpha =
            (static_cast<double>(temporal_window) / 24.0) *
            0.95 * static_cast<double>(distance_factor);
        state.hyperlapse_filtered_anchor = djiEisQuaternionSlerp(
            current_horizontal,
            state.hyperlapse_filtered_anchor,
            alpha);
    }
    return finishDirectionLockUpdate(
        state, state.hyperlapse_filtered_anchor, frame.frame_index);
}

Result<DjiEisMatrix4> updateDjiDirectionLockFromVideoMetadata(
    DjiDirectionLockState& state,
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    std::int32_t frame_index,
    std::vector<Quaternion>& first_physical_front,
    std::vector<Quaternion>& first_physical_back,
    std::int32_t calculation_mode,
    const VideoImuFrame* previous_frame,
    const VideoImuFrame* next_frame) {
    if (!metadata.sensor_height || *metadata.sensor_height == 0U ||
        *metadata.sensor_height >
            static_cast<std::uint32_t>(
                std::numeric_limits<std::int32_t>::max())) {
        return Status::error(
            ErrorCode::invalid_format,
            "DirectionLock 时序需要正的 32 位传感器高度");
    }
    const TimedVideoAttitude* current =
        current_frame.preferredAttitude();
    if (current == nullptr || current->imu_to_world.empty()) {
        return Status::error(
            ErrorCode::invalid_format,
            "DirectionLock 当前帧缺少融合 IMU 姿态");
    }

    const std::int32_t sensor_height =
        static_cast<std::int32_t>(*metadata.sensor_height);
    const std::int32_t center_row = (sensor_height - 1) / 2;
    VideoSliceTiming timing;
    timing.slice_count = 1;
    timing.slice_start = -center_row;
    timing.slice_extent = sensor_height;
    timing.calculation_mode = calculation_mode;
    timing.video_mode = static_cast<std::int32_t>(state.video_mode);
    auto sampled = sampleVideoSliceAttitudes(
        metadata, current_frame, timing, previous_frame, next_frame);
    if (!sampled) {
        return sampled.status();
    }

    DjiDirectionLockFrame frame;
    frame.frame_index = frame_index;
    frame.current_attitudes = current->imu_to_world;
    frame.sampled_attitude = sampled.value().front();
    frame.product_53_0_0 = metadata.product_name == "53.0.0";
    return updateDjiDirectionLock(
        state, frame, first_physical_front, first_physical_back);
}

Result<DjiEisMatrix4> updateDjiDirectionLockConstantAnchor(
    DjiDirectionLockState& state,
    const Quaternion& front_anchor,
    const Quaternion& back_anchor) {
    if (!isFiniteNonZero(front_anchor) ||
        !isFiniteNonZero(back_anchor)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DirectionLock 锚点必须为有限非零四元数");
    }

    const Quaternion front = normalizeWithoutFallback(front_anchor);
    const Quaternion back = normalizeWithoutFallback(back_anchor);
    constexpr double kEquivalentRotationTolerance = 1.0e-9;
    if (std::abs(quaternionDot(front, back)) <
        1.0 - kEquivalentRotationTolerance) {
        return Status::error(
            ErrorCode::unsupported,
            "恒定锚点便捷接口要求前后旋转等价");
    }
    if (state.update_count > static_cast<std::size_t>(
            std::numeric_limits<std::int32_t>::max())) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "恒定锚点帧号超出 Studio 的 32 位范围");
    }

    DjiDirectionLockFrame frame;
    frame.frame_index = static_cast<std::int32_t>(state.update_count);
    frame.current_attitudes.push_back(front_anchor);
    frame.sampled_attitude = front_anchor;
    std::vector<Quaternion> first_front{front_anchor};
    std::vector<Quaternion> first_back{back_anchor};
    return updateDjiDirectionLock(
        state, frame, first_front, first_back);
}

}  // namespace panostitchkit
