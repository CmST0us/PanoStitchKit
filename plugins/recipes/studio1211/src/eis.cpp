// EIS 的四元数运算、逐切片旋转表与方向锁定。
//
// 逐位复刻，按机械变换搬运；原有逐处说明"为什么不能整理"的注释全部保留。
// 四元数插值在 slice_sampling.cpp，这里不重复。

#include "pano/recipes/studio1211/eis.hpp"

#include "pano/recipes/studio1211/quaternion_slerp.hpp"
#include "pano/recipes/studio1211/pano_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace pano::recipes::studio1211 {
namespace {

constexpr double kEisQuaternionLengthThreshold = 1.0e-5;
constexpr double kEisSlerpLinearThreshold = 0.999999;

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
    Vector3 primary;
    Vector3 secondary;
    double primary_projection = 0.0;
    double secondary_projection = 0.0;
};

HorizontalAxes horizontalAxes(const Quaternion& input,
                              bool product53_0_0) noexcept {
    const Quaternion camera = eisGimbalToCamera(
        normalizeWithoutFallback(input));
    HorizontalAxes axes;
    // 同 view_hold：这里要的是 DJI 版的旋转，不是 Core 的。
    axes.primary = rotateDjiCompatible(camera, Vector3{0.0, 0.0, 1.0});
    axes.secondary = rotateDjiCompatible(
        camera, Vector3{0.0, product53_0_0 ? 1.0 : -1.0, 0.0});
    axes.primary_projection = std::hypot(
        axes.primary.x, axes.primary.z);
    axes.secondary_projection = std::hypot(
        axes.secondary.x, axes.secondary.z);
    return axes;
}

Vector3 crossProduct(const Vector3& first, const Vector3& second) noexcept {
    return {
        first.y * second.z - first.z * second.y,
        first.z * second.x - first.x * second.z,
        first.x * second.y - first.y * second.x,
    };
}

Quaternion headingQuaternion(const Vector3& direction) noexcept {
    const double heading = std::atan2(direction.x, direction.z);
    const double half = heading * 0.5;
    return {0.0, 0.0, std::sin(half), std::cos(half)};
}

Quaternion panoramicHorizontalQuaternion(
    const Quaternion& input,
    std::int32_t& selected_axis,
    bool product53_0_0) noexcept {
    const HorizontalAxes axes = horizontalAxes(input, product53_0_0);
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
    bool product53_0_0) noexcept {
    const HorizontalAxes axes = horizontalAxes(input, product53_0_0);
    const Vector3 normal = crossProduct(axes.primary, axes.secondary);
    const Vector3 projected = crossProduct(normal, {0.0, 1.0, 0.0});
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
    const Quaternion inverse_current = eisQuaternionInverse(current);
    const Quaternion previous_delta = eisQuaternionMultiply(
        inverse_current, previous);
    const Quaternion next_delta = eisQuaternionMultiply(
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
    return eisQuaternionMultiply(
        current, quaternionExpForControlPoint(tangent));
}

Quaternion squad(const std::array<Quaternion, 4>& knots,
                 const std::array<std::int32_t, 4>& frames,
                 std::int32_t frameIndex) noexcept {
    const std::int32_t denominator = frames[2] - frames[1];
    if (denominator == 0) {
        return knots[1];
    }
    const float interpolation_float =
        static_cast<float>(frameIndex - frames[1]) /
        static_cast<float>(denominator);
    const double interpolation =
        static_cast<double>(interpolation_float);
    const Quaternion first_control =
        controlPoint(knots[0], knots[1], knots[2]);
    const Quaternion second_control =
        controlPoint(knots[1], knots[2], knots[3]);
    const Quaternion direct = quaternionSlerp(
        knots[1], knots[2], interpolation);
    const Quaternion controls = quaternionSlerp(
        first_control, second_control, interpolation);
    return quaternionSlerp(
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

bool validVideoMode(DirectionLockVideoMode mode) noexcept {
    return mode == DirectionLockVideoMode::panoramic ||
           mode == DirectionLockVideoMode::hyperlapse;
}

Status validateQuaternionVector(const std::vector<Quaternion>& values,
                                const char* message) {
    for (const Quaternion& value : values) {
        if (!isFiniteNonZero(value)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument, message);
        }
    }
    return success();
}

EisMatrix4 finishDirectionLockUpdate(
    DirectionLockState& state,
    const Quaternion& horizontal,
    std::int32_t frameIndex) noexcept {
    state.anchor = horizontal;
    state.headingRadians =
        2.0 * std::atan2(horizontal.z, horizontal.w);
    state.lastFrameIndex = frameIndex;
    state.initialized = true;
    ++state.updateCount;
    return eisQuaternionToMatrix(horizontal);
}

}  // namespace

Quaternion eisCameraToGimbal(const Quaternion& camera) noexcept {
    return {camera.z, camera.x, camera.y, camera.w};
}

Quaternion eisGimbalToCamera(const Quaternion& gimbal) noexcept {
    return {gimbal.y, gimbal.z, gimbal.x, gimbal.w};
}

Quaternion eisQuaternionMultiply(const Quaternion& first,
                                    const Quaternion& second) noexcept {
    const Quaternion product = hamiltonProduct(first, second);
    const double length = std::sqrt(squaredLength(product));
    if (length < kEisQuaternionLengthThreshold) {
        return {};
    }
    return {
        product.x / length,
        product.y / length,
        product.z / length,
        product.w / length,
    };
}

Quaternion eisQuaternionInverse(const Quaternion& input) noexcept {
    const double length = std::sqrt(squaredLength(input));
    return {
        -input.x / length,
        -input.y / length,
        -input.z / length,
        input.w / length,
    };
}

// 四元数球面插值在 slice_sampling.cpp：那里是它的自然归属，
// 逐切片采样是唯一的调用方。
EisMatrix4 eisQuaternionToMatrix(const Quaternion& input) noexcept {
    const double xx2 = 2.0 * input.x * input.x;
    const double yy2 = 2.0 * input.y * input.y;
    const double zz2 = 2.0 * input.z * input.z;
    const double xy2 = 2.0 * input.x * input.y;
    const double xz2 = 2.0 * input.x * input.z;
    const double yz2 = 2.0 * input.y * input.z;
    const double wx2 = 2.0 * input.w * input.x;
    const double wy2 = 2.0 * input.w * input.y;
    const double wz2 = 2.0 * input.w * input.z;

    EisMatrix4 matrix;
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
    if (length < kEisQuaternionLengthThreshold) return {};
    return {p.x / length, p.y / length, p.z / length, p.w / length};
}
Quaternion sliceQuaternionInverse(const Quaternion& q) {
    const double length = std::sqrt(std::fma(q.w, q.w,
        std::fma(q.z, q.z, std::fma(q.x, q.x, q.y * q.y))));
    return {-q.x / length, -q.y / length, -q.z / length, q.w / length};
}
// 1.2.11 rotationToQuaternion: conjugated result, no normalization.
Quaternion sliceRotationQuaternion(const EisRotation3d& rotation) {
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

static Result<EisPanoRollingRotationOptions> makePanoRollingOptions(
    const DualLensCalibration& calibration, bool oq102) {
    auto tuning = oq102 ? makeOq102EisFineTuning(calibration)
                        : makeOq101EisFineTuning(calibration);
    if (!tuning) return std::move(tuning).error();
    EisPanoRollingRotationOptions output;
    output.masterPostRotation0 = tuning.value().quaternion0810;
    output.masterPostRotation1 = tuning.value().quaternion0850;
    const auto& master = calibration.master;
    const auto& slave = calibration.slave;
    if (oq102 ? (master.cameraImuCalibrationEnabled && slave.cameraImuCalibrationEnabled)
              : (master.calibrationTemperature >= 1 && slave.calibrationTemperature >= 1)) {
        output.slavePostRotation1 = slave.cameraImuExtrinsic;
    } else {
        constexpr double pi = 0x1.921fb542fe938p+1;
        const auto lensQuaternion = [&](const LensCalibration& lens) {
            return sliceRotationQuaternion(threeAxisEisRotation(
                (lens.pitch / 180.0) * pi, (lens.yaw / 180.0) * pi,
                (lens.roll / 180.0) * pi));
        };
        const auto q_slave = lensQuaternion(slave);
        const auto q_master = lensQuaternion(master);
        const auto q_7a8 = sliceRotationQuaternion(tuning.value().rotation07a8);
        const auto q_760 = sliceRotationQuaternion(tuning.value().rotation0760);
        auto q = sliceQuaternionProduct(sliceQuaternionInverse(q_master), q_760);
        q = sliceQuaternionProduct(q_slave, q);
        output.slavePostRotation1 = sliceQuaternionProduct(q_7a8, q);
    }
    if (!isFiniteNonZero(output.slavePostRotation1)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "OQ101 rolling camera-IMU quaternion is invalid");
    }
    output.slavePostRotation0 = sliceQuaternionInverse(output.slavePostRotation1);
    return output;
}

Result<EisPanoRollingRotationOptions> makeOq101PanoRollingOptions(
    const DualLensCalibration& calibration) {
    return makePanoRollingOptions(calibration, false);
}

Result<EisPanoRollingRotationOptions> makeOq102PanoRollingOptions(
    const DualLensCalibration& calibration) {
    return makePanoRollingOptions(calibration, true);
}

Result<std::vector<EisMatrix4>> buildEisSliceRotations(
    const std::vector<Quaternion>& samples,
    const EisSliceRotationOptions& options) {
    if (samples.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "EIS 切片姿态样本不能为空");
    }
    if (options.referenceIndex >= samples.size()) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "EIS 参考样本索引越界");
    }
    if (!isFiniteNonZero(samples[options.referenceIndex])) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "EIS 参考姿态必须为有限非零四元数");
    }

    const Quaternion inverse_reference =
        sliceQuaternionInverse(samples[options.referenceIndex]);
    std::vector<EisMatrix4> matrices;
    matrices.reserve(samples.size());
    for (const Quaternion& sample : samples) {
        if (!isFiniteNonZero(sample)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "EIS 切片姿态必须为有限非零四元数");
        }
        Quaternion rotation =
            sliceQuaternionProduct(sample, inverse_reference);
        rotation = sliceQuaternionProduct(
            rotation, options.postRotation0);
        rotation = sliceQuaternionProduct(
            options.postRotation1, rotation);
        rotation = eisGimbalToCamera(rotation);
        matrices.push_back(eisQuaternionToMatrix(rotation));
    }
    return matrices;
}

Result<std::vector<EisMatrix4>>
buildEisSliceRotationsWithExternalReference(
    const std::vector<Quaternion>& samples,
    const Quaternion& external_reference,
    const Quaternion& postRotation0,
    const Quaternion& postRotation1) {
    if (samples.empty()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "EIS 切片姿态样本不能为空");
    }
    if (!isFiniteNonZero(external_reference)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "EIS 外部参考姿态必须为有限非零四元数");
    }
    const Quaternion inverse_reference =
        eisQuaternionInverse(external_reference);
    std::vector<EisMatrix4> matrices;
    matrices.reserve(samples.size());
    for (const Quaternion& sample : samples) {
        if (!isFiniteNonZero(sample)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "EIS 切片姿态必须为有限非零四元数");
        }
        Quaternion rotation = eisQuaternionMultiply(
            sample, inverse_reference);
        rotation = eisQuaternionMultiply(rotation, postRotation0);
        rotation = eisQuaternionMultiply(rotation, postRotation1);
        rotation = eisGimbalToCamera(rotation);
        matrices.push_back(eisQuaternionToMatrix(rotation));
    }
    return matrices;
}

Result<EisDualCameraSliceRotations> buildEisDualCameraSliceRotations(
    const std::vector<Quaternion>& masterSamples,
    const EisSliceRotationOptions& masterOptions,
    const std::vector<Quaternion>& slaveSamples,
    const EisSliceRotationOptions& slaveOptions) {
    auto master = buildEisSliceRotations(masterSamples, masterOptions);
    if (!master) {
        return std::move(master).error();
    }
    auto slave = buildEisSliceRotations(slaveSamples, slaveOptions);
    if (!slave) {
        return std::move(slave).error();
    }

    EisDualCameraSliceRotations output;
    output.master = std::move(master).value();
    output.slave = std::move(slave).value();
    return output;
}

Result<EisDualCameraSliceRotations> buildEisPanoRollingRotations(
    const std::vector<Quaternion>& samples,
    const EisPanoRollingRotationOptions& options) {
    EisSliceRotationOptions master;
    master.referenceIndex = kPanoRollingReferenceIndex;
    master.postRotation0 = options.masterPostRotation0;
    master.postRotation1 = options.masterPostRotation1;
    EisSliceRotationOptions slave;
    slave.referenceIndex = kPanoRollingReferenceIndex;
    slave.postRotation0 = options.slavePostRotation0;
    slave.postRotation1 = options.slavePostRotation1;
    return buildEisDualCameraSliceRotations(samples, master, samples, slave);
}

Result<EisDualCameraSliceRotations> buildEisPanoStabilizedRollingRotations(
    const std::vector<Quaternion>& samples,
    const Quaternion& clipReferenceImuToWorld,
    const EisPanoRollingRotationOptions& options) {
    // 增稳时参考姿态跨帧固定，不能用表内参考项——那会让每一帧各自对齐到
    // 自己的中心，画面反而抖。
    auto master = buildEisSliceRotationsWithExternalReference(
        samples, clipReferenceImuToWorld, options.masterPostRotation0,
        options.masterPostRotation1);
    if (!master) return std::move(master).error();
    auto slave = buildEisSliceRotationsWithExternalReference(
        samples, clipReferenceImuToWorld, options.slavePostRotation0,
        options.slavePostRotation1);
    if (!slave) return std::move(slave).error();
    return EisDualCameraSliceRotations{std::move(master).value(),
                                       std::move(slave).value()};
}

void resetDirectionLock(DirectionLockState& state) noexcept {
    state.initialized = false;
    state.headingRadians = 0.0;
    state.anchor = {};
    state.updateCount = 0;
    state.panoramicKnotFrames = {};
    state.panoramicKnots = {};
    state.continuityAnchor = {};
    state.hyperlapseFilteredAnchor = {};
    state.lastFrameIndex = 0;
    state.hyperlapseInitialized = false;
    state.panoramic_horizontal_axis = 0;
    state.hyperlapse_horizontal_axis = 0;
}

Result<EisMatrix4> updateDirectionLock(
    DirectionLockState& state,
    const DirectionLockFrame& frame,
    std::vector<Quaternion>& first_physical_front,
    std::vector<Quaternion>& first_physical_back) {
    if (!validVideoMode(state.videoMode)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
            "不支持该 DJI DirectionLock VideoMode");
    }
    if (!std::isfinite(state.output_frame_rate) ||
        state.output_frame_rate <= 0.0F) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DirectionLock 输出帧率必须为有限正数");
    }
    if (first_physical_front.size() >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        first_physical_back.size() >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "DirectionLock 锚点向量超出 Studio 的 32 位范围");
    }
    const Status front_status = validateQuaternionVector(
        first_physical_front,
        "DirectionLock 前向锚点包含无效四元数");
    if (!front_status) {
        return std::move(front_status).error();
    }
    const Status back_status = validateQuaternionVector(
        first_physical_back,
        "DirectionLock 后向锚点包含无效四元数");
    if (!back_status) {
        return std::move(back_status).error();
    }

    if (state.videoMode == DirectionLockVideoMode::panoramic) {
        if (frame.currentAttitudes.empty()) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "panoramic DirectionLock 缺少当前姿态");
        }
        if (!isFiniteNonZero(frame.currentAttitudes.front())) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "panoramic 当前姿态必须为有限非零四元数");
        }

        Quaternion current = frame.currentAttitudes.front();
        makeQuaternionSequenceContinuous(
            first_physical_front, current, first_physical_back,
            state.continuityAnchor);
        if (!state.initialized) {
            if (frame.product53_0_0) {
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
            return makeError(domain::contracts, ErrorCode::outOfBounds,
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
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                "DirectionLock 帧率产生了无效滤波半径");
        }
        const std::int32_t radius =
            static_cast<std::int32_t>(doubled_rate);

        const std::int64_t frame64 = frame.frameIndex;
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
                frame.frameIndex < state.panoramicKnotFrames[1] ||
                frame.frameIndex >= state.panoramicKnotFrames[3];
        }
        if (initialize_window) {
            state.panoramicKnotFrames = {
                clampedFrame(frame64 - interval),
                clampedFrame(frame64),
                clampedFrame(frame64 + interval),
                clampedFrame(frame64 + 2LL * interval),
            };
            for (std::size_t index = 0; index < 4U; ++index) {
                state.panoramicKnots[index] =
                    panoramicHorizontalQuaternion(
                        filteredAnchor(
                            state.panoramicKnotFrames[index],
                            frame.frameIndex,
                            first_physical_front,
                            current,
                            first_physical_back,
                            radius),
                        state.panoramic_horizontal_axis,
                        frame.product53_0_0);
            }
            alignSign(state.panoramicKnots[0],
                      state.panoramicKnots[1]);
            alignSign(state.panoramicKnots[2],
                      state.panoramicKnots[1]);
            alignSign(state.panoramicKnots[3],
                      state.panoramicKnots[2]);
        } else if (frame.frameIndex >=
                   state.panoramicKnotFrames[2]) {
            state.panoramicKnotFrames[0] =
                state.panoramicKnotFrames[1];
            state.panoramicKnotFrames[1] =
                state.panoramicKnotFrames[2];
            state.panoramicKnotFrames[2] =
                state.panoramicKnotFrames[3];
            state.panoramicKnots[0] = state.panoramicKnots[1];
            state.panoramicKnots[1] = state.panoramicKnots[2];
            state.panoramicKnots[2] = state.panoramicKnots[3];
            state.panoramicKnotFrames[3] = clampedFrame(
                static_cast<std::int64_t>(
                    state.panoramicKnotFrames[2]) + interval);
            state.panoramicKnots[3] =
                panoramicHorizontalQuaternion(
                    filteredAnchor(
                        state.panoramicKnotFrames[3],
                        frame.frameIndex,
                        first_physical_front,
                        current,
                        first_physical_back,
                        radius),
                    state.panoramic_horizontal_axis,
                    frame.product53_0_0);
            alignSign(state.panoramicKnots[3],
                      state.panoramicKnots[2]);
        }

        const Quaternion output = squad(
            state.panoramicKnots,
            state.panoramicKnotFrames,
            frame.frameIndex);
        return finishDirectionLockUpdate(
            state, output, frame.frameIndex);
    }

    if (!isFiniteNonZero(frame.sampledAttitude)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "hyperlapse 采样姿态必须为有限非零四元数");
    }
    const Quaternion ftr = quaternionFtr(
        first_physical_front, first_physical_back,
        frame.sampledAttitude);
    const Quaternion current_horizontal =
        hyperlapseHorizontalQuaternion(
            ftr, state.hyperlapse_horizontal_axis,
            frame.product53_0_0);
    const std::size_t maximum_anchor_count = std::max(
        first_physical_front.size(), first_physical_back.size());
    const std::int32_t temporal_window = std::min<std::int32_t>(
        static_cast<std::int32_t>(
            static_cast<double>(maximum_anchor_count) * 0.25),
        24);

    if (!state.hyperlapseInitialized) {
        state.hyperlapseFilteredAnchor = current_horizontal;
        state.hyperlapseInitialized = true;
    } else if (state.lastFrameIndex != frame.frameIndex) {
        const std::uint64_t distance = state.lastFrameIndex < frame.frameIndex
            ? static_cast<std::uint64_t>(frame.frameIndex) -
                  static_cast<std::uint64_t>(state.lastFrameIndex)
            : static_cast<std::uint64_t>(state.lastFrameIndex) -
                  static_cast<std::uint64_t>(frame.frameIndex);
        const double limited_distance = static_cast<double>(
            std::min<std::uint64_t>(distance, 10U));
        const float distance_factor = static_cast<float>(
            1.0 - limited_distance / 10.0);
        const double alpha =
            (static_cast<double>(temporal_window) / 24.0) *
            0.95 * static_cast<double>(distance_factor);
        state.hyperlapseFilteredAnchor = quaternionSlerp(
            current_horizontal,
            state.hyperlapseFilteredAnchor,
            alpha);
    }
    return finishDirectionLockUpdate(
        state, state.hyperlapseFilteredAnchor, frame.frameIndex);
}

// updateDirectionLockFromVideoMetadata 没有随迁：它做的是"从相机元数据里
// 取出这一帧的姿态、算出中心行的时序、再调用 updateDirectionLock"——那是
// 组合层的编排，不是配方的数学。配方只提供 updateDirectionLock 本身。

Result<EisMatrix4> updateDirectionLockConstantAnchor(
    DirectionLockState& state,
    const Quaternion& front_anchor,
    const Quaternion& back_anchor) {
    if (!isFiniteNonZero(front_anchor) ||
        !isFiniteNonZero(back_anchor)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DirectionLock 锚点必须为有限非零四元数");
    }

    const Quaternion front = normalizeWithoutFallback(front_anchor);
    const Quaternion back = normalizeWithoutFallback(back_anchor);
    constexpr double kEquivalentRotationTolerance = 1.0e-9;
    if (std::abs(quaternionDot(front, back)) <
        1.0 - kEquivalentRotationTolerance) {
        return makeError(domain::contracts, ErrorCode::unsupported,
            "恒定锚点便捷接口要求前后旋转等价");
    }
    if (state.updateCount > static_cast<std::size_t>(
            std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
            "恒定锚点帧号超出 Studio 的 32 位范围");
    }

    DirectionLockFrame frame;
    frame.frameIndex = static_cast<std::int32_t>(state.updateCount);
    frame.currentAttitudes.push_back(front_anchor);
    frame.sampledAttitude = front_anchor;
    std::vector<Quaternion> first_front{front_anchor};
    std::vector<Quaternion> first_back{back_anchor};
    return updateDirectionLock(
        state, frame, first_front, first_back);
}

}  // namespace pano::recipes::studio1211
