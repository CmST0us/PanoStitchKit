#include "panostitchkit/eis_stabilizer.hpp"

#include "panostitchkit/eis.hpp"
#include "panostitchkit/video_metadata.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace panostitchkit {
namespace {

Status timingStatus(const DjiVideoMetadata& metadata) {
    if (!((metadata.product_schema == "oq101" && metadata.product_name == "Osmo 360") ||
          (metadata.product_schema == "oq102" && metadata.product_name == "Osmo 360 II")) ||
        !metadata.imu_sampling_rate || *metadata.imu_sampling_rate == 0 ||
        *metadata.imu_sampling_rate > 1000000U ||
        !metadata.eis_itd_value || !metadata.lro_value || !metadata.sensor_height ||
        !metadata.sensor_width || *metadata.sensor_width != 3840U ||
        *metadata.sensor_height != 3840U || *metadata.lro_value == 0U ||
        *metadata.lro_value > static_cast<std::uint32_t>(INT32_MAX)) {
        return Status::error(ErrorCode::invalid_format,
                             "OQ101 EIS 需要有效 schema、3840 传感器和完整时序");
    }
    const auto itd = static_cast<std::int64_t>(*metadata.eis_itd_value) * 125;
    if (itd < INT32_MIN || itd > INT32_MAX) {
        return Status::error(ErrorCode::out_of_bounds, "EIS ITD*125 超出 int32");
    }
    return Status::success();
}

bool validQuaternion(const Quaternion& q) {
    const double length = std::fma(q.w, q.w,
        std::fma(q.z, q.z, std::fma(q.x, q.x, q.y * q.y)));
    return std::isfinite(length) && length > 0.0;
}

DjiEisRuntimeMatrix3 studioView(
    const DjiEisRotation3d& direction, const DjiEisRotation3d& eis) {
    // wrapper 先收窄 D/E 再以 float 相乘，随后 C^T*(D*E)*C 再转置。
    DjiEisRotation3d product;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const float middle = static_cast<float>(direction(r, 1)) *
                                 static_cast<float>(eis(1, c));
            const float head = std::fma(static_cast<float>(direction(r, 0)),
                static_cast<float>(eis(0, c)), middle);
            product.values[r * 3 + c] = std::fma(
                static_cast<float>(direction(r, 2)), static_cast<float>(eis(2, c)), head);
        }
    }
    DjiEisRotation3d basis;
    basis.values = {{0, 0, 1, 0, -1, 0, 1, 0, 0}};
    // 保留旧 wrapper 的从 +0 开始逐项 double 累加，包括零符号。
    const auto multiply = [](const DjiEisRotation3d& a, const DjiEisRotation3d& b) {
        DjiEisRotation3d result;
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) {
            double sum = 0.0;
            for (int i = 0; i < 3; ++i) sum += a(r, i) * b(i, c);
            result.values[r * 3 + c] = sum;
        }
        return result;
    };
    const auto rows = multiply(multiply(basis, product), basis);
    DjiEisRuntimeMatrix3 result;
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c)
        result.row_major[r * 3 + c] = rows(c, r);
    return result;
}

}  // namespace

Result<Quaternion> sampleDjiOq101EisAttitude(
    const DjiVideoMetadata& metadata, const VideoImuFrame& frame) {
    const auto timing = timingStatus(metadata);
    if (!timing) return timing;
    const auto* current = frame.preferredAttitude();
    if (!current || current->imu_to_world.empty() || frame.exposure_time.size() < 2 ||
        frame.exposure_time[0] < 0 || frame.exposure_time[1] <= 0 ||
        frame.vsync_position.value_or(0U) > 7U) {
        return Status::error(ErrorCode::invalid_format, "OQ101 EIS 姿态、曝光或 vsync 无效");
    }
    const auto& samples = current->imu_to_world;
    // EisWrapper 的 FrameMetaOfIMU 在 multi_previous 缺省时复制当前组。
    const auto& previous = frame.multi_previous && !frame.multi_previous->imu_to_world.empty()
        ? frame.multi_previous->imu_to_world : samples;
    for (const auto* group : {&previous, &samples}) {
        if (group->size() > static_cast<std::size_t>(INT32_MAX)) {
            return Status::error(ErrorCode::out_of_bounds, "EIS 姿态组超出 int32");
        }
        for (const auto& q : *group) if (!validQuaternion(q)) {
            return Status::error(ErrorCode::invalid_format, "EIS 姿态组包含无效四元数");
        }
    }
    const std::size_t prefix = 33U * (*metadata.imu_sampling_rate / 1000U);
    if (samples.size() > static_cast<std::size_t>(INT32_MAX) - prefix) {
        return Status::error(ErrorCode::out_of_bounds, "EIS 合并姿态组超出 int32");
    }
    const std::size_t count = prefix + samples.size();
    const auto at = [&](std::size_t index) -> const Quaternion& {
        if (index >= prefix) return samples[index - prefix];
        const auto previous_index = static_cast<std::int64_t>(previous.size()) -
                                    static_cast<std::int64_t>(prefix) +
                                    static_cast<std::int64_t>(index);
        return previous[static_cast<std::size_t>(std::max<std::int64_t>(0, previous_index))];
    };
    float row_time = 959.0F / 1920.0F;
    row_time *= static_cast<float>(*metadata.lro_value);
    row_time *= static_cast<float>(*metadata.sensor_height);
    const double exposure = (static_cast<double>(frame.exposure_time[0]) /
                             static_cast<double>(frame.exposure_time[1])) * 1000000.0 * 0.5;
    const std::int32_t period = 1000000 / static_cast<std::int32_t>(*metadata.imu_sampling_rate);
    const std::int32_t phase = static_cast<std::int32_t>(frame.vsync_position.value_or(0U));
    double position = static_cast<double>(row_time) / 1000.0 +
                      static_cast<double>(*metadata.eis_itd_value * 125) - exposure;
    position -= static_cast<double>((period / 8) * (8 - phase));
    const float rounded = static_cast<float>(position / static_cast<double>(period));
    if (!std::isfinite(rounded)) {
        return Status::error(ErrorCode::invalid_format, "EIS 采样位置非有限");
    }
    const auto index = [&](double value) {
        return static_cast<std::size_t>(std::clamp(value, 0.0, static_cast<double>(count - 1U)));
    };
    const auto lower = index(std::floor(rounded));
    const auto upper = index(std::ceil(rounded));
    const double fraction = lower == upper ? 0.0 :
        static_cast<double>(rounded - static_cast<float>(lower));
    const auto output = djiEisQuaternionSlerp(at(lower), at(upper), fraction);
    if (!validQuaternion(output)) {
        return Status::error(ErrorCode::invalid_format, "EIS SLERP 产生无效四元数");
    }
    return output;
}

Status DjiOq101EisStabilizer::initialize(const DjiVideoMetadata& metadata) {
    reset();
    const auto timing = timingStatus(metadata);
    if (!timing) return timing;
    if (!metadata.calibration || metadata.imu_frames.empty()) {
        return Status::error(ErrorCode::invalid_format, "OQ101 EIS 缺少标定或帧");
    }
    auto parameters = metadata.product_schema == "oq102"
        ? makeDjiOq102EisFineTuning(*metadata.calibration)
        : makeDjiOq101EisFineTuning(*metadata.calibration);
    if (!parameters) return parameters.status();
    const auto* anchor = metadata.imu_frames.front().preferredAttitude();
    if (!anchor || anchor->imu_to_world.empty() || !validQuaternion(anchor->imu_to_world.back())) {
        return Status::error(ErrorCode::invalid_format, "OQ101 EIS 缺少有效 frame0 方向锚");
    }
    auto direction = buildDjiEisDefaultDirection(anchor->imu_to_world);
    if (!direction) return direction.status();
    parameters_ = parameters.value();
    direction_ = direction.value();
    metadata_ = &metadata;
    return Status::success();
}

Result<DjiEisRuntimeFrameMatrices> DjiOq101EisStabilizer::matrices(
    const DjiVideoMetadata& metadata, std::size_t frame_index) {
    if (metadata_ != &metadata) {
        return Status::error(ErrorCode::invalid_argument, "EIS 未初始化或 metadata 身份不一致");
    }
    if (frame_index != next_frame_ || frame_index >= metadata.imu_frames.size()) {
        return Status::error(ErrorCode::out_of_bounds, "EIS 帧必须从 0 严格递增且不越界");
    }
    auto sampled = sampleDjiOq101EisAttitude(metadata, metadata.imu_frames[frame_index]);
    if (!sampled) return sampled.status();
    auto eis = composeDjiEisAndHorizontalRotation(sampled.value(), parameters_);
    if (!eis) return eis.status();
    DjiEisRuntimeFrameMatrices output;
    output.frame_index = frame_index;
    output.direction_lock.row_major = direction_.values;
    output.eis_and_horizontal.row_major = eis.value().values;
    output.studio_view = studioView(direction_, eis.value());
    if (!std::all_of(output.studio_view.row_major.begin(),
                     output.studio_view.row_major.end(),
                     [](double value) { return std::isfinite(value); })) {
        return Status::error(ErrorCode::invalid_format,
                             "EIS Studio view 收窄产生非有限矩阵");
    }
    ++next_frame_;
    return output;
}

void DjiOq101EisStabilizer::reset() noexcept {
    metadata_ = nullptr;
    parameters_ = {};
    direction_ = {};
    next_frame_ = 0;
}

}  // namespace panostitchkit
