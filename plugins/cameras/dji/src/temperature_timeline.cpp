#include "pano/cameras/dji/temperature_timeline.hpp"

#include <algorithm>

namespace pano::cameras::dji {

Result<TemperatureTimeline> TemperatureTimeline::build(
    std::span<const ExposureFrame> exposures,
    std::span<const SensorTemperatureFrame> temperatures,
    std::size_t metadataTrack) {
    TemperatureTimeline result;
    std::optional<std::uint64_t> first;
    std::uint64_t previous = 0;
    for (const ExposureFrame& exposure : exposures) {
        if (exposure.metadataTrack != metadataTrack) continue;
        if (!first.has_value()) first = exposure.frameTimestamp;
        // 时间轴必须单调。乱序说明样本被重排过，二分查找会给出错误结果。
        if (exposure.frameTimestamp < previous) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                             "温度时间轴的曝光记录不是单调递增的");
        }
        previous = exposure.frameTimestamp;
        // 时间戳是微秒，时间轴用毫秒。
        result.offsets_.push_back(static_cast<std::int64_t>(
            (exposure.frameTimestamp - *first) / 1000U));
    }
    for (const SensorTemperatureFrame& temperature : temperatures) {
        if (temperature.metadataTrack == metadataTrack) {
            result.values_.push_back(temperature.value);
        }
    }

    result.valid_ = !result.offsets_.empty() &&
                    result.offsets_.size() == result.values_.size();
    // 数量不符时清空而不是截断：错位的温度比没有温度更糟。
    if (!result.valid_) result.values_.clear();
    return result;
}

float TemperatureTimeline::atIndex(std::int64_t index) const noexcept {
    if (index < 0 ||
        static_cast<std::uint64_t>(index) >= values_.size()) {
        return -1.0F;
    }
    return values_[static_cast<std::size_t>(index)];
}

float TemperatureTimeline::atTimeMilliseconds(std::int64_t time) const noexcept {
    if (!valid_) return -1.0F;
    const auto found = std::lower_bound(offsets_.begin(), offsets_.end(), time);
    if (found == offsets_.begin()) return values_.front();
    if (found == offsets_.end()) return values_.back();
    auto index = static_cast<std::size_t>(found - offsets_.begin());
    // 内部查询夹在两个非负偏移之间，减法不会溢出。严格小于保留了
    // "中点取后一条" 的规则。
    if (time - offsets_[index - 1U] < offsets_[index] - time) --index;
    return values_[index];
}

}  // namespace pano::cameras::dji
