#include "pano/recipes/studio1211/slice_sampling.hpp"

#include <cmath>
#include <limits>

namespace pano::recipes::studio1211 {
namespace {

// 夹角余弦超过这个值就退化为线性插值：再算 atan2 只会放大舍入误差。
constexpr double kLinearThreshold = 0.999999;

Error invalid(std::string message) {
    return makeError(domain::contracts, ErrorCode::invalidArgument,
                     std::move(message));
}
Error malformed(std::string message) {
    return makeError(domain::contracts, ErrorCode::invalidFormat,
                     std::move(message));
}

bool usableQuaternion(const Quaternion& value) noexcept {
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z) && std::isfinite(value.w) &&
           value.norm() > 1.0e-12;
}

}  // namespace

Quaternion quaternionSlerp(const Quaternion& first, const Quaternion& second,
                           double interpolation) noexcept {
    Quaternion adjusted = second;
    // 1.1.45 arm64 的顺序是 y 积 → FMA(x) → FMA(z) → FMA(w)。
    // 显式写出来，不依赖编译器自行选择乘加融合。
    float cosine = static_cast<float>(std::fma(
        first.w, second.w,
        std::fma(first.z, second.z,
                 std::fma(first.x, second.x, first.y * second.y))));
    // 取短弧：夹角大于 90° 时翻转一端，否则会绕远路。
    if (cosine < 0.0F) {
        adjusted = {-second.x, -second.y, -second.z, -second.w};
        cosine = -cosine;
    }

    double firstWeight = 0.0;
    double secondWeight = 0.0;
    if (static_cast<double>(cosine) > kLinearThreshold) {
        firstWeight = 1.0 - interpolation;
        secondWeight = interpolation;
    } else {
        const auto sine = static_cast<float>(
            std::sqrt(1.0 - static_cast<double>(cosine * cosine)));
        const float angle = std::atan2(sine, cosine);
        firstWeight = std::sin((1.0 - interpolation) *
                               static_cast<double>(angle)) /
                      static_cast<double>(sine);
        secondWeight =
            std::sin(interpolation * static_cast<double>(angle)) /
            static_cast<double>(sine);
    }

    const auto firstWeightFloat = static_cast<float>(firstWeight);
    const auto secondWeightFloat = static_cast<float>(secondWeight);
    const Quaternion result{
        std::fma(first.x, firstWeightFloat, adjusted.x * secondWeightFloat),
        std::fma(first.y, firstWeightFloat, adjusted.y * secondWeightFloat),
        std::fma(first.z, firstWeightFloat, adjusted.z * secondWeightFloat),
        std::fma(first.w, firstWeightFloat, adjusted.w * secondWeightFloat),
    };
    const double length = std::sqrt(std::fma(
        result.w, result.w,
        std::fma(result.z, result.z,
                 std::fma(result.x, result.x, result.y * result.y))));
    return {result.x / length, result.y / length, result.z / length,
            result.w / length};
}

Result<std::vector<Quaternion>> combineAttitudeBuffers(
    const AttitudeBuffers& buffers, std::uint32_t imuSamplingRate) {
    if (imuSamplingRate == 0 || imuSamplingRate > 1000000U) {
        return malformed("IMU 采样率必须在 1..1000000 Hz");
    }
    if (buffers.current.empty()) return malformed("本帧没有姿态可用");

    // 33 毫秒的前缀。整数除法先取每毫秒的采样数，与参考实现一致。
    const std::size_t previousPrefix =
        33U * static_cast<std::size_t>(imuSamplingRate / 1000U);
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    if (previousPrefix > kMax - buffers.current.size() ||
        previousPrefix + buffers.current.size() > kMax - buffers.next.size()) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "姿态缓冲长度溢出");
    }

    std::vector<Quaternion> combined;
    combined.reserve(previousPrefix + buffers.current.size() +
                     buffers.next.size());
    if (previousPrefix != 0) {
        if (buffers.previous.empty()) {
            // 没有上一帧就用本帧的第一条铺满前缀：索引对齐不能变。
            combined.insert(combined.end(), previousPrefix,
                            buffers.current.front());
        } else if (buffers.previous.size() >= previousPrefix) {
            combined.insert(combined.end(),
                            buffers.previous.end() -
                                static_cast<std::ptrdiff_t>(previousPrefix),
                            buffers.previous.end());
        } else {
            // 参考实现假定这里足够长，不够时会越界读。向左延展最早的
            // 可用姿态，既不越界又保持后续索引的对齐关系。
            combined.insert(combined.end(),
                            previousPrefix - buffers.previous.size(),
                            buffers.previous.front());
            combined.insert(combined.end(), buffers.previous.begin(),
                            buffers.previous.end());
        }
    }
    combined.insert(combined.end(), buffers.current.begin(),
                    buffers.current.end());
    combined.insert(combined.end(), buffers.next.begin(), buffers.next.end());

    for (const Quaternion& quaternion : combined) {
        if (!usableQuaternion(quaternion)) {
            return malformed("姿态缓冲里有非法四元数");
        }
    }
    return combined;
}

Result<std::vector<Quaternion>> sampleSliceAttitudes(
    const SliceSamplingInputs& inputs, const SliceTiming& timing,
    std::span<const Quaternion> combined) {
    if (timing.sliceCount == 0 || timing.sliceExtent <= 0 ||
        timing.sliceCount > static_cast<std::size_t>(
                                std::numeric_limits<std::int32_t>::max())) {
        return invalid("切片时序需要正的数量与正的 32 位跨度");
    }
    if (combined.empty()) return malformed("姿态缓冲为空");
    if (inputs.imuSamplingRate == 0 || inputs.imuSamplingRate > 1000000U) {
        return malformed("IMU 采样率必须在 1..1000000 Hz");
    }
    if (inputs.lroValue > static_cast<std::uint32_t>(
                              std::numeric_limits<std::int32_t>::max()) ||
        inputs.sensorHeight > static_cast<std::uint32_t>(
                                  std::numeric_limits<std::int32_t>::max())) {
        return malformed("LRO 与传感器高度必须能放进 32 位有符号数");
    }
    if (inputs.exposureDenominator == 0) return malformed("曝光时长分母为零");
    if (inputs.vsyncPosition > static_cast<std::uint32_t>(
                                   std::numeric_limits<std::int32_t>::max())) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "vsync 相位超出 32 位有符号范围");
    }
    if (inputs.specialProduct &&
        (!inputs.sensorFrameRate.has_value() ||
         !std::isfinite(*inputs.sensorFrameRate) ||
         *inputs.sensorFrameRate <= 0.0F)) {
        return malformed("53.0.0 的时序需要传感器帧率");
    }

    const auto lro = static_cast<std::int32_t>(inputs.lroValue);
    const auto sensorHeight = static_cast<std::int32_t>(inputs.sensorHeight);
    const std::int64_t readoutProduct =
        static_cast<std::int64_t>(lro) * sensorHeight;
    // 参考实现在 32 位里做这个乘法；超出范围时它的结果没有意义。
    if (readoutProduct > std::numeric_limits<std::int32_t>::max()) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "LRO 乘传感器高度超出 32 位范围");
    }
    const double totalReadoutUs = static_cast<double>(readoutProduct) / 1000.0;
    const double halfExposureUs =
        0.5 *
        (static_cast<double>(inputs.exposureNumerator) /
         static_cast<double>(inputs.exposureDenominator)) *
        1000000.0;
    if (!std::isfinite(halfExposureUs)) return invalid("曝光时长不是有限值");

    const std::int32_t samplePeriodUs =
        1000000 / static_cast<std::int32_t>(inputs.imuSamplingRate);
    // 采样周期的八分之一，向上取整。vsync 相位以它为单位。
    const std::int32_t subperiodUs = (samplePeriodUs + 7) >> 3;
    const auto vsync = static_cast<std::int32_t>(inputs.vsyncPosition);

    std::vector<Quaternion> output;
    output.reserve(timing.sliceCount);
    for (std::size_t index = 0; index < timing.sliceCount; ++index) {
        const std::int64_t difference64 =
            static_cast<std::int64_t>(index) - timing.sliceStart;
        if (difference64 < std::numeric_limits<std::int32_t>::min() ||
            difference64 > std::numeric_limits<std::int32_t>::max()) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "切片索引差超出 32 位范围");
        }
        const auto difference = static_cast<std::int32_t>(difference64);

        // 这几步刻意停在 float，直到参考实现执行 fcvt 为止。
        float rowScaled = static_cast<float>(difference) /
                          static_cast<float>(timing.sliceExtent);
        rowScaled *= static_cast<float>(lro);
        rowScaled *= static_cast<float>(sensorHeight);
        const double rowTimeUs = static_cast<double>(rowScaled) / 1000.0;

        double samplePosition = 0.0;
        if (inputs.specialProduct) {
            const auto rate = static_cast<double>(inputs.imuSamplingRate);
            const double samplesPerFrame =
                std::floor(rate /
                           static_cast<double>(*inputs.sensorFrameRate)) +
                1.0;
            const double correctionDouble = samplesPerFrame * 32000.0 / rate;
            if (correctionDouble <
                    static_cast<double>(
                        std::numeric_limits<std::int32_t>::min()) ||
                correctionDouble >
                    static_cast<double>(
                        std::numeric_limits<std::int32_t>::max())) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "53.0.0 的时序修正超出 32 位范围");
            }
            const auto correction = static_cast<std::int32_t>(correctionDouble);
            const std::int64_t adjustedItd =
                -static_cast<std::int64_t>(inputs.itdValue) - correction;
            if (adjustedItd < std::numeric_limits<std::int32_t>::min() ||
                adjustedItd > std::numeric_limits<std::int32_t>::max()) {
                return makeError(domain::contracts, ErrorCode::outOfBounds,
                                 "53.0.0 的修正后 ITD 超出 32 位范围");
            }
            const float specialOffsetUs =
                std::fma(static_cast<float>(adjustedItd) / 32000.0F, 1000000.0F,
                         33000.0F);
            const double exactSamplePeriod = 1000000.0 / rate;
            double timeUs = rowTimeUs +
                            static_cast<double>(specialOffsetUs) -
                            halfExposureUs;
            timeUs = std::fma(static_cast<double>(vsync),
                              exactSamplePeriod * 0.125, timeUs);
            samplePosition = timeUs / exactSamplePeriod;
        } else {
            double timeUs = 0.0;
            if (timing.calculationMode == 1) {
                // 居中读出：先把行时间加倍再减去整幅读出时长，等价于以
                // 画面中心为时间原点。加倍在 float 上做，不能提前转 double。
                const float doubledRowScaled = rowScaled + rowScaled;
                timeUs = static_cast<double>(doubledRowScaled) / 1000.0 -
                         totalReadoutUs +
                         static_cast<double>(inputs.itdValue) * 125.0;
                if (timing.videoMode == 2) timeUs -= halfExposureUs;
            } else {
                timeUs = rowTimeUs +
                         static_cast<double>(inputs.itdValue) * 125.0 -
                         halfExposureUs;
            }
            // vsync 相位以 (8 - phase) 个八分之一周期回退，不是以 phase 前进。
            timeUs -= static_cast<double>(subperiodUs) *
                      static_cast<double>(8 - vsync);
            samplePosition = timeUs / static_cast<double>(samplePeriodUs);
        }

        // 采样位置降到 float 之后再定位：参考实现在这里做 fcvt，
        // 保留 double 会在边界上选到相邻的一条姿态。
        const auto roundedPosition = static_cast<float>(samplePosition);
        if (!std::isfinite(roundedPosition)) {
            return malformed("算出的切片采样位置不是有限值");
        }
        const std::size_t last = combined.size() - 1U;
        std::size_t lower = 0;
        std::size_t upper = 0;
        if (roundedPosition >= static_cast<float>(last)) {
            lower = last;
            upper = last;
        } else if (roundedPosition > 0.0F) {
            lower = static_cast<std::size_t>(std::floor(roundedPosition));
            upper = static_cast<std::size_t>(std::ceil(roundedPosition));
        }
        const double fraction =
            lower == upper
                ? 0.0
                : static_cast<double>(roundedPosition -
                                      static_cast<float>(lower));
        output.push_back(
            quaternionSlerp(combined[lower], combined[upper], fraction));
    }
    return output;
}

}  // namespace pano::recipes::studio1211

namespace pano::recipes::studio1211 {

RollingSliceProfile panoRollingSliceProfile(std::int32_t calculationMode,
                                            std::int32_t videoMode) noexcept {
    RollingSliceProfile profile;
    profile.timing.sliceCount = kPanoRollingSliceCount;
    profile.timing.sliceStart = kPanoRollingSliceStart;
    profile.timing.sliceExtent = kPanoRollingSliceExtent;
    profile.timing.calculationMode = calculationMode;
    profile.timing.videoMode = videoMode;
    profile.includeNextAttitudes = videoMode == 3 || videoMode == 4;
    return profile;
}

RollingSliceProfile panoRollingActiveSliceProfile(
    std::int32_t calculationMode, std::int32_t videoMode) noexcept {
    RollingSliceProfile profile;
    // 活动区的 sliceStart 是 0，但 sliceExtent 仍是 1920——这样第 y 张的
    // 行位置与完整表第 240+y 张一致。改 extent 会让公式整体变形。
    profile.timing.sliceCount =
        static_cast<std::size_t>(kPanoRollingSliceExtent);
    profile.timing.sliceStart = 0;
    profile.timing.sliceExtent = kPanoRollingSliceExtent;
    profile.timing.calculationMode = calculationMode;
    profile.timing.videoMode = videoMode;
    profile.includeNextAttitudes = videoMode == 3 || videoMode == 4;
    return profile;
}

}  // namespace pano::recipes::studio1211
