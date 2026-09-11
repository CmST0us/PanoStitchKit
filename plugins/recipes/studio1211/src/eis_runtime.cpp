#include "pano/recipes/studio1211/eis_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "pano/recipes/studio1211/slice_sampling.hpp"

namespace pano::recipes::studio1211 {
namespace {

bool validQuaternion(const Quaternion& q) noexcept {
    // 逐字保留参考实现的 FMA 嵌套顺序：先 x*x + y*y，再套 z、再套 w。
    const double length =
        std::fma(q.w, q.w, std::fma(q.z, q.z, std::fma(q.x, q.x, q.y * q.y)));
    return std::isfinite(length) && length > 0.0;
}

}  // namespace

EisRuntimeMatrix3 composeStudioViewMatrix(const EisRotation3d& direction,
                                          const EisRotation3d& eis) noexcept {
    // D * E：**先收窄到 float**，再用 FMA 累加。这一步与外面两次基变换的精度
    // 不同，见头文件。
    EisRotation3d product;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            const float middle = static_cast<float>(direction(row, 1)) *
                                 static_cast<float>(eis(1, column));
            const float head =
                std::fma(static_cast<float>(direction(row, 0)),
                         static_cast<float>(eis(0, column)), middle);
            product.values[static_cast<std::size_t>(row * 3 + column)] =
                std::fma(static_cast<float>(direction(row, 2)),
                         static_cast<float>(eis(2, column)), head);
        }
    }

    EisRotation3d basis;
    basis.values = {{0, 0, 1, 0, -1, 0, 1, 0, 0}};
    // 从 +0 开始逐项 double 累加——**包括零的符号**。改成 fma 或改变初值会让
    // 含零元素的那几项翻符号。
    const auto multiply = [](const EisRotation3d& a, const EisRotation3d& b) {
        EisRotation3d result;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                double sum = 0.0;
                for (int index = 0; index < 3; ++index) {
                    sum += a(row, index) * b(index, column);
                }
                result.values[static_cast<std::size_t>(row * 3 + column)] = sum;
            }
        }
        return result;
    };
    const EisRotation3d rows = multiply(multiply(basis, product), basis);

    EisRuntimeMatrix3 result;
    // 末尾转置，见头文件：wrapper 把行主序的连续值当作 GPU 的列。
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            result.rowMajor[static_cast<std::size_t>(row * 3 + column)] =
                rows(column, row);
        }
    }
    return result;
}

Status validateEisSamplingFacts(const EisSamplingFacts& facts,
                                std::uint32_t sensorWidth,
                                std::uint32_t sensorHeight) {
    if (facts.imuSamplingRate == 0U || facts.imuSamplingRate > 1000000U ||
        facts.lroValue == 0U ||
        facts.lroValue >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        facts.sensorHeight == 0U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "EIS 的采样时序字段缺失或超范围");
    }
    // 见头文件：行时间的算式写死了 959/1920，换一个传感器尺寸没有意义。
    if (sensorWidth != 3840U || sensorHeight != 3840U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "这条 EIS 链只支持 3840×3840 的传感器");
    }
    const auto itd = static_cast<std::int64_t>(facts.itdValue) * 125;
    if (itd < std::numeric_limits<std::int32_t>::min() ||
        itd > std::numeric_limits<std::int32_t>::max()) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "ITD×125 超出 int32");
    }
    return success();
}

Result<Quaternion> sampleOq101EisAttitude(
    const EisSamplingFacts& facts, const std::vector<Quaternion>& current,
    const std::vector<Quaternion>& previous) {
    if (current.empty() || facts.exposureNumerator < 0 ||
        facts.exposureDenominator <= 0 || facts.vsyncPosition > 7U) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "EIS 的姿态、曝光或 vsync 无效");
    }
    // 见头文件：previous 为空时**复制当前组**。
    const std::vector<Quaternion>& earlier = previous.empty() ? current : previous;
    for (const std::vector<Quaternion>* group : {&earlier, &current}) {
        if (group->size() >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "EIS 姿态组超出 int32");
        }
        for (const Quaternion& value : *group) {
            if (!validQuaternion(value)) {
                return makeError(domain::contracts, ErrorCode::invalidFormat,
                                 "EIS 姿态组含无效四元数");
            }
        }
    }

    const std::size_t prefix = 33U * (facts.imuSamplingRate / 1000U);
    if (current.size() >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) - prefix) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                         "EIS 合并姿态组超出 int32");
    }
    const std::size_t count = prefix + current.size();
    const auto at = [&](std::size_t index) -> const Quaternion& {
        if (index >= prefix) return current[index - prefix];
        const auto earlierIndex = static_cast<std::int64_t>(earlier.size()) -
                                  static_cast<std::int64_t>(prefix) +
                                  static_cast<std::int64_t>(index);
        return earlier[static_cast<std::size_t>(
            std::max<std::int64_t>(0, earlierIndex))];
    };

    // 行时间在 **float** 上连乘三次。统一成 double 会改变落到哪一对姿态之间。
    float rowTime = 959.0F / 1920.0F;
    rowTime *= static_cast<float>(facts.lroValue);
    rowTime *= static_cast<float>(facts.sensorHeight);
    const double exposure = (static_cast<double>(facts.exposureNumerator) /
                             static_cast<double>(facts.exposureDenominator)) *
                            1000000.0 * 0.5;
    const auto period =
        1000000 / static_cast<std::int32_t>(facts.imuSamplingRate);
    const auto phase = static_cast<std::int32_t>(facts.vsyncPosition);
    double position = static_cast<double>(rowTime) / 1000.0 +
                      static_cast<double>(facts.itdValue * 125) - exposure;
    // 整数除法在前、乘法在后：`(period / 8) * (8 - phase)`，不是
    // `period * (8 - phase) / 8`。两者在 period 不是 8 的倍数时不同。
    position -= static_cast<double>((period / 8) * (8 - phase));
    const auto rounded = static_cast<float>(position / static_cast<double>(period));
    if (!std::isfinite(rounded)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "EIS 采样位置非有限");
    }

    const auto index = [&](double value) {
        return static_cast<std::size_t>(
            std::clamp(value, 0.0, static_cast<double>(count - 1U)));
    };
    const std::size_t lower = index(std::floor(rounded));
    const std::size_t upper = index(std::ceil(rounded));
    const double fraction =
        lower == upper ? 0.0
                       : static_cast<double>(rounded - static_cast<float>(lower));
    const Quaternion output = quaternionSlerp(at(lower), at(upper), fraction);
    if (!validQuaternion(output)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
                         "EIS 的 SLERP 产生了无效四元数");
    }
    return output;
}

}  // namespace pano::recipes::studio1211
