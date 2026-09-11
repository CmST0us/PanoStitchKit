#include "pano/recipes/studio1211/view_hold.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "pano/recipes/studio1211/projection.hpp"
#include "pano/recipes/studio1211/quaternion_slerp.hpp"

namespace pano::recipes::studio1211 {
namespace {

constexpr double kPi = 3.14159265358979323846;

bool finiteQuaternion(const Quaternion& value) noexcept {
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z) && std::isfinite(value.w);
}

}  // namespace

Quaternion viewHoldAttitudeForRow(const ViewHoldOptions& options, std::size_t row,
                                  std::size_t rowCount) {
    const auto& samples = options.currentImuToWorld;
    if (samples.size() == 1U) return normalizedForDjiViewHold(samples.front());

    if (options.sampleLayout == ViewHoldSampleLayout::sliceCenters &&
        samples.size() == rowCount) {
        // 等高切片不经过浮点坐标换算，输出行直接取同索引的姿态。
        //
        // **这条捷径当前是冗余的，但不能因此删掉。** 量过三件事：
        //
        //   1. `(row + 0.5) / n * n - 0.5` 并不精确落回 `row`——n ≤ 4096 时正向
        //      有 7.6%、反向有 40% 差那么一点（首个在 n = 3）。
        //   2. 但差的那点被 `slerpDjiCompatible` 里的 `float(t)` 吸收了：偏差在
        //      1e-16 量级，转成 float 之后恰好是 0 或 1，于是插值退化成取端点，
        //      与捷径同解。
        //   3. 所以**单独**去掉捷径零处失败；**单独**把 slerp 的 t 改成 double
        //      会被抓（20 处）；**两者同时改则失败**——耦合验证过。
        //
        // 也就是说：捷径是这条链上的第二道保险，只有在另一处复现细节也被"改好"
        // 时才显出来。删掉它等于把安全边界押在 slerp 永远用 float 上。
        const std::size_t sample = options.reverseScan ? rowCount - 1U - row : row;
        return normalizedForDjiViewHold(samples[sample]);
    }

    double position =
        (static_cast<double>(row) + 0.5) / static_cast<double>(rowCount);
    if (options.reverseScan) position = 1.0 - position;
    double samplePosition = 0.0;
    if (options.sampleLayout == ViewHoldSampleLayout::sliceCenters) {
        // 样本数与输出高度不同时仍按切片中心对齐，不引入半行偏移。
        samplePosition = position * static_cast<double>(samples.size()) - 0.5;
    } else {
        samplePosition = position * static_cast<double>(samples.size() - 1U);
    }
    samplePosition = std::clamp(samplePosition, 0.0,
                                static_cast<double>(samples.size() - 1U));
    const auto first = static_cast<std::size_t>(std::floor(samplePosition));
    const std::size_t second = std::min(first + 1U, samples.size() - 1U);
    return slerpDjiCompatible(samples[first], samples[second],
                              samplePosition - static_cast<double>(first));
}

Result<ViewHoldMap> buildViewHoldMap(std::size_t width, std::size_t height,
                                     const ViewHoldOptions& viewHold) {
    if (width == 0U || height == 0U ||
        width > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) ||
        width > std::numeric_limits<std::size_t>::max() / height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "ViewHold 坐标表的尺寸为空或溢出");
    }
    if (viewHold.enabled) {
        // 启用却没有姿态流是错误，不是"退化成不启用"——后者会让一次配置失误
        // 静默地变成"没做稳定"，而画面看起来只是抖。
        if (viewHold.currentImuToWorld.empty() ||
            !finiteQuaternion(viewHold.referenceImuToWorld) ||
            !finiteQuaternion(viewHold.panoramaToImu)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "ViewHold 需要有效的参考/当前姿态与 panoramaToImu");
        }
        for (const Quaternion& sample : viewHold.currentImuToWorld) {
            if (!finiteQuaternion(sample)) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                                 "ViewHold 的姿态流含无效四元数");
            }
        }
    }

    ViewHoldMap output;
    output.width = width;
    output.height = height;
    output.sourceCoordinates.resize(width * height);
    const Quaternion referencePanoramaToWorld =
        viewHold.enabled
            ? normalizedForDjiViewHold(
                  viewHold.referenceImuToWorld.multiplied(viewHold.panoramaToImu))
            : Quaternion{};
    const double widthScale = static_cast<double>(width) / (2.0 * kPi);
    const double heightScale = static_cast<double>(height) / kPi;

    for (std::size_t y = 0U; y < height; ++y) {
        Quaternion outputToCurrent;
        if (viewHold.enabled) {
            const Quaternion current = viewHoldAttitudeForRow(viewHold, y, height);
            const Quaternion currentPanoramaToWorld = normalizedForDjiViewHold(
                current.multiplied(viewHold.panoramaToImu));
            // 单位四元数的逆即共轭。
            // 归一化一律用 DJI 版：这条链上混用两种写法会让姿态在最后一两位
            // 漂开，而长序列上会累积。
            outputToCurrent = normalizedForDjiViewHold(
                inverseForDjiViewHold(currentPanoramaToWorld)
                    .multiplied(referencePanoramaToWorld));
        }
        for (std::size_t x = 0U; x < width; ++x) {
            auto ray = equirectangularRay(static_cast<std::uint32_t>(x),
                                          static_cast<std::uint32_t>(y),
                                          static_cast<std::uint32_t>(width),
                                          static_cast<std::uint32_t>(height));
            if (!ray) return std::move(ray).error();
            Vector3 direction = ray.value();
            if (viewHold.enabled) direction = outputToCurrent.rotate(direction);
            const double longitude = std::atan2(direction.x, direction.z);
            const double latitude =
                std::atan2(direction.y, std::hypot(direction.x, direction.z));
            const double sourceX = (longitude + kPi) * widthScale - 0.5;
            // 纬度方向夹取，经度方向**不夹**——采样时循环。夹了会让接近 ±π 的
            // 像素统统贴到同一列。
            const double sourceY =
                std::clamp((latitude + 0.5 * kPi) * heightScale - 0.5, 0.0,
                           static_cast<double>(height - 1U));
            output.sourceCoordinates[y * width + x] = {
                static_cast<float>(sourceX), static_cast<float>(sourceY)};
        }
    }
    return output;
}

}  // namespace pano::recipes::studio1211
