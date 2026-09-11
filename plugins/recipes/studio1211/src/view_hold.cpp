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
            // 用 DJI 版而不是 Core 的 `Quaternion::rotate()`：那条不归一化、
            // 对角线的结合也不同，实测已归一化输入上仍有约 74% 逐位不同。
            if (viewHold.enabled) {
                direction = rotateDjiCompatible(outputToCurrent, direction);
            }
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

namespace {

// 采样表的公共校验。x 允许到 -0.501 是因为经度方向循环采样——最左一列的左邻居
// 在图像右端，坐标可以落在 -0.5 附近。y 不允许越界：纬度方向没有环形可言。
Status validateMap(const ViewHoldMap& map, std::size_t sourceWidth,
                   std::size_t sourceHeight) {
    if (sourceWidth != map.width || sourceHeight != map.height || map.width == 0U ||
        map.height == 0U ||
        map.width > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) ||
        map.width > std::numeric_limits<std::size_t>::max() / map.height ||
        map.sourceCoordinates.size() != map.width * map.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "ViewHold 采样表与源图的尺寸或项目数不一致");
    }
    for (const ViewHoldSourceCoordinate& coordinate : map.sourceCoordinates) {
        if (!std::isfinite(coordinate.x) || !std::isfinite(coordinate.y) ||
            coordinate.x < -0.501F ||
            coordinate.x > static_cast<float>(map.width) - 0.499F ||
            coordinate.y < 0.0F ||
            coordinate.y > static_cast<float>(map.height - 1U)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "ViewHold 采样表含非有限或越界的坐标");
        }
    }
    return success();
}

// 双线性采样：x 循环、y 夹取。**在 double 上做**，最后一步才量化。
template <typename Element, std::size_t Channels, typename RowFn>
void sampleBilinear(RowFn row, std::size_t width, std::size_t height,
                    const ViewHoldSourceCoordinate& coordinate, double* output) {
    const double sourceX = static_cast<double>(coordinate.x);
    const double sourceY = std::clamp(static_cast<double>(coordinate.y), 0.0,
                                      static_cast<double>(height - 1U));
    const double xFloor = std::floor(sourceX);
    const auto signedX = static_cast<std::int64_t>(xFloor);
    const auto signedWidth = static_cast<std::int64_t>(width);
    // 两次取模：C++ 的 % 对负数返回负值，一次取模会得到负下标。
    // **两次取模**：C++ 的 % 对负数返回负值，一次取模会得到负下标，转成 size_t
    // 之后是个天文数字。变异验证过：改成裸取模，进程直接 SIGBUS。
    const auto x0 = static_cast<std::size_t>((signedX % signedWidth + signedWidth) %
                                             signedWidth);
    const std::size_t x1 = (x0 + 1U) % width;
    const auto y0 = static_cast<std::size_t>(std::floor(sourceY));
    // 这个 min 是**内存安全**的守卫，不是数值上的。
    //
    // `sourceY` 已经夹到 [0, height-1]，所以 y0 落在末行时 `ty` 恒为 0——第二行
    // 的权重是零，读到什么都不影响结果。变异验证过：去掉 min 之后零处失败。
    // 但那时读的是 `row(height)`，越出缓冲；它没崩只是因为越读的那点落在分配的
    // 富余里。**对照测不出这一条**，所以这里写清楚它为什么必须留着。
    const std::size_t y1 = std::min(y0 + 1U, height - 1U);
    const double tx = sourceX - xFloor;
    const double ty = sourceY - static_cast<double>(y0);
    const Element* row0 = row(y0);
    const Element* row1 = row(y1);
    for (std::size_t channel = 0; channel < Channels; ++channel) {
        const double top = static_cast<double>(row0[x0 * Channels + channel]) *
                               (1.0 - tx) +
                           static_cast<double>(row0[x1 * Channels + channel]) * tx;
        const double bottom = static_cast<double>(row1[x0 * Channels + channel]) *
                                  (1.0 - tx) +
                              static_cast<double>(row1[x1 * Channels + channel]) * tx;
        output[channel] = top * (1.0 - ty) + bottom * ty;
    }
}

}  // namespace

Result<platforms::host::ImageBuffer> applyViewHoldMap(
    const platforms::host::ImageSpan& source, const ViewHoldMap& map) {
    if (Status valid = source.validate(); !valid) return std::move(valid).error();
    if (Status valid = validateMap(map, source.descriptor.width,
                                   source.descriptor.height);
        !valid) {
        return std::move(valid).error();
    }
    auto allocated = platforms::host::ImageBuffer::allocate(source.descriptor);
    if (!allocated) return std::move(allocated).error();
    platforms::host::ImageBuffer output = std::move(allocated).value();
    // 只支持交错的 unorm8。平面格式没有单一的"每像素字节数"，在这条路径上也
    // 没有意义——ViewHold 重采样是逐像素的。
    const std::size_t channels = platforms::host::bytesPerPixel(
        source.descriptor.sample, source.descriptor.channels);
    if (source.descriptor.sample != SampleType::unorm8 || channels == 0U ||
        channels > 4U) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "ViewHold 的 8 位重采样只支持交错的 unorm8");
    }
    double sampled[4]{};
    for (std::size_t index = 0; index < map.sourceCoordinates.size(); ++index) {
        const auto row = [&](std::size_t y) { return source.row(y); };
        switch (channels) {
            case 1U:
                sampleBilinear<std::uint8_t, 1U>(row, map.width, map.height,
                                                 map.sourceCoordinates[index],
                                                 sampled);
                break;
            case 3U:
                sampleBilinear<std::uint8_t, 3U>(row, map.width, map.height,
                                                 map.sourceCoordinates[index],
                                                 sampled);
                break;
            default:
                sampleBilinear<std::uint8_t, 4U>(row, map.width, map.height,
                                                 map.sourceCoordinates[index],
                                                 sampled);
                break;
        }
        std::uint8_t* destination = output.pixels.data() + index * channels;
        for (std::size_t channel = 0; channel < channels; ++channel) {
            destination[channel] = static_cast<std::uint8_t>(
                std::lround(std::clamp(sampled[channel], 0.0, 255.0)));
        }
    }
    return output;
}

Result<platforms::host::Rgba16Buffer> applyViewHoldMapRgba16(
    const platforms::host::Rgba16Span& source, const ViewHoldMap& map) {
    if (Status valid = validateMap(map, source.width, source.height); !valid) {
        return std::move(valid).error();
    }
    auto allocated = platforms::host::Rgba16Buffer::allocate(source.width,
                                                             source.height);
    if (!allocated) return std::move(allocated).error();
    platforms::host::Rgba16Buffer output = std::move(allocated).value();
    double sampled[4]{};
    const auto row = [&](std::size_t y) {
        return reinterpret_cast<const std::uint16_t*>(
            reinterpret_cast<const std::uint8_t*>(source.data) + y * source.rowStride);
    };
    for (std::size_t index = 0; index < map.sourceCoordinates.size(); ++index) {
        sampleBilinear<std::uint16_t, 4U>(row, map.width, map.height,
                                          map.sourceCoordinates[index], sampled);
        std::uint16_t* destination = output.pixels.data() + index * 4U;
        for (std::size_t channel = 0; channel < 4U; ++channel) {
            destination[channel] = static_cast<std::uint16_t>(
                std::lround(std::clamp(sampled[channel], 0.0, 65535.0)));
        }
    }
    return output;
}

}  // namespace pano::recipes::studio1211
