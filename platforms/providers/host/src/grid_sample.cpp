#include "pano/platforms/host/grid_sample.hpp"

#include <algorithm>
#include <cmath>

namespace pano::platforms::host {
namespace {

// 归一化坐标 → 源坐标。见头文件第 3 条。
double sourceCoordinate(double normalized, std::size_t extent,
                        bool alignCorners) noexcept {
    const double size = static_cast<double>(extent);
    if (alignCorners) {
        return (normalized + 1.0) / 2.0 * (size - 1.0);
    }
    return ((normalized + 1.0) * size - 1.0) / 2.0;
}

// 把坐标镜像折回 [low, high]。周期是 2*(high-low)，折点在两端。
double reflect(double value, double low, double high) noexcept {
    if (high <= low) return low;
    const double span = (high - low) * 2.0;
    double shifted = std::fmod(value - low, span);
    if (shifted < 0.0) shifted += span;
    return shifted <= (high - low) ? low + shifted : low + span - shifted;
}

// 一批的数值规则。**单张版与批量版共用这一份**：两份分开写的话，头文件那四条
// 约定就有两处实现，而它们不一致时两个入口都不会报错。
void sampleOne(std::span<const float> source, std::size_t channels,
               std::size_t height, std::size_t width,
               std::span<const float> coordinates, std::size_t outHeight,
               std::size_t outWidth, GridSampleOptions options,
               std::span<float> destination) noexcept {
    for (std::size_t row = 0; row < outHeight; ++row) {
        for (std::size_t column = 0; column < outWidth; ++column) {
            const std::size_t at = (row * outWidth + column) * 2U;
            // 第 1 条：xy 序。
            double x = sourceCoordinate(coordinates[at + 0U], width,
                                        options.alignCorners);
            double y = sourceCoordinate(coordinates[at + 1U], height,
                                        options.alignCorners);
            if (options.padding == GridSamplePadding::reflection) {
                // **先折坐标，再取邻居。** 折的区间随 alignCorners 变：为真时是
                // `[0, n-1]`（像素中心），为假时是 `[-0.5, n-0.5]`（像素边界）。
                const double lowX = options.alignCorners ? 0.0 : -0.5;
                const double highX = options.alignCorners
                    ? static_cast<double>(width) - 1.0
                    : static_cast<double>(width) - 0.5;
                const double lowY = options.alignCorners ? 0.0 : -0.5;
                const double highY = options.alignCorners
                    ? static_cast<double>(height) - 1.0
                    : static_cast<double>(height) - 0.5;
                x = reflect(x, lowX, highX);
                y = reflect(y, lowY, highY);
            }
            const double leftEdge = std::floor(x);
            const double topEdge = std::floor(y);
            const double dx = x - leftEdge;
            const double dy = y - topEdge;
            const long long left = static_cast<long long>(leftEdge);
            const long long top = static_cast<long long>(topEdge);
            // 第 4 条：四个邻居各自判界，越界的那个贡献 0 —— 权重照算。
            const long long columns[2] = {left, left + 1};
            const long long rows[2] = {top, top + 1};
            const double weights[2][2] = {{(1.0 - dy) * (1.0 - dx), (1.0 - dy) * dx},
                                          {dy * (1.0 - dx), dy * dx}};
            const bool zeroPadding = options.padding == GridSamplePadding::zeros;
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const std::size_t plane = channel * height * width;
                double sum = 0.0;
                for (int vertical = 0; vertical < 2; ++vertical) {
                    const long long sampleRow = rows[vertical];
                    if (zeroPadding &&
                        (sampleRow < 0 ||
                         sampleRow >= static_cast<long long>(height))) {
                        continue;
                    }
                    const std::size_t clampedRow = static_cast<std::size_t>(
                        std::min<long long>(std::max<long long>(sampleRow, 0),
                                            static_cast<long long>(height) - 1));
                    for (int horizontal = 0; horizontal < 2; ++horizontal) {
                        const long long sampleColumn = columns[horizontal];
                        if (zeroPadding &&
                            (sampleColumn < 0 ||
                             sampleColumn >= static_cast<long long>(width))) {
                            continue;
                        }
                        const double weight = weights[vertical][horizontal];
                        if (weight == 0.0) continue;
                        // border 与 reflection 都在这里夹取：reflection 的坐标已经
                        // 折回界内，剩下的越界只可能是最后半个像素的邻居。
                        const std::size_t clampedColumn = static_cast<std::size_t>(
                            std::min<long long>(std::max<long long>(sampleColumn, 0),
                                                static_cast<long long>(width) - 1));
                        sum += weight *
                               static_cast<double>(
                                   source[plane + clampedRow * width + clampedColumn]);
                    }
                }
                destination[channel * outHeight * outWidth + row * outWidth + column] =
                    static_cast<float>(sum);
            }
        }
    }
}

Error nonZero() {
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     "重采样的张量尺寸必须非零");
}

}  // namespace

Result<std::vector<float>> gridSampleBilinear(
    std::span<const float> source, std::size_t channels, std::size_t height,
    std::size_t width, std::span<const float> coordinates,
    std::size_t outHeight, std::size_t outWidth, GridSampleOptions options) {
    if (channels == 0U || height == 0U || width == 0U || outHeight == 0U ||
        outWidth == 0U) {
        return nonZero();
    }
    if (source.size() != channels * height * width) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "源张量的元素数与声明的 [1,C,H,W] 不符");
    }
    if (coordinates.size() != outHeight * outWidth * 2U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "坐标张量的元素数与声明的 [1,H,W,2] 不符");
    }

    std::vector<float> output(channels * outHeight * outWidth, 0.0F);
    sampleOne(source, channels, height, width, coordinates, outHeight, outWidth,
              options, output);
    return output;
}

Status gridSampleBilinearBatch(
    std::span<const float> source, std::size_t batch, std::size_t channels,
    std::size_t height, std::size_t width, std::span<const float> coordinates,
    std::size_t outHeight, std::size_t outWidth, std::span<float> destination,
    GridSampleOptions options) {
    if (batch == 0U || channels == 0U || height == 0U || width == 0U ||
        outHeight == 0U || outWidth == 0U) {
        return nonZero();
    }
    const std::size_t sourceStride = channels * height * width;
    const std::size_t coordinateStride = outHeight * outWidth * 2U;
    const std::size_t destinationStride = channels * outHeight * outWidth;
    if (source.size() != batch * sourceStride) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "源张量的元素数与声明的 [N,C,H,W] 不符");
    }
    if (coordinates.size() != batch * coordinateStride) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "坐标张量的元素数与声明的 [N,H,W,2] 不符");
    }
    if (destination.size() != batch * destinationStride) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "目标张量的元素数与声明的 [N,C,H,W] 不符");
    }
    for (std::size_t index = 0; index < batch; ++index) {
        sampleOne(source.subspan(index * sourceStride, sourceStride), channels,
                  height, width,
                  coordinates.subspan(index * coordinateStride, coordinateStride),
                  outHeight, outWidth, options,
                  destination.subspan(index * destinationStride, destinationStride));
    }
    return {};
}

}  // namespace pano::platforms::host
