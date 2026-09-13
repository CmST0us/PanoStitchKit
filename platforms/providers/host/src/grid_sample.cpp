#include "pano/platforms/host/grid_sample.hpp"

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

}  // namespace

Result<std::vector<float>> gridSampleBilinear(
    std::span<const float> source, std::size_t channels, std::size_t height,
    std::size_t width, std::span<const float> coordinates,
    std::size_t outHeight, std::size_t outWidth, GridSampleOptions options) {
    if (channels == 0U || height == 0U || width == 0U || outHeight == 0U ||
        outWidth == 0U) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "重采样的张量尺寸必须非零");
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
    for (std::size_t row = 0; row < outHeight; ++row) {
        for (std::size_t column = 0; column < outWidth; ++column) {
            const std::size_t at = (row * outWidth + column) * 2U;
            // 第 1 条：xy 序。
            const double x = sourceCoordinate(coordinates[at + 0U], width,
                                              options.alignCorners);
            const double y = sourceCoordinate(coordinates[at + 1U], height,
                                              options.alignCorners);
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
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const std::size_t plane = channel * height * width;
                double sum = 0.0;
                for (int vertical = 0; vertical < 2; ++vertical) {
                    const long long sampleRow = rows[vertical];
                    if (sampleRow < 0 ||
                        sampleRow >= static_cast<long long>(height)) {
                        continue;
                    }
                    for (int horizontal = 0; horizontal < 2; ++horizontal) {
                        const long long sampleColumn = columns[horizontal];
                        if (sampleColumn < 0 ||
                            sampleColumn >= static_cast<long long>(width)) {
                            continue;
                        }
                        const double weight = weights[vertical][horizontal];
                        if (weight == 0.0) continue;
                        sum += weight *
                               static_cast<double>(
                                   source[plane +
                                          static_cast<std::size_t>(sampleRow) * width +
                                          static_cast<std::size_t>(sampleColumn)]);
                    }
                }
                output[channel * outHeight * outWidth + row * outWidth + column] =
                    static_cast<float>(sum);
            }
        }
    }
    return output;
}

}  // namespace pano::platforms::host
