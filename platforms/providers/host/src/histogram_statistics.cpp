#include "pano/platforms/host/histogram_statistics.hpp"

#include <algorithm>
#include <cmath>

#include "edge_mask_tables.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::platforms::host {
namespace {

constexpr std::size_t kMaximumSide = 16384;
constexpr std::size_t kTileWidth = 8;
// 比较两路灰度时给分母加的偏置。它是 half 能表示的一个具体值，不是
// "一个小量"——换成 0.001f 会改变比值落在阈值哪一侧。
constexpr float kGrayBias = 0.00100040435791015625F;

Error invalid(std::string message) {
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     std::move(message));
}

#if defined(__aarch64__)
bool nativeHalfIsIeee() noexcept {
    std::uint64_t fpcr = 0;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    return (fpcr & ((3ULL << 22) | (1ULL << 24) | (1ULL << 19) |
                    (1ULL << 26))) == 0;
}
#endif

struct Column {
    int validA = 0;
    int validB = 0;
    int start = 0;
    int end = 0;
    int matches = 0;
    float threshold = 0.0F;
    float sumA = 0.0F;
    float sumB = 0.0F;
    float countA = 0.0F;
    float countB = 0.0F;
};

}  // namespace

Result<HistogramStatistics> collectHistogramStatistics(
    ImageSpan first, ImageSpan second, float maskedThreshold,
    float validThreshold, HalfRounding rounding) {
    if (Status status = first.validate(); !status) return std::move(status).error();
    if (Status status = second.validate(); !status) {
        return std::move(status).error();
    }
    const ImageDescriptor& a = first.descriptor;
    const ImageDescriptor& b = second.descriptor;
    if (a.width != b.width || a.height != b.height || a.sample != b.sample ||
        a.channels != b.channels) {
        return invalid("两路图像尺寸或像素格式不一致");
    }
    if (a.sample != SampleType::unorm8 || !a.hasAlpha || !b.hasAlpha ||
        (a.channels != ChannelOrder::rgba && a.channels != ChannelOrder::bgra)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "直方图统计只实现了 8 bit 四通道带 alpha 的输入");
    }
    if (a.width > kMaximumSide || a.height > kMaximumSide) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "直方图统计的图像超出支持的尺寸");
    }
    if (!std::isfinite(maskedThreshold) || !std::isfinite(validThreshold) ||
        maskedThreshold < 0.0F || maskedThreshold > 1.0F ||
        validThreshold < 0.0F || validThreshold > 1.0F) {
        return invalid("一致性阈值不在 [0,1] 内");
    }

    const std::size_t width = a.width;
    const int height = static_cast<int>(a.height);

    Result<ImageBuffer> allocated = ImageBuffer::allocate(a);
    if (!allocated) return std::move(allocated).error();

    HistogramStatistics out;
    out.comparison = std::move(allocated).value();
    out.validLeft.assign(width, 0);
    out.validRight.assign(width, 0);
    out.matches.assign(width, 0);
    out.histogram.assign(width * 48, 0);
    out.gray.assign(width * 4, 0.0F);

    const float alpha = roundToHalf(0.99F);
    const float validInHalf = roundToHalf(validThreshold);
    const float maskedInHalf = roundToHalf(maskedThreshold);
    // UNORM8 经 binary16 读入，与 texture2d<half>::read 一致。
    float normalized[256];
    for (unsigned index = 0; index < 256; ++index) {
        normalized[index] = roundToHalf(static_cast<float>(index) / 255.0F);
    }

    const auto readPixel = [&](ImageSpan image, std::size_t x, int y,
                               float* color) {
        const std::uint8_t* p = image.pixel(x, static_cast<std::size_t>(y));
        for (unsigned logical = 0; logical < 4; ++logical) {
            color[logical] =
                normalized[p[channelIndex(image.descriptor.channels, logical)]];
        }
    };
    // 亮度用 BT.709 的系数，与前面几个核的 BT.601 不同——这里统计的是
    // 感知亮度，不是要转回 RGB 的 YCbCr。
    const auto luminance = [](const float* color) {
        return std::fma(color[2], 0.0722F,
                        std::fma(color[1], 0.7152F, color[0] * 0.2126F));
    };

    const auto processTiles = [&](std::size_t begin, std::size_t finish,
                                  auto roundHalf) {
        for (std::size_t tile = begin; tile < finish; ++tile) {
            const std::size_t firstColumn = tile * kTileWidth;
            const std::size_t lastColumn =
                std::min(firstColumn + kTileWidth, width);
            Column columns[kTileWidth];

            for (int y = 0; y < height; ++y) {
                for (std::size_t x = firstColumn; x < lastColumn; ++x) {
                    Column& column = columns[x - firstColumn];
                    column.validA +=
                        normalized[first.pixel(x, y)[3]] > alpha;
                    column.validB +=
                        normalized[second.pixel(x, y)[3]] > alpha;
                }
            }

            for (std::size_t x = firstColumn; x < lastColumn; ++x) {
                Column& column = columns[x - firstColumn];
                const int validA = column.validA;
                const int validB = column.validB;
                out.validLeft[x] = validA;
                out.validRight[x] = validB;
                // 两路的有效区错开得够多时，只在真正的交叠段上取样；
                // 否则整列都算。10% 的容差来自参考实现。
                const bool restricted = height - validB < validA - height / 10;
                column.start =
                    std::clamp(restricted ? height - validB : 0, 0, height);
                column.end = std::clamp(restricted ? validA : height,
                                        column.start, height);
                // 重叠越充分，阈值越靠近 validThreshold；重叠不足时向
                // maskedThreshold 收紧。factor 被截在 [0,1]（0.2 × 5）。
                const float factor = roundHalf(
                    std::clamp(1.0F - static_cast<float>(
                                          std::max(validA + validB - height, 0)) /
                                          static_cast<float>(height),
                               0.0F, 0.2F) *
                    5.0F);
                column.threshold = roundHalf(std::fma(
                    roundHalf(maskedInHalf - validInHalf), factor, validInHalf));
            }

            for (int y = 0; y < height; ++y) {
                for (std::size_t x = firstColumn; x < lastColumn; ++x) {
                    Column& column = columns[x - firstColumn];
                    float colorA[4];
                    float colorB[4];
                    readPixel(first, x, y, colorA);
                    readPixel(second, x, y, colorB);
                    const bool inside = y >= column.start && y < column.end;
                    const bool validA = inside && !(colorA[3] < alpha);
                    const bool validB = inside && !(colorB[3] < alpha);

                    float grayA = 0.0F;
                    float grayB = 0.0F;
                    if (validA) {
                        grayA = luminance(colorA);
                        ++out.histogram[x * 48 +
                                        std::clamp(static_cast<int>(std::fma(
                                                       grayA, 23.0F, 0.5F)),
                                                   0, 23)];
                        column.sumA += grayA;
                        column.countA += 1;
                    }
                    if (validB) {
                        grayB = luminance(colorB);
                        ++out.histogram[x * 48 + 24 +
                                        std::clamp(static_cast<int>(std::fma(
                                                       grayB, 23.0F, 0.5F)),
                                                   0, 23)];
                        column.sumB += grayB;
                        column.countB += 1;
                    }
                    if (!(validA && validB)) continue;

                    float difference = 0.0F;
                    for (unsigned channel = 0; channel < 3; ++channel) {
                        difference = std::max(
                            difference,
                            std::abs(roundHalf(colorA[channel] -
                                               colorB[channel])));
                    }
                    bool rejected = difference > column.threshold;
                    if (!rejected) {
                        // 三条判据：亮度比、相对于暗侧的差、相对于亮侧的
                        // 差。任何一条超标就判不一致。
                        const float high =
                            roundHalf(std::max(grayA, grayB) + kGrayBias);
                        const float low =
                            roundHalf(std::min(grayA, grayB) + kGrayBias);
                        rejected = roundHalf(high / low) > 2.2F ||
                                   roundHalf(difference / low) >
                                       roundToHalf(1.3F) ||
                                   roundHalf(difference / high) >
                                       roundToHalf(0.3F);
                    }
                    std::uint8_t* p = out.comparison.row(
                                          static_cast<std::size_t>(y)) +
                                      x * 4;
                    p[0] = p[1] = p[2] = rejected ? 0 : 255;
                    p[3] = 255;
                    column.matches += !rejected;
                }
            }

            for (std::size_t x = firstColumn; x < lastColumn; ++x) {
                const Column& column = columns[x - firstColumn];
                out.matches[x] = column.matches;
                out.gray[x * 4] = column.sumA;
                out.gray[x * 4 + 1] = column.countA;
                out.gray[x * 4 + 2] = column.sumB;
                out.gray[x * 4 + 3] = column.countB;
            }
        }
    };

    parallelForRows(
        (width + kTileWidth - 1) / kTileWidth,
        [&](std::size_t begin, std::size_t finish) {
#if defined(__aarch64__)
            if (rounding == HalfRounding::nativeFp16 && nativeHalfIsIeee()) {
                processTiles(begin, finish, [](float value) {
                    return static_cast<float>(static_cast<__fp16>(value));
                });
                return;
            }
#else
            (void)rounding;
#endif
            processTiles(begin, finish,
                         [](float value) { return roundToHalf(value); });
        });
    return out;
}

}  // namespace pano::platforms::host
