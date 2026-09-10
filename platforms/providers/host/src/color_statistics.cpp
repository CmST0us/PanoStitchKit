#include "pano/platforms/host/color_statistics.hpp"

#include <algorithm>
#include <cmath>

#include "edge_mask_tables.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::platforms::host {
namespace {

constexpr std::size_t kMaximumSide = 16384;
constexpr std::size_t kTileWidth = 8;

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
    int start = 0;
    int end = 0;
    // 掩码否决时是否仍然收下这一列的样本。
    bool acceptWithoutMask = false;
    float sums[4][3] = {};
    int counts[4] = {};
};

}  // namespace

Result<ColorStatistics> collectColorStatistics(
    ImageSpan first, ImageSpan second, ImageSpan comparisonMask,
    const ColorColumnGeometry& geometry, HalfRounding rounding) {
    if (Status status = first.validate(); !status) return std::move(status).error();
    if (Status status = second.validate(); !status) {
        return std::move(status).error();
    }
    if (Status status = comparisonMask.validate(); !status) {
        return std::move(status).error();
    }
    const ImageDescriptor& a = first.descriptor;
    const ImageDescriptor& b = second.descriptor;
    const ImageDescriptor& m = comparisonMask.descriptor;
    if (a.width != b.width || a.height != b.height || a.sample != b.sample ||
        a.channels != b.channels) {
        return invalid("两路图像尺寸或像素格式不一致");
    }
    if (m.width != a.width || m.height != a.height || m.sample != a.sample ||
        m.channels != a.channels) {
        return invalid("比较掩码与两路图像的尺寸或像素格式不一致");
    }
    if (a.sample != SampleType::unorm8 || !a.hasAlpha || !b.hasAlpha ||
        (a.channels != ChannelOrder::rgba && a.channels != ChannelOrder::bgra)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "颜色统计只实现了 8 bit 四通道带 alpha 的输入");
    }
    if (a.width > kMaximumSide || a.height > kMaximumSide) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "颜色统计的图像超出支持的尺寸");
    }

    const std::size_t width = a.width;
    const int height = static_cast<int>(a.height);
    if (geometry.validLeft.size() != width ||
        geometry.validRight.size() != width ||
        geometry.columnBlocks.size() != width) {
        return invalid("列几何的长度与图像宽度不一致");
    }
    for (std::size_t x = 0; x < width; ++x) {
        for (std::int32_t count : {geometry.validLeft[x], geometry.validRight[x]}) {
            if (count < 0 || count > height) {
                return invalid("列有效行数落在 [0, height] 之外");
            }
        }
        const std::int32_t block = geometry.columnBlocks[x];
        if (block < 0 || block >= 64) return invalid("列所属的块号越界");
    }

    ColorStatistics out;
    out.counts.assign(width * 4, 0);
    out.y.assign(width * 4, 0.0F);
    out.cr.assign(width * 4, 0.0F);
    out.cb.assign(width * 4, 0.0F);

    // 这里的归一化**不**过 half——与边缘光度统计不同，那边过。
    float normalized[256];
    for (unsigned index = 0; index < 256; ++index) {
        normalized[index] = static_cast<float>(index) / 255.0F;
    }
    // 有效性阈值仍然要过一次 half。
    const float alpha = roundToHalf(0.99F);
    const std::size_t maskRedChannel = channelIndex(m.channels, 0);

    const auto readPixel = [&](ImageSpan image, std::size_t x, int row,
                               float* out4) {
        const std::uint8_t* p = image.pixel(x, static_cast<std::size_t>(row));
        for (unsigned logical = 0; logical < 4; ++logical) {
            out4[logical] =
                normalized[p[channelIndex(image.descriptor.channels, logical)]];
        }
    };

    const auto processTiles = [&](std::size_t begin, std::size_t finish,
                                  auto roundHalf) {
        for (std::size_t tile = begin; tile < finish; ++tile) {
            const std::size_t firstColumn = tile * kTileWidth;
            const std::size_t lastColumn =
                std::min(firstColumn + kTileWidth, width);
            Column columns[kTileWidth];
            int firstRow = height;
            int lastRow = 0;
            for (std::size_t x = firstColumn; x < lastColumn; ++x) {
                Column& column = columns[x - firstColumn];
                column.start = height - geometry.validRight[x];
                column.end = geometry.validLeft[x];
                const float overlap = std::clamp(
                    static_cast<float>(column.end - column.start) /
                        static_cast<float>(height),
                    0.0F, 1.0F);
                column.acceptWithoutMask =
                    geometry.blockTrusted[geometry.columnBlocks[x]] &&
                    overlap > 0.95F;
                firstRow = std::min(firstRow, column.start);
                lastRow = std::max(lastRow, column.end);
            }

            for (int row = firstRow; row < lastRow; ++row) {
                for (std::size_t x = firstColumn; x < lastColumn; ++x) {
                    Column& column = columns[x - firstColumn];
                    if (row < column.start || row >= column.end) continue;
                    const std::uint8_t maskValue =
                        comparisonMask.pixel(x, static_cast<std::size_t>(row))
                            [maskRedChannel];
                    if (!(normalized[maskValue] > 0.5F ||
                          column.acceptWithoutMask)) {
                        continue;
                    }

                    float left[4];
                    float right[4];
                    readPixel(first, x, row, left);
                    readPixel(second, x, row, right);
                    const bool leftValid = !(left[3] < alpha);
                    const bool rightValid = !(right[3] < alpha);

                    // 无效样本按黑色参与，而不是被跳过：计数仍然增加。
                    // 这是参考实现的行为，改成跳过会改变均值的分母。
                    const auto toYCrCb = [](float* rgb, bool valid,
                                            float* result) {
                        for (unsigned index = 0; index < 3; ++index) {
                            rgb[index] *= static_cast<float>(valid);
                        }
                        const float luma =
                            std::fma(rgb[2], 0.114F,
                                     std::fma(rgb[1], 0.587F, rgb[0] * 0.299F));
                        result[0] = luma;
                        result[1] = std::fma(rgb[0] - luma, 0.713F, 0.5F);
                        result[2] = std::fma(rgb[2] - luma, 0.564F, 0.5F);
                    };
                    float leftColor[3];
                    float rightColor[3];
                    toYCrCb(left, leftValid, leftColor);
                    toYCrCb(right, rightValid, rightColor);

                    const auto add = [&](unsigned plane, const float* values) {
                        ++column.counts[plane];
                        for (unsigned channel = 0; channel < 3; ++channel) {
                            column.sums[plane][channel] =
                                roundHalf(column.sums[plane][channel] +
                                          values[channel]);
                        }
                    };
                    // 内部平面还要求两路都有效，且离重叠区两端各 4 行。
                    if (leftValid && rightValid && row >= column.start + 4 &&
                        row < column.end - 4) {
                        add(1, leftColor);
                        add(2, rightColor);
                    }
                    if (leftValid) add(0, leftColor);
                    if (rightValid) add(3, rightColor);
                }
            }

            for (std::size_t x = firstColumn; x < lastColumn; ++x) {
                const Column& column = columns[x - firstColumn];
                for (unsigned plane = 0; plane < 4; ++plane) {
                    const std::size_t index = x + plane * width;
                    out.counts[index] = column.counts[plane];
                    out.y[index] = column.sums[plane][0];
                    out.cr[index] = column.sums[plane][1];
                    out.cb[index] = column.sums[plane][2];
                }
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
