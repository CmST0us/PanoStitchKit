#include "pano/platforms/host/edge_light.hpp"

#include <algorithm>
#include <cmath>

#include "edge_mask_tables.hpp"
#include "pano/platforms/host/metal_compatible_math.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::platforms::host {
namespace {

// 掩码与统计的列跨度固定 1920，与实际宽度无关：下游按这个跨度索引。
constexpr std::size_t kInfoStride = 1920;
constexpr std::size_t kMaximumWidth = 1920;
constexpr std::size_t kMaximumHeight = 16384;
// 一个 tile 内的列共享一次 y 扫描：邻近列的像素在同一条缓存行上，
// 而每列的累加状态足够小，能一直留在 L1。
constexpr std::size_t kTileWidth = 8;

Error invalid(std::string message) {
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     std::move(message));
}

#if defined(__aarch64__)
// FPCR 必须是 IEEE half、就近偶数、且 float 与 half 的次正规都开启。
// 检查放在 worker 里做：复用的 worker 线程不一定继承调用方的 FPCR。
bool nativeHalfEnvironmentIsIeee() noexcept {
    std::uint64_t fpcr = 0;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    constexpr std::uint64_t incompatible =
        (3ULL << 22) | (1ULL << 24) | (1ULL << 19) | (1ULL << 26);
    return (fpcr & incompatible) == 0;
}

float roundToHalfNative(float value) noexcept {
    const __fp16 rounded = static_cast<__fp16>(value);
    return static_cast<float>(rounded);
}
#endif

// 一列的重叠几何与累加状态。
struct Column {
    int overlap = 0;
    int start = 0;
    int low = 0;
    int high = 0;
    float missing = 0.0F;
    float inverseSpan = 0.0F;
    float edge = 0.0F;
    int counts[8] = {};
    float sums[8][3] = {};
    float luminance = 0.0F;
};

// 从两路的有效计数解出这一列的重叠区与取样窗口。
//
// missing 是"没有重叠的比例"。重叠很少时窗口向外扩 5% 高度，让统计还有
// 样本可用；重叠存在时两端各收 4 行，避开遮罩边界上的过渡像素。
Column solveColumn(int leftCount, int rightCount, int height, unsigned eye) {
    Column column;
    column.overlap = std::max(leftCount - height + rightCount, 0);
    column.start = height - rightCount;
    const int end = leftCount;
    column.low = column.start;
    column.high = end;
    column.missing = std::fma(-static_cast<float>(column.overlap),
                              metalFastReciprocal(static_cast<float>(height)),
                              1.0F);
    const int margin =
        static_cast<int>(std::ceil(static_cast<float>(height) * 0.05F));
    if (eye == 0 && column.missing > 0.3F) {
        column.low = std::clamp(column.start - margin, 0, height);
    } else if (eye != 0 && column.missing > 0.3F) {
        column.high = std::clamp(end + margin, 0, height);
    }
    if (column.missing > 1e-4F) {
        column.low = std::clamp(column.start + 4, 0, height);
        column.high = std::clamp(end - 4, 0, height);
    }
    column.inverseSpan =
        column.overlap > 1
            ? metalFastReciprocal(static_cast<float>(column.overlap) - 1.0F)
            : 0.0F;
    column.edge =
        column.overlap > 0
            ? std::max(0.1F, 4.0F * metalFastReciprocal(
                                        static_cast<float>(column.overlap)))
            : 0.1F;
    return column;
}

void writeColumnOutputs(const Column& column, std::size_t x,
                        std::vector<float>& infos, float& forwardCurve) {
    for (unsigned region = 0; region < 8; ++region) {
        for (unsigned channel = 0; channel < 3; ++channel) {
            infos[(channel * 8 + region) * kInfoStride + x] =
                column.sums[region][channel];
        }
        infos[(24 + region) * kInfoStride + x] =
            static_cast<float>(column.counts[region]);
    }
    // 1e-5 不是"防止除零"的装饰：重叠为 0 时它决定曲线的量级。
    forwardCurve =
        column.luminance * 255.0F *
        metalFastReciprocal(
            std::fma(static_cast<float>(column.overlap), 0.4F, 1e-5F));
}

// 直方图按列归到 64 个块里。宽度不足 64 时每列自成一块，多出的列并入
// 最后一块——这与着色器的整数除法一致。
void mergeHistogram(const std::vector<std::int32_t>& bins, std::size_t width,
                    std::vector<std::int32_t>& histogram) {
    const std::size_t columnsPerBlock = std::max(width / 64, std::size_t{1});
    for (std::size_t x = 0; x < width; ++x) {
        const std::size_t block =
            std::min(x / columnsPerBlock, std::size_t{63});
        for (unsigned bin = 0; bin < 16; ++bin) {
            histogram[block * 16 + bin] += bins[x * 16 + bin];
        }
    }
}

}  // namespace

Result<EdgeLightStatistics> collectEdgeLight(
    ImageSpan image, ImageSpan mask, const std::vector<std::int32_t>& left,
    const std::vector<std::int32_t>& right, unsigned eye,
    HalfRounding rounding) {
    if (Status status = image.validate(); !status) return std::move(status).error();
    if (Status status = mask.validate(); !status) return std::move(status).error();
    const ImageDescriptor& a = image.descriptor;
    const ImageDescriptor& m = mask.descriptor;
    if (a.sample != SampleType::unorm8 || !a.hasAlpha ||
        (a.channels != ChannelOrder::rgba && a.channels != ChannelOrder::bgra)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "边缘光度统计只实现了 8 bit 四通道带 alpha 的输入");
    }
    if (m.sample != SampleType::unorm8 || m.channels != ChannelOrder::rgba) {
        return invalid("掩码必须是 RGBA8");
    }
    if (a.width != m.width || a.height != m.height) {
        return invalid("掩码与图像尺寸不一致");
    }
    if (a.width > kMaximumWidth || a.height > kMaximumHeight) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "边缘光度统计的图像超出支持的尺寸");
    }
    if (left.size() != a.width || right.size() != a.width || eye > 1) {
        return invalid("列计数长度与图像宽度不一致，或视角编号无效");
    }
    const std::size_t width = a.width;
    const int height = static_cast<int>(a.height);
    for (std::size_t x = 0; x < width; ++x) {
        if (left[x] < 0 || right[x] < 0 || left[x] > height ||
            right[x] > height) {
            return invalid("列计数落在 [0, height] 之外");
        }
    }

    EdgeLightStatistics out;
    for (std::vector<float>& curve : out.curves) curve.resize(width);
    out.histogram.assign(1024, 0);
    out.infos.assign(32 * kInfoStride, 0.0F);
    // 每一列独占自己的桶，并行结束后再按整数精确合并。
    std::vector<std::int32_t> bins(width * 16, 0);

    const std::size_t redChannel = channelIndex(a.channels, 0);
    const std::size_t blueChannel = channelIndex(a.channels, 2);

    // 归一化表**始终**用可移植舍入建，即使像素累加走原生 half：原实现
    // 就是这样，而这张表决定了有效性判定落在哪个字节上。
    float normalized[256];
    for (unsigned index = 0; index < 256; ++index) {
        normalized[index] = roundToHalf(static_cast<float>(index) / 255.0F);
    }

    const auto processTiles = [&](std::size_t begin, std::size_t finish,
                                  auto roundHalf) {
        for (std::size_t tile = begin; tile < finish; ++tile) {
            const std::size_t first = tile * kTileWidth;
            const std::size_t last = std::min(first + kTileWidth, width);
            Column columns[kTileWidth];
            int firstRow = height;
            int lastRow = 0;
            for (std::size_t x = first; x < last; ++x) {
                columns[x - first] =
                    solveColumn(left[x], right[x], height, eye);
                firstRow = std::min(firstRow, columns[x - first].low);
                lastRow = std::max(lastRow, columns[x - first].high);
            }

            for (int y = firstRow; y < lastRow; ++y) {
                for (std::size_t x = first; x < last; ++x) {
                    Column& column = columns[x - first];
                    if (y < column.low || y >= column.high) continue;
                    const std::uint8_t* p = image.pixel(x, y);
                    if (normalized[p[3]] < 0.99F) continue;
                    const float t =
                        column.overlap > 1
                            ? std::clamp((static_cast<float>(y) -
                                          static_cast<float>(column.start)) *
                                             column.inverseSpan,
                                         0.0F, 1.0F)
                            : 0.0F;
                    // 重叠充足、或位置落在中段之外时，还要求掩码判定
                    // 这一像素两路一致。
                    if ((column.missing < 0.3F || (t > 0.1F && t < 0.9F)) &&
                        !(normalized[mask.pixel(x, y)[0]] > 0.5F)) {
                        continue;
                    }

                    const float r = normalized[p[redChannel]];
                    const float g = normalized[p[1]];
                    const float b = normalized[p[blueChannel]];
                    const float luma =
                        std::fma(b, 0.114F, std::fma(g, 0.587F, r * 0.299F));
                    const float color[] = {
                        roundHalf(luma), roundHalf(std::fma(r - luma, 0.713F, 0.5F)),
                        roundHalf(std::fma(b - luma, 0.564F, 0.5F))};

                    const bool regions[] = {t < column.edge,
                                            t < 0.3F,
                                            t >= 0.05F && t < 0.35F,
                                            t >= 0.2F && t < 0.6F,
                                            t >= 0.4F && t < 0.8F,
                                            t >= 0.65F && t < 0.95F,
                                            t >= 0.7F,
                                            t >= 1.0F - column.edge};
                    for (unsigned region = 0; region < 8; ++region) {
                        if (!regions[region]) continue;
                        ++column.counts[region];
                        for (unsigned channel = 0; channel < 3; ++channel) {
                            column.sums[region][channel] = roundHalf(
                                column.sums[region][channel] + color[channel]);
                        }
                    }
                    if (t >= 0.3F && t < 0.7F) {
                        // 亮度累加**不**过 half，与区间和不同。
                        column.luminance += color[0];
                        ++bins[x * 16 +
                               std::clamp(static_cast<int>(
                                              std::fma(luma, 15.0F, 0.5F)),
                                          0, 15)];
                    }
                }
            }

            for (std::size_t x = first; x < last; ++x) {
                float curve = 0.0F;
                writeColumnOutputs(columns[x - first], x, out.infos, curve);
                out.curves[0][x] = curve;
                out.curves[1][width - 1 - x] = curve;
            }
        }
    };

    parallelForRows(
        (width + kTileWidth - 1) / kTileWidth,
        [&](std::size_t begin, std::size_t finish) {
#if defined(__aarch64__)
            if (rounding == HalfRounding::nativeFp16 &&
                nativeHalfEnvironmentIsIeee()) {
                processTiles(begin, finish, [](float value) {
                    return roundToHalfNative(value);
                });
                return;
            }
#else
            (void)rounding;
#endif
            processTiles(begin, finish,
                         [](float value) { return roundToHalf(value); });
        });

    mergeHistogram(bins, width, out.histogram);
    return out;
}

Result<EdgeMaskStatistics> collectEdgeMask(ImageSpan first, ImageSpan second,
                                           float threshold) {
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
                         "掩码统计只实现了 8 bit 四通道带 alpha 的输入");
    }
    if (a.width < 32 || a.width > kMaximumHeight || a.height > kMaximumHeight) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "掩码统计的图像超出支持的尺寸");
    }
    if (!std::isfinite(threshold) || threshold < 0.0F || threshold > 1.0F) {
        return invalid("图像差异阈值不在 [0,1] 内");
    }

    ImageDescriptor maskDescriptor = a;
    // 掩码固定 RGBA8：三个通道分别是两路的有效性与一致性，与输入的
    // 字节顺序无关。
    maskDescriptor.channels = ChannelOrder::rgba;
    maskDescriptor.hasAlpha = true;
    maskDescriptor.color = ColorSpec{};
    Result<ImageBuffer> allocated = ImageBuffer::allocate(maskDescriptor);
    if (!allocated) return std::move(allocated).error();

    EdgeMaskStatistics out;
    out.mask = std::move(allocated).value();
    for (std::vector<std::int32_t>& column : out.columns) {
        column.assign(a.width, 0);
    }

    const EdgeMaskByteTables tables(threshold);
    const std::size_t width = a.width;
    const std::size_t height = a.height;
    // 每个 worker 独占完整的列块与其整数桶。先横穿一条缓存行再换行，
    // 避免为相邻列反复取整幅图像，也就不需要原子合并。
    constexpr std::size_t maskTileWidth = 16;

    parallelForRows((width + maskTileWidth - 1) / maskTileWidth,
                    [&](std::size_t begin, std::size_t end) {
        for (std::size_t tile = begin; tile < end; ++tile) {
            const std::size_t last =
                std::min((tile + 1) * maskTileWidth, width);
            for (std::size_t y = 0; y < height; ++y) {
                for (std::size_t x = tile * maskTileWidth; x < last; ++x) {
                    const std::uint8_t* p = first.pixel(x, y);
                    const std::uint8_t* q = second.pixel(x, y);
                    const bool leftValid =
                        tables.normalized[p[3]] > tables.alpha;
                    const bool rightValid =
                        tables.normalized[q[3]] > tables.alpha;
                    // 两路格式相同，因此"最大 RGB 差"与通道顺序无关，
                    // 这里按物理通道比较即可。
                    const bool match =
                        leftValid && rightValid && p[0] >= tables.lower[q[0]] &&
                        p[0] <= tables.upper[q[0]] &&
                        p[1] >= tables.lower[q[1]] &&
                        p[1] <= tables.upper[q[1]] &&
                        p[2] >= tables.lower[q[2]] && p[2] <= tables.upper[q[2]];
                    std::uint8_t* target = out.mask.row(y) + x * 4;
                    target[0] = leftValid ? 255 : 0;
                    target[1] = rightValid ? 255 : 0;
                    target[2] = match ? 255 : 0;
                    out.columns[0][x] += leftValid;
                    out.columns[1][x] += rightValid;
                    out.columns[2][x] += match;
                }
            }
        }
    });
    return out;
}

Result<EdgeFrameInput> collectEdgeFrameInput(ImageSpan first, ImageSpan second,
                                             float threshold,
                                             HalfRounding rounding) {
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
                         "边缘统计只实现了 8 bit 四通道带 alpha 的输入");
    }
    if (a.width < 32 || a.width > kMaximumWidth || a.height > kMaximumHeight) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "边缘统计的图像超出支持的尺寸");
    }
    if (!std::isfinite(threshold) || threshold < 0.0F || threshold > 1.0F) {
        return invalid("图像差异阈值不在 [0,1] 内");
    }

    const std::size_t width = a.width;
    const int height = static_cast<int>(a.height);
    EdgeFrameInput out;
    for (std::vector<std::int32_t>& counts : out.columns) counts.assign(width, 0);
    for (std::vector<float>& curve : out.curves) curve.assign(width, 0.0F);
    for (std::vector<std::int32_t>& histogram : out.histogram) {
        histogram.assign(1024, 0);
    }
    for (std::vector<float>& infos : out.lightInfos) {
        infos.assign(32 * kInfoStride, 0.0F);
    }
    std::array<std::vector<std::int32_t>, 2> bins;
    for (std::vector<std::int32_t>& item : bins) item.assign(width * 16, 0);

    const EdgeMaskByteTables tables(threshold);
    const std::size_t redChannel = channelIndex(a.channels, 0);
    const std::size_t blueChannel = channelIndex(a.channels, 2);
    const ImageSpan images[] = {first, second};

    const auto processTiles = [&](std::size_t begin, std::size_t finish,
                                  auto roundHalf) {
        for (std::size_t tile = begin; tile < finish; ++tile) {
            const std::size_t first_x = tile * kTileWidth;
            const std::size_t last_x = std::min(first_x + kTileWidth, width);

            // 光度统计只依赖本 tile 的列计数，先把计数算完，再在两路的
            // 像素还留在缓存里时一并消费。不需要整幅掩码，也不需要在
            // worker 之间加屏障。
            for (int y = 0; y < height; ++y) {
                for (std::size_t x = first_x; x < last_x; ++x) {
                    const std::uint8_t* p = first.pixel(x, y);
                    const std::uint8_t* q = second.pixel(x, y);
                    const bool leftValid =
                        tables.normalized[p[3]] > tables.alpha;
                    const bool rightValid =
                        tables.normalized[q[3]] > tables.alpha;
                    const bool match =
                        leftValid && rightValid && p[0] >= tables.lower[q[0]] &&
                        p[0] <= tables.upper[q[0]] &&
                        p[1] >= tables.lower[q[1]] &&
                        p[1] <= tables.upper[q[1]] &&
                        p[2] >= tables.lower[q[2]] && p[2] <= tables.upper[q[2]];
                    out.columns[0][x] += leftValid;
                    out.columns[1][x] += rightValid;
                    out.columns[2][x] += match;
                }
            }

            Column columns[2][kTileWidth];
            int firstRow = height;
            int lastRow = 0;
            for (unsigned eye = 0; eye < 2; ++eye) {
                for (std::size_t x = first_x; x < last_x; ++x) {
                    columns[eye][x - first_x] = solveColumn(
                        out.columns[0][x], out.columns[1][x], height, eye);
                    firstRow = std::min(firstRow, columns[eye][x - first_x].low);
                    lastRow = std::max(lastRow, columns[eye][x - first_x].high);
                }
            }

            // 交错的是两路，不是一列内的行：每一次 half 求和与亮度累加
            // 都保持公开收集器的 y 顺序。
            for (int y = firstRow; y < lastRow; ++y) {
                for (std::size_t x = first_x; x < last_x; ++x) {
                    // 掩码的红通道是**第一路**的有效性，分析第二路时
                    // 用的也是它。匹配通道只在上面的列计数里用到。
                    const bool maskValid =
                        tables.normalized[first.pixel(x, y)[3]] > tables.alpha;
                    for (unsigned eye = 0; eye < 2; ++eye) {
                        Column& column = columns[eye][x - first_x];
                        if (y < column.low || y >= column.high) continue;
                        const std::uint8_t* p = images[eye].pixel(x, y);
                        if (tables.normalized[p[3]] < 0.99F) continue;
                        const float t =
                            column.overlap > 1
                                ? std::clamp((static_cast<float>(y) -
                                              static_cast<float>(column.start)) *
                                                 column.inverseSpan,
                                             0.0F, 1.0F)
                                : 0.0F;
                        if ((column.missing < 0.3F || (t > 0.1F && t < 0.9F)) &&
                            !maskValid) {
                            continue;
                        }

                        const float r = tables.normalized[p[redChannel]];
                        const float g = tables.normalized[p[1]];
                        const float blue = tables.normalized[p[blueChannel]];
                        const float luma = std::fma(
                            blue, 0.114F, std::fma(g, 0.587F, r * 0.299F));
                        const float color[] = {
                            roundHalf(luma),
                            roundHalf(std::fma(r - luma, 0.713F, 0.5F)),
                            roundHalf(std::fma(blue - luma, 0.564F, 0.5F))};

                        const bool regions[] = {t < column.edge,
                                                t < 0.3F,
                                                t >= 0.05F && t < 0.35F,
                                                t >= 0.2F && t < 0.6F,
                                                t >= 0.4F && t < 0.8F,
                                                t >= 0.65F && t < 0.95F,
                                                t >= 0.7F,
                                                t >= 1.0F - column.edge};
                        for (unsigned region = 0; region < 8; ++region) {
                            if (!regions[region]) continue;
                            ++column.counts[region];
                            for (unsigned channel = 0; channel < 3; ++channel) {
                                column.sums[region][channel] =
                                    roundHalf(column.sums[region][channel] +
                                              color[channel]);
                            }
                        }
                        if (t >= 0.3F && t < 0.7F) {
                            column.luminance += color[0];
                            ++bins[eye][x * 16 +
                                        std::clamp(
                                            static_cast<int>(
                                                std::fma(luma, 15.0F, 0.5F)),
                                            0, 15)];
                        }
                    }
                }
            }

            for (unsigned eye = 0; eye < 2; ++eye) {
                for (std::size_t x = first_x; x < last_x; ++x) {
                    float curve = 0.0F;
                    writeColumnOutputs(columns[eye][x - first_x], x,
                                       out.lightInfos[eye], curve);
                    out.curves[eye * 2][x] = curve;
                    out.curves[eye * 2 + 1][width - 1 - x] = curve;
                }
            }
        }
    };

    parallelForRows(
        (width + kTileWidth - 1) / kTileWidth,
        [&](std::size_t begin, std::size_t finish) {
#if defined(__aarch64__)
            if (rounding == HalfRounding::nativeFp16 &&
                nativeHalfEnvironmentIsIeee()) {
                processTiles(begin, finish, [](float value) {
                    return roundToHalfNative(value);
                });
                return;
            }
#else
            (void)rounding;
#endif
            processTiles(begin, finish,
                         [](float value) { return roundToHalf(value); });
        });

    for (unsigned eye = 0; eye < 2; ++eye) {
        mergeHistogram(bins[eye], width, out.histogram[eye]);
    }
    return out;
}

}  // namespace pano::platforms::host
