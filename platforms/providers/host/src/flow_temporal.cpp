#include "pano/platforms/host/flow_temporal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "edge_mask_tables.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::platforms::host {
namespace {

constexpr std::size_t kMaximumSide = 16384;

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

// OpenCV 的 BORDER_REFLECT_101：边界像素本身不重复。
std::size_t reflect101(std::int64_t index, std::size_t size) noexcept {
    if (size <= 1) return 0;
    const std::int64_t last = static_cast<std::int64_t>(size - 1);
    while (index < 0 || index > last) {
        index = index < 0 ? -index : 2 * last - index;
    }
    return static_cast<std::size_t>(index);
}

FlowBuffer copyFlow(FlowSpan source) {
    FlowBuffer output;
    output.width = source.width;
    output.height = source.height;
    output.rowStride = source.width * 2;
    output.values.resize(output.rowStride * output.height);
    for (std::size_t y = 0; y < source.height; ++y) {
        std::copy_n(source.row(y), source.width * 2,
                    output.values.data() + y * output.rowStride);
    }
    return output;
}

Status validateFinite(FlowSpan flow, const char* what) {
    for (std::size_t y = 0; y < flow.height; ++y) {
        for (std::size_t index = 0; index < flow.width * 2; ++index) {
            if (!std::isfinite(flow.row(y)[index])) return invalid(what);
        }
    }
    return success();
}

}  // namespace

Result<FlowBuffer> wrapFlowEdges(FlowSpan source) {
    if (Status status = source.validate(); !status) {
        return std::move(status).error();
    }
    constexpr std::size_t edge = kFlowEdgeWidth;
    constexpr std::size_t span = edge * 2;
    constexpr int radius = static_cast<int>(kFlowEdgeKernel / 2);
    if (source.width < edge) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "边界接合要求光流宽度至少为 10");
    }

    std::vector<float> raw(source.height * span * 2, 0.0F);
    std::vector<float> smoothed(raw.size(), 0.0F);
    const auto rawAt = [&](std::size_t y, std::size_t x,
                           std::size_t channel) -> float& {
        return raw[(y * span + x) * 2 + channel];
    };
    const auto smoothedAt = [&](std::size_t y, std::size_t x,
                                std::size_t channel) -> float& {
        return smoothed[(y * span + x) * 2 + channel];
    };

    // 把右端 10 列接在左端 10 列之前：拼出来的 20 列里，第 10 列就是
    // 全景图的那条缝。
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t x = 0; x < edge; ++x) {
            for (std::size_t channel = 0; channel < 2; ++channel) {
                rawAt(y, x, channel) =
                    source.at(source.width - edge + x, y, channel);
                rawAt(y, edge + x, channel) = source.at(x, y, channel);
            }
        }
    }

    // 缝两侧各 5 列取同一个均值。不做这一步，后面的平滑只会把台阶抹圆，
    // 不会把它抹平。
    const std::size_t centerBegin = edge / 2;
    const std::size_t centerEnd = (edge * 3) / 2;
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t channel = 0; channel < 2; ++channel) {
            float average = 0.0F;
            for (std::size_t x = centerBegin; x < centerEnd; ++x) {
                average += rawAt(y, x, channel);
            }
            average /= static_cast<float>(edge);
            for (std::size_t x = centerBegin; x < centerEnd; ++x) {
                rawAt(y, x, channel) = average;
            }
        }
    }

    constexpr float denominator =
        static_cast<float>(kFlowEdgeKernel * kFlowEdgeKernel);
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t x = 0; x < span; ++x) {
            for (std::size_t channel = 0; channel < 2; ++channel) {
                float sum = 0.0F;
                for (int dy = -radius; dy <= radius; ++dy) {
                    const std::size_t sy = reflect101(
                        static_cast<std::int64_t>(y) + dy, source.height);
                    for (int dx = -radius; dx <= radius; ++dx) {
                        const std::size_t sx = reflect101(
                            static_cast<std::int64_t>(x) + dx, span);
                        sum += rawAt(sy, sx, channel);
                    }
                }
                smoothedAt(y, x, channel) = sum / denominator;
            }
        }
    }

    FlowBuffer output = copyFlow(source);
    for (std::size_t y = 0; y < source.height; ++y) {
        for (std::size_t x = 0; x < edge; ++x) {
            for (std::size_t channel = 0; channel < 2; ++channel) {
                output.values[y * output.rowStride +
                              (source.width - edge + x) * 2 + channel] =
                    smoothedAt(y, x, channel);
                output.values[y * output.rowStride + x * 2 + channel] =
                    smoothedAt(y, edge + x, channel);
            }
        }
    }
    return output;
}

Result<FlowBuffer> finishFusedFlow(FlowSpan flow) {
    if (Status status = flow.validate(); !status) return std::move(status).error();
    if (flow.width < 10 || flow.height < 3 || flow.width > kMaximumSide ||
        flow.height > kMaximumSide) {
        return invalid("后处理要求宽度 >=10、高度 >=3，且都不超过 16384");
    }
    if (Status status = validateFinite(flow, "后处理的输入含非有限值");
        !status) {
        return std::move(status).error();
    }

    const std::size_t width = flow.width;
    const std::size_t height = flow.height;
    // 实测的 MPS k5x1RGBA1X1Yf / k1x5RGBA1X12Yf 系数。垂直方向低一个 ulp。
    constexpr float kHorizontal = 0x1.99999ap-3f;
    constexpr float kVertical = 0x1.999998p-3f;

    FlowBuffer horizontal;
    horizontal.width = width;
    horizontal.height = height;
    horizontal.rowStride = width * 2;
    horizontal.values.resize(width * height * 2);
    FlowBuffer filtered = horizontal;

    parallelForRows(height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                for (unsigned channel = 0; channel < 2; ++channel) {
                    float sum = 0.0F;
                    for (int dx = -2; dx <= 2; ++dx) {
                        const auto ix = static_cast<std::size_t>(std::clamp(
                            static_cast<int>(x) + dx, 0,
                            static_cast<int>(width) - 1));
                        // 顺序累加的 fma，不是一次性求和：中间量保持
                        // float32，改写会换一种舍入。
                        sum = std::fma(flow.at(ix, y, channel), kHorizontal,
                                       sum);
                    }
                    horizontal.values[y * horizontal.rowStride + x * 2 +
                                      channel] = sum;
                }
            }
        }
    });
    parallelForRows(height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            for (std::size_t x = 0; x < width; ++x) {
                for (unsigned channel = 0; channel < 2; ++channel) {
                    float sum = 0.0F;
                    for (int dy = -2; dy <= 2; ++dy) {
                        const auto iy = static_cast<std::size_t>(std::clamp(
                            static_cast<int>(y) + dy, 0,
                            static_cast<int>(height) - 1));
                        sum = std::fma(
                            horizontal.values[iy * horizontal.rowStride +
                                              x * 2 + channel],
                            kVertical, sum);
                    }
                    filtered.values[y * filtered.rowStride + x * 2 + channel] =
                        sum;
                }
            }
        }
    });

    for (float value : filtered.values) {
        if (!std::isfinite(value)) {
            return makeError(domain::platform, ErrorCode::invalidFormat,
                             "后处理的输出含非有限值");
        }
    }
    return wrapFlowEdges(filtered.span());
}

struct FusedTemporalFilter::State {
    ImageBuffer first;
    ImageBuffer second;
    FlowBuffer previous;
    std::size_t frames = 0;
};

FusedTemporalFilter::FusedTemporalFilter() = default;
FusedTemporalFilter::~FusedTemporalFilter() = default;
FusedTemporalFilter::FusedTemporalFilter(FusedTemporalFilter&&) noexcept
    = default;
FusedTemporalFilter& FusedTemporalFilter::operator=(
    FusedTemporalFilter&&) noexcept = default;

void FusedTemporalFilter::reset() noexcept { state_.reset(); }

std::size_t FusedTemporalFilter::frameCount() const noexcept {
    return state_ ? state_->frames : 0;
}

Result<FlowBuffer> FusedTemporalFilter::process(ImageSpan first,
                                                ImageSpan second,
                                                FlowSpan fused,
                                                HalfRounding rounding) {
    if (Status status = first.validate(); !status) return std::move(status).error();
    if (Status status = second.validate(); !status) {
        return std::move(status).error();
    }
    if (Status status = fused.validate(); !status) {
        return std::move(status).error();
    }
    const ImageDescriptor& a = first.descriptor;
    const ImageDescriptor& b = second.descriptor;
    if (a.sample != SampleType::unorm8 ||
        (a.channels != ChannelOrder::rgba && a.channels != ChannelOrder::bgra) ||
        b.sample != a.sample || b.channels != a.channels ||
        a.width != b.width || a.height != b.height || a.width != fused.width ||
        a.height != fused.height || a.width > kMaximumSide ||
        a.height > kMaximumSide) {
        return invalid("时域滤波的图像与光流必须同尺寸且格式受支持");
    }
    if (Status status = validateFinite(fused, "时域滤波的输入含非有限值");
        !status) {
        return std::move(status).error();
    }
    // 换片段必须显式 reset：把两个片段的历史混在一起，接缝会拖着上一段的
    // 形变走好几帧。
    if (state_ && state_->frames != 0 &&
        (state_->first.descriptor.width != a.width ||
         state_->first.descriptor.height != a.height ||
         state_->first.descriptor.channels != a.channels)) {
        return invalid("片段已切换，需要先 reset");
    }

    const std::size_t width = a.width;
    const std::size_t height = a.height;
    auto next = std::make_unique<State>();
    const auto copyImage = [](ImageSpan source) -> Result<ImageBuffer> {
        Result<ImageBuffer> allocated =
            ImageBuffer::allocate(source.descriptor);
        if (!allocated) return allocated;
        ImageBuffer out = std::move(allocated).value();
        for (std::size_t y = 0; y < source.descriptor.height; ++y) {
            std::copy_n(source.row(y), out.rowStride, out.row(y));
        }
        return out;
    };
    Result<ImageBuffer> firstCopy = copyImage(first);
    if (!firstCopy) return std::move(firstCopy).error();
    Result<ImageBuffer> secondCopy = copyImage(second);
    if (!secondCopy) return std::move(secondCopy).error();
    next->first = std::move(firstCopy).value();
    next->second = std::move(secondCopy).value();

    FlowBuffer output;
    output.width = width;
    output.height = height;
    output.rowStride = width * 2;
    output.values.resize(width * height * 2);

    if (!state_ || state_->frames == 0) {
        // 第一帧透传：没有历史可混合。
        for (std::size_t y = 0; y < height; ++y) {
            std::copy_n(fused.row(y), width * 2,
                        output.values.data() + y * output.rowStride);
        }
    } else {
        // 每个运动像素读 12 个 UNORM 值。它们的 half 取值只取决于字节，
        // 所以整次调用只算一遍表。
        float normalized[256];
        for (unsigned value = 0; value < 256; ++value) {
            normalized[value] = roundToHalf(static_cast<float>(value) / 255.0F);
        }
        const ImageSpan previousFirst = state_->first.span();
        const ImageSpan previousSecond = state_->second.span();
        const std::size_t red = channelIndex(a.channels, 0);
        const std::size_t blue = channelIndex(a.channels, 2);
        const FlowBuffer& previousFlow = state_->previous;

        const auto processRows = [&](std::size_t begin, std::size_t end,
                                     auto roundHalf) {
            for (std::size_t y = begin; y < end; ++y) {
                for (std::size_t x = 0; x < width; ++x) {
                    const std::size_t index = y * output.rowStride + x * 2;
                    const auto difference = [&](ImageSpan current,
                                                ImageSpan previous) {
                        const std::uint8_t* now = current.pixel(x, y);
                        const std::uint8_t* before = previous.pixel(x, y);
                        const float r = std::abs(roundHalf(
                            normalized[now[red]] - normalized[before[red]]));
                        const float g = std::abs(roundHalf(
                            normalized[now[1]] - normalized[before[1]]));
                        const float bl = std::abs(roundHalf(
                            normalized[now[blue]] - normalized[before[blue]]));
                        // 求和顺序是 (g + r) + b，每一步都过 half。
                        return roundHalf(roundHalf(g + r) + bl);
                    };
                    const float motion = std::min(
                        1.0F,
                        std::max(difference(first, previousFirst) *
                                     0.637499988079071F,
                                 difference(second, previousSecond) *
                                     0.637499988079071F));
                    // 天顶与天底的上限更低：那里拼接误差本来就大，
                    // 过度平滑会把真实的形变一起抹掉。
                    const float cap =
                        (y < height / 4 || y > (height * 3) / 4) ? 0.5F : 0.8F;
                    const float alpha = std::clamp(
                        std::fma(-(motion * 4.0F),
                                 std::abs(fused.at(x, y, 1)), 1.0F),
                        0.1F, cap);
                    for (unsigned channel = 0; channel < 2; ++channel) {
                        const float current =
                            (1.0F - alpha) * fused.at(x, y, channel);
                        output.values[index + channel] = std::fma(
                            previousFlow.values[index + channel], alpha,
                            current);
                    }
                }
            }
        };

        parallelForRows(height, [&](std::size_t begin, std::size_t end) {
#if defined(__aarch64__)
            if (rounding == HalfRounding::nativeFp16 && nativeHalfIsIeee()) {
                processRows(begin, end, [](float value) {
                    return static_cast<float>(static_cast<__fp16>(value));
                });
                return;
            }
#else
            (void)rounding;
#endif
            processRows(begin, end,
                        [](float value) { return roundToHalf(value); });
        });
    }

    next->previous = output;
    next->frames = frameCount() + 1;
    state_ = std::move(next);
    return output;
}

}  // namespace pano::platforms::host
