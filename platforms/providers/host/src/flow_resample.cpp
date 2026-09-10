#include "pano/platforms/host/flow_resample.hpp"

#include <algorithm>
#include <cmath>

#include "pano/platforms/host/metal_compatible_math.hpp"
#include "pano/platforms/host/parallel_for.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace pano::platforms::host {
namespace {

constexpr std::size_t kMaximumSide = 16384;
// 模型输入的固定张量尺寸。
constexpr std::size_t kModelWidth = 960;
constexpr std::size_t kModelHeight = 96;
// 重叠不足这么多行的列没有可信的形变量。
constexpr int kMinimumOverlap = 45;

Error invalid(std::string message) {
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     std::move(message));
}

}  // namespace

Status FlowSpan::validate() const {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    if (values == nullptr || width == 0 || height == 0 || width > kMax / 2 ||
        rowStride < width * 2) {
        return invalid("光流场的布局为空或不自洽");
    }
    return success();
}

Result<FlowBuffer> resizeFlow(FlowSpan flow, std::size_t width,
                              std::size_t height, float scaleX, float scaleY) {
    if (Status status = flow.validate(); !status) return std::move(status).error();
    if (width == 0 || height == 0 || width > kMaximumSide ||
        height > kMaximumSide || flow.width > kMaximumSide ||
        flow.height > kMaximumSide || !std::isfinite(scaleX) ||
        !std::isfinite(scaleY)) {
        return invalid("光流重采样的尺寸或缩放无效");
    }
    // 非有限输入会在双线性里传播成整片 NaN，之后分不清源头。
    for (std::size_t y = 0; y < flow.height; ++y) {
        for (std::size_t index = 0; index < flow.width * 2; ++index) {
            if (!std::isfinite(flow.row(y)[index])) {
                return invalid("光流重采样的输入含非有限值");
            }
        }
    }

    FlowBuffer out;
    out.width = width;
    out.height = height;
    out.rowStride = width * 2;
    out.values.resize(width * height * 2);

    // 倒数用实测表，而且**在循环外**只取一次：Metal 的快速数学会把它提到
    // 循环外，逐次现算会换一种舍入。
    const float inverseWidth = metalIntegerReciprocal(width);
    const float inverseHeight = metalIntegerReciprocal(height);

    for (std::size_t j = 0; j < height; ++j) {
        for (std::size_t i = 0; i < width; ++i) {
            const float px =
                std::fma(static_cast<float>(i) + 0.5F,
                         static_cast<float>(flow.width) * inverseWidth, -0.5F);
            const float py = std::fma(static_cast<float>(j) + 0.5F,
                                      static_cast<float>(flow.height) *
                                          inverseHeight,
                                      -0.5F);
            const int x = static_cast<int>(std::floor(px));
            const int y = static_cast<int>(std::floor(py));

            for (unsigned component = 0; component < 2; ++component) {
                float value = 0.0F;
                if (x < 0 || y < 0 || x >= static_cast<int>(flow.width) ||
                    y >= static_cast<int>(flow.height)) {
                    value = flow.at(
                        static_cast<std::size_t>(std::clamp(
                            x, 0, static_cast<int>(flow.width) - 1)),
                        static_cast<std::size_t>(std::clamp(
                            y, 0, static_cast<int>(flow.height) - 1)),
                        component);
                } else {
                    const float dx = px - static_cast<float>(x);
                    const float dy = py - static_cast<float>(y);
                    const float w00 = (1.0F - dx) * (1.0F - dy);
                    const float w10 = (1.0F - dy) * dx;
                    const float w01 = (1.0F - dx) * dy;
                    const float w11 = dx * dy;
                    const auto x1 = static_cast<std::size_t>(
                        std::min(x + 1, static_cast<int>(flow.width) - 1));
                    const auto y1 = static_cast<std::size_t>(
                        std::min(y + 1, static_cast<int>(flow.height) - 1));
                    const auto x0 = static_cast<std::size_t>(x);
                    const auto y0 = static_cast<std::size_t>(y);
                    // 三次 fma 的顺序是契约：改成一次性求和会换一种舍入。
                    value = std::fma(w10, flow.at(x1, y0, component),
                                     w00 * flow.at(x0, y0, component));
                    value = std::fma(w01, flow.at(x0, y1, component), value);
                    value = std::fma(w11, flow.at(x1, y1, component), value);
                }
                out.values[j * out.rowStride + i * 2 + component] =
                    value * (component != 0 ? scaleY : scaleX);
            }
        }
    }
    return out;
}

Result<std::vector<float>> packModelInput(ImageSpan input) {
    if (Status status = input.validate(); !status) return std::move(status).error();
    const ImageDescriptor& descriptor = input.descriptor;
    if (descriptor.width != kModelWidth || descriptor.height != kModelHeight ||
        descriptor.sample != SampleType::unorm8 ||
        (descriptor.channels != ChannelOrder::rgba &&
         descriptor.channels != ChannelOrder::bgra)) {
        return invalid("模型输入必须是 960x96 的 8 bit 四通道图像");
    }

    constexpr std::size_t plane = kModelWidth * kModelHeight;
    std::vector<float> out(plane * 3, 0.0F);
    for (std::size_t y = 0; y < kModelHeight; ++y) {
        for (std::size_t x = 0; x < kModelWidth; ++x) {
            const std::uint8_t* p = input.pixel(x, y);
            // alpha 不超过 127 的像素留 0：模型把它当作这里没有内容。
            if (p[3] <= 127) continue;
            for (unsigned logical = 0; logical < 3; ++logical) {
                const std::size_t physical =
                    channelIndex(descriptor.channels, logical);
                out[logical * plane + y * kModelWidth + x] =
                    (static_cast<float>(p[physical]) / 255.0F) * 255.0F;
            }
        }
    }
    return out;
}

Result<std::vector<float>> calculateWarpThresholds(ImageSpan first,
                                                   ImageSpan second) {
    if (Status status = first.validate(); !status) return std::move(status).error();
    if (Status status = second.validate(); !status) {
        return std::move(status).error();
    }
    const ImageDescriptor& a = first.descriptor;
    const ImageDescriptor& b = second.descriptor;
    if (a.width != b.width || a.height != b.height || a.sample != b.sample ||
        a.channels != b.channels || a.sample != SampleType::unorm8 ||
        (a.channels != ChannelOrder::rgba && a.channels != ChannelOrder::bgra) ||
        a.width > kMaximumSide || a.height > kMaximumSide) {
        return invalid("形变阈值的输入图像尺寸或像素格式无效");
    }

    const std::size_t width = a.width;
    const int height = static_cast<int>(a.height);
    std::vector<float> output(width, 0.0F);

    parallelForRows(width, [&](std::size_t begin, std::size_t end) {
        for (std::size_t x = begin; x < end; ++x) {
            // 自下而上找第二路的最后一个透明行，自上而下找第一路的第一个
            // 透明行；两者之间就是这一列的重叠区。
            int bottom = 0;
            int top = height - 1;
            for (int y = height - 1; y >= 0; --y) {
                if (second.pixel(x, static_cast<std::size_t>(y))[3] < 128) {
                    bottom = y + 1;
                    break;
                }
            }
            for (int y = 0; y < height; ++y) {
                if (first.pixel(x, static_cast<std::size_t>(y))[3] < 128) {
                    top = std::max(y - 1, 0);
                    break;
                }
            }
            if (top - bottom < kMinimumOverlap) {
                output[x] = 0.0F;
                continue;
            }
            const float margin =
                (static_cast<float>(top - bottom) -
                 static_cast<float>(kMinimumOverlap)) *
                0.5F;
            // 1e-6 的偏置出现在三处，位置不同、作用也不同：这里防止
            // size 恰好抵消，后面两处是给结果的下界。
            const float size = static_cast<float>(height) + 1.0e-6F;
            const float denominator =
                std::fma(-(static_cast<float>(top) - margin),
                         metalFastReciprocal(size), 1.0F);
            const float first_bound =
                std::fma(margin, metalFastReciprocal(denominator), 1.0e-6F);
            const float second_bound = std::fma(
                size * margin,
                metalFastReciprocal(static_cast<float>(bottom) + margin),
                1.0e-6F);
            output[x] = std::min(std::min(first_bound, second_bound),
                                 static_cast<float>(height));
        }
    });
    return output;
}

}  // namespace pano::platforms::host
