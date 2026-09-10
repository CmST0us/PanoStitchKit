#include "pano/platforms/host/compensation_prepare.hpp"

#include <algorithm>
#include <cmath>

#include "pano/core/half.hpp"
#include "pano/platforms/host/gaussian_blur.hpp"
#include "pano/platforms/host/metal_compatible_math.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::platforms::host {
namespace {

constexpr std::size_t kMaximumSide = 16384;

Error invalid(std::string message) {
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     std::move(message));
}

}  // namespace

Result<CompensationPreparedImages> prepareCompensationImages(
    ImageSpan first, ImageSpan second, std::uint32_t top,
    std::uint32_t roiHeight, std::uint32_t width, std::uint32_t height) {
    if (Status status = first.validate(); !status) return std::move(status).error();
    if (Status status = second.validate(); !status) {
        return std::move(status).error();
    }
    const ImageDescriptor& a = first.descriptor;
    const ImageDescriptor& b = second.descriptor;
    if (a.width != b.width || a.height != b.height ||
        a.sample != b.sample || a.channels != b.channels) {
        return invalid("裁剪的两路图像尺寸或像素格式不一致");
    }
    if (a.sample != SampleType::unorm8 || !a.hasAlpha || !b.hasAlpha ||
        (a.channels != ChannelOrder::rgba && a.channels != ChannelOrder::bgra)) {
        return makeError(domain::platform, ErrorCode::unsupported,
                         "裁剪只实现了 8 bit 四通道带 alpha 的输入");
    }
    if (a.width > kMaximumSide || a.height > kMaximumSide || width == 0 ||
        height == 0 || width > kMaximumSide || height > kMaximumSide) {
        return makeError(domain::platform, ErrorCode::outOfBounds,
                         "裁剪的源图或目标网格超出支持的尺寸");
    }
    if (roiHeight == 0 || top >= a.height || roiHeight > a.height - top) {
        return invalid("垂直裁剪窗口落在源图像之外");
    }

    // 三个倒数都走 Metal 的近似倒数：着色器里是除法，用精确除法会在
    // 采样位置上偏一个 ulp，进而在边界像素上选到相邻的一行。
    const float inverseWidth = metalFastReciprocal(static_cast<float>(width));
    const float inverseHeight = metalFastReciprocal(static_cast<float>(height));
    const float inverseSourceHeight =
        metalFastReciprocal(static_cast<float>(a.height));

    ImageDescriptor target = a;
    target.width = width;
    target.height = height;
    target.validRegion = Rect{};

    CompensationPreparedImages result;
    const ImageSpan inputs[] = {first, second};
    for (unsigned eye = 0; eye < 2; ++eye) {
        Result<ImageBuffer> allocated = ImageBuffer::allocate(target);
        if (!allocated) return std::move(allocated).error();
        result.cropped[eye] = std::move(allocated).value();
        ImageBuffer& out = result.cropped[eye];
        const ImageSpan input = inputs[eye];
        const int sourceWidth = static_cast<int>(input.descriptor.width);
        const int sourceHeight = static_cast<int>(input.descriptor.height);

        parallelForRows(height, [&](std::size_t begin, std::size_t end) {
            for (std::size_t y = begin; y < end; ++y) {
                // 先在归一化坐标里把 ROI 映回整幅源图，再转成像素中心。
                const float v =
                    std::fma(static_cast<float>(roiHeight) *
                                 (static_cast<float>(y) + 0.5F),
                             inverseHeight, static_cast<float>(top)) *
                    inverseSourceHeight;
                const float py = v * static_cast<float>(sourceHeight) - 0.5F;
                const int y0 = static_cast<int>(std::floor(py));
                const unsigned fy = static_cast<unsigned>(std::floor(
                    (py - static_cast<float>(y0)) * 256.0F + 0.5F));
                const std::uint8_t* row0 =
                    input.row(std::clamp(y0, 0, sourceHeight - 1));
                const std::uint8_t* row1 =
                    input.row(std::clamp(y0 + 1, 0, sourceHeight - 1));

                for (std::uint32_t x = 0; x < width; ++x) {
                    const float u = (static_cast<float>(x) + 0.5F) * inverseWidth;
                    const float px = u * static_cast<float>(sourceWidth) - 0.5F;
                    const int x0 = static_cast<int>(std::floor(px));
                    const unsigned fx = static_cast<unsigned>(std::floor(
                        (px - static_cast<float>(x0)) * 256.0F + 0.5F));
                    const std::size_t col0 =
                        std::size_t(std::clamp(x0, 0, sourceWidth - 1)) * 4;
                    const std::size_t col1 =
                        std::size_t(std::clamp(x0 + 1, 0, sourceWidth - 1)) * 4;

                    for (unsigned channel = 0; channel < 4; ++channel) {
                        // 双线性在定点域完成：两次水平混合再一次垂直混合，
                        // 全程整数，最后一次性归一化。
                        const unsigned sum =
                            (row0[col0 + channel] * (256 - fx) +
                             row0[col1 + channel] * fx) *
                                (256 - fy) +
                            (row1[col0 + channel] * (256 - fx) +
                             row1[col1 + channel] * fx) *
                                fy;
                        const float sampled = decodeBinary16(encodeBinary16(
                            static_cast<float>((sum + 2048) >> 12) / 4080.0F));
                        const double scaled =
                            static_cast<double>(sampled) * 255.0;
                        double base = std::floor(scaled);
                        const double fraction = scaled - base;
                        if (fraction > 0.5 ||
                            (fraction == 0.5 && std::fmod(base, 2.0) != 0)) {
                            base += 1;
                        }
                        out.row(y)[x * 4 + channel] =
                            static_cast<std::uint8_t>(
                                std::clamp(base, 0.0, 255.0));
                    }
                }
            }
        });

        Result<ImageBuffer> blurred = blurGaussian15(out.span());
        if (!blurred) return std::move(blurred).error();
        result.statistics[eye] = std::move(blurred).value();
    }
    return result;
}

}  // namespace pano::platforms::host
