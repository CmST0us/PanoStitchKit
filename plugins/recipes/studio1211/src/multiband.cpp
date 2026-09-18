// 多频段与线性融合。
//
// 逐位复刻，按机械变换搬运；原有注释全部保留。内部沿用与光流相同的
// View / Image 表示，只在公开入口与 provider 的 ImageSpan / ImageBuffer
// 转换一次。

#include "pano/recipes/studio1211/multiband.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "multiband_internal.hpp"
#include "optical_flow_image.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::recipes::studio1211 {
namespace {

// 字面值来自 FlowBlender 的 MPSImageConvolution 构造器。这里刻意不从 sigma
// 重新生成：Studio 保存的是已舍入十进制系数，其和为 0.9999949988，并非 1。
constexpr std::array<float, 25> kDjiGaussian5x5 = {{
    0.002969F, 0.013306F, 0.021938F, 0.013306F, 0.002969F,
    0.013306F, 0.059634F, 0.098320F, 0.059634F, 0.013306F,
    0.021938F, 0.098320F, 0.162103F, 0.098320F, 0.021938F,
    0.013306F, 0.059634F, 0.098320F, 0.059634F, 0.013306F,
    0.002969F, 0.013306F, 0.021938F, 0.013306F, 0.002969F,
}};

float clampFloat(float value, float low, float high) noexcept {
    return std::fmin(std::fmax(value, low), high);
}

float rightWeight(float y, float begin, float end) noexcept {
    if (y < begin) {
        return 0.0F;
    }
    if (y > end) {
        return 1.0F;
    }
    return (clampFloat(y, begin, end) - begin) / (end - begin);
}

void repairOptInterval(float& begin, float& end) noexcept {
    // multibandBlendOptShader 的 select 不夹取修复后的端点。
    if (!(end > begin)) {
        end = begin + 1.0F;
    }
}

void repairSeamInterval(float last_row,
                        float& begin,
                        float& end) noexcept {
    // multibandBlendOptSeamShader 中的精确双分支修复。
    if (end > begin) {
        return;
    }
    const float advanced = std::fmin(begin + 1.0F, last_row);
    if (advanced > begin) {
        end = advanced;
        return;
    }
    begin = std::fmax(advanced - 1.0F, 0.0F);
    end = advanced;
}

float highFrequencyScale(float y, float height) noexcept {
    const float center = height * 0.5F;
    const float pole_weight = y < center
        ? y / center
        : (height - y) / center;
    return 1.0F + pole_weight * 0.5F;
}

template <std::size_t channels>
std::vector<std::uint8_t> gaussian5x5Channels(const View& image) {
    std::vector<std::uint8_t> output(image.width * image.height * channels);
    const std::int64_t last_x = static_cast<std::int64_t>(image.width - 1);
    const std::int64_t last_y = static_cast<std::int64_t>(image.height - 1);
    // Exact UNorm8 division, reused for every tap (not a reciprocal estimate).
    std::array<float, 256> normalized{};
    for (std::size_t i = 0; i < normalized.size(); ++i)
        normalized[i] = static_cast<float>(i) / 255.0F;
    // Clamp/stride calculations depend only on the column or row, not on the
    // channel or tap value. Reuse them without changing floating-point order.
    std::vector<std::array<std::size_t, 5>> columns(image.width);
    for (std::size_t x = 0; x < image.width; ++x)
        for (std::int64_t kx = -2; kx <= 2; ++kx)
            columns[x][kx + 2] = static_cast<std::size_t>(std::clamp(
                static_cast<std::int64_t>(x) + kx, std::int64_t{0}, last_x)) * channels;

    // Independent rows retain the original 25-tap accumulation order.
    platforms::host::parallelForRows(image.height, [&](std::size_t begin,
                                                       std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            std::array<const std::uint8_t*, 5> rows{};
            for (std::int64_t ky = -2; ky <= 2; ++ky) {
                const auto sy = static_cast<std::size_t>(std::clamp(
                    static_cast<std::int64_t>(y) + ky, std::int64_t{0}, last_y));
                rows[ky + 2] = image.data + sy * image.row_stride;
            }
            for (std::size_t x = 0; x < image.width; ++x) {
                auto* destination = output.data() + (y * image.width + x) * channels;
                // Keep independent channel accumulators in registers. Fixed channel
                // counts allow SIMD without regrouping the 25 spatial taps.
                std::array<float, channels> sums{};
                std::size_t kernel_index = 0;
                for (std::size_t ky = 0; ky < 5; ++ky) {
                    for (std::size_t kx = 0; kx < 5; ++kx) {
                        const float weight = kDjiGaussian5x5[kernel_index++];
                        const std::uint8_t* source = rows[ky] + columns[x][kx];
                        for (std::size_t channel = 0; channel < channels; ++channel) {
                            sums[channel] +=
                                normalized[source[channel]] * weight;
                        }
                    }
                }
                // 在 8 位 SDK 路径中，Studio 的 MPS 卷积目标与 warp 输入使用相同
                // UNorm 格式。因此片元阶段采样到的是已按 8 位舍入的低频，而不是
                // 累加器的完整精度。
                for (std::size_t channel = 0; channel < channels; ++channel) {
                    destination[channel] = static_cast<std::uint8_t>(
                        std::round(std::clamp(sums[channel], 0.0F, 1.0F) *
                                   255.0F));
                }
            }
        }
    });
    return output;
}

// The low-frequency image is already UNorm8 after convolution. Store those
// bytes, then perform the same float / 255 at the consumer, avoiding four-byte
// storage of a value with only 256 possible states.
std::vector<std::uint8_t> gaussian5x5(const View& image) {
    switch (channelCount(image.format)) {
        case 1: return gaussian5x5Channels<1>(image);
        case 3: return gaussian5x5Channels<3>(image);
        default: return gaussian5x5Channels<4>(image);
    }
}

using Float4 = std::array<float, 4>;

Float4 sampleGainTexture(const GainTexture& texture,
                         float u,
                         float v) noexcept {
    const float sample_x = u * static_cast<float>(texture.width) - 0.5F;
    const float sample_y = v * static_cast<float>(texture.height) - 0.5F;
    const float floor_x = std::floor(sample_x);
    const float floor_y = std::floor(sample_y);
    const std::int64_t x0_raw = static_cast<std::int64_t>(floor_x);
    const std::int64_t y0_raw = static_cast<std::int64_t>(floor_y);
    const std::int64_t last_x =
        static_cast<std::int64_t>(texture.width - 1);
    const std::int64_t last_y =
        static_cast<std::int64_t>(texture.height - 1);
    const std::size_t x0 = static_cast<std::size_t>(
        std::clamp(x0_raw, std::int64_t{0}, last_x));
    const std::size_t x1 = static_cast<std::size_t>(
        std::clamp(x0_raw + 1, std::int64_t{0}, last_x));
    const std::size_t y0 = static_cast<std::size_t>(
        std::clamp(y0_raw, std::int64_t{0}, last_y));
    const std::size_t y1 = static_cast<std::size_t>(
        std::clamp(y0_raw + 1, std::int64_t{0}, last_y));
    const float tx = sample_x - floor_x;
    const float ty = sample_y - floor_y;
    const Float4& p00 = texture.pixels[y0 * texture.width + x0];
    const Float4& p10 = texture.pixels[y0 * texture.width + x1];
    const Float4& p01 = texture.pixels[y1 * texture.width + x0];
    const Float4& p11 = texture.pixels[y1 * texture.width + x1];
    Float4 output{};
    for (std::size_t channel = 0; channel < output.size(); ++channel) {
        const float top = p00[channel] +
                          (p10[channel] - p00[channel]) * tx;
        const float bottom = p01[channel] +
                             (p11[channel] - p01[channel]) * tx;
        output[channel] = top + (bottom - top) * ty;
    }
    return output;
}

Float4 diffuseGainStack(const GainTexture& texture,
                        const DiffuseGainParams& params,
                        float u,
                        float combined_y,
                        bool upper,
                        bool additive) noexcept {
    const std::int32_t leading_rows =
        upper ? params.topRows : params.bottomRows;
    const std::int32_t trailing_rows =
        upper ? params.bottomRows : params.topRows;
    const float seamHeight = static_cast<float>(params.seamHeight);
    float sample_v = 0.5F / seamHeight;
    float amount = 0.0F;
    bool diffuse = false;

    if (combined_y < static_cast<float>(leading_rows)) {
        if (leading_rows > 1) {
            const float denominator = static_cast<float>(leading_rows - 1);
            amount = (denominator - combined_y) / denominator;
        } else {
            // AIR 对两组环绕堆叠采用不对称的回退值。
            amount = upper ? 1.0F : 0.0F;
        }
        if (upper) {
            amount *= params.fraction_at_end;
        }
        amount = clampFloat(amount, 0.0F, 1.0F);
        diffuse = true;
    } else if (combined_y <
               seamHeight + static_cast<float>(leading_rows)) {
        sample_v = (combined_y + 0.5F -
                    static_cast<float>(leading_rows)) / seamHeight;
    } else {
        if (trailing_rows > 1) {
            amount = (combined_y - seamHeight -
                      static_cast<float>(leading_rows)) /
                     static_cast<float>(trailing_rows - 1);
            amount = clampFloat(amount, 0.0F, 1.0F);
        }
        if (!upper) {
            amount *= params.fraction_at_end;
            amount = clampFloat(amount, 0.0F, 1.0F);
        }
        sample_v = (seamHeight - 0.5F) / seamHeight;
        diffuse = true;
    }

    Float4 gain = sampleGainTexture(texture, u, sample_v);
    if (diffuse) {
        gain = applyDiffuseGain(
            gain, amount, params.chroma_ratio,
            additive ? 0 : params.gain_mode);
    }
    return gain;
}

Float4 correctedGainPixel(const Float4& source,
                          const Float4& gain,
                          const Float4& add,
                          bool multiplicative,
                          bool gaussian,
                          bool source_valid) noexcept {
    const float valid = source_valid ? 1.0F : 0.0F;
    Float4 output = source;
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const float candidate = multiplicative
            ? add[channel] + source[channel] * gain[channel]
            : source[channel] + gain[channel];
        output[channel] = clampFloat(
            source[channel] + (candidate - source[channel]) * valid,
            0.0F, 1.0F);
    }
    output[3] = gaussian ? 1.0F : source[3];
    return output;
}

Status validateGainBlendCommon(
    const View& image_l,
    const View& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const MultiBandGainMaps& gain_maps,
    const DiffuseGainParams& diffuse) {
    const Status left_status = image_l.validate();
    if (!left_status) return std::move(left_status).error();
    const Status right_status = image_r.validate();
    if (!right_status) return std::move(right_status).error();
    if (image_l.width != image_r.width ||
        image_l.height != image_r.height ||
        image_l.format != image_r.format || !hasAlpha(image_l.format)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI 增益融合要求两张同尺寸、同格式且带 alpha 的四通道 warp 图像");
    }
    if (image_l.width > static_cast<std::size_t>(
                            std::numeric_limits<std::int32_t>::max()) ||
        image_l.height > static_cast<std::size_t>(
                             std::numeric_limits<std::int32_t>::max()) ||
        image_l.width > std::numeric_limits<std::size_t>::max() /
                            image_l.height ||
        imageL_last_valid_row.size() != image_l.width ||
        imageR_first_valid_row.size() != image_l.width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI gain blend dimensions or mask boundaries are invalid");
    }
    if (diffuse.seamHeight <= 0 || diffuse.topRows < 0 ||
        diffuse.bottomRows < 0 || diffuse.combinedHeight <= 0 ||
        !std::isfinite(diffuse.fraction_at_end) ||
        !std::isfinite(diffuse.chroma_ratio)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DiffuseGainParams contains invalid dimensions or values");
    }
    Status gain_status = gain_maps.upper.validate();
    if (!gain_status) return std::move(gain_status).error();
    gain_status = gain_maps.lower.validate();
    if (!gain_status) return std::move(gain_status).error();
    if (gain_maps.upper.height !=
            static_cast<std::size_t>(diffuse.seamHeight) ||
        gain_maps.lower.height !=
            static_cast<std::size_t>(diffuse.seamHeight)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "gain texture height differs from DiffuseGainParams seamHeight");
    }
    if (diffuse.gain_mode == 2) {
        gain_status = gain_maps.upper_add.validate();
        if (!gain_status) return std::move(gain_status).error();
        gain_status = gain_maps.lower_add.validate();
        if (!gain_status) return std::move(gain_status).error();
        if (gain_maps.upper_add.height !=
                static_cast<std::size_t>(diffuse.seamHeight) ||
            gain_maps.lower_add.height !=
                static_cast<std::size_t>(diffuse.seamHeight)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "additive gain texture height differs from seamHeight");
        }
    }
    return success();
}

Result<Image> blendLinearWithGainImpl(
    const View& image_l,
    const View& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const std::vector<std::int32_t>* seam_y,
    const MultiBandGainMaps& gain_maps,
    const DiffuseGainParams& diffuse) {
    const Status status = validateGainBlendCommon(
        image_l, image_r, imageL_last_valid_row,
        imageR_first_valid_row, gain_maps, diffuse);
    if (!status) return std::move(status).error();
    if (seam_y != nullptr && seam_y->size() != image_l.width) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI seam gain blend needs one seam row per image column");
    }

    auto allocated = Image::allocate(
        image_l.width, image_l.height, image_l.format);
    if (!allocated) return std::move(allocated).error();
    Image output = std::move(allocated).value();
    constexpr std::size_t kChannels = 4;
    const bool multiplicative = diffuse.gain_mode == 2;
    const Float4 zero_add = {0.0F, 0.0F, 0.0F, 1.0F};

    for (std::size_t y = 0; y < image_l.height; ++y) {
        const std::uint8_t* row_l = image_l.data + y * image_l.row_stride;
        const std::uint8_t* row_r = image_r.data + y * image_r.row_stride;
        std::uint8_t* destination =
            output.pixels.data() + y * output.row_stride;
        const float v = (static_cast<float>(y) + 0.5F) /
                        static_cast<float>(image_l.height);
        const float combined_y =
            static_cast<float>(diffuse.combinedHeight) * v;
        for (std::size_t x = 0; x < image_l.width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) /
                            static_cast<float>(image_l.width);
            const Float4 upper_gain = diffuseGainStack(
                gain_maps.upper, diffuse, u, combined_y, true, false);
            const Float4 lower_gain = diffuseGainStack(
                gain_maps.lower, diffuse, u, combined_y, false, false);
            const Float4 upper_add = multiplicative
                ? diffuseGainStack(gain_maps.upper_add, diffuse, u,
                                   combined_y, true, true)
                : zero_add;
            const Float4 lower_add = multiplicative
                ? diffuseGainStack(gain_maps.lower_add, diffuse, u,
                                   combined_y, false, true)
                : zero_add;

            const std::size_t offset = x * kChannels;
            Float4 source_l{};
            Float4 source_r{};
            for (std::size_t logical_channel = 0;
                 logical_channel < kChannels; ++logical_channel) {
                const std::size_t physical_channel =
                    logicalChannelIndex(image_l.format, logical_channel);
                source_l[logical_channel] = static_cast<float>(
                    row_l[offset + physical_channel]) / 255.0F;
                source_r[logical_channel] = static_cast<float>(
                    row_r[offset + physical_channel]) / 255.0F;
            }
            const Float4 corrected_l = correctedGainPixel(
                source_l, upper_gain, upper_add, multiplicative, false,
                source_l[3] >= 0.001F);
            const Float4 corrected_r = correctedGainPixel(
                source_r, lower_gain, lower_add, multiplicative, false,
                source_r[3] >= 0.001F);
            const float master_weight = seam_y == nullptr
                ? novelLinearMasterWeight(
                      imageL_last_valid_row[x], imageR_first_valid_row[x],
                      image_l.height, y)
                : seamLinearMasterWeight(
                      imageL_last_valid_row[x], imageR_first_valid_row[x],
                      (*seam_y)[x], image_l.height, y);
            for (std::size_t logical_channel = 0;
                 logical_channel < 3; ++logical_channel) {
                const float value = corrected_l[logical_channel] +
                    (corrected_r[logical_channel] -
                     corrected_l[logical_channel]) *
                        master_weight;
                const std::size_t physical_channel =
                    logicalChannelIndex(image_l.format, logical_channel);
                destination[offset + physical_channel] =
                    static_cast<std::uint8_t>(std::lround(
                        std::clamp(value, 0.0F, 1.0F) * 255.0F));
            }
            destination[offset + 3] = 255;
        }
    }
    return output;
}

}  // namespace

Status GainTexture::validate() const {
    if (width == 0 || height == 0 ||
        width > std::numeric_limits<std::size_t>::max() / height ||
        pixels.size() != width * height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "gain texture dimensions and pixel count differ");
    }
    for (const auto& pixel : pixels) {
        for (float value : pixel) {
            if (!std::isfinite(value)) {
                return makeError(domain::contracts, ErrorCode::invalidArgument,
                                     "gain texture contains a non-finite value");
            }
        }
    }
    return success();
}

std::array<float, 4> applyDiffuseGain(
    const std::array<float, 4>& gain,
    float amount,
    float chroma_ratio,
    std::int32_t gain_mode) noexcept {
    constexpr float kPi = 3.1415927410125732F;
    constexpr float kEpsilon = 1.0e-6F;
    const float luma_cosine = std::cos(kPi * amount) + 1.0F;
    const float ratio = std::fmin(
        amount / std::fmax(chroma_ratio, kEpsilon), 1.0F);
    const float chroma_cosine =
        (std::cos(kPi * ratio) + 1.0F) * 0.5F;
    Float4 output{};
    if (gain_mode == 2) {
        const float red = std::fmax(gain[0], kEpsilon);
        const float green = std::fmax(gain[1], kEpsilon);
        const float blue = std::fmax(gain[2], kEpsilon);
        const float luma =
            1.0F + luma_cosine * 0.5F * (green - 1.0F);
        const float red_ratio =
            1.0F + chroma_cosine * (red / green - 1.0F);
        const float blue_ratio =
            1.0F + chroma_cosine * (blue / green - 1.0F);
        output = {red_ratio * luma, luma, blue_ratio * luma, 1.0F};
    } else {
        const float luma = gain[1] * 0.5F * luma_cosine;
        output = {
            luma + chroma_cosine * (gain[0] - gain[1]),
            luma,
            luma + chroma_cosine * (gain[2] - gain[1]),
            1.0F,
        };
    }
    return output;
}
// 权重构造在 multiband_weights.cpp：它先迁的，这里不重复。
// 权重构造在 multiband_weights.cpp：它先迁的，这里不重复。

Result<Image> blendMultiBandLowHighFromViews(
    const View& image_l,
    const View& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const MultiBandOptions& options) {
    const Status left_status = image_l.validate();
    if (!left_status) {
        return std::move(left_status).error();
    }
    const Status right_status = image_r.validate();
    if (!right_status) {
        return std::move(right_status).error();
    }
    if (image_l.width != image_r.width ||
        image_l.height != image_r.height ||
        image_l.format != image_r.format) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI multiband inputs must have identical dimensions and formats");
    }
    if (image_l.width > static_cast<std::size_t>(
                            std::numeric_limits<std::int32_t>::max()) ||
        image_l.height > static_cast<std::size_t>(
                             std::numeric_limits<std::int32_t>::max()) ||
        image_l.width > std::numeric_limits<std::size_t>::max() /
                            image_l.height) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "DJI multiband image dimensions overflow");
    }
    if (imageL_last_valid_row.size() != image_l.width ||
        imageR_first_valid_row.size() != image_l.width ||
        (!options.seam_y.empty() &&
         options.seam_y.size() != image_l.width)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI multiband blend needs one mask boundary and optional seam per column");
    }
    if (options.band_step <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "DJI multiband band_step must be positive");
    }

    const std::size_t channels = channelCount(image_l.format);
    const std::size_t pixel_count = image_l.width * image_l.height;
    if (pixel_count > std::numeric_limits<std::size_t>::max() / channels) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "DJI multiband channel count overflows");
    }

    const auto gaussian_l = gaussian5x5(image_l);
    const auto gaussian_r = gaussian5x5(image_r);
    auto allocated = Image::allocate(
        image_l.width, image_l.height, image_l.format);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();

    platforms::host::parallelForRows(image_l.height, [&](std::size_t begin,
                                                       std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const std::uint8_t* row_l = image_l.data + y * image_l.row_stride;
            const std::uint8_t* row_r = image_r.data + y * image_r.row_stride;
            std::uint8_t* destination = output.pixels.data() + y * output.row_stride;
            for (std::size_t x = 0; x < image_l.width; ++x) {
                const MultiBandWeights weights =
                    options.seam_y.empty()
                        ? multiBandLowHighWeights(
                              imageL_last_valid_row[x], imageR_first_valid_row[x],
                              image_l.height, y, options.band_step)
                        : multiBandSeamLowHighWeights(
                              imageL_last_valid_row[x], imageR_first_valid_row[x],
                              options.seam_y[x], image_l.height, y,
                              options.band_step);
                const float low_l_weight = 1.0F - weights.lowImageR;
                const float high_l_weight = 1.0F - weights.highImageR;
                const std::size_t image_offset = (y * image_l.width + x) * channels;
                const std::size_t row_offset = x * channels;
                for (std::size_t channel = 0; channel < channels; ++channel) {
                    const float low_l = float(gaussian_l[image_offset + channel]) / 255.0F;
                    const float low_r = float(gaussian_r[image_offset + channel]) / 255.0F;
                    const float high_l =
                        static_cast<float>(row_l[row_offset + channel]) / 255.0F -
                        low_l;
                    const float high_r =
                        static_cast<float>(row_r[row_offset + channel]) / 255.0F -
                        low_r;
                    const float low =
                        low_l * low_l_weight + low_r * weights.lowImageR;
                    const float high =
                        high_l * high_l_weight + high_r * weights.highImageR;
                    const float value = low + high * weights.highFrequencyScale;
                    destination[row_offset + channel] = static_cast<std::uint8_t>(
                        std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
                }
            }
        }
    });
    return output;
}

Result<Image> blendMultiBandWithGainFromViews(
    const View& image_l,
    const View& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const MultiBandGainMaps& gain_maps,
    const DiffuseGainParams& diffuse,
    std::int32_t band_step) {
    const Status left_status = image_l.validate();
    if (!left_status) {
        return std::move(left_status).error();
    }
    const Status right_status = image_r.validate();
    if (!right_status) {
        return std::move(right_status).error();
    }
    if (image_l.width != image_r.width ||
        image_l.height != image_r.height ||
        image_l.format != image_r.format || !hasAlpha(image_l.format)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI 增益多频融合要求两张同尺寸、同格式且带 alpha 的四通道 warp 图像");
    }
    if (image_l.width > static_cast<std::size_t>(
                            std::numeric_limits<std::int32_t>::max()) ||
        image_l.height > static_cast<std::size_t>(
                             std::numeric_limits<std::int32_t>::max()) ||
        image_l.width > std::numeric_limits<std::size_t>::max() /
                            image_l.height ||
        imageL_last_valid_row.size() != image_l.width ||
        imageR_first_valid_row.size() != image_l.width ||
        band_step <= 0) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "DJI gain multiband dimensions, boundaries, or band step are invalid");
    }
    if (diffuse.seamHeight <= 0 || diffuse.topRows < 0 ||
        diffuse.bottomRows < 0 || diffuse.combinedHeight <= 0 ||
        !std::isfinite(diffuse.fraction_at_end) ||
        !std::isfinite(diffuse.chroma_ratio)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "DiffuseGainParams contains invalid dimensions or values");
    }
    Status gain_status = gain_maps.upper.validate();
    if (!gain_status) {
        return std::move(gain_status).error();
    }
    gain_status = gain_maps.lower.validate();
    if (!gain_status) {
        return std::move(gain_status).error();
    }
    if (gain_maps.upper.height !=
            static_cast<std::size_t>(diffuse.seamHeight) ||
        gain_maps.lower.height !=
            static_cast<std::size_t>(diffuse.seamHeight)) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
            "multiplicative/additive gain stack height differs from seamHeight");
    }
    const bool multiplicative = diffuse.gain_mode == 2;
    if (multiplicative) {
        gain_status = gain_maps.upper_add.validate();
        if (!gain_status) {
            return std::move(gain_status).error();
        }
        gain_status = gain_maps.lower_add.validate();
        if (!gain_status) {
            return std::move(gain_status).error();
        }
        if (gain_maps.upper_add.height !=
                static_cast<std::size_t>(diffuse.seamHeight) ||
            gain_maps.lower_add.height !=
                static_cast<std::size_t>(diffuse.seamHeight)) {
            return makeError(domain::contracts, ErrorCode::invalidArgument,
                "additive gain stack height differs from seamHeight");
        }
    }

    const auto gaussian_l = gaussian5x5(image_l);
    const auto gaussian_r = gaussian5x5(image_r);
    auto allocated = Image::allocate(
        image_l.width, image_l.height, image_l.format);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();
    constexpr std::size_t kChannels = 4;
    const Float4 zero_add = {0.0F, 0.0F, 0.0F, 1.0F};

    for (std::size_t y = 0; y < image_l.height; ++y) {
        const std::uint8_t* row_l = image_l.data + y * image_l.row_stride;
        const std::uint8_t* row_r = image_r.data + y * image_r.row_stride;
        std::uint8_t* destination =
            output.pixels.data() + y * output.row_stride;
        const float v = (static_cast<float>(y) + 0.5F) /
                        static_cast<float>(image_l.height);
        const float combined_y =
            static_cast<float>(diffuse.combinedHeight) * v;
        for (std::size_t x = 0; x < image_l.width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) /
                            static_cast<float>(image_l.width);
            const Float4 upper_gain = diffuseGainStack(
                gain_maps.upper, diffuse, u, combined_y, true, false);
            const Float4 lower_gain = diffuseGainStack(
                gain_maps.lower, diffuse, u, combined_y, false, false);
            const Float4 upper_add = multiplicative
                ? diffuseGainStack(gain_maps.upper_add, diffuse, u,
                                   combined_y, true, true)
                : zero_add;
            const Float4 lower_add = multiplicative
                ? diffuseGainStack(gain_maps.lower_add, diffuse, u,
                                   combined_y, false, true)
                : zero_add;

            const std::size_t row_offset = x * kChannels;
            const std::size_t image_offset =
                (y * image_l.width + x) * kChannels;
            Float4 source_l{};
            Float4 source_r{};
            Float4 low_l{};
            Float4 low_r{};
            for (std::size_t logical_channel = 0;
                 logical_channel < kChannels; ++logical_channel) {
                const std::size_t physical_channel =
                    logicalChannelIndex(image_l.format, logical_channel);
                source_l[logical_channel] = static_cast<float>(
                    row_l[row_offset + physical_channel]) / 255.0F;
                source_r[logical_channel] = static_cast<float>(
                    row_r[row_offset + physical_channel]) / 255.0F;
                low_l[logical_channel] =
                    float(gaussian_l[image_offset + physical_channel]) / 255.0F;
                low_r[logical_channel] =
                    float(gaussian_r[image_offset + physical_channel]) / 255.0F;
            }
            const bool valid_l = source_l[3] >= 0.001F;
            const bool valid_r = source_r[3] >= 0.001F;
            const Float4 corrected_l = correctedGainPixel(
                source_l, upper_gain, upper_add, multiplicative, false,
                valid_l);
            const Float4 corrected_r = correctedGainPixel(
                source_r, lower_gain, lower_add, multiplicative, false,
                valid_r);
            const Float4 corrected_low_l = correctedGainPixel(
                low_l, upper_gain, upper_add, multiplicative, true, valid_l);
            const Float4 corrected_low_r = correctedGainPixel(
                low_r, lower_gain, lower_add, multiplicative, true, valid_r);

            const MultiBandWeights weights =
                multiBandLowHighWeights(
                    imageL_last_valid_row[x], imageR_first_valid_row[x],
                    image_l.height, y, band_step);
            for (std::size_t logical_channel = 0;
                 logical_channel < kChannels; ++logical_channel) {
                const float high_l =
                    corrected_l[logical_channel] -
                    corrected_low_l[logical_channel];
                const float high_r =
                    corrected_r[logical_channel] -
                    corrected_low_r[logical_channel];
                const float high = high_l * (1.0F - weights.highImageR) +
                                   high_r * weights.highImageR;
                const float low =
                    corrected_low_l[logical_channel] *
                        (1.0F - weights.lowImageR) +
                    corrected_low_r[logical_channel] *
                        weights.lowImageR;
                const float value =
                    low + high * weights.highFrequencyScale;
                const std::size_t physical_channel =
                    logicalChannelIndex(image_l.format, logical_channel);
                destination[row_offset + physical_channel] =
                    static_cast<std::uint8_t>(std::lround(
                        std::clamp(value, 0.0F, 1.0F) * 255.0F));
            }
        }
    }
    return output;
}

Result<Image> blendNovelLinearWithGainFromViews(
    const View& image_l,
    const View& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const MultiBandGainMaps& gain_maps,
    const DiffuseGainParams& diffuse) {
    return blendLinearWithGainImpl(
        image_l, image_r, imageL_last_valid_row,
        imageR_first_valid_row, nullptr, gain_maps, diffuse);
}

Result<Image> blendSeamLinearWithGainFromViews(
    const View& image_l,
    const View& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const std::vector<std::int32_t>& seam_y,
    const MultiBandGainMaps& gain_maps,
    const DiffuseGainParams& diffuse) {
    return blendLinearWithGainImpl(
        image_l, image_r, imageL_last_valid_row,
        imageR_first_valid_row, &seam_y, gain_maps, diffuse);
}


// ---- 公开入口：边界上做一次 ImageSpan/View 与 Image/ImageBuffer 的转换 ----

platforms::host::ImageBuffer toImageBuffer(Image&& image) {
    platforms::host::ImageBuffer out;
    out.descriptor.width = static_cast<std::uint32_t>(image.width);
    out.descriptor.height = static_cast<std::uint32_t>(image.height);
    out.descriptor.sample = SampleType::unorm8;
    out.descriptor.channels = image.format;
    out.descriptor.hasAlpha = hasAlpha(image.format);
    out.rowStride = image.row_stride;
    out.pixels = std::move(image.pixels);
    return out;
}

Result<View> toView(const platforms::host::ImageSpan& span) {
    if (Status status = span.validate(); !status) {
        return std::move(status).error();
    }
    if (span.descriptor.sample != SampleType::unorm8) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "融合只实现了 8 bit 输入");
    }
    return View{span.data, span.descriptor.width, span.descriptor.height,
                span.rowStride, span.descriptor.channels};
}

Result<platforms::host::ImageBuffer> blendMultiBandLowHigh(
    const platforms::host::ImageSpan& imageL,
    const platforms::host::ImageSpan& imageR,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const MultiBandOptions& options) {
    Result<View> a = toView(imageL);
    if (!a) return std::move(a).error();
    Result<View> b = toView(imageR);
    if (!b) return std::move(b).error();
    Result<Image> blended = blendMultiBandLowHighFromViews(
        a.value(), b.value(), imageLLastValidRow, imageRFirstValidRow,
        options);
    if (!blended) return std::move(blended).error();
    return toImageBuffer(std::move(blended).value());
}

Result<platforms::host::ImageBuffer> blendMultiBandWithGain(
    const platforms::host::ImageSpan& imageL,
    const platforms::host::ImageSpan& imageR,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const MultiBandGainMaps& gainMaps, const DiffuseGainParams& diffuse,
    std::int32_t bandStep) {
    Result<View> a = toView(imageL);
    if (!a) return std::move(a).error();
    Result<View> b = toView(imageR);
    if (!b) return std::move(b).error();
    Result<Image> blended = blendMultiBandWithGainFromViews(
        a.value(), b.value(), imageLLastValidRow, imageRFirstValidRow,
        gainMaps, diffuse, bandStep);
    if (!blended) return std::move(blended).error();
    return toImageBuffer(std::move(blended).value());
}

Result<platforms::host::ImageBuffer> blendNovelLinearWithGain(
    const platforms::host::ImageSpan& imageL,
    const platforms::host::ImageSpan& imageR,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const MultiBandGainMaps& gainMaps, const DiffuseGainParams& diffuse) {
    Result<View> a = toView(imageL);
    if (!a) return std::move(a).error();
    Result<View> b = toView(imageR);
    if (!b) return std::move(b).error();
    Result<Image> blended = blendNovelLinearWithGainFromViews(
        a.value(), b.value(), imageLLastValidRow, imageRFirstValidRow,
        gainMaps, diffuse);
    if (!blended) return std::move(blended).error();
    return toImageBuffer(std::move(blended).value());
}

Result<platforms::host::ImageBuffer> blendSeamLinearWithGain(
    const platforms::host::ImageSpan& imageL,
    const platforms::host::ImageSpan& imageR,
    const std::vector<std::int32_t>& imageLLastValidRow,
    const std::vector<std::int32_t>& imageRFirstValidRow,
    const std::vector<std::int32_t>& seamY,
    const MultiBandGainMaps& gainMaps, const DiffuseGainParams& diffuse) {
    Result<View> a = toView(imageL);
    if (!a) return std::move(a).error();
    Result<View> b = toView(imageR);
    if (!b) return std::move(b).error();
    Result<Image> blended = blendSeamLinearWithGainFromViews(
        a.value(), b.value(), imageLLastValidRow, imageRFirstValidRow, seamY,
        gainMaps, diffuse);
    if (!blended) return std::move(blended).error();
    return toImageBuffer(std::move(blended).value());
}

}  // namespace pano::recipes::studio1211
