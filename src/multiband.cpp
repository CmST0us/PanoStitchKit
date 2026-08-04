#include "panostitchkit/multiband.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "panostitchkit/stitcher.hpp"

namespace panostitchkit {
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

std::vector<float> gaussian5x5(const ConstImageView& image) {
    const std::size_t channels = channelCount(image.format);
    std::vector<float> output(image.width * image.height * channels, 0.0F);
    const std::int64_t last_x = static_cast<std::int64_t>(image.width - 1);
    const std::int64_t last_y = static_cast<std::int64_t>(image.height - 1);

    for (std::size_t y = 0; y < image.height; ++y) {
        for (std::size_t x = 0; x < image.width; ++x) {
            float* destination = output.data() +
                (y * image.width + x) * channels;
            std::size_t kernel_index = 0;
            for (std::int64_t ky = -2; ky <= 2; ++ky) {
                const std::size_t source_y = static_cast<std::size_t>(
                    std::clamp(static_cast<std::int64_t>(y) + ky,
                               std::int64_t{0}, last_y));
                const std::uint8_t* row =
                    image.data + source_y * image.row_stride;
                for (std::int64_t kx = -2; kx <= 2; ++kx) {
                    const std::size_t source_x = static_cast<std::size_t>(
                        std::clamp(static_cast<std::int64_t>(x) + kx,
                                   std::int64_t{0}, last_x));
                    const float weight = kDjiGaussian5x5[kernel_index++];
                    const std::uint8_t* source =
                        row + source_x * channels;
                    for (std::size_t channel = 0; channel < channels;
                         ++channel) {
                        destination[channel] +=
                            (static_cast<float>(source[channel]) / 255.0F) *
                            weight;
                    }
                }
            }
            // 在 8 位 SDK 路径中，Studio 的 MPS 卷积目标与 warp 输入使用相同
            // UNorm 格式。因此片元阶段采样到的是已按 8 位舍入的低频，而不是
            // 累加器的完整精度。
            for (std::size_t channel = 0; channel < channels; ++channel) {
                destination[channel] = std::round(
                    std::clamp(destination[channel], 0.0F, 1.0F) * 255.0F) /
                    255.0F;
            }
        }
    }
    return output;
}

using Float4 = std::array<float, 4>;

Float4 sampleGainTexture(const DjiGainTexture& texture,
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

Float4 diffuseGainStack(const DjiGainTexture& texture,
                        const DjiDiffuseGainParams& params,
                        float u,
                        float combined_y,
                        bool upper,
                        bool additive) noexcept {
    const std::int32_t leading_rows =
        upper ? params.top_rows : params.bottom_rows;
    const std::int32_t trailing_rows =
        upper ? params.bottom_rows : params.top_rows;
    const float seam_height = static_cast<float>(params.seam_height);
    float sample_v = 0.5F / seam_height;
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
               seam_height + static_cast<float>(leading_rows)) {
        sample_v = (combined_y + 0.5F -
                    static_cast<float>(leading_rows)) / seam_height;
    } else {
        if (trailing_rows > 1) {
            amount = (combined_y - seam_height -
                      static_cast<float>(leading_rows)) /
                     static_cast<float>(trailing_rows - 1);
            amount = clampFloat(amount, 0.0F, 1.0F);
        }
        if (!upper) {
            amount *= params.fraction_at_end;
            amount = clampFloat(amount, 0.0F, 1.0F);
        }
        sample_v = (seam_height - 0.5F) / seam_height;
        diffuse = true;
    }

    Float4 gain = sampleGainTexture(texture, u, sample_v);
    if (diffuse) {
        gain = djiApplyDiffuseGain(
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
    const ConstImageView& image_l,
    const ConstImageView& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const DjiMultiBandGainMaps& gain_maps,
    const DjiDiffuseGainParams& diffuse) {
    const Status left_status = image_l.validate();
    if (!left_status.ok()) return left_status;
    const Status right_status = image_r.validate();
    if (!right_status.ok()) return right_status;
    if (image_l.width != image_r.width ||
        image_l.height != image_r.height ||
        image_l.format != image_r.format || !hasAlpha(image_l.format)) {
        return Status::error(
            ErrorCode::invalid_argument,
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
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI gain blend dimensions or mask boundaries are invalid");
    }
    if (diffuse.seam_height <= 0 || diffuse.top_rows < 0 ||
        diffuse.bottom_rows < 0 || diffuse.combined_height <= 0 ||
        !std::isfinite(diffuse.fraction_at_end) ||
        !std::isfinite(diffuse.chroma_ratio)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DiffuseGainParams contains invalid dimensions or values");
    }
    Status gain_status = gain_maps.upper.validate();
    if (!gain_status.ok()) return gain_status;
    gain_status = gain_maps.lower.validate();
    if (!gain_status.ok()) return gain_status;
    if (gain_maps.upper.height !=
            static_cast<std::size_t>(diffuse.seam_height) ||
        gain_maps.lower.height !=
            static_cast<std::size_t>(diffuse.seam_height)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "gain texture height differs from DiffuseGainParams seam_height");
    }
    if (diffuse.gain_mode == 2) {
        gain_status = gain_maps.upper_add.validate();
        if (!gain_status.ok()) return gain_status;
        gain_status = gain_maps.lower_add.validate();
        if (!gain_status.ok()) return gain_status;
        if (gain_maps.upper_add.height !=
                static_cast<std::size_t>(diffuse.seam_height) ||
            gain_maps.lower_add.height !=
                static_cast<std::size_t>(diffuse.seam_height)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "additive gain texture height differs from seam_height");
        }
    }
    return Status::success();
}

Result<Image> blendDjiLinearWithGainImpl(
    const ConstImageView& image_l,
    const ConstImageView& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const std::vector<std::int32_t>* seam_y,
    const DjiMultiBandGainMaps& gain_maps,
    const DjiDiffuseGainParams& diffuse) {
    const Status status = validateGainBlendCommon(
        image_l, image_r, imageL_last_valid_row,
        imageR_first_valid_row, gain_maps, diffuse);
    if (!status.ok()) return status;
    if (seam_y != nullptr && seam_y->size() != image_l.width) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI seam gain blend needs one seam row per image column");
    }

    auto allocated = Image::allocate(
        image_l.width, image_l.height, image_l.format);
    if (!allocated) return allocated.status();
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
            static_cast<float>(diffuse.combined_height) * v;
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
                ? djiNovelLinearMasterWeight(
                      imageL_last_valid_row[x], imageR_first_valid_row[x],
                      image_l.height, y)
                : djiSeamLinearMasterWeight(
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

Status DjiGainTexture::validate() const {
    if (width == 0 || height == 0 ||
        width > std::numeric_limits<std::size_t>::max() / height ||
        pixels.size() != width * height) {
        return Status::error(ErrorCode::invalid_argument,
                             "gain texture dimensions and pixel count differ");
    }
    for (const auto& pixel : pixels) {
        for (float value : pixel) {
            if (!std::isfinite(value)) {
                return Status::error(ErrorCode::invalid_argument,
                                     "gain texture contains a non-finite value");
            }
        }
    }
    return Status::success();
}

std::array<float, 4> djiApplyDiffuseGain(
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

DjiMultiBandWeights djiMultiBandLowHighWeights(
    std::int32_t imageL_last_valid_row,
    std::int32_t imageR_first_valid_row,
    std::size_t panorama_height,
    std::size_t row,
    std::int32_t band_step) noexcept {
    DjiMultiBandWeights output;
    if (panorama_height == 0 ||
        panorama_height > static_cast<std::size_t>(
                              std::numeric_limits<std::int32_t>::max())) {
        return output;
    }

    const float height = static_cast<float>(panorama_height);
    const float last_row = static_cast<float>(panorama_height - 1);
    const float y = static_cast<float>(
        std::min(row, panorama_height - 1));
    const float image_l = static_cast<float>(imageL_last_valid_row);
    const float image_r = static_cast<float>(imageR_first_valid_row);
    const float delta = image_l - image_r;
    const float half_floor = std::floor(delta * 0.5F);

    const float low_cap = std::fmin(half_floor, 110.0F);
    const float low_margin = (delta - low_cap) * 0.5F;
    float low_begin = clampFloat(image_r + low_margin, 0.0F, last_row);
    float low_end = clampFloat(image_l - low_margin, 0.0F, last_row);
    repairOptInterval(low_begin, low_end);

    const float high_cap = std::fmin(
        half_floor, static_cast<float>(band_step));
    const float high_margin = (delta - high_cap) * 0.5F;
    float high_begin = clampFloat(image_r + high_margin, 0.0F, last_row);
    float high_end = clampFloat(image_l - high_margin, 0.0F, last_row);
    repairOptInterval(high_begin, high_end);

    output.low_image_r = rightWeight(y, low_begin, low_end);
    output.high_image_r = rightWeight(y, high_begin, high_end);
    output.high_frequency_scale = highFrequencyScale(y, height);
    return output;
}

DjiMultiBandWeights djiMultiBandSeamLowHighWeights(
    std::int32_t imageL_last_valid_row,
    std::int32_t imageR_first_valid_row,
    std::int32_t seam_y,
    std::size_t panorama_height,
    std::size_t row,
    std::int32_t band_step) noexcept {
    DjiMultiBandWeights output;
    if (panorama_height == 0 ||
        panorama_height > static_cast<std::size_t>(
                              std::numeric_limits<std::int32_t>::max())) {
        return output;
    }

    const float height = static_cast<float>(panorama_height);
    const float last_row = static_cast<float>(panorama_height - 1);
    const float y = static_cast<float>(
        std::min(row, panorama_height - 1));
    const float image_l = static_cast<float>(imageL_last_valid_row);
    const float image_r = static_cast<float>(imageR_first_valid_row);
    const float seam = static_cast<float>(seam_y);
    const float delta = image_l - image_r;

    // AIR 字面值为 0.05F：先把两段过渡夹到有效重叠的内部 90%，再围绕
    // seam 居中。
    const float inner_begin = clampFloat(
        image_r + delta * 0.05F, 0.0F, last_row);
    const float inner_end = clampFloat(
        image_l - delta * 0.05F, 0.0F, last_row);

    const float requested_low_end = std::fmin(seam + 55.0F, inner_end);
    float low_begin = std::fmax(requested_low_end - 110.0F, inner_begin);
    float low_end = std::fmin(low_begin + 110.0F, inner_end);
    low_begin = clampFloat(low_begin, 0.0F, last_row);
    low_end = clampFloat(low_end, 0.0F, last_row);
    repairSeamInterval(last_row, low_begin, low_end);

    const float high_width = static_cast<float>(band_step);
    const float requested_high_end = std::fmin(
        seam + high_width * 0.5F, inner_end);
    float high_begin = std::fmax(
        requested_high_end - high_width, inner_begin);
    float high_end = std::fmin(high_begin + high_width, inner_end);
    high_begin = clampFloat(high_begin, 0.0F, last_row);
    high_end = clampFloat(high_end, 0.0F, last_row);
    repairSeamInterval(last_row, high_begin, high_end);

    constexpr float kMinimumWidth = 1.0e-6F;
    const float low_width = std::fmax(low_end - low_begin, kMinimumWidth);
    const float high_interval =
        std::fmax(high_end - high_begin, kMinimumWidth);
    output.low_image_r = y < low_begin
        ? 0.0F
        : (y > low_end
               ? 1.0F
               : (clampFloat(y, low_begin, low_end) - low_begin) /
                     low_width);
    output.high_image_r = y < high_begin
        ? 0.0F
        : (y > high_end
               ? 1.0F
               : (clampFloat(y, high_begin, high_end) - high_begin) /
                     high_interval);
    output.high_frequency_scale = highFrequencyScale(y, height);
    return output;
}

Result<Image> blendDjiMultiBandLowHigh(
    const ConstImageView& image_l,
    const ConstImageView& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const DjiMultiBandOptions& options) {
    const Status left_status = image_l.validate();
    if (!left_status.ok()) {
        return left_status;
    }
    const Status right_status = image_r.validate();
    if (!right_status.ok()) {
        return right_status;
    }
    if (image_l.width != image_r.width ||
        image_l.height != image_r.height ||
        image_l.format != image_r.format) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI multiband inputs must have identical dimensions and formats");
    }
    if (image_l.width > static_cast<std::size_t>(
                            std::numeric_limits<std::int32_t>::max()) ||
        image_l.height > static_cast<std::size_t>(
                             std::numeric_limits<std::int32_t>::max()) ||
        image_l.width > std::numeric_limits<std::size_t>::max() /
                            image_l.height) {
        return Status::error(ErrorCode::out_of_bounds,
                             "DJI multiband image dimensions overflow");
    }
    if (imageL_last_valid_row.size() != image_l.width ||
        imageR_first_valid_row.size() != image_l.width ||
        (!options.seam_y.empty() &&
         options.seam_y.size() != image_l.width)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI multiband blend needs one mask boundary and optional seam per column");
    }
    if (options.band_step <= 0) {
        return Status::error(ErrorCode::invalid_argument,
                             "DJI multiband band_step must be positive");
    }

    const std::size_t channels = channelCount(image_l.format);
    const std::size_t pixel_count = image_l.width * image_l.height;
    if (pixel_count > std::numeric_limits<std::size_t>::max() / channels) {
        return Status::error(ErrorCode::out_of_bounds,
                             "DJI multiband channel count overflows");
    }

    const std::vector<float> gaussian_l = gaussian5x5(image_l);
    const std::vector<float> gaussian_r = gaussian5x5(image_r);
    auto allocated = Image::allocate(
        image_l.width, image_l.height, image_l.format);
    if (!allocated) {
        return allocated.status();
    }
    Image output = std::move(allocated).value();

    for (std::size_t y = 0; y < image_l.height; ++y) {
        const std::uint8_t* row_l = image_l.data + y * image_l.row_stride;
        const std::uint8_t* row_r = image_r.data + y * image_r.row_stride;
        std::uint8_t* destination =
            output.pixels.data() + y * output.row_stride;
        for (std::size_t x = 0; x < image_l.width; ++x) {
            const DjiMultiBandWeights weights = options.seam_y.empty()
                ? djiMultiBandLowHighWeights(
                      imageL_last_valid_row[x], imageR_first_valid_row[x],
                      image_l.height, y, options.band_step)
                : djiMultiBandSeamLowHighWeights(
                      imageL_last_valid_row[x], imageR_first_valid_row[x],
                      options.seam_y[x], image_l.height, y,
                      options.band_step);
            const float low_l_weight = 1.0F - weights.low_image_r;
            const float high_l_weight = 1.0F - weights.high_image_r;
            const std::size_t image_offset =
                (y * image_l.width + x) * channels;
            const std::size_t row_offset = x * channels;
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const float low_l = gaussian_l[image_offset + channel];
                const float low_r = gaussian_r[image_offset + channel];
                const float high_l =
                    static_cast<float>(row_l[row_offset + channel]) / 255.0F -
                    low_l;
                const float high_r =
                    static_cast<float>(row_r[row_offset + channel]) / 255.0F -
                    low_r;
                const float low = low_l * low_l_weight +
                                  low_r * weights.low_image_r;
                const float high = high_l * high_l_weight +
                                   high_r * weights.high_image_r;
                const float value =
                    low + high * weights.high_frequency_scale;
                destination[row_offset + channel] =
                    static_cast<std::uint8_t>(std::lround(
                        std::clamp(value, 0.0F, 1.0F) * 255.0F));
            }
        }
    }
    return output;
}

Result<Image> blendDjiMultiBandWithGain(
    const ConstImageView& image_l,
    const ConstImageView& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const DjiMultiBandGainMaps& gain_maps,
    const DjiDiffuseGainParams& diffuse,
    std::int32_t band_step) {
    const Status left_status = image_l.validate();
    if (!left_status.ok()) {
        return left_status;
    }
    const Status right_status = image_r.validate();
    if (!right_status.ok()) {
        return right_status;
    }
    if (image_l.width != image_r.width ||
        image_l.height != image_r.height ||
        image_l.format != image_r.format || !hasAlpha(image_l.format)) {
        return Status::error(
            ErrorCode::invalid_argument,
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
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI gain multiband dimensions, boundaries, or band step are invalid");
    }
    if (diffuse.seam_height <= 0 || diffuse.top_rows < 0 ||
        diffuse.bottom_rows < 0 || diffuse.combined_height <= 0 ||
        !std::isfinite(diffuse.fraction_at_end) ||
        !std::isfinite(diffuse.chroma_ratio)) {
        return Status::error(ErrorCode::invalid_argument,
                             "DiffuseGainParams contains invalid dimensions or values");
    }
    Status gain_status = gain_maps.upper.validate();
    if (!gain_status.ok()) {
        return gain_status;
    }
    gain_status = gain_maps.lower.validate();
    if (!gain_status.ok()) {
        return gain_status;
    }
    if (gain_maps.upper.height !=
            static_cast<std::size_t>(diffuse.seam_height) ||
        gain_maps.lower.height !=
            static_cast<std::size_t>(diffuse.seam_height)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "multiplicative/additive gain stack height differs from seam_height");
    }
    const bool multiplicative = diffuse.gain_mode == 2;
    if (multiplicative) {
        gain_status = gain_maps.upper_add.validate();
        if (!gain_status.ok()) {
            return gain_status;
        }
        gain_status = gain_maps.lower_add.validate();
        if (!gain_status.ok()) {
            return gain_status;
        }
        if (gain_maps.upper_add.height !=
                static_cast<std::size_t>(diffuse.seam_height) ||
            gain_maps.lower_add.height !=
                static_cast<std::size_t>(diffuse.seam_height)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "additive gain stack height differs from seam_height");
        }
    }

    const std::vector<float> gaussian_l = gaussian5x5(image_l);
    const std::vector<float> gaussian_r = gaussian5x5(image_r);
    auto allocated = Image::allocate(
        image_l.width, image_l.height, image_l.format);
    if (!allocated) {
        return allocated.status();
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
            static_cast<float>(diffuse.combined_height) * v;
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
                    gaussian_l[image_offset + physical_channel];
                low_r[logical_channel] =
                    gaussian_r[image_offset + physical_channel];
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

            const DjiMultiBandWeights weights =
                djiMultiBandLowHighWeights(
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
                const float high = high_l * (1.0F - weights.high_image_r) +
                                   high_r * weights.high_image_r;
                const float low =
                    corrected_low_l[logical_channel] *
                        (1.0F - weights.low_image_r) +
                    corrected_low_r[logical_channel] *
                        weights.low_image_r;
                const float value =
                    low + high * weights.high_frequency_scale;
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

Result<Image> blendDjiNovelLinearWithGain(
    const ConstImageView& image_l,
    const ConstImageView& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const DjiMultiBandGainMaps& gain_maps,
    const DjiDiffuseGainParams& diffuse) {
    return blendDjiLinearWithGainImpl(
        image_l, image_r, imageL_last_valid_row,
        imageR_first_valid_row, nullptr, gain_maps, diffuse);
}

Result<Image> blendDjiSeamLinearWithGain(
    const ConstImageView& image_l,
    const ConstImageView& image_r,
    const std::vector<std::int32_t>& imageL_last_valid_row,
    const std::vector<std::int32_t>& imageR_first_valid_row,
    const std::vector<std::int32_t>& seam_y,
    const DjiMultiBandGainMaps& gain_maps,
    const DjiDiffuseGainParams& diffuse) {
    return blendDjiLinearWithGainImpl(
        image_l, image_r, imageL_last_valid_row,
        imageR_first_valid_row, &seam_y, gain_maps, diffuse);
}

}  // namespace panostitchkit
