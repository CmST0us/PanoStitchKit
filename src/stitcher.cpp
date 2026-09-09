#include "panostitchkit/stitcher.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "panostitchkit/multiband.hpp"
#include "panostitchkit/projection.hpp"
#include "parallel_for_rows.hpp"

namespace panostitchkit {
namespace {

constexpr std::uint8_t kMasterValid = 1;
constexpr std::uint8_t kSlaveValid = 2;
constexpr double kPi = 3.14159265358979323846264338327950288;

bool finiteQuaternion(const Quaternion& quaternion) {
    return std::isfinite(quaternion.x) && std::isfinite(quaternion.y) &&
           std::isfinite(quaternion.z) && std::isfinite(quaternion.w) &&
           norm(quaternion) > 1.0e-12;
}

Quaternion attitudeForRow(const ViewHoldOptions& options,
                          std::size_t row,
                          std::size_t row_count) {
    const auto& samples = options.current_imu_to_world;
    if (samples.size() == 1) {
        return normalized(samples.front());
    }
    if (options.sample_layout == ViewHoldSampleLayout::slice_centers &&
        samples.size() == row_count) {
        // 等高切片不经过浮点坐标换算，确保输出行精确采用同索引姿态。
        const std::size_t sample = options.reverse_scan
            ? row_count - 1 - row
            : row;
        return normalized(samples[sample]);
    }

    double position =
        (static_cast<double>(row) + 0.5) /
        static_cast<double>(row_count);
    if (options.reverse_scan) {
        position = 1.0 - position;
    }
    double sample_position = 0.0;
    if (options.sample_layout == ViewHoldSampleLayout::slice_centers) {
        // 样本数与输出高度不同时仍按像素/切片中心对齐，不引入半行偏移。
        sample_position =
            position * static_cast<double>(samples.size()) - 0.5;
    } else {
        sample_position =
            position * static_cast<double>(samples.size() - 1);
    }
    sample_position = std::clamp(
        sample_position, 0.0, static_cast<double>(samples.size() - 1));
    const std::size_t first = static_cast<std::size_t>(std::floor(sample_position));
    const std::size_t second = std::min(first + 1, samples.size() - 1);
    return slerpDjiCompatible(samples[first], samples[second],
                             sample_position - static_cast<double>(first));
}

Result<Vec2> cameraCoordinate(const FactoryLensCalibration& camera,
                              const Mat3& panorama_to_raw,
                              const Vec3& panorama_ray,
                              std::size_t source_width,
                              std::size_t source_height) {
    const Vec3 raw_ray = transform(panorama_to_raw, panorama_ray);
    auto coordinate = projectFTheta(camera.ftheta(), raw_ray);
    if (!coordinate) {
        return coordinate.status();
    }

    const double calibration_width = camera.image_width > 1
                                         ? static_cast<double>(camera.image_width - 1)
                                         : static_cast<double>(source_width - 1);
    const double calibration_height = camera.image_height > 1
                                          ? static_cast<double>(camera.image_height - 1)
                                          : static_cast<double>(source_height - 1);
    const double width_scale = source_width > 1
                                   ? static_cast<double>(source_width - 1) /
                                         calibration_width
                                   : 1.0;
    const double height_scale = source_height > 1
                                    ? static_cast<double>(source_height - 1) /
                                          calibration_height
                                    : 1.0;
    Vec2 scaled{coordinate.value().x * width_scale,
                coordinate.value().y * height_scale};
    if (!std::isfinite(scaled.x) || !std::isfinite(scaled.y) ||
        scaled.x < 0.0 || scaled.y < 0.0 ||
        scaled.x > static_cast<double>(source_width - 1) ||
        scaled.y > static_cast<double>(source_height - 1)) {
        return Status::error(ErrorCode::out_of_bounds,
                             "projected fisheye coordinate lies outside the source image");
    }
    return scaled;
}

void bilinearSample(const ConstImageView& image,
                    float x,
                    float y,
                    double* output) {
    const std::size_t channels = channelCount(image.format);
    const double clamped_x = std::clamp(static_cast<double>(x), 0.0,
                                        static_cast<double>(image.width - 1));
    const double clamped_y = std::clamp(static_cast<double>(y), 0.0,
                                        static_cast<double>(image.height - 1));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(clamped_x));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(clamped_y));
    const std::size_t x1 = std::min(x0 + 1, image.width - 1);
    const std::size_t y1 = std::min(y0 + 1, image.height - 1);
    const double tx = clamped_x - static_cast<double>(x0);
    const double ty = clamped_y - static_cast<double>(y0);
    const std::uint8_t* row0 = image.data + y0 * image.row_stride;
    const std::uint8_t* row1 = image.data + y1 * image.row_stride;
    for (std::size_t channel = 0; channel < channels; ++channel) {
        const double top = row0[x0 * channels + channel] * (1.0 - tx) +
                           row0[x1 * channels + channel] * tx;
        const double bottom = row1[x0 * channels + channel] * (1.0 - tx) +
                              row1[x1 * channels + channel] * tx;
        output[channel] = top * (1.0 - ty) + bottom * ty;
    }
}

void bilinearSampleEquirectangular(
    const ConstImageView& image,
    const EquirectangularSourceCoordinate& coordinate,
    double* output) noexcept {
    const std::size_t channels = channelCount(image.format);
    const double source_x = static_cast<double>(coordinate.x);
    const double source_y = std::clamp(
        static_cast<double>(coordinate.y), 0.0,
        static_cast<double>(image.height - 1U));
    const double x_floor = std::floor(source_x);
    const std::int64_t x0_signed = static_cast<std::int64_t>(x_floor);
    const std::int64_t width = static_cast<std::int64_t>(image.width);
    const std::size_t x0 = static_cast<std::size_t>(
        (x0_signed % width + width) % width);
    const std::size_t x1 = (x0 + 1U) % image.width;
    const std::size_t y0 = static_cast<std::size_t>(std::floor(source_y));
    const std::size_t y1 = std::min(y0 + 1U, image.height - 1U);
    const double tx = source_x - x_floor;
    const double ty = source_y - static_cast<double>(y0);
    const std::uint8_t* row0 = image.data + y0 * image.row_stride;
    const std::uint8_t* row1 = image.data + y1 * image.row_stride;
    for (std::size_t channel = 0; channel < channels; ++channel) {
        const double top =
            static_cast<double>(row0[x0 * channels + channel]) *
                (1.0 - tx) +
            static_cast<double>(row0[x1 * channels + channel]) * tx;
        const double bottom =
            static_cast<double>(row1[x0 * channels + channel]) *
                (1.0 - tx) +
            static_cast<double>(row1[x1 * channels + channel]) * tx;
        output[channel] = top * (1.0 - ty) + bottom * ty;
    }
}

constexpr std::size_t kRgba16Channels = 4U;
constexpr double kRgba16Maximum = 65535.0;

const std::uint16_t* rgba16Row(const ConstRgba16ImageView& image,
                               std::size_t y) noexcept {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(image.data);
    return reinterpret_cast<const std::uint16_t*>(
        bytes + y * image.row_stride);
}

std::uint16_t quantizeRgba16(double value) noexcept {
    return static_cast<std::uint16_t>(std::lround(
        std::clamp(value, 0.0, kRgba16Maximum)));
}

void bilinearSampleRgba16(const ConstRgba16ImageView& image,
                          float x,
                          float y,
                          double* output) noexcept {
    const double clamped_x = std::clamp(
        static_cast<double>(x), 0.0,
        static_cast<double>(image.width - 1U));
    const double clamped_y = std::clamp(
        static_cast<double>(y), 0.0,
        static_cast<double>(image.height - 1U));
    const std::size_t x0 = static_cast<std::size_t>(std::floor(clamped_x));
    const std::size_t y0 = static_cast<std::size_t>(std::floor(clamped_y));
    const std::size_t x1 = std::min(x0 + 1U, image.width - 1U);
    const std::size_t y1 = std::min(y0 + 1U, image.height - 1U);
    const double tx = clamped_x - static_cast<double>(x0);
    const double ty = clamped_y - static_cast<double>(y0);
    const std::uint16_t* row0 = rgba16Row(image, y0);
    const std::uint16_t* row1 = rgba16Row(image, y1);
    for (std::size_t channel = 0; channel < kRgba16Channels; ++channel) {
        const double top =
            static_cast<double>(row0[x0 * kRgba16Channels + channel]) *
                (1.0 - tx) +
            static_cast<double>(row0[x1 * kRgba16Channels + channel]) * tx;
        const double bottom =
            static_cast<double>(row1[x0 * kRgba16Channels + channel]) *
                (1.0 - tx) +
            static_cast<double>(row1[x1 * kRgba16Channels + channel]) * tx;
        output[channel] = top * (1.0 - ty) + bottom * ty;
    }
}

void bilinearSampleEquirectangularRgba16(
    const ConstRgba16ImageView& image,
    const EquirectangularSourceCoordinate& coordinate,
    double* output) noexcept {
    const double source_x = static_cast<double>(coordinate.x);
    const double source_y = std::clamp(
        static_cast<double>(coordinate.y), 0.0,
        static_cast<double>(image.height - 1U));
    const double x_floor = std::floor(source_x);
    const std::int64_t x0_signed = static_cast<std::int64_t>(x_floor);
    const std::int64_t width = static_cast<std::int64_t>(image.width);
    const std::size_t x0 = static_cast<std::size_t>(
        (x0_signed % width + width) % width);
    const std::size_t x1 = (x0 + 1U) % image.width;
    const std::size_t y0 = static_cast<std::size_t>(std::floor(source_y));
    const std::size_t y1 = std::min(y0 + 1U, image.height - 1U);
    const double tx = source_x - x_floor;
    const double ty = source_y - static_cast<double>(y0);
    const std::uint16_t* row0 = rgba16Row(image, y0);
    const std::uint16_t* row1 = rgba16Row(image, y1);
    for (std::size_t channel = 0; channel < kRgba16Channels; ++channel) {
        const double top =
            static_cast<double>(row0[x0 * kRgba16Channels + channel]) *
                (1.0 - tx) +
            static_cast<double>(row0[x1 * kRgba16Channels + channel]) * tx;
        const double bottom =
            static_cast<double>(row1[x0 * kRgba16Channels + channel]) *
                (1.0 - tx) +
            static_cast<double>(row1[x1 * kRgba16Channels + channel]) * tx;
        output[channel] = top * (1.0 - ty) + bottom * ty;
    }
}

bool isRgba16LinearBlendMode(BlendMode mode) noexcept {
    return mode == BlendMode::novel_linear ||
           mode == BlendMode::novel_linear_shrink ||
           mode == BlendMode::seam_linear ||
           mode == BlendMode::equal_weights ||
           mode == BlendMode::equal_weights_with_mask;
}

Status validateRgba16GainsAndMode(const BlendOptions& blend) {
    if (!std::isfinite(blend.master_gain) ||
        !std::isfinite(blend.slave_gain) || blend.master_gain < 0.0 ||
        blend.slave_gain < 0.0) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 相机增益必须是非负有限数");
    }
    if (!isRgba16LinearBlendMode(blend.mode)) {
        return Status::error(
            ErrorCode::unsupported,
            "RGBA16 通路尚未实现依赖 8 位产品 shader/MNN 的 multiband 或 "
            "AI-color 融合；请选择线性融合模式");
    }
    return Status::success();
}

Status validateRgba16RemapInputs(const ConstRgba16ImageView& master,
                                 const ConstRgba16ImageView& slave,
                                 const PanoramaRemap& remap) {
    const Status master_status = master.validate();
    if (!master_status) return master_status;
    const Status slave_status = slave.validate();
    if (!slave_status) return slave_status;
    if (master.width != remap.master_width ||
        master.height != remap.master_height ||
        slave.width != remap.slave_width ||
        slave.height != remap.slave_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 输入尺寸与 PanoramaRemap 的相机尺寸不一致");
    }
    if (remap.output_width == 0U || remap.output_height == 0U ||
        remap.output_width > std::numeric_limits<std::size_t>::max() /
                                 remap.output_height ||
        remap.points.size() != remap.output_width * remap.output_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 PanoramaRemap 的输出尺寸或点数不一致");
    }
    for (const RemapPoint& point : remap.points) {
        if ((point.valid & ~(kMasterValid | kSlaveValid)) != 0U) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16 PanoramaRemap 含未知的有效位");
        }
        if (((point.valid & kMasterValid) != 0U &&
             (!std::isfinite(point.master_x) ||
              !std::isfinite(point.master_y))) ||
            ((point.valid & kSlaveValid) != 0U &&
             (!std::isfinite(point.slave_x) ||
              !std::isfinite(point.slave_y)))) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16 PanoramaRemap 含非有限采样坐标");
        }
    }
    return Status::success();
}

Status validateRgba16BoundaryBlend(
    std::size_t width,
    std::size_t height,
    const std::vector<std::int32_t>& image_l_last_valid_row,
    const std::vector<std::int32_t>& image_r_first_valid_row,
    const BlendOptions& blend,
    bool novel_uses_boundaries) {
    const bool needs_boundaries =
        (novel_uses_boundaries && blend.mode == BlendMode::novel_linear) ||
        blend.mode == BlendMode::novel_linear_shrink ||
        blend.mode == BlendMode::seam_linear;
    if (needs_boundaries &&
        (image_l_last_valid_row.size() != width ||
         image_r_first_valid_row.size() != width)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 线性融合需要每个输出列都有两条有效掩码边界");
    }
    if (needs_boundaries &&
        (height == 0U ||
         height > static_cast<std::size_t>(
                      std::numeric_limits<std::int32_t>::max()))) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "RGBA16 融合高度超出产品 int32 边界坐标范围");
    }
    if (needs_boundaries) {
        const std::int32_t last = static_cast<std::int32_t>(height - 1U);
        const std::int32_t end = static_cast<std::int32_t>(height);
        for (std::size_t x = 0; x < width; ++x) {
            if (image_l_last_valid_row[x] < 0 ||
                image_l_last_valid_row[x] > last ||
                image_r_first_valid_row[x] < 0 ||
                image_r_first_valid_row[x] > end) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "RGBA16 融合的掩码边界超出输出高度");
            }
        }
    }
    if (blend.mode == BlendMode::seam_linear &&
        blend.seam_y.size() != width) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 SeamLinear 融合需要每个输出列都有 seam 行坐标");
    }
    if (blend.mode == BlendMode::seam_linear) {
        const std::int32_t last = static_cast<std::int32_t>(height - 1U);
        for (const std::int32_t seam : blend.seam_y) {
            if (seam < 0 || seam > last ||
                seam > std::numeric_limits<std::int32_t>::max() - 55) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "RGBA16 SeamLinear 的 seam 行坐标超出输出高度或安全整数域");
            }
        }
    }
    return Status::success();
}

Result<Image> applyScalarColorGain(const ConstImageView& image,
                                   double gain) {
    if (!std::isfinite(gain) || gain < 0.0) {
        return Status::error(ErrorCode::invalid_argument,
                             "warped panorama gain must be finite and non-negative");
    }
    auto allocated = Image::allocate(image.width, image.height, image.format);
    if (!allocated) {
        return allocated.status();
    }
    Image output = std::move(allocated).value();
    const std::size_t channels = channelCount(image.format);
    for (std::size_t y = 0; y < image.height; ++y) {
        const std::uint8_t* source = image.data + y * image.row_stride;
        std::uint8_t* destination =
            output.pixels.data() + y * output.row_stride;
        for (std::size_t x = 0; x < image.width; ++x) {
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const bool alpha = hasAlpha(image.format) && channel == 3;
                const double value = static_cast<double>(
                    source[x * channels + channel]) *
                    (alpha ? 1.0 : gain);
                destination[x * channels + channel] =
                    static_cast<std::uint8_t>(std::lround(
                        std::clamp(value, 0.0, 255.0)));
            }
        }
    }
    return output;
}

ConstImageView cropRows(const Image& image,
                        std::size_t first_row,
                        std::size_t height) noexcept {
    return {image.pixels.data() + first_row * image.row_stride,
            image.width, height, image.row_stride, image.format};
}

struct DjiAiRuntimeSeamGeometry {
    std::size_t core_height = 0;
    std::size_t cap_height = 0;
    std::size_t output_height = 0;
};

Result<DjiAiRuntimeSeamGeometry> calculateDjiAiRuntimeSeamGeometry(
    std::size_t wide_height,
    float crop_ratio_top,
    float crop_ratio_bottom) {
    const std::size_t int_max = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max());
    if (wide_height == 0 || wide_height > int_max) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "普通 PISFlowAi 的 Hwide 必须位于产品 int32 尺寸范围内");
    }
    if (!std::isfinite(crop_ratio_top) ||
        !std::isfinite(crop_ratio_bottom) ||
        crop_ratio_top < 1.0F || crop_ratio_bottom < 1.0F) {
        return Status::error(
            ErrorCode::invalid_argument,
            "普通 PISFlowAi 的 top/bottom crop ratio 必须是大于等于 1 的有限数");
    }

    const float denominator = crop_ratio_top + crop_ratio_bottom;
    const float factor =
        2.0F * std::min(crop_ratio_top, crop_ratio_bottom) / denominator;
    const float scaled = factor * static_cast<float>(wide_height);
    if (!std::isfinite(denominator) || denominator <= 0.0F ||
        !std::isfinite(factor) || factor <= 0.0F ||
        !std::isfinite(scaled) || scaled < 0.5F) {
        return Status::error(
            ErrorCode::invalid_argument,
            "普通 PISFlowAi 的原始 crop ratio 计算不出有效 core 高度");
    }

    // StitcherSharedContext 先以 fcvtas 对正数执行最近整数、半值远离零，
    // 再仅在 factor 与 1 的差超过 1e-6 时向下对齐到偶数。
    std::size_t core_height =
        static_cast<std::size_t>(std::round(scaled));
    if (static_cast<double>(std::fabs(factor - 1.0F)) > 1.0e-6) {
        core_height &= ~std::size_t{1U};
    }
    if (core_height == 0 || core_height > wide_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "普通 PISFlowAi 的 core 高度为零或大于 Hwide");
    }

    // aiStitchSeams 是否执行 CropCopyTo/最终 cap 回填，只由两个原始 float
    // 比例之差决定；它与上面的 SharedContext core 偶数条件彼此独立。即使
    // 不裁剪也必须先完成 factor 计算，不能让 FLT_MAX/FLT_MAX 的 inf/inf
    // 静默通过。
    const bool need_crop =
        static_cast<double>(std::fabs(crop_ratio_top - crop_ratio_bottom)) >
        1.0e-6;
    if (!need_crop) {
        if (core_height != wide_height) {
            return Status::error(
                ErrorCode::unsupported,
                "普通 PISFlowAi 的比例差未触发 selector crop，但 SharedContext "
                "core 与 Hwide 不同，产品输入契约不安全");
        }
        return DjiAiRuntimeSeamGeometry{
            wide_height, 0U, wide_height};
    }

    const std::size_t cap_height = wide_height - core_height;
    if (wide_height > int_max - cap_height) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "普通 PISFlowAi 回填上下 cap 后的输出高度超出 int32 范围");
    }
    return DjiAiRuntimeSeamGeometry{
        core_height, cap_height, wide_height + cap_height};
}

Result<Image> composeDjiAiSeamWithCaps(
    const ConstImageView& upper_wide,
    const ConstImageView& lower_wide,
    const ConstImageView& blended_core,
    const DjiAiRuntimeSeamGeometry& geometry) {
    if (upper_wide.width != lower_wide.width ||
        upper_wide.height != lower_wide.height ||
        upper_wide.format != lower_wide.format ||
        blended_core.width != upper_wide.width ||
        blended_core.height != geometry.core_height ||
        blended_core.format != upper_wide.format ||
        geometry.cap_height + geometry.core_height != upper_wide.height ||
        geometry.output_height != upper_wide.height + geometry.cap_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "普通 PISFlowAi 的 core/cap 组合尺寸不一致");
    }
    auto allocated = Image::allocate(
        upper_wide.width, geometry.output_height, upper_wide.format);
    if (!allocated) {
        return allocated.status();
    }
    Image output = std::move(allocated).value();
    const std::size_t row_bytes =
        upper_wide.width * channelCount(upper_wide.format);

    // 产品固定保留 upper 的头部、融合 core，再保留 lower 的尾部；top 与
    // bottom 谁更大都不会交换这个方向。
    for (std::size_t y = 0; y < geometry.cap_height; ++y) {
        std::memcpy(output.pixels.data() + y * output.row_stride,
                    upper_wide.data + y * upper_wide.row_stride,
                    row_bytes);
    }
    for (std::size_t y = 0; y < geometry.core_height; ++y) {
        std::memcpy(
            output.pixels.data() +
                (geometry.cap_height + y) * output.row_stride,
            blended_core.data + y * blended_core.row_stride,
            row_bytes);
    }
    for (std::size_t y = 0; y < geometry.cap_height; ++y) {
        std::memcpy(
            output.pixels.data() +
                (upper_wide.height + y) * output.row_stride,
            lower_wide.data +
                (geometry.core_height + y) * lower_wide.row_stride,
            row_bytes);
    }
    return output;
}

Result<Image> copyImageView(const ConstImageView& source) {
    auto allocated = Image::allocate(
        source.width, source.height, source.format);
    if (!allocated) {
        return allocated.status();
    }
    Image output = std::move(allocated).value();
    const std::size_t row_bytes =
        source.width * channelCount(source.format);
    for (std::size_t y = 0; y < source.height; ++y) {
        std::memcpy(output.pixels.data() + y * output.row_stride,
                    source.data + y * source.row_stride,
                    row_bytes);
    }
    return output;
}

struct ApproximateSeamCrop {
    std::size_t first_row = 0;
    std::size_t height = 0;
};

ApproximateSeamCrop approximateSeamCrop(
    std::size_t panorama_height,
    const RemapOptions& options,
    std::size_t requested_height) noexcept {
    // 这里仅为没有 DJI CSV/EIS mesh 的便捷投影选择近似中央带；采样本身
    // 不冒充 PanoRectPass。
    const std::size_t height = std::min(requested_height, panorama_height);
    const double center = 0.5 *
        (options.master_overlap_begin + options.master_overlap_end);
    const std::int64_t centered_row = static_cast<std::int64_t>(std::llround(
        center * static_cast<double>(panorama_height) -
        0.5 * static_cast<double>(height)));
    const std::size_t first_row = static_cast<std::size_t>(std::clamp(
        centered_row, std::int64_t{0},
        static_cast<std::int64_t>(panorama_height - height)));
    return {first_row, height};
}

Result<Image> composePanoramaFromStitchedSeam(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const ConstImageView& seam,
    std::size_t first_row) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return upper_status;
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return lower_status;
    }
    const Status seam_status = seam.validate();
    if (!seam_status) {
        return seam_status;
    }
    if (upper.width != lower.width || upper.height != lower.height ||
        upper.format != lower.format || seam.width != upper.width ||
        seam.format != upper.format || first_row > upper.height ||
        seam.height > upper.height - first_row) {
        return Status::error(
            ErrorCode::invalid_argument,
            "接缝回填要求上下视图同尺寸同格式，且 seam 位于全景行范围内");
    }

    auto allocated = Image::allocate(
        upper.width, upper.height, upper.format);
    if (!allocated) {
        return allocated.status();
    }
    Image output = std::move(allocated).value();
    const std::size_t row_bytes =
        upper.width * channelCount(upper.format);
    for (std::size_t y = 0; y < upper.height; ++y) {
        const std::uint8_t* source = nullptr;
        if (y < first_row) {
            source = upper.data + y * upper.row_stride;
        } else if (y < first_row + seam.height) {
            source = seam.data + (y - first_row) * seam.row_stride;
        } else {
            source = lower.data + y * lower.row_stride;
        }
        std::memcpy(output.pixels.data() + y * output.row_stride,
                    source, row_bytes);
    }
    return output;
}

DjiWarpedMaskBoundaries cropMaskBoundaries(
    const DjiWarpedMaskBoundaries& source,
    std::size_t first_row,
    std::size_t height) {
    DjiWarpedMaskBoundaries output;
    const std::size_t width = source.imageL_last_valid_row.size();
    output.imageL_last_valid_row.resize(width);
    output.imageR_first_valid_row.resize(width);
    const std::int64_t offset = static_cast<std::int64_t>(first_row);
    const std::int64_t last = static_cast<std::int64_t>(height - 1);
    const std::int64_t end = static_cast<std::int64_t>(height);
    for (std::size_t x = 0; x < width; ++x) {
        output.imageL_last_valid_row[x] = static_cast<std::int32_t>(
            std::clamp(
                static_cast<std::int64_t>(
                    source.imageL_last_valid_row[x]) - offset,
                std::int64_t{0}, last));
        output.imageR_first_valid_row[x] = static_cast<std::int32_t>(
            std::clamp(
                static_cast<std::int64_t>(
                    source.imageR_first_valid_row[x]) - offset,
                std::int64_t{0}, end));
    }
    return output;
}

void translateMaskBoundaries(DjiWarpedMaskBoundaries* boundaries,
                             std::size_t first_row,
                             std::size_t panorama_height) noexcept {
    const std::int64_t offset = static_cast<std::int64_t>(first_row);
    const std::int64_t last =
        static_cast<std::int64_t>(panorama_height - 1);
    const std::int64_t end = static_cast<std::int64_t>(panorama_height);
    for (std::int32_t& value : boundaries->imageL_last_valid_row) {
        value = static_cast<std::int32_t>(std::clamp(
            static_cast<std::int64_t>(value) + offset,
            std::int64_t{0}, last));
    }
    for (std::int32_t& value : boundaries->imageR_first_valid_row) {
        value = static_cast<std::int32_t>(std::clamp(
            static_cast<std::int64_t>(value) + offset,
            std::int64_t{0}, end));
    }
}

Result<std::vector<std::uint8_t>> resizeValidityMask(
    const ConstImageView& source,
    std::size_t width,
    std::size_t height) {
    std::vector<std::uint8_t> output(width * height, 255);
    if (!hasAlpha(source.format)) {
        return output;
    }
    std::vector<std::uint8_t> alpha(source.width * source.height);
    for (std::size_t y = 0; y < source.height; ++y) {
        const std::uint8_t* row =
            source.data + y * source.row_stride;
        for (std::size_t x = 0; x < source.width; ++x) {
            alpha[y * source.width + x] = row[x * 4 + 3];
        }
    }
    const MaskView alpha_view{
        alpha.data(), source.width, source.height, source.width};
    return resizeDjiMcvLinearMask(alpha_view, width, height);
}

bool blendUsesSeam(BlendMode mode) noexcept {
    return mode == BlendMode::seam_linear ||
           mode == BlendMode::seam_linear_ai_color ||
           mode == BlendMode::multiband_seam_low_high;
}

}  // namespace

float djiNovelLinearMasterWeight(
    std::int32_t imageL_last_valid_row,
    std::int32_t imageR_first_valid_row,
    std::size_t panorama_height,
    std::size_t row) noexcept {
    if (panorama_height == 0 ||
        panorama_height > static_cast<std::size_t>(
                              std::numeric_limits<std::int32_t>::max())) {
        return 0.0F;
    }

    const std::int32_t height = static_cast<std::int32_t>(panorama_height);
    const std::int32_t last_row = height - 1;
    const std::int32_t delta =
        imageL_last_valid_row - imageR_first_valid_row;
    // AIR 的 air.convert.s.i32.f.f32 按向零方向截断。
    const std::int32_t half = static_cast<std::int32_t>(
        static_cast<float>(delta) * 0.5F);
    const std::int32_t quarter = (delta - half) / 2;
    std::int32_t begin = std::clamp(
        imageR_first_valid_row + quarter, std::int32_t{0}, last_row);
    std::int32_t end = std::clamp(
        imageL_last_valid_row - quarter, std::int32_t{0}, last_row);

    if (end <= begin) {
        if (begin < last_row) {
            end = begin + 1;
        } else if (end > 0) {
            begin = end - 1;
        }
    }

    const std::int32_t y = std::clamp(
        row > static_cast<std::size_t>(last_row)
            ? last_row
            : static_cast<std::int32_t>(row),
        begin, end);
    return static_cast<float>(y - begin) /
           static_cast<float>(end - begin);
}

float djiNovelLinearShrinkMasterWeight(
    std::int32_t imageL_last_valid_row,
    std::int32_t imageR_first_valid_row,
    std::size_t panorama_height,
    std::size_t row) noexcept {
    if (panorama_height < 2 ||
        panorama_height > static_cast<std::size_t>(
                              std::numeric_limits<std::int32_t>::max())) {
        return 0.0F;
    }

    const std::int32_t height = static_cast<std::int32_t>(panorama_height);
    const std::int32_t last_row = height - 1;
    const std::int32_t delta =
        imageL_last_valid_row - imageR_first_valid_row;
    const std::int32_t half = static_cast<std::int32_t>(
        static_cast<float>(delta) * 0.5F);
    const std::int32_t quarter = (delta - half) / 2;
    std::int32_t begin = std::clamp(
        imageR_first_valid_row + quarter, std::int32_t{0}, last_row);
    std::int32_t end = std::clamp(
        imageL_last_valid_row - quarter, std::int32_t{0}, last_row);
    if (end <= begin) {
        if (begin < last_row) {
            end = begin + 1;
        } else if (end > 0) {
            begin = end - 1;
        }
    }

    const std::int32_t lower_limit = static_cast<std::int32_t>(
        static_cast<float>(height) * 0.35F);
    const std::int32_t upper_limit = static_cast<std::int32_t>(
        static_cast<float>(height) * 0.65F);
    const std::int32_t narrowed_begin = std::max(
        begin, std::min(lower_limit, end - 1));
    const std::int32_t narrowed_end = std::min(
        end, std::max(upper_limit, narrowed_begin + 1));
    const std::int32_t y = std::clamp(
        row > static_cast<std::size_t>(last_row)
            ? last_row
            : static_cast<std::int32_t>(row),
        narrowed_begin, narrowed_end);
    return static_cast<float>(y - narrowed_begin) /
           static_cast<float>(narrowed_end - narrowed_begin);
}

float djiSeamLinearMasterWeight(
    std::int32_t imageL_last_valid_row,
    std::int32_t imageR_first_valid_row,
    std::int32_t seam_y,
    std::size_t panorama_height,
    std::size_t row) noexcept {
    if (panorama_height == 0 ||
        panorama_height > static_cast<std::size_t>(
                              std::numeric_limits<std::int32_t>::max())) {
        return 0.0F;
    }

    const std::int32_t height = static_cast<std::int32_t>(panorama_height);
    const std::int32_t last_row = height - 1;
    const float delta = static_cast<float>(
        imageL_last_valid_row - imageR_first_valid_row);
    const float inner_begin =
        static_cast<float>(imageR_first_valid_row) + delta * 0.05F;
    const float inner_end =
        static_cast<float>(imageL_last_valid_row) - delta * 0.05F;
    const float requested_end = std::min(
        static_cast<float>(seam_y + 55), inner_end);
    const float begin_f = std::max(requested_end - 110.0F, inner_begin);
    const std::int32_t begin = std::clamp(
        static_cast<std::int32_t>(begin_f), std::int32_t{0}, last_row);
    std::int32_t end = std::clamp(
        static_cast<std::int32_t>(std::min(begin_f + 110.0F, inner_end)),
        std::int32_t{0}, last_row);
    if (end <= begin) {
        // AIR 内核刻意不夹取这个修复值，因此 begin 位于末行时会得到
        // end == height。
        end = begin + 1;
    }

    const std::int32_t y = row > static_cast<std::size_t>(last_row)
        ? last_row
        : static_cast<std::int32_t>(row);
    if (y < begin) {
        return 0.0F;
    }
    if (y > end) {
        return 1.0F;
    }
    return static_cast<float>(y - begin) /
           static_cast<float>(end - begin);
}

Result<EquirectangularViewHoldMap> buildEquirectangularViewHoldMap(
    std::size_t width,
    std::size_t height,
    const ViewHoldOptions& view_hold) {
    if (width == 0U || height == 0U ||
        width > static_cast<std::size_t>(
                    std::numeric_limits<std::int64_t>::max()) ||
        width > std::numeric_limits<std::size_t>::max() / height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "经纬 ViewHold 坐标表尺寸为空、超出 64 位循环索引或发生溢出");
    }
    if (view_hold.enabled) {
        if (view_hold.current_imu_to_world.empty() ||
            !finiteQuaternion(view_hold.reference_imu_to_world) ||
            !finiteQuaternion(view_hold.panorama_to_imu)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "经纬 ViewHold 需要有效的参考/当前姿态和 panorama_to_imu");
        }
        for (const Quaternion& sample : view_hold.current_imu_to_world) {
            if (!finiteQuaternion(sample)) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "经纬 ViewHold 姿态流含无效四元数");
            }
        }
    }

    EquirectangularViewHoldMap output;
    output.width = width;
    output.height = height;
    output.source_coordinates.resize(width * height);
    const Quaternion reference_panorama_to_world = view_hold.enabled
        ? normalized(multiply(view_hold.reference_imu_to_world,
                              view_hold.panorama_to_imu))
        : Quaternion{};
    const double width_scale = static_cast<double>(width) / (2.0 * kPi);
    const double height_scale = static_cast<double>(height) / kPi;

    for (std::size_t y = 0U; y < height; ++y) {
        Quaternion output_to_current;
        if (view_hold.enabled) {
            const Quaternion current = attitudeForRow(
                view_hold, y, height);
            const Quaternion current_panorama_to_world = normalized(
                multiply(current, view_hold.panorama_to_imu));
            output_to_current = normalized(multiply(
                inverse(current_panorama_to_world),
                reference_panorama_to_world));
        }
        for (std::size_t x = 0U; x < width; ++x) {
            auto ray_result = equirectangularRay(x, y, width, height);
            if (!ray_result) {
                return ray_result.status();
            }
            Vec3 ray = ray_result.value();
            if (view_hold.enabled) {
                ray = rotate(output_to_current, ray);
            }
            const double longitude = std::atan2(ray.x, ray.z);
            const double latitude = std::atan2(
                ray.y, std::hypot(ray.x, ray.z));
            const double source_x =
                (longitude + kPi) * width_scale - 0.5;
            const double source_y = std::clamp(
                (latitude + 0.5 * kPi) * height_scale - 0.5,
                0.0,
                static_cast<double>(height - 1U));
            output.source_coordinates[y * width + x] = {
                static_cast<float>(source_x),
                static_cast<float>(source_y),
            };
        }
    }
    return output;
}

Result<Image> applyEquirectangularViewHoldMap(
    const ConstImageView& source,
    const EquirectangularViewHoldMap& map) {
    const Status source_status = source.validate();
    if (!source_status) {
        return source_status;
    }
    if (source.width != map.width || source.height != map.height ||
        map.width == 0U || map.height == 0U ||
        map.width > static_cast<std::size_t>(
                        std::numeric_limits<std::int64_t>::max()) ||
        map.width > std::numeric_limits<std::size_t>::max() / map.height ||
        map.source_coordinates.size() != map.width * map.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "经纬 ViewHold 坐标表与源图尺寸或项目数量不一致");
    }
    for (const EquirectangularSourceCoordinate& coordinate :
         map.source_coordinates) {
        if (!std::isfinite(coordinate.x) ||
            !std::isfinite(coordinate.y) ||
            coordinate.x < -0.501F ||
            coordinate.x > static_cast<float>(map.width) - 0.499F ||
            coordinate.y < 0.0F ||
            coordinate.y > static_cast<float>(map.height - 1U)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "经纬 ViewHold 坐标表含非有限或越界项目");
        }
    }

    auto allocated = Image::allocate(
        map.width, map.height, source.format);
    if (!allocated) {
        return allocated.status();
    }
    Image output = std::move(allocated).value();
    const std::size_t channels = channelCount(source.format);
    double sampled[4]{};
    for (std::size_t index = 0U;
         index < map.source_coordinates.size();
         ++index) {
        bilinearSampleEquirectangular(
            source, map.source_coordinates[index], sampled);
        std::uint8_t* destination =
            output.pixels.data() + index * channels;
        for (std::size_t channel = 0U; channel < channels; ++channel) {
            destination[channel] = static_cast<std::uint8_t>(std::lround(
                std::clamp(sampled[channel], 0.0, 255.0)));
        }
    }
    return output;
}

Result<Rgba16Image> applyEquirectangularViewHoldMapRgba16(
    const ConstRgba16ImageView& source,
    const EquirectangularViewHoldMap& map) {
    const Status source_status = source.validate();
    if (!source_status) {
        return source_status;
    }
    if (source.width != map.width || source.height != map.height ||
        map.width == 0U || map.height == 0U ||
        map.width > static_cast<std::size_t>(
                        std::numeric_limits<std::int64_t>::max()) ||
        map.width > std::numeric_limits<std::size_t>::max() / map.height ||
        map.source_coordinates.size() != map.width * map.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 经纬 ViewHold 坐标表与源图尺寸或项目数量不一致");
    }
    for (const EquirectangularSourceCoordinate& coordinate :
         map.source_coordinates) {
        if (!std::isfinite(coordinate.x) ||
            !std::isfinite(coordinate.y) ||
            coordinate.x < -0.501F ||
            coordinate.x > static_cast<float>(map.width) - 0.499F ||
            coordinate.y < 0.0F ||
            coordinate.y > static_cast<float>(map.height - 1U)) {
            return Status::error(
                ErrorCode::invalid_argument,
                "RGBA16 经纬 ViewHold 坐标表含非有限或越界项目");
        }
    }

    auto allocated = Rgba16Image::allocate(map.width, map.height);
    if (!allocated) {
        return allocated.status();
    }
    Rgba16Image output = std::move(allocated).value();
    double sampled[kRgba16Channels]{};
    for (std::size_t index = 0U;
         index < map.source_coordinates.size();
         ++index) {
        bilinearSampleEquirectangularRgba16(
            source, map.source_coordinates[index], sampled);
        std::uint16_t* destination =
            output.pixels.data() + index * kRgba16Channels;
        for (std::size_t channel = 0U;
             channel < kRgba16Channels;
             ++channel) {
            destination[channel] = quantizeRgba16(sampled[channel]);
        }
    }
    return output;
}

Result<PanoramaRemap> buildPanoramaRemap(
    const PanoramaCalibration& calibration,
    std::size_t master_width,
    std::size_t master_height,
    std::size_t slave_width,
    std::size_t slave_height,
    const RemapOptions& options,
    const ViewHoldOptions& view_hold) {
    if (master_width < 2 || master_height < 2 ||
        slave_width < 2 || slave_height < 2 ||
        options.output_width == 0 || options.output_height == 0) {
        return Status::error(ErrorCode::invalid_argument,
                             "source and output panorama dimensions must be non-empty");
    }
    if (!(options.master_overlap_begin >= 0.0) ||
        !(options.master_overlap_end <= 1.0) ||
        !(options.master_overlap_begin < options.master_overlap_end)) {
        return Status::error(ErrorCode::invalid_argument,
                             "panorama overlap must satisfy 0 <= begin < end <= 1");
    }
    if (!(calibration.master.fx > 0.0) || !(calibration.master.fy > 0.0) ||
        !(calibration.slave.fx > 0.0) || !(calibration.slave.fy > 0.0)) {
        return Status::error(ErrorCode::invalid_argument,
                             "both camera calibrations need positive focal lengths");
    }
    if (options.output_width > std::numeric_limits<std::size_t>::max() /
                                   options.output_height ||
        options.output_height > static_cast<std::size_t>(
                                    std::numeric_limits<std::int32_t>::max())) {
        return Status::error(ErrorCode::out_of_bounds,
                             "panorama remap dimensions overflow");
    }
    if (view_hold.enabled) {
        if (view_hold.current_imu_to_world.empty() ||
            !finiteQuaternion(view_hold.reference_imu_to_world) ||
            !finiteQuaternion(view_hold.panorama_to_imu)) {
            return Status::error(ErrorCode::invalid_argument,
                                 "view hold needs valid reference/current attitudes and panorama-to-IMU calibration");
        }
        for (const Quaternion& sample : view_hold.current_imu_to_world) {
            if (!finiteQuaternion(sample)) {
                return Status::error(ErrorCode::invalid_argument,
                                     "view-hold attitude stream contains an invalid quaternion");
            }
        }
    }

    PanoramaRemap output;
    output.output_width = options.output_width;
    output.output_height = options.output_height;
    output.master_width = master_width;
    output.master_height = master_height;
    output.slave_width = slave_width;
    output.slave_height = slave_height;
    output.points.resize(options.output_width * options.output_height);
    output.imageL_last_valid_row.assign(
        options.output_width,
        static_cast<std::int32_t>(options.output_height - 1));
    output.imageR_first_valid_row.assign(options.output_width, 0);

    const Mat3 master_panorama_to_raw = djiExtrinsicRotation(
        calibration.master.pitch, calibration.master.yaw, calibration.master.roll);
    const Mat3 slave_panorama_to_raw = djiExtrinsicRotation(
        calibration.slave.pitch, calibration.slave.yaw, calibration.slave.roll);
    const Quaternion reference_panorama_to_world = view_hold.enabled
        ? normalized(multiply(view_hold.reference_imu_to_world,
                              view_hold.panorama_to_imu))
        : Quaternion{};

    for (std::size_t y = 0; y < options.output_height; ++y) {
        const double vertical =
            (static_cast<double>(y) + 0.5) /
            static_cast<double>(options.output_height);
        Quaternion output_to_current;
        if (view_hold.enabled) {
            const Quaternion current_imu_to_world = attitudeForRow(
                view_hold, y, options.output_height);
            const Quaternion current_panorama_to_world = normalized(
                multiply(current_imu_to_world, view_hold.panorama_to_imu));
            output_to_current = normalized(
                multiply(inverse(current_panorama_to_world),
                         reference_panorama_to_world));
        }

        for (std::size_t x = 0; x < options.output_width; ++x) {
            const std::size_t index = y * options.output_width + x;
            RemapPoint& point = output.points[index];
            auto ray_result = equirectangularRay(
                x, y, options.output_width, options.output_height);
            if (!ray_result) {
                return ray_result.status();
            }
            Vec3 ray = ray_result.value();
            if (view_hold.enabled) {
                ray = rotate(output_to_current, ray);
            }

            if (vertical >= options.master_overlap_begin) {
                auto coordinate = cameraCoordinate(
                    calibration.master, master_panorama_to_raw, ray,
                    master_width, master_height);
                if (coordinate) {
                    point.master_x = static_cast<float>(coordinate.value().x);
                    point.master_y = static_cast<float>(coordinate.value().y);
                    point.valid |= kMasterValid;
                }
            }
            if (vertical <= options.master_overlap_end) {
                auto coordinate = cameraCoordinate(
                    calibration.slave, slave_panorama_to_raw, ray,
                    slave_width, slave_height);
                if (coordinate) {
                    point.slave_x = static_cast<float>(coordinate.value().x);
                    point.slave_y = static_cast<float>(coordinate.value().y);
                    point.valid |= kSlaveValid;
                }
            }

            if ((point.valid & kMasterValid) != 0 &&
                (point.valid & kSlaveValid) == 0) {
                point.master_weight = 1.0F;
            } else {
                point.master_weight = 0.0F;
            }
        }
    }

    // 对应 initSelfiStickMaskInfoShader：imageL 是上方/slave seam，Studio
    // 从底向顶搜索；imageR 是下方/master seam，从顶向底搜索。
    for (std::size_t x = 0; x < options.output_width; ++x) {
        for (std::size_t y = options.output_height; y-- > 0;) {
            const RemapPoint& point =
                output.points[y * options.output_width + x];
            if ((point.valid & kSlaveValid) != 0) {
                output.imageL_last_valid_row[x] =
                    static_cast<std::int32_t>(y);
                break;
            }
        }
        for (std::size_t y = 0; y < options.output_height; ++y) {
            const RemapPoint& point =
                output.points[y * options.output_width + x];
            if ((point.valid & kMasterValid) != 0) {
                output.imageR_first_valid_row[x] =
                    static_cast<std::int32_t>(y);
                break;
            }
        }
        for (std::size_t y = 0; y < options.output_height; ++y) {
            RemapPoint& point = output.points[y * options.output_width + x];
            if (point.valid == (kMasterValid | kSlaveValid)) {
                point.master_weight = djiNovelLinearMasterWeight(
                    output.imageL_last_valid_row[x],
                    output.imageR_first_valid_row[x],
                    options.output_height, y);
            }
        }
    }
    return output;
}

Result<DjiFlowWarpedPair> renderPanoramaRemapViews(
    const ConstImageView& master,
    const ConstImageView& slave,
    const PanoramaRemap& remap) {
    const Status master_status = master.validate();
    if (!master_status) {
        return master_status;
    }
    const Status slave_status = slave.validate();
    if (!slave_status) {
        return slave_status;
    }
    if (master.format != slave.format) {
        return Status::error(ErrorCode::invalid_argument,
                             "master and slave pixel formats differ");
    }
    if (master.width != remap.master_width ||
        master.height != remap.master_height ||
        slave.width != remap.slave_width ||
        slave.height != remap.slave_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "source image dimensions do not match the panorama remap");
    }
    if (remap.output_width == 0 || remap.output_height == 0 ||
        remap.output_width > std::numeric_limits<std::size_t>::max() /
                                 remap.output_height ||
        remap.points.size() != remap.output_width * remap.output_height) {
        return Status::error(ErrorCode::invalid_argument,
                             "panorama remap point count is inconsistent");
    }

    auto upper_allocated = Image::allocate(
        remap.output_width, remap.output_height, slave.format);
    if (!upper_allocated) {
        return upper_allocated.status();
    }
    auto lower_allocated = Image::allocate(
        remap.output_width, remap.output_height, master.format);
    if (!lower_allocated) {
        return lower_allocated.status();
    }
    DjiFlowWarpedPair output{
        std::move(upper_allocated).value(),
        std::move(lower_allocated).value()};
    const std::size_t channels = channelCount(master.format);
    double master_sample[4]{};
    double slave_sample[4]{};

    for (std::size_t index = 0; index < remap.points.size(); ++index) {
        const RemapPoint& point = remap.points[index];
        std::uint8_t* upper_pixel =
            output.upper.pixels.data() + index * channels;
        std::uint8_t* lower_pixel =
            output.lower.pixels.data() + index * channels;
        if ((point.valid & kSlaveValid) != 0) {
            bilinearSample(slave, point.slave_x, point.slave_y, slave_sample);
            for (std::size_t channel = 0; channel < channels; ++channel) {
                upper_pixel[channel] = static_cast<std::uint8_t>(std::lround(
                    std::clamp(slave_sample[channel], 0.0, 255.0)));
            }
        }
        if ((point.valid & kMasterValid) != 0) {
            bilinearSample(master, point.master_x, point.master_y,
                           master_sample);
            for (std::size_t channel = 0; channel < channels; ++channel) {
                lower_pixel[channel] = static_cast<std::uint8_t>(std::lround(
                    std::clamp(master_sample[channel], 0.0, 255.0)));
            }
        }
    }
    return output;
}

Result<Rgba16WarpedPair> renderPanoramaRemapViewsRgba16(
    const ConstRgba16ImageView& master,
    const ConstRgba16ImageView& slave,
    const PanoramaRemap& remap) {
    const Status valid = validateRgba16RemapInputs(master, slave, remap);
    if (!valid) return valid;

    auto upper_allocated = Rgba16Image::allocate(
        remap.output_width, remap.output_height);
    if (!upper_allocated) return upper_allocated.status();
    auto lower_allocated = Rgba16Image::allocate(
        remap.output_width, remap.output_height);
    if (!lower_allocated) return lower_allocated.status();
    Rgba16WarpedPair output{
        std::move(upper_allocated).value(),
        std::move(lower_allocated).value()};

    for (std::size_t index = 0; index < remap.points.size(); ++index) {
        const RemapPoint& point = remap.points[index];
        std::uint16_t* upper =
            output.upper.pixels.data() + index * kRgba16Channels;
        std::uint16_t* lower =
            output.lower.pixels.data() + index * kRgba16Channels;
        double sample[kRgba16Channels]{};
        if ((point.valid & kSlaveValid) != 0U) {
            bilinearSampleRgba16(
                slave, point.slave_x, point.slave_y, sample);
            for (std::size_t channel = 0; channel < kRgba16Channels;
                 ++channel) {
                upper[channel] = quantizeRgba16(sample[channel]);
            }
        }
        if ((point.valid & kMasterValid) != 0U) {
            bilinearSampleRgba16(
                master, point.master_x, point.master_y, sample);
            for (std::size_t channel = 0; channel < kRgba16Channels;
                 ++channel) {
                lower[channel] = quantizeRgba16(sample[channel]);
            }
        }
    }
    return output;
}

Result<Rgba16Image> applyPanoramaRemapRgba16(
    const ConstRgba16ImageView& master,
    const ConstRgba16ImageView& slave,
    const PanoramaRemap& remap,
    const BlendOptions& blend) {
    const Status valid = validateRgba16RemapInputs(master, slave, remap);
    if (!valid) return valid;
    const Status mode_status = validateRgba16GainsAndMode(blend);
    if (!mode_status) return mode_status;
    const Status boundary_status = validateRgba16BoundaryBlend(
        remap.output_width,
        remap.output_height,
        remap.imageL_last_valid_row,
        remap.imageR_first_valid_row,
        blend,
        false);
    if (!boundary_status) return boundary_status;

    auto allocated = Rgba16Image::allocate(
        remap.output_width, remap.output_height);
    if (!allocated) return allocated.status();
    Rgba16Image output = std::move(allocated).value();

    for (std::size_t index = 0; index < remap.points.size(); ++index) {
        const RemapPoint& point = remap.points[index];
        const bool master_valid = (point.valid & kMasterValid) != 0U;
        const bool slave_valid = (point.valid & kSlaveValid) != 0U;
        std::uint16_t* destination =
            output.pixels.data() + index * kRgba16Channels;
        if (!master_valid && !slave_valid) {
            continue;
        }

        double master_sample[kRgba16Channels]{};
        double slave_sample[kRgba16Channels]{};
        if (master_valid) {
            bilinearSampleRgba16(
                master, point.master_x, point.master_y, master_sample);
        }
        if (slave_valid) {
            bilinearSampleRgba16(
                slave, point.slave_x, point.slave_y, slave_sample);
        }

        if (blend.mode == BlendMode::equal_weights_with_mask) {
            const double slave_alpha = slave_valid
                ? slave_sample[3] / kRgba16Maximum
                : 0.0;
            const double master_alpha = master_valid
                ? master_sample[3] / kRgba16Maximum
                : 0.0;
            for (std::size_t channel = 0; channel < 3U; ++channel) {
                const double value = 0.5 * (
                    slave_sample[channel] * blend.slave_gain * slave_alpha +
                    master_sample[channel] * blend.master_gain *
                        master_alpha);
                destination[channel] = quantizeRgba16(value);
            }
            destination[3] = quantizeRgba16(
                slave_alpha * master_alpha * kRgba16Maximum);
            continue;
        }

        double master_weight = master_valid ? 1.0 : 0.0;
        if (master_valid && slave_valid) {
            const std::size_t x = index % remap.output_width;
            const std::size_t y = index / remap.output_width;
            switch (blend.mode) {
                case BlendMode::novel_linear:
                    if (!std::isfinite(point.master_weight)) {
                        return Status::error(
                            ErrorCode::invalid_argument,
                            "RGBA16 PanoramaRemap 含非有限融合权重");
                    }
                    master_weight = std::clamp(
                        static_cast<double>(point.master_weight), 0.0, 1.0);
                    break;
                case BlendMode::novel_linear_shrink:
                    master_weight = djiNovelLinearShrinkMasterWeight(
                        remap.imageL_last_valid_row[x],
                        remap.imageR_first_valid_row[x],
                        remap.output_height,
                        y);
                    break;
                case BlendMode::seam_linear:
                    master_weight = djiSeamLinearMasterWeight(
                        remap.imageL_last_valid_row[x],
                        remap.imageR_first_valid_row[x],
                        blend.seam_y[x],
                        remap.output_height,
                        y);
                    break;
                case BlendMode::equal_weights:
                    master_weight = 0.5;
                    break;
                case BlendMode::equal_weights_with_mask:
                case BlendMode::novel_linear_ai_color:
                case BlendMode::seam_linear_ai_color:
                case BlendMode::multiband_low_high:
                case BlendMode::multiband_seam_low_high:
                case BlendMode::multiband_ai_color:
                    break;
            }
        }
        const double slave_weight =
            slave_valid ? 1.0 - master_weight : 0.0;
        for (std::size_t channel = 0; channel < 3U; ++channel) {
            const double value =
                master_sample[channel] * blend.master_gain * master_weight +
                slave_sample[channel] * blend.slave_gain * slave_weight;
            destination[channel] = quantizeRgba16(value);
        }
        // Studio 的不带掩码线性融合把有效像素 alpha 固定为 1。
        destination[3] = std::numeric_limits<std::uint16_t>::max();
    }
    return output;
}

Result<Image> applyPanoramaRemap(const ConstImageView& master,
                                const ConstImageView& slave,
                                const PanoramaRemap& remap,
                                const BlendOptions& blend) {
    const Status master_status = master.validate();
    if (!master_status.ok()) {
        return master_status;
    }
    const Status slave_status = slave.validate();
    if (!slave_status.ok()) {
        return slave_status;
    }
    if (master.format != slave.format) {
        return Status::error(ErrorCode::invalid_argument,
                             "master and slave pixel formats differ");
    }
    if (master.width != remap.master_width ||
        master.height != remap.master_height ||
        slave.width != remap.slave_width ||
        slave.height != remap.slave_height) {
        return Status::error(ErrorCode::invalid_argument,
                             "source image dimensions do not match the panorama remap");
    }
    if (remap.output_width == 0 || remap.output_height == 0 ||
        remap.output_width > std::numeric_limits<std::size_t>::max() /
                                 remap.output_height ||
        remap.points.size() != remap.output_width * remap.output_height) {
        return Status::error(ErrorCode::invalid_argument,
                             "panorama remap point count is inconsistent");
    }
    if (!std::isfinite(blend.master_gain) || !std::isfinite(blend.slave_gain) ||
        blend.master_gain < 0.0 || blend.slave_gain < 0.0) {
        return Status::error(ErrorCode::invalid_argument,
                             "camera gains must be finite and non-negative");
    }
    switch (blend.mode) {
        case BlendMode::novel_linear:
        case BlendMode::equal_weights:
            break;
        case BlendMode::novel_linear_shrink:
            if (remap.imageL_last_valid_row.size() != remap.output_width ||
                remap.imageR_first_valid_row.size() != remap.output_width) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "NovelLinearShrink 融合需要每列两条掩码边界");
            }
            break;
        case BlendMode::equal_weights_with_mask:
            if (!hasAlpha(master.format)) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "带掩码等权融合需要带 alpha 的四通道输入");
            }
            break;
        case BlendMode::novel_linear_ai_color:
            if (!hasAlpha(master.format) ||
                remap.imageL_last_valid_row.size() != remap.output_width ||
                remap.imageR_first_valid_row.size() != remap.output_width) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "AI-color novel-linear blend needs RGBA8 inputs and two mask boundaries per column");
            }
            break;
        case BlendMode::seam_linear:
            if (blend.seam_y.size() != remap.output_width ||
                remap.imageL_last_valid_row.size() != remap.output_width ||
                remap.imageR_first_valid_row.size() != remap.output_width) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "seam blend needs one seam and two mask boundaries per output column");
            }
            break;
        case BlendMode::seam_linear_ai_color:
            if (!hasAlpha(master.format) ||
                blend.seam_y.size() != remap.output_width ||
                remap.imageL_last_valid_row.size() != remap.output_width ||
                remap.imageR_first_valid_row.size() != remap.output_width) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "AI-color seam blend needs RGBA8 inputs, one seam, and two mask boundaries per column");
            }
            break;
        case BlendMode::multiband_low_high:
            if (remap.imageL_last_valid_row.size() != remap.output_width ||
                remap.imageR_first_valid_row.size() != remap.output_width ||
                blend.multiband_step <= 0) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "multiband blend needs two mask boundaries per output column and a positive step");
            }
            break;
        case BlendMode::multiband_ai_color:
            if (!hasAlpha(master.format) ||
                remap.imageL_last_valid_row.size() != remap.output_width ||
                remap.imageR_first_valid_row.size() != remap.output_width ||
                blend.multiband_step <= 0) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "AI-color multiband needs RGBA8 inputs, two mask boundaries per column, and a positive step");
            }
            break;
        case BlendMode::multiband_seam_low_high:
            if (blend.seam_y.size() != remap.output_width ||
                remap.imageL_last_valid_row.size() != remap.output_width ||
                remap.imageR_first_valid_row.size() != remap.output_width ||
                blend.multiband_step <= 0) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "seam multiband blend needs one seam, two mask boundaries per column, and a positive step");
            }
            break;
        default:
            return Status::error(ErrorCode::invalid_argument,
                                 "unknown panorama blend mode");
    }

    if (blend.mode == BlendMode::multiband_low_high ||
        blend.mode == BlendMode::multiband_seam_low_high ||
        blend.mode == BlendMode::multiband_ai_color ||
        blend.mode == BlendMode::novel_linear_ai_color ||
        blend.mode == BlendMode::seam_linear_ai_color) {
        auto left_allocated = Image::allocate(
            remap.output_width, remap.output_height, slave.format);
        if (!left_allocated) {
            return left_allocated.status();
        }
        auto right_allocated = Image::allocate(
            remap.output_width, remap.output_height, master.format);
        if (!right_allocated) {
            return right_allocated.status();
        }
        Image image_l = std::move(left_allocated).value();
        Image image_r = std::move(right_allocated).value();
        const std::size_t channels = channelCount(master.format);
        double master_sample[4]{};
        double slave_sample[4]{};

        for (std::size_t index = 0; index < remap.points.size(); ++index) {
            const RemapPoint& point = remap.points[index];
            const bool master_valid = (point.valid & kMasterValid) != 0;
            const bool slave_valid = (point.valid & kSlaveValid) != 0;
            std::uint8_t* left = image_l.pixels.data() + index * channels;
            std::uint8_t* right = image_r.pixels.data() + index * channels;
            if (slave_valid) {
                bilinearSample(slave, point.slave_x, point.slave_y,
                               slave_sample);
            }
            if (master_valid) {
                bilinearSample(master, point.master_x, point.master_y,
                               master_sample);
            }
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const bool alpha =
                    hasAlpha(master.format) && channel == 3;
                if (slave_valid) {
                    const double value = slave_sample[channel] *
                        (alpha ? 1.0 : blend.slave_gain);
                    left[channel] = static_cast<std::uint8_t>(std::lround(
                        std::clamp(value, 0.0, 255.0)));
                }
                if (master_valid) {
                    const double value = master_sample[channel] *
                        (alpha ? 1.0 : blend.master_gain);
                    right[channel] = static_cast<std::uint8_t>(std::lround(
                        std::clamp(value, 0.0, 255.0)));
                }
            }
        }

        DjiMultiBandOptions options;
        options.band_step = blend.multiband_step;
        if (blend.mode == BlendMode::multiband_seam_low_high) {
            options.seam_y = blend.seam_y;
        }
        if (blend.mode == BlendMode::multiband_ai_color) {
            auto color_options = makeDjiNnColorBlendOptions(
                remap.output_height, DjiNnColorBlendPath::multiband);
            if (!color_options) return color_options.status();
            auto blended = blendDjiNnColorMultiBand(
                image_l.view(), image_r.view(),
                remap.imageL_last_valid_row,
                remap.imageR_first_valid_row, color_options.value(),
                blend.multiband_step);
            if (!blended) return blended.status();
            return std::move(blended).value().image;
        }
        if (blend.mode == BlendMode::novel_linear_ai_color) {
            auto color_options = makeDjiNnColorBlendOptions(
                remap.output_height, DjiNnColorBlendPath::novel_linear);
            if (!color_options) return color_options.status();
            auto blended = blendDjiNnColorNovelLinear(
                image_l.view(), image_r.view(),
                remap.imageL_last_valid_row,
                remap.imageR_first_valid_row, color_options.value());
            if (!blended) return blended.status();
            return std::move(blended).value().image;
        }
        if (blend.mode == BlendMode::seam_linear_ai_color) {
            auto color_options = makeDjiNnColorBlendOptions(
                remap.output_height, DjiNnColorBlendPath::seam_linear);
            if (!color_options) return color_options.status();
            auto blended = blendDjiNnColorSeamLinear(
                image_l.view(), image_r.view(),
                remap.imageL_last_valid_row,
                remap.imageR_first_valid_row, blend.seam_y,
                color_options.value());
            if (!blended) return blended.status();
            return std::move(blended).value().image;
        }
        return blendDjiMultiBandLowHigh(
            image_l.view(), image_r.view(),
            remap.imageL_last_valid_row,
            remap.imageR_first_valid_row, options);
    }

    auto allocated = Image::allocate(remap.output_width,
                                     remap.output_height,
                                     master.format);
    if (!allocated) {
        return allocated.status();
    }
    Image output = std::move(allocated).value();
    const std::size_t channels = channelCount(master.format);
    internal::parallelForRows(remap.output_height, [&](std::size_t begin, std::size_t end) {
    double master_sample[4]{};
    double slave_sample[4]{};
    for (std::size_t index = begin * remap.output_width;
         index < end * remap.output_width; ++index) {
        const RemapPoint& point = remap.points[index];
        std::uint8_t* destination = output.pixels.data() + index * channels;
        const bool master_valid = (point.valid & kMasterValid) != 0;
        const bool slave_valid = (point.valid & kSlaveValid) != 0;
        if (!master_valid && !slave_valid) {
            std::fill(destination, destination + channels, 0);
            continue;
        }
        if (master_valid) {
            bilinearSample(master, point.master_x, point.master_y, master_sample);
        }
        if (slave_valid) {
            bilinearSample(slave, point.slave_x, point.slave_y, slave_sample);
        }

        double master_weight = master_valid ? 1.0 : 0.0;
        if (master_valid && slave_valid) {
            switch (blend.mode) {
                case BlendMode::novel_linear:
                    master_weight = std::clamp(
                        static_cast<double>(point.master_weight), 0.0, 1.0);
                    break;
                case BlendMode::novel_linear_shrink: {
                    const std::size_t x = index % remap.output_width;
                    const std::size_t y = index / remap.output_width;
                    master_weight = djiNovelLinearShrinkMasterWeight(
                        remap.imageL_last_valid_row[x],
                        remap.imageR_first_valid_row[x],
                        remap.output_height, y);
                    break;
                }
                case BlendMode::seam_linear: {
                    const std::size_t x = index % remap.output_width;
                    const std::size_t y = index / remap.output_width;
                    master_weight = djiSeamLinearMasterWeight(
                        remap.imageL_last_valid_row[x],
                        remap.imageR_first_valid_row[x], blend.seam_y[x],
                        remap.output_height, y);
                    break;
                }
                case BlendMode::equal_weights:
                    master_weight = 0.5;
                    break;
                case BlendMode::equal_weights_with_mask:
                    // 该模式在下面按两路 alpha 独立计算，不使用几何权重。
                    break;
                case BlendMode::multiband_low_high:
                case BlendMode::multiband_seam_low_high:
                case BlendMode::multiband_ai_color:
                case BlendMode::novel_linear_ai_color:
                case BlendMode::seam_linear_ai_color:
                    // 这些模式已由上方独立的 warped-view 路径返回。
                    break;
            }
        }
        if (blend.mode == BlendMode::equal_weights_with_mask) {
            const double slave_alpha = slave_valid
                ? slave_sample[3] / 255.0
                : 0.0;
            const double master_alpha = master_valid
                ? master_sample[3] / 255.0
                : 0.0;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const double value = 0.5 * (
                    slave_sample[channel] * blend.slave_gain * slave_alpha +
                    master_sample[channel] * blend.master_gain * master_alpha);
                destination[channel] = static_cast<std::uint8_t>(std::lround(
                    std::clamp(value, 0.0, 255.0)));
            }
            destination[3] = static_cast<std::uint8_t>(std::lround(
                std::clamp(slave_alpha * master_alpha * 255.0,
                           0.0, 255.0)));
            continue;
        }
        const double slave_weight = slave_valid ? 1.0 - master_weight : 0.0;
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const bool alpha = hasAlpha(master.format) && channel == 3;
            if (alpha) {
                // 已恢复的三个 Studio 融合内核都把输出 alpha 强制为 1，
                // 不插值 warp 输入的掩码。
                destination[channel] = 255;
                continue;
            }
            const double master_gain = alpha ? 1.0 : blend.master_gain;
            const double slave_gain = alpha ? 1.0 : blend.slave_gain;
            const double value = master_sample[channel] * master_gain * master_weight +
                                 slave_sample[channel] * slave_gain * slave_weight;
            destination[channel] = static_cast<std::uint8_t>(
                std::lround(std::clamp(value, 0.0, 255.0)));
        }
    }
    });
    return output;
}

Result<Image> blendDjiWarpedPanorama(
    const ConstImageView& image_l,
    const ConstImageView& image_r,
    const DjiWarpedMaskBoundaries& boundaries,
    const BlendOptions& blend) {
    const Status left_status = image_l.validate();
    if (!left_status) {
        return left_status;
    }
    const Status right_status = image_r.validate();
    if (!right_status) {
        return right_status;
    }
    if (image_l.width != image_r.width ||
        image_l.height != image_r.height ||
        image_l.format != image_r.format) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI warped panorama inputs must have identical dimensions and formats");
    }
    if (!std::isfinite(blend.master_gain) ||
        !std::isfinite(blend.slave_gain) ||
        blend.master_gain < 0.0 || blend.slave_gain < 0.0) {
        return Status::error(ErrorCode::invalid_argument,
                             "camera gains must be finite and non-negative");
    }

    const bool needs_boundaries =
        blend.mode != BlendMode::equal_weights &&
        blend.mode != BlendMode::equal_weights_with_mask;
    if (needs_boundaries &&
        (boundaries.imageL_last_valid_row.size() != image_l.width ||
         boundaries.imageR_first_valid_row.size() != image_l.width)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI warped panorama blend needs two mask boundaries per column");
    }
    const bool seam_mode =
        blend.mode == BlendMode::seam_linear ||
        blend.mode == BlendMode::seam_linear_ai_color ||
        blend.mode == BlendMode::multiband_seam_low_high;
    if (seam_mode && blend.seam_y.size() != image_l.width) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI seam blend needs one seam row per image column");
    }
    const bool ai_mode =
        blend.mode == BlendMode::novel_linear_ai_color ||
        blend.mode == BlendMode::seam_linear_ai_color ||
        blend.mode == BlendMode::multiband_ai_color;
    if (ai_mode && !hasAlpha(image_l.format)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI AI 颜色融合需要带 alpha 的四通道 warp 图像");
    }
    if (blend.mode == BlendMode::equal_weights_with_mask &&
        !hasAlpha(image_l.format)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI 带掩码等权融合需要带 alpha 的四通道 warp 视图");
    }
    if ((blend.mode == BlendMode::multiband_low_high ||
         blend.mode == BlendMode::multiband_seam_low_high ||
         blend.mode == BlendMode::multiband_ai_color) &&
        blend.multiband_step <= 0) {
        return Status::error(ErrorCode::invalid_argument,
                             "DJI multiband step must be positive");
    }

    switch (blend.mode) {
        case BlendMode::multiband_low_high:
        case BlendMode::multiband_seam_low_high:
        case BlendMode::multiband_ai_color:
        case BlendMode::novel_linear_ai_color:
        case BlendMode::seam_linear_ai_color: {
            Image gained_l;
            Image gained_r;
            ConstImageView view_l = image_l;
            ConstImageView view_r = image_r;
            if (blend.slave_gain != 1.0) {
                auto gained = applyScalarColorGain(
                    image_l, blend.slave_gain);
                if (!gained) {
                    return gained.status();
                }
                gained_l = std::move(gained).value();
                view_l = gained_l.view();
            }
            if (blend.master_gain != 1.0) {
                auto gained = applyScalarColorGain(
                    image_r, blend.master_gain);
                if (!gained) {
                    return gained.status();
                }
                gained_r = std::move(gained).value();
                view_r = gained_r.view();
            }

            if (blend.mode == BlendMode::multiband_ai_color) {
                auto color_options = makeDjiNnColorBlendOptions(
                    image_l.height, DjiNnColorBlendPath::multiband);
                if (!color_options) {
                    return color_options.status();
                }
                auto blended = blendDjiNnColorMultiBand(
                    view_l, view_r,
                    boundaries.imageL_last_valid_row,
                    boundaries.imageR_first_valid_row,
                    color_options.value(), blend.multiband_step);
                if (!blended) {
                    return blended.status();
                }
                return std::move(blended).value().image;
            }
            if (blend.mode == BlendMode::novel_linear_ai_color) {
                auto color_options = makeDjiNnColorBlendOptions(
                    image_l.height, DjiNnColorBlendPath::novel_linear);
                if (!color_options) {
                    return color_options.status();
                }
                auto blended = blendDjiNnColorNovelLinear(
                    view_l, view_r,
                    boundaries.imageL_last_valid_row,
                    boundaries.imageR_first_valid_row,
                    color_options.value());
                if (!blended) {
                    return blended.status();
                }
                return std::move(blended).value().image;
            }
            if (blend.mode == BlendMode::seam_linear_ai_color) {
                auto color_options = makeDjiNnColorBlendOptions(
                    image_l.height, DjiNnColorBlendPath::seam_linear);
                if (!color_options) {
                    return color_options.status();
                }
                auto blended = blendDjiNnColorSeamLinear(
                    view_l, view_r,
                    boundaries.imageL_last_valid_row,
                    boundaries.imageR_first_valid_row, blend.seam_y,
                    color_options.value());
                if (!blended) {
                    return blended.status();
                }
                return std::move(blended).value().image;
            }

            DjiMultiBandOptions multiband;
            multiband.band_step = blend.multiband_step;
            if (blend.mode == BlendMode::multiband_seam_low_high) {
                multiband.seam_y = blend.seam_y;
            }
            return blendDjiMultiBandLowHigh(
                view_l, view_r,
                boundaries.imageL_last_valid_row,
                boundaries.imageR_first_valid_row, multiband);
        }
        case BlendMode::novel_linear:
        case BlendMode::novel_linear_shrink:
        case BlendMode::seam_linear:
        case BlendMode::equal_weights:
        case BlendMode::equal_weights_with_mask:
            break;
        default:
            return Status::error(ErrorCode::invalid_argument,
                                 "unknown DJI warped panorama blend mode");
    }

    auto allocated = Image::allocate(
        image_l.width, image_l.height, image_l.format);
    if (!allocated) {
        return allocated.status();
    }
    Image output = std::move(allocated).value();
    const std::size_t channels = channelCount(image_l.format);
    for (std::size_t y = 0; y < image_l.height; ++y) {
        const std::uint8_t* row_l = image_l.data + y * image_l.row_stride;
        const std::uint8_t* row_r = image_r.data + y * image_r.row_stride;
        std::uint8_t* destination =
            output.pixels.data() + y * output.row_stride;
        for (std::size_t x = 0; x < image_l.width; ++x) {
            if (blend.mode == BlendMode::equal_weights_with_mask) {
                const std::size_t offset = x * 4;
                const double alpha_l =
                    static_cast<double>(row_l[offset + 3]) / 255.0;
                const double alpha_r =
                    static_cast<double>(row_r[offset + 3]) / 255.0;
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    // 1.1.45 EqualWeightsWithMaskViewBlendShader：每路 RGB
                    // 先乘自身 alpha 后等权，输出 alpha 为两路 alpha 乘积。
                    const double value = 0.5 * (
                        static_cast<double>(row_l[offset + channel]) *
                            blend.slave_gain * alpha_l +
                        static_cast<double>(row_r[offset + channel]) *
                            blend.master_gain * alpha_r);
                    destination[offset + channel] =
                        static_cast<std::uint8_t>(std::lround(
                            std::clamp(value, 0.0, 255.0)));
                }
                destination[offset + 3] =
                    static_cast<std::uint8_t>(std::lround(
                        std::clamp(alpha_l * alpha_r * 255.0,
                                   0.0, 255.0)));
                continue;
            }
            float image_r_weight = 0.5F;
            if (blend.mode == BlendMode::novel_linear) {
                image_r_weight = djiNovelLinearMasterWeight(
                    boundaries.imageL_last_valid_row[x],
                    boundaries.imageR_first_valid_row[x],
                    image_l.height, y);
            } else if (blend.mode == BlendMode::novel_linear_shrink) {
                image_r_weight = djiNovelLinearShrinkMasterWeight(
                    boundaries.imageL_last_valid_row[x],
                    boundaries.imageR_first_valid_row[x],
                    image_l.height, y);
            } else if (blend.mode == BlendMode::seam_linear) {
                image_r_weight = djiSeamLinearMasterWeight(
                    boundaries.imageL_last_valid_row[x],
                    boundaries.imageR_first_valid_row[x], blend.seam_y[x],
                    image_l.height, y);
            }
            const double weight_r = static_cast<double>(image_r_weight);
            const double weight_l = 1.0 - weight_r;
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const std::size_t offset = x * channels + channel;
                if (hasAlpha(image_l.format) && channel == 3) {
                    // 三个不带掩码的 Studio 融合内核都把输出 alpha 强制为 1。
                    destination[offset] = 255;
                    continue;
                }
                const double value =
                    static_cast<double>(row_l[offset]) * blend.slave_gain *
                        weight_l +
                    static_cast<double>(row_r[offset]) * blend.master_gain *
                        weight_r;
                destination[offset] = static_cast<std::uint8_t>(std::lround(
                    std::clamp(value, 0.0, 255.0)));
            }
        }
    }
    return output;
}

Result<Rgba16Image> blendDjiWarpedPanoramaRgba16(
    const ConstRgba16ImageView& image_l,
    const ConstRgba16ImageView& image_r,
    const DjiWarpedMaskBoundaries& boundaries,
    const BlendOptions& blend) {
    const Status left_status = image_l.validate();
    if (!left_status) return left_status;
    const Status right_status = image_r.validate();
    if (!right_status) return right_status;
    if (image_l.width != image_r.width ||
        image_l.height != image_r.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "RGBA16 warped panorama 两路输入尺寸必须完全相同");
    }
    const Status mode_status = validateRgba16GainsAndMode(blend);
    if (!mode_status) return mode_status;
    const Status boundary_status = validateRgba16BoundaryBlend(
        image_l.width,
        image_l.height,
        boundaries.imageL_last_valid_row,
        boundaries.imageR_first_valid_row,
        blend,
        true);
    if (!boundary_status) return boundary_status;

    auto allocated = Rgba16Image::allocate(image_l.width, image_l.height);
    if (!allocated) return allocated.status();
    Rgba16Image output = std::move(allocated).value();
    for (std::size_t y = 0; y < image_l.height; ++y) {
        const std::uint16_t* row_l = rgba16Row(image_l, y);
        const std::uint16_t* row_r = rgba16Row(image_r, y);
        std::uint16_t* destination =
            output.pixels.data() + y * image_l.width * kRgba16Channels;
        for (std::size_t x = 0; x < image_l.width; ++x) {
            const std::size_t offset = x * kRgba16Channels;
            if (blend.mode == BlendMode::equal_weights_with_mask) {
                const double alpha_l =
                    static_cast<double>(row_l[offset + 3U]) /
                    kRgba16Maximum;
                const double alpha_r =
                    static_cast<double>(row_r[offset + 3U]) /
                    kRgba16Maximum;
                for (std::size_t channel = 0; channel < 3U; ++channel) {
                    const double value = 0.5 * (
                        static_cast<double>(row_l[offset + channel]) *
                            blend.slave_gain * alpha_l +
                        static_cast<double>(row_r[offset + channel]) *
                            blend.master_gain * alpha_r);
                    destination[offset + channel] = quantizeRgba16(value);
                }
                destination[offset + 3U] = quantizeRgba16(
                    alpha_l * alpha_r * kRgba16Maximum);
                continue;
            }

            double master_weight = 0.5;
            if (blend.mode == BlendMode::novel_linear) {
                master_weight = djiNovelLinearMasterWeight(
                    boundaries.imageL_last_valid_row[x],
                    boundaries.imageR_first_valid_row[x],
                    image_l.height,
                    y);
            } else if (blend.mode == BlendMode::novel_linear_shrink) {
                master_weight = djiNovelLinearShrinkMasterWeight(
                    boundaries.imageL_last_valid_row[x],
                    boundaries.imageR_first_valid_row[x],
                    image_l.height,
                    y);
            } else if (blend.mode == BlendMode::seam_linear) {
                master_weight = djiSeamLinearMasterWeight(
                    boundaries.imageL_last_valid_row[x],
                    boundaries.imageR_first_valid_row[x],
                    blend.seam_y[x],
                    image_l.height,
                    y);
            }
            const double slave_weight = 1.0 - master_weight;
            for (std::size_t channel = 0; channel < 3U; ++channel) {
                const double value =
                    static_cast<double>(row_l[offset + channel]) *
                        blend.slave_gain * slave_weight +
                    static_cast<double>(row_r[offset + channel]) *
                        blend.master_gain * master_weight;
                destination[offset + channel] = quantizeRgba16(value);
            }
            destination[offset + 3U] =
                std::numeric_limits<std::uint16_t>::max();
        }
    }
    return output;
}

Result<Rgba16Image> blendDjiPisFlowAiSepCompensatedRgba16(
    const ConstRgba16ImageView& image_l,
    const ConstRgba16ImageView& image_r,
    const DjiWarpedMaskBoundaries& boundaries,
    const std::vector<std::int32_t>& seam_y,
    const DjiPisFlowAiSepCompensationReplay& compensation,
    std::int32_t device_type) {
    const Status left_status = image_l.validate();
    if (!left_status) return left_status;
    const Status right_status = image_r.validate();
    if (!right_status) return right_status;
    if (image_l.width != image_r.width ||
        image_l.height != image_r.height ||
        image_l.height > static_cast<std::size_t>(
                             std::numeric_limits<std::int32_t>::max())) {
        return Status::error(
            ErrorCode::invalid_argument,
            "补偿 RGBA16 warped imageL/imageR 的几何必须一致且可由 int32 表示");
    }
    BlendOptions seam_options;
    seam_options.mode = BlendMode::seam_linear;
    seam_options.seam_y = seam_y;
    const Status boundary_status = validateRgba16BoundaryBlend(
        image_l.width,
        image_l.height,
        boundaries.imageL_last_valid_row,
        boundaries.imageR_first_valid_row,
        seam_options,
        true);
    if (!boundary_status) return boundary_status;
    if (!compensation.valid ||
        compensation.ver_alpha0.size() != image_l.height ||
        compensation.ver_alpha1.size() != image_l.height ||
        compensation.hor_factors0.size() != image_l.width * 4U ||
        compensation.hor_factors1.size() != image_l.width * 4U ||
        compensation.hor_edge_gains0.size() != image_l.width * 3U ||
        compensation.hor_edge_gains1.size() != image_l.width * 3U ||
        (device_type != 1 && device_type != 2)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "AiCompensate RGBA16 payload 的六组缓冲尺寸或 device_type 无效");
    }
    const std::array<const std::vector<float>*, 6U> buffers{{
        &compensation.ver_alpha0,
        &compensation.ver_alpha1,
        &compensation.hor_factors0,
        &compensation.hor_factors1,
        &compensation.hor_edge_gains0,
        &compensation.hor_edge_gains1,
    }};
    for (const std::vector<float>* buffer : buffers) {
        if (!std::all_of(buffer->begin(), buffer->end(), [](float value) {
                return std::isfinite(value);
            })) {
            return Status::error(
                ErrorCode::invalid_argument,
                "AiCompensate RGBA16 payload 含非有限值");
        }
    }
    const auto alpha_valid = [](const std::vector<float>& values) {
        return std::all_of(values.begin(), values.end(), [](float value) {
            return value >= 0.0F && value <= 1.0F;
        });
    };
    if (!alpha_valid(compensation.ver_alpha0) ||
        !alpha_valid(compensation.ver_alpha1)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "AiCompensate RGBA16 垂直 alpha 超出 [0,1]");
    }

    const float width = static_cast<float>(image_l.width);
    const float height = static_cast<float>(image_l.height);
    std::uint32_t effective_height =
        static_cast<std::uint32_t>(image_l.height);
    if (width * 0.037999998778104783F < height) {
        effective_height = static_cast<std::uint32_t>(
            height * 0.5F + width * 0.01899999938905239F);
    }
    if (effective_height == 0U) {
        return Status::error(
            ErrorCode::invalid_argument,
            "AiCompensate RGBA16 有效高度计算为零");
    }

    auto allocated = Rgba16Image::allocate(image_l.width, image_l.height);
    if (!allocated) return allocated.status();
    Rgba16Image output = std::move(allocated).value();
    const float inverse_max = 1.0F / 65535.0F;
    const auto adjusted = [&](const std::uint16_t* source,
                              float vertical_alpha,
                              const float* factors,
                              const float* edge_gains,
                              std::size_t y,
                              bool image_l_side) {
        std::array<float, 3U> rgb{{
            static_cast<float>(source[0]) * inverse_max,
            static_cast<float>(source[1]) * inverse_max,
            static_cast<float>(source[2]) * inverse_max,
        }};
        const float alpha = static_cast<float>(source[3]) * inverse_max;
        if (alpha < 0.9900000095367432F && device_type == 1) {
            return std::array<float, 3U>{{0.0F, 0.0F, 0.0F}};
        }

        const float y_value =
            0.29899999499320984F * rgb[0] +
            0.5870000123977661F * rgb[1] +
            0.11400000005960464F * rgb[2];
        const float cr =
            (rgb[0] - y_value) * 0.7129999995231628F + 0.5F;
        const float cb =
            (rgb[2] - y_value) * 0.5640000104904175F + 0.5F;
        std::array<float, 3U> ycrcb{{y_value, cr, cb}};
        for (std::size_t channel = 0U; channel < 3U; ++channel) {
            const float gained = std::clamp(
                (factors[channel] * 100.0F) * ycrcb[channel],
                0.0F,
                100.0F) * 0.009999999776482582F;
            ycrcb[channel] =
                ycrcb[channel] * (1.0F - vertical_alpha) +
                gained * vertical_alpha;
        }

        float edge_weight = 0.0F;
        if (image_l_side) {
            edge_weight = std::clamp(
                static_cast<float>(y) /
                    static_cast<float>(effective_height),
                0.0F,
                1.0F);
        } else {
            const std::int64_t position =
                static_cast<std::int64_t>(effective_height) -
                static_cast<std::int64_t>(image_l.height) +
                static_cast<std::int64_t>(y);
            if (position >= 0) {
                edge_weight = 1.0F - std::clamp(
                    static_cast<float>(position) /
                        static_cast<float>(effective_height),
                    0.0F,
                    1.0F);
            }
        }
        for (std::size_t channel = 0U; channel < 3U; ++channel) {
            ycrcb[channel] = std::clamp(
                ycrcb[channel] + edge_weight * edge_gains[channel],
                0.0F,
                1.0F);
        }

        const float blue =
            ycrcb[0] +
            (ycrcb[2] - 0.5F) * 1.7730495929718018F;
        const float red =
            ycrcb[0] +
            (ycrcb[1] - 0.5F) * 1.4025245904922485F;
        const float green =
            (ycrcb[0] -
             0.29899999499320984F * red -
             0.11400000005960464F * blue) *
            1.7035775184631348F;
        return std::array<float, 3U>{{red, green, blue}};
    };

    const std::int32_t last_row =
        static_cast<std::int32_t>(image_l.height - 1U);
    for (std::size_t y = 0U; y < image_l.height; ++y) {
        const std::uint16_t* row_l = rgba16Row(image_l, y);
        const std::uint16_t* row_r = rgba16Row(image_r, y);
        std::uint16_t* destination =
            output.pixels.data() + y * image_l.width * kRgba16Channels;
        for (std::size_t x = 0U; x < image_l.width; ++x) {
            const std::size_t pixel = x * kRgba16Channels;
            const std::array<float, 3U> adjusted_l = adjusted(
                row_l + pixel,
                compensation.ver_alpha0[y],
                compensation.hor_factors0.data() + x * 4U,
                compensation.hor_edge_gains0.data() + x * 3U,
                y,
                true);
            const std::array<float, 3U> adjusted_r = adjusted(
                row_r + pixel,
                compensation.ver_alpha1[y],
                compensation.hor_factors1.data() + x * 4U,
                compensation.hor_edge_gains1.data() + x * 3U,
                y,
                false);

            const std::int32_t image_l_boundary =
                boundaries.imageL_last_valid_row[x];
            const std::int32_t image_r_boundary =
                boundaries.imageR_first_valid_row[x];
            const float delta = static_cast<float>(
                image_l_boundary - image_r_boundary);
            const float inner_begin =
                static_cast<float>(image_r_boundary) +
                delta * 0.050000011920928955F;
            const float inner_end =
                static_cast<float>(image_l_boundary) -
                delta * 0.050000011920928955F;
            const float requested_end = std::min(
                static_cast<float>(seam_y[x] + 55), inner_end);
            const float begin_f = std::max(
                requested_end - 110.0F, inner_begin);
            const std::int32_t begin = std::clamp(
                static_cast<std::int32_t>(begin_f),
                std::int32_t{0},
                last_row);
            std::int32_t end = std::clamp(
                static_cast<std::int32_t>(
                    std::min(begin_f + 110.0F, inner_end)),
                std::int32_t{0},
                last_row);
            if (end <= begin) end = begin + 1;
            const std::int32_t row = static_cast<std::int32_t>(y);
            float image_l_weight = 1.0F;
            if (row > end) {
                image_l_weight = 0.0F;
            } else if (row >= begin) {
                image_l_weight =
                    1.0F -
                    static_cast<float>(row - begin) /
                        static_cast<float>(end - begin);
            }
            for (std::size_t channel = 0U; channel < 3U; ++channel) {
                const float normalized =
                    adjusted_r[channel] * (1.0F - image_l_weight) +
                    adjusted_l[channel] * image_l_weight;
                destination[pixel + channel] = quantizeRgba16(
                    static_cast<double>(normalized) * kRgba16Maximum);
            }
            destination[pixel + 3U] =
                std::numeric_limits<std::uint16_t>::max();
        }
    }
    return output;
}

Result<DjiExposureGainField> computeDjiExposureGainField(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiExposurePipelineOptions& options) {
    auto prepass = computeDjiExposureHistogramPrepass(
        upper, lower, options.histogram_prepass);
    if (!prepass) {
        return prepass.status();
    }

    DjiExposureBlockAnalysisOptions block_options = options.block_analysis;
    if (block_options.block_count > upper.width) {
        block_options.block_count = upper.width;
    }
    auto analysis_result = computeDjiExposureBlockAnalysis(
        prepass.value(), block_options);
    if (!analysis_result) {
        return analysis_result.status();
    }
    DjiExposureBlockAnalysis analysis =
        std::move(analysis_result).value();

    DjiExposureStatisticsOptions statistics_options;
    statistics_options.upper_valid_height.resize(upper.width);
    statistics_options.lower_valid_height.resize(upper.width);
    for (std::size_t x = 0; x < upper.width; ++x) {
        statistics_options.upper_valid_height[x] =
            prepass.value().columns[x].upper_valid_height;
        statistics_options.lower_valid_height[x] =
            prepass.value().columns[x].lower_valid_height;
    }
    statistics_options.column_to_block = analysis.layout.column_to_block;
    statistics_options.histogram_blocks.resize(analysis.blocks.size());
    for (std::size_t index = 0; index < analysis.blocks.size(); ++index) {
        const DjiExposureAnalyzedBlock& source = analysis.blocks[index];
        DjiExposureHistogramBlockInfo& destination =
            statistics_options.histogram_blocks[index];
        destination.cosine_similarity =
            source.histogram.cosine_similarity;
        destination.peak = source.histogram.peak_mass;
        destination.mean_upper = source.mean_upper;
        destination.mean_lower = source.mean_lower;
        destination.valid = source.state;
    }

    auto columns = computeDjiExposureColumnStatistics(
        upper, lower, prepass.value().maskView(), statistics_options);
    if (!columns) {
        return columns.status();
    }
    auto block_statistics = aggregateDjiExposureBlockStatistics(
        columns.value(), analysis.layout.block_end_columns);
    if (!block_statistics) {
        return block_statistics.status();
    }
    if (block_statistics.value().size() != analysis.blocks.size()) {
        return Status::error(
            ErrorCode::invalid_format,
            "曝光统计块数与分析块数不一致");
    }

    const bool has_temporal_history =
        options.temporal_state != nullptr &&
        options.temporal_state->initialized;
    if (has_temporal_history &&
        options.temporal_state->previous_gains.size() !=
            analysis.blocks.size()) {
        return Status::error(
            ErrorCode::invalid_argument,
            "曝光时域历史的块数与当前分析不一致");
    }

    std::vector<DjiExposureBlockGains> gains(analysis.blocks.size());
    for (std::size_t index = 0; index < analysis.blocks.size(); ++index) {
        DjiExposureAnalyzedBlock& block = analysis.blocks[index];
        DjiExposureSceneMetrics metrics;
        metrics.cosine_similarity = block.histogram.cosine_similarity;
        metrics.peak_mass = block.histogram.peak_mass;
        metrics.spread_mass = block.histogram.spread_mass;
        metrics.valid = block.state;
        metrics.boundary =
            index == 0 || index + 1 == analysis.blocks.size();
        const DjiExposureSolveWeights weights =
            djiAdjustExposureSolveWeights(metrics);
        const DjiExposureBlockGains previous = has_temporal_history
            ? options.temporal_state->previous_gains[index]
            : DjiExposureBlockGains{};
        const DjiExposureSolvedBlock solved =
            djiSolveExposureBlockGains(
                block_statistics.value()[index], weights, block, previous);
        gains[index] = solved.gains;
        block.state = solved.state;
    }

    auto field = postProcessDjiExposureGains(
        gains, analysis, upper.width, options.temporal_state);
    if (!field) {
        return field.status();
    }
    field.value().device_type = options.device_type;
    return std::move(field).value();
}

Result<DjiSimpleSeamStitchResult> stitchDjiSimpleSeams(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiSimpleStitchOptions& options) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return upper_status;
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return lower_status;
    }
    if (upper.width != lower.width || upper.height != lower.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Studio simpleStitchSeams 要求两张 seam 纹理尺寸相同");
    }
    if (upper.format != lower.format || !hasAlpha(upper.format)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Studio simpleStitchSeams 需要同格式、带 alpha 的四通道 seam 纹理");
    }

    DjiFlowWarpedPair fusion_views;
    std::optional<Image> sun_glare_gamma;
    if (options.run_sun_glare_host) {
        DjiPisFlowAbSunGlareOptions sun_glare_options;
        sun_glare_options.entry = DjiPisFlowAbSunGlareEntry::simple_stitch;
        sun_glare_options.enable_sun_glare = options.enable_sun_glare;
        sun_glare_options.device_type = options.sun_glare_device_type;
        // 非活跃组合仍把有效 gamma 原样带回结果，复现 Objective-C 纹理未被改写。
        auto sun_glare = applyDjiPisFlowAbSunGlare(
            upper, lower, options.sun_glare_gamma, sun_glare_options);
        if (!sun_glare) {
            return sun_glare.status();
        }
        DjiPisFlowAbSunGlareResult sun_glare_result =
            std::move(sun_glare).value();
        fusion_views.upper = std::move(sun_glare_result.upper);
        fusion_views.lower = std::move(sun_glare_result.lower);
        sun_glare_gamma = std::move(sun_glare_result.gamma);
    } else {
        auto upper_copy = copyImageView(upper);
        if (!upper_copy) {
            return upper_copy.status();
        }
        auto lower_copy = copyImageView(lower);
        if (!lower_copy) {
            return lower_copy.status();
        }
        fusion_views.upper = std::move(upper_copy).value();
        fusion_views.lower = std::move(lower_copy).value();
    }
    DjiExposureGainField computed_gains;
    const DjiExposureGainField* active_gains = options.exposure_gains;
    if (active_gains == nullptr && options.compensate) {
        auto calculated = computeDjiExposureGainField(
            fusion_views.upper.view(), fusion_views.lower.view(),
            options.exposure);
        if (!calculated) {
            return calculated.status();
        }
        computed_gains = std::move(calculated).value();
        active_gains = &computed_gains;
    }
    const bool compensated = active_gains != nullptr;
    if (compensated) {
        auto pair = applyDjiExposureCompensation(
            fusion_views.upper.view(), fusion_views.lower.view(),
            *active_gains);
        if (!pair) {
            return pair.status();
        }
        fusion_views.upper = std::move(pair.value().upper);
        fusion_views.lower = std::move(pair.value().lower);
    }

    auto boundaries = updateDjiWarpedMaskBoundaries(
        fusion_views.upper.view(), fusion_views.lower.view(),
        compensated ? 0.99F : 0.5F);
    if (!boundaries) {
        return boundaries.status();
    }
    auto seam = blendDjiWarpedPanorama(
        fusion_views.upper.view(), fusion_views.lower.view(),
        boundaries.value(), options.blend);
    if (!seam) {
        return seam.status();
    }

    DjiSimpleSeamStitchResult result;
    result.seam = std::move(seam).value();
    result.boundaries = std::move(boundaries).value();
    result.computed_exposure_gains = std::move(computed_gains);
    result.compensated = compensated;
    result.sun_glare_gamma = std::move(sun_glare_gamma);
    return result;
}

Result<Image> stitchDjiHighPrecisionSeams(
    const ConstImageView& upper,
    const ConstImageView& lower,
    DjiHighPrecisionHost& host) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return upper_status;
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return lower_status;
    }
    if (upper.format != PixelFormat::bgra8 ||
        lower.format != PixelFormat::bgra8) {
        return Status::error(
            ErrorCode::unsupported,
            "HighPrecision seam 只接受物理字节顺序为 BGRA8 的两张输入");
    }
    if (upper.width != lower.width || upper.height != lower.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision 两张 seam 输入的尺寸必须完全相同");
    }
    if (host.state() != DjiHighPrecisionState::ready ||
        host.seamWidth() != upper.width ||
        host.seamHeight() != upper.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision Host 未就绪，或其初始化尺寸与 seam 输入不一致");
    }

    auto stitched = host.stitch(
        {upper.data, upper.width, upper.height, upper.row_stride},
        {lower.data, lower.width, lower.height, lower.row_stride});
    if (!stitched) {
        return stitched.status();
    }
    DjiHighPrecisionBgraImage product = std::move(stitched).value();
    Image output;
    output.width = product.width;
    output.height = product.height;
    output.row_stride = product.row_stride;
    output.format = PixelFormat::bgra8;
    output.pixels = std::move(product.pixels);
    return output;
}

Result<DjiHighPrecisionCompensationResult>
stitchDjiHighPrecisionSeamsWithCompensation(
    const ConstImageView& upper,
    const ConstImageView& lower,
    DjiHighPrecisionCompensationHost& host,
    bool compensate,
    bool use_lsc) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return upper_status;
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return lower_status;
    }
    if (upper.format != PixelFormat::bgra8 ||
        lower.format != PixelFormat::bgra8) {
        return Status::error(
            ErrorCode::unsupported,
            "HighPrecision 补偿 seam 只接受物理字节顺序为 BGRA8 的两张输入");
    }
    if (upper.width != lower.width || upper.height != lower.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision 补偿的两张 seam 输入尺寸必须完全相同");
    }
    if (host.state() != DjiHighPrecisionCompensationState::ready ||
        host.seamWidth() != upper.width ||
        host.seamHeight() != upper.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "HighPrecision 补偿 Host 未就绪，或其初始化尺寸与 seam 输入不一致");
    }
    return host.stitch(
        {upper.data, upper.width, upper.height, upper.row_stride},
        {lower.data, lower.width, lower.height, lower.row_stride},
        compensate,
        use_lsc);
}

Result<DjiSimpleStitchResult> stitchDualFisheyeSimpleDji(
    const ConstImageView& master,
    const ConstImageView& slave,
    const PanoramaCalibration& calibration,
    const RemapOptions& remap_options,
    const ViewHoldOptions& view_hold,
    const DjiSimpleStitchOptions& options) {
    const Status master_status = master.validate();
    if (!master_status) {
        return master_status;
    }
    const Status slave_status = slave.validate();
    if (!slave_status) {
        return slave_status;
    }
    if (master.format != slave.format || !hasAlpha(master.format)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Studio simpleStitchSeams 需要同格式、带 alpha 的四通道 seam 纹理");
    }

    auto remap = buildPanoramaRemap(
        calibration, master.width, master.height,
        slave.width, slave.height, remap_options, view_hold);
    if (!remap) {
        return remap.status();
    }
    auto rendered = renderPanoramaRemapViews(
        master, slave, remap.value());
    if (!rendered) {
        return rendered.status();
    }
    auto stitched = stitchDjiSimpleSeams(
        rendered.value().upper.view(), rendered.value().lower.view(), options);
    if (!stitched) {
        return stitched.status();
    }

    DjiSimpleStitchResult result;
    result.panorama = std::move(stitched.value().seam);
    result.boundaries = std::move(stitched.value().boundaries);
    result.computed_exposure_gains =
        std::move(stitched.value().computed_exposure_gains);
    result.compensated = stitched.value().compensated;
    result.sun_glare_gamma =
        std::move(stitched.value().sun_glare_gamma);
    return result;
}

Result<Image> stitchDualFisheye(const ConstImageView& master,
                               const ConstImageView& slave,
                               const PanoramaCalibration& calibration,
                               const RemapOptions& remap_options,
                               const ViewHoldOptions& view_hold,
                               const BlendOptions& blend) {
    const Status master_status = master.validate();
    if (!master_status.ok()) {
        return master_status;
    }
    const Status slave_status = slave.validate();
    if (!slave_status.ok()) {
        return slave_status;
    }
    if (master.format == slave.format && hasAlpha(master.format)) {
        DjiSimpleStitchOptions options;
        options.blend = blend;
        auto stitched = stitchDualFisheyeSimpleDji(
            master, slave, calibration, remap_options, view_hold, options);
        if (!stitched) {
            return stitched.status();
        }
        return std::move(stitched).value().panorama;
    }
    auto remap = buildPanoramaRemap(calibration,
                                    master.width, master.height,
                                    slave.width, slave.height,
                                    remap_options, view_hold);
    if (!remap) {
        return remap.status();
    }
    return applyPanoramaRemap(master, slave, remap.value(), blend);
}

Result<Rgba16Image> stitchDualFisheyeRgba16(
    const ConstRgba16ImageView& master,
    const ConstRgba16ImageView& slave,
    const PanoramaCalibration& calibration,
    const RemapOptions& remap_options,
    const ViewHoldOptions& view_hold,
    const BlendOptions& blend) {
    const Status master_status = master.validate();
    if (!master_status) return master_status;
    const Status slave_status = slave.validate();
    if (!slave_status) return slave_status;
    auto remap = buildPanoramaRemap(
        calibration,
        master.width,
        master.height,
        slave.width,
        slave.height,
        remap_options,
        view_hold);
    if (!remap) return remap.status();
    return applyPanoramaRemapRgba16(
        master, slave, remap.value(), blend);
}

Result<DjiFlowSeamStitchResult> stitchDjiSeamsWithDjiPisFlow(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiFlowStitchOptions& options,
    const DjiWarpedMaskBoundaries* static_boundaries) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return upper_status;
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return lower_status;
    }
    if (upper.width != lower.width || upper.height != lower.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI FlowStitch 要求两张 seam 输入尺寸相同");
    }
    if (upper.format != lower.format || !hasAlpha(upper.format)) {
        return Status::error(
            ErrorCode::unsupported,
            "DJI FlowStitch 要求同格式、带 alpha 的四通道 seam 输入");
    }
    if (!options.update_dynamic_boundaries) {
        if (static_boundaries == nullptr ||
            static_boundaries->imageL_last_valid_row.size() != upper.width ||
            static_boundaries->imageR_first_valid_row.size() != upper.width) {
            return Status::error(
                ErrorCode::invalid_argument,
                "关闭动态边界刷新时必须提供每列完整的静态 seam 边界");
        }
    }

    DjiPisFlowAbSunGlareOptions sun_glare_options;
    sun_glare_options.entry = DjiPisFlowAbSunGlareEntry::flow_stitch;
    sun_glare_options.enable_sun_glare = options.enable_sun_glare;
    sun_glare_options.low_level = options.sun_glare_low_level;
    sun_glare_options.coarsest_scale = options.flow.coarsest_scale;
    sun_glare_options.device_type = options.sun_glare_device_type;
    const ConstImageView* active_gamma = options.sun_glare_gamma;
    auto sun_glare = applyDjiPisFlowAbSunGlare(
        upper, lower, active_gamma, sun_glare_options);
    if (!sun_glare) {
        return sun_glare.status();
    }
    DjiPisFlowAbSunGlareResult sun_glare_result =
        std::move(sun_glare).value();

    // 产品在 SG 前只构建一次 low：估流复用这两张 low，warp 才读取可能已被
    // SG 修改的 full U/D。重新从修改后的 full 下采样会改变产品光流。
    auto flow = estimateDjiPisFlowWithPreparedLow(
        sun_glare_result.upper.view(),
        sun_glare_result.lower.view(),
        sun_glare_result.upper_low.view(),
        sun_glare_result.lower_low.view(),
        options.flow,
        options.temporal_state);
    if (!flow) {
        return flow.status();
    }
    auto warped = warpDjiFlowAlignedPair(
        sun_glare_result.upper.view(),
        sun_glare_result.lower.view(),
        flow.value());
    if (!warped) {
        return warped.status();
    }

    DjiFlowWarpedPair fusion_views = std::move(warped).value();
    DjiExposureGainField computed_gains;
    const DjiExposureGainField* active_gains = options.exposure_gains;
    if (active_gains == nullptr && options.compensate) {
        auto calculated = computeDjiExposureGainField(
            fusion_views.upper.view(), fusion_views.lower.view(),
            options.exposure);
        if (!calculated) {
            return calculated.status();
        }
        computed_gains = std::move(calculated).value();
        active_gains = &computed_gains;
    }
    if (active_gains != nullptr) {
        auto compensated = applyDjiExposureCompensation(
            fusion_views.upper.view(), fusion_views.lower.view(),
            *active_gains);
        if (!compensated) {
            return compensated.status();
        }
        DjiCompensatedPair pair = std::move(compensated).value();
        fusion_views.upper = std::move(pair.upper);
        fusion_views.lower = std::move(pair.lower);
    }

    DjiWarpedMaskBoundaries boundaries;
    if (options.update_dynamic_boundaries) {
        const float coverage_threshold =
            active_gains == nullptr &&
                    !options.compensated_coverage_without_exposure_gains
                ? 0.5F
                : 0.99F;
        auto updated = updateDjiWarpedMaskBoundaries(
            fusion_views.upper.view(), fusion_views.lower.view(),
            coverage_threshold);
        if (!updated) {
            return updated.status();
        }
        boundaries = std::move(updated).value();
    } else {
        boundaries = *static_boundaries;
    }

    auto seam = blendDjiWarpedPanorama(
        fusion_views.upper.view(), fusion_views.lower.view(), boundaries,
        options.blend);
    if (!seam) {
        return seam.status();
    }

    DjiFlowSeamStitchResult result;
    result.seam = std::move(seam).value();
    result.flow = std::move(flow).value();
    result.boundaries = std::move(boundaries);
    result.sun_glare_gamma = std::move(sun_glare_result.gamma);
    return result;
}

Result<DjiFlowStitchResult> stitchDualFisheyeWithDjiPisFlow(
    const ConstImageView& master,
    const ConstImageView& slave,
    const PanoramaCalibration& calibration,
    const RemapOptions& remap_options,
    const ViewHoldOptions& view_hold,
    const DjiFlowStitchOptions& options) {
    const Status master_status = master.validate();
    if (!master_status) {
        return master_status;
    }
    const Status slave_status = slave.validate();
    if (!slave_status) {
        return slave_status;
    }
    if (master.format != slave.format || !hasAlpha(master.format)) {
        return Status::error(
            ErrorCode::unsupported,
            "DJI FlowStitch 要求同格式、带 alpha 的四通道输入，alpha 是有效性掩码");
    }

    auto remap = buildPanoramaRemap(
        calibration, master.width, master.height,
        slave.width, slave.height, remap_options, view_hold);
    if (!remap) {
        return remap.status();
    }
    auto static_views = renderPanoramaRemapViews(
        master, slave, remap.value());
    if (!static_views) {
        return static_views.status();
    }

    const std::size_t panorama_width = static_views.value().upper.width;
    const std::size_t panorama_height = static_views.value().upper.height;
    DjiStudioSeamGeometryOptions seam_geometry_options;
    seam_geometry_options.half_size =
        static_cast<double>(panorama_width) * 0.5;
    seam_geometry_options.stitch_type = 0;
    seam_geometry_options.seam_overlap_ratio = options.seam_overlap_ratio;
    auto seam_geometry =
        calculateDjiStudioSeamGeometry(seam_geometry_options);
    if (!seam_geometry) {
        return seam_geometry.status();
    }
    const ApproximateSeamCrop crop = approximateSeamCrop(
        panorama_height, remap_options,
        seam_geometry.value().extracted_height);
    const ConstImageView upper_seam = cropRows(
        static_views.value().upper, crop.first_row, crop.height);
    const ConstImageView lower_seam = cropRows(
        static_views.value().lower, crop.first_row, crop.height);

    DjiWarpedMaskBoundaries full_static;
    full_static.imageL_last_valid_row =
        remap.value().imageL_last_valid_row;
    full_static.imageR_first_valid_row =
        remap.value().imageR_first_valid_row;
    const DjiWarpedMaskBoundaries cropped_static = cropMaskBoundaries(
        full_static, crop.first_row, crop.height);
    auto stitched = stitchDjiSeamsWithDjiPisFlow(
        upper_seam, lower_seam, options,
        options.update_dynamic_boundaries ? nullptr : &cropped_static);
    if (!stitched) {
        return stitched.status();
    }
    auto panorama = composePanoramaFromStitchedSeam(
        static_views.value().upper.view(),
        static_views.value().lower.view(),
        stitched.value().seam.view(), crop.first_row);
    if (!panorama) {
        return panorama.status();
    }

    DjiFlowStitchResult result;
    result.panorama = std::move(panorama).value();
    result.flow = std::move(stitched.value().flow);
    result.boundaries = std::move(stitched.value().boundaries);
    translateMaskBoundaries(
        &result.boundaries, crop.first_row, panorama_height);
    result.seam_crop_y = crop.first_row;
    result.seam_crop_height = crop.height;
    result.sun_glare_gamma =
        std::move(stitched.value().sun_glare_gamma);
    return result;
}

Result<DjiAiFlowSeamStitchResult> stitchDjiSeamsWithDjiPisFlowAi(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiAiFlowStitchOptions& options) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return upper_status;
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return lower_status;
    }
    if (upper.width != lower.width || upper.height != lower.height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "DJI AI FlowStitch 要求两张 seam 输入尺寸相同");
    }
    if (upper.format != lower.format || !hasAlpha(upper.format)) {
        return Status::error(
            ErrorCode::unsupported,
            "DJI AI FlowStitch 要求同格式、带 alpha 的四通道 seam 输入");
    }

    auto geometry = calculateDjiAiRuntimeSeamGeometry(
        upper.height,
        options.seam_crop_ratio_top,
        options.seam_crop_ratio_bottom);
    if (!geometry) {
        return geometry.status();
    }
    const std::size_t cap_height = geometry.value().cap_height;
    const ConstImageView upper_core{
        upper.data + cap_height * upper.row_stride,
        upper.width,
        geometry.value().core_height,
        upper.row_stride,
        upper.format};
    const ConstImageView lower_core{
        lower.data,
        lower.width,
        geometry.value().core_height,
        lower.row_stride,
        lower.format};

    auto estimated = estimateDjiPisFlowAi(
        upper_core, lower_core, options.flow, options.temporal_state);
    if (!estimated) {
        return estimated.status();
    }
    DjiPisFlowAiResult flow = std::move(estimated).value();

    DjiDynamicSeamFinder local_seam_finder;
    DjiDynamicSeamFinder* seam_finder = options.seam_finder != nullptr
        ? options.seam_finder
        : &local_seam_finder;
    const std::size_t flow_width = flow.computation_width;
    const std::size_t flow_height = flow.computation_height;
    auto upper_mask_result = resizeValidityMask(
        upper_core, flow_width, flow_height);
    if (!upper_mask_result) {
        return upper_mask_result.status();
    }
    auto lower_mask_result = resizeValidityMask(
        lower_core, flow_width, flow_height);
    if (!lower_mask_result) {
        return lower_mask_result.status();
    }
    const std::vector<std::uint8_t> upper_mask =
        std::move(upper_mask_result).value();
    const std::vector<std::uint8_t> lower_mask =
        std::move(lower_mask_result).value();
    const MaskView upper_mask_view{
        upper_mask.data(), flow_width, flow_height, flow_width};
    const MaskView lower_mask_view{
        lower_mask.data(), flow_width, flow_height, flow_width};
    auto dynamic_seam = seam_finder->compute(
        flow.first_to_second_grid.view(),
        flow.second_to_first_grid.view(),
        upper_mask_view, lower_mask_view);
    if (!dynamic_seam) {
        return dynamic_seam.status();
    }
    auto upscaled_seam = upscaleDjiSeamYPrecise(
        dynamic_seam.value().seam_y,
        dynamic_seam.value().seam_y.size(), flow_height,
        upper_core.width, upper_core.height);
    if (!upscaled_seam) {
        return upscaled_seam.status();
    }
    std::vector<std::int32_t> seam_y =
        std::move(upscaled_seam).value();

    auto warped = warpDjiFlowAlignedPair(upper_core, lower_core, flow);
    if (!warped) {
        return warped.status();
    }
    DjiFlowWarpedPair fusion_views = std::move(warped).value();

    DjiExposureGainField computed_gains;
    const DjiExposureGainField* active_gains = options.exposure_gains;
    if (active_gains == nullptr && options.compensate) {
        auto calculated = computeDjiExposureGainField(
            fusion_views.upper.view(), fusion_views.lower.view(),
            options.exposure);
        if (!calculated) {
            return calculated.status();
        }
        computed_gains = std::move(calculated).value();
        active_gains = &computed_gains;
    }
    if (active_gains != nullptr) {
        auto compensated = applyDjiExposureCompensation(
            fusion_views.upper.view(), fusion_views.lower.view(),
            *active_gains);
        if (!compensated) {
            return compensated.status();
        }
        DjiCompensatedPair pair = std::move(compensated).value();
        fusion_views.upper = std::move(pair.upper);
        fusion_views.lower = std::move(pair.lower);
    }

    // aiStitchSeams 没有 isDynamic 参数；产品每次都在 AI warp 后刷新边界。
    const float coverage_threshold =
        active_gains == nullptr &&
                !options.compensated_coverage_without_exposure_gains
            ? 0.5F
            : 0.99F;
    auto updated = updateDjiWarpedMaskBoundaries(
        fusion_views.upper.view(), fusion_views.lower.view(),
        coverage_threshold);
    if (!updated) {
        return updated.status();
    }
    DjiWarpedMaskBoundaries boundaries = std::move(updated).value();

    BlendOptions blend = options.blend;
    if (blendUsesSeam(blend.mode)) {
        blend.seam_y = seam_y;
    }
    auto stitched_core = blendDjiWarpedPanorama(
        fusion_views.upper.view(), fusion_views.lower.view(),
        boundaries, blend);
    if (!stitched_core) {
        return stitched_core.status();
    }
    auto stitched_seam = composeDjiAiSeamWithCaps(
        upper, lower, stitched_core.value().view(), geometry.value());
    if (!stitched_seam) {
        return stitched_seam.status();
    }

    DjiAiFlowSeamStitchResult result;
    result.seam = std::move(stitched_seam).value();
    result.flow = std::move(flow);
    result.boundaries = std::move(boundaries);
    translateMaskBoundaries(
        &result.boundaries, cap_height, result.seam.height);
    result.seam_y = std::move(seam_y);
    for (std::int32_t& row : result.seam_y) {
        row += static_cast<std::int32_t>(cap_height);
    }
    return result;
}

Result<DjiAiFlowStitchResult> stitchDualFisheyeWithDjiPisFlowAi(
    const ConstImageView& master,
    const ConstImageView& slave,
    const PanoramaCalibration& calibration,
    const RemapOptions& remap_options,
    const ViewHoldOptions& view_hold,
    const DjiAiFlowStitchOptions& options) {
    const Status master_status = master.validate();
    if (!master_status) {
        return master_status;
    }
    const Status slave_status = slave.validate();
    if (!slave_status) {
        return slave_status;
    }
    if (master.format != slave.format || !hasAlpha(master.format)) {
        return Status::error(
            ErrorCode::unsupported,
            "DJI AI FlowStitch 要求同格式、带 alpha 的四通道输入，alpha 是有效性掩码");
    }
    if (static_cast<double>(std::fabs(
            options.seam_crop_ratio_top -
            options.seam_crop_ratio_bottom)) > 1.0e-6) {
        return Status::error(
            ErrorCode::unsupported,
            "普通 AI 的非对称 crop 会把 core 与上下 cap 组合成大于 Hwide 的 "
            "seam；整图便捷入口缺少产品 PanoRectPass/PanoSpherePass 的坐标"
            "映射，不能把扩展 seam 当作中央行带回填。请使用严格 extracted-"
            "seam 入口");
    }

    auto remap = buildPanoramaRemap(
        calibration, master.width, master.height,
        slave.width, slave.height, remap_options, view_hold);
    if (!remap) {
        return remap.status();
    }
    auto static_views = renderPanoramaRemapViews(
        master, slave, remap.value());
    if (!static_views) {
        return static_views.status();
    }

    const std::size_t panorama_width = static_views.value().upper.width;
    const std::size_t panorama_height = static_views.value().upper.height;
    DjiStudioSeamGeometryOptions seam_geometry_options;
    seam_geometry_options.half_size =
        static_cast<double>(panorama_width) * 0.5;
    seam_geometry_options.stitch_type = 3;
    seam_geometry_options.ai_crop_ratio_top = options.seam_crop_ratio_top;
    seam_geometry_options.ai_crop_ratio_bottom = options.seam_crop_ratio_bottom;
    seam_geometry_options.ai_inner_ratio = options.seam_inner_ratio;
    auto seam_geometry =
        calculateDjiStudioSeamGeometry(seam_geometry_options);
    if (!seam_geometry) {
        return seam_geometry.status();
    }
    const ApproximateSeamCrop crop = approximateSeamCrop(
        panorama_height, remap_options,
        seam_geometry.value().extracted_height);
    const ConstImageView upper_seam = cropRows(
        static_views.value().upper, crop.first_row, crop.height);
    const ConstImageView lower_seam = cropRows(
        static_views.value().lower, crop.first_row, crop.height);
    auto stitched = stitchDjiSeamsWithDjiPisFlowAi(
        upper_seam, lower_seam, options);
    if (!stitched) {
        return stitched.status();
    }
    auto panorama = composePanoramaFromStitchedSeam(
        static_views.value().upper.view(),
        static_views.value().lower.view(),
        stitched.value().seam.view(), crop.first_row);
    if (!panorama) {
        return panorama.status();
    }

    DjiAiFlowStitchResult result;
    result.panorama = std::move(panorama).value();
    result.flow = std::move(stitched.value().flow);
    result.boundaries = std::move(stitched.value().boundaries);
    translateMaskBoundaries(
        &result.boundaries, crop.first_row, panorama_height);
    result.seam_y = std::move(stitched.value().seam_y);
    for (std::int32_t& row : result.seam_y) {
        row += static_cast<std::int32_t>(crop.first_row);
    }
    result.seam_crop_y = crop.first_row;
    result.seam_crop_height = crop.height;
    return result;
}

DjiStudioStitchType resolveDjiStudioStitchType(
    std::int32_t stitch_type) noexcept {
    switch (stitch_type) {
        case 0:
            return DjiStudioStitchType::dynamic_flow;
        case 1:
            return DjiStudioStitchType::simple;
        case 2:
            return DjiStudioStitchType::equal_weights;
        case 3:
            return DjiStudioStitchType::ai_flow;
        case 4:
            return DjiStudioStitchType::equal_weights_with_mask;
        default:
            return DjiStudioStitchType::simple;
    }
}

DjiStudioStitchType resolveDjiStudioWholeImageStitchType(
    std::int32_t stitch_type) noexcept {
    switch (stitch_type) {
        case 0:
            return DjiStudioStitchType::dynamic_flow;
        case 1:
            return DjiStudioStitchType::simple;
        case 2:
            return DjiStudioStitchType::equal_weights;
        case 3:
            return DjiStudioStitchType::ai_flow;
        case 4:
            return DjiStudioStitchType::equal_weights_with_mask;
        case 5:
            return DjiStudioStitchType::raw;
        default:
            return DjiStudioStitchType::dynamic_flow;
    }
}

DjiStudioDeviceType resolveDjiStudioDeviceType(
    std::string_view product_version) noexcept {
    if (product_version == "10.2.0") {
        return DjiStudioDeviceType::type_4;
    }
    if (product_version == "53.0.0") {
        return DjiStudioDeviceType::type_3;
    }
    // 00.1.0、10.1.0 和所有未知字符串均落到构造器的默认 DEVICE_TYPE 2。
    return DjiStudioDeviceType::type_2;
}

bool isDjiStudioParallelStitchingEnabled(
    std::int32_t stitch_type,
    std::string_view product_version,
    bool high_precision,
    bool enable_parallel_stitching,
    std::uint8_t parallel_stitching_mask) noexcept {
    if (!enable_parallel_stitching || high_precision) {
        return false;
    }

    const bool product_allowed = product_version == "10.1.0" ||
                                 product_version == "10.2.0" ||
                                 product_version == "00.1.0";
    if (!product_allowed) {
        return false;
    }

    switch (stitch_type) {
        case 0:
            return (parallel_stitching_mask & 0x01U) != 0U;
        case 3:
            return (parallel_stitching_mask & 0x02U) != 0U;
        default:
            return false;
    }
}

Result<DjiStudioSeamGeometry> calculateDjiStudioSeamGeometry(
    const DjiStudioSeamGeometryOptions& options) {
    const auto valid_ratio = [](float value) {
        return std::isfinite(value) && value > 0.0F;
    };
    if (!std::isfinite(options.half_size) || options.half_size <= 0.0 ||
        !valid_ratio(options.seam_overlap_ratio) ||
        !valid_ratio(options.high_precision_ratio) ||
        !valid_ratio(options.ai_crop_ratio_top) ||
        !valid_ratio(options.ai_crop_ratio_bottom) ||
        !valid_ratio(options.ai_inner_ratio)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "Studio seam 几何要求正的有限半幅尺寸与比例");
    }
    const double width_value = std::trunc(options.half_size * 2.0);
    if (width_value < 1.0 ||
        width_value > static_cast<double>(
            std::numeric_limits<std::int32_t>::max())) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "Studio seam 宽度超出产品 32 位尺寸范围");
    }

    const auto nearest_even = [](float value) -> Result<std::int32_t> {
        if (!std::isfinite(value) || value < 0.0F) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Studio seam 最近偶数舍入输入超出 32 位范围");
        }
        // 产品 helper 的指令顺序为：乘 0.5、frinta、结果自加、fcvtzs。
        // 因而它是“最近偶数尺寸，半偶数点远离零”，不是 ties-to-even。
        const float half = value * 0.5F;
        const float rounded = std::round(half);
        const float doubled = rounded + rounded;
        if (!std::isfinite(doubled) ||
            static_cast<double>(doubled) > static_cast<double>(
                std::numeric_limits<std::int32_t>::max())) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Studio seam 最近偶数舍入结果超出 32 位范围");
        }
        return static_cast<std::int32_t>(doubled);
    };
    const auto away_from_zero_f32 = [](float value) -> Result<std::int32_t> {
        if (!std::isfinite(value) || value < 0.0F) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Studio seam 向远离零方向舍入输入超出 32 位范围");
        }
        const float rounded = std::round(value);
        if (static_cast<double>(rounded) > static_cast<double>(
                std::numeric_limits<std::int32_t>::max())) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Studio seam 向远离零方向舍入结果超出 32 位范围");
        }
        return static_cast<std::int32_t>(rounded);
    };
    const auto away_from_zero_f64 = [](double value) -> Result<std::int32_t> {
        if (!std::isfinite(value) || value < 0.0) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Studio seam 双精度舍入输入超出 32 位范围");
        }
        const double rounded = std::round(value);
        if (rounded > static_cast<double>(
                          std::numeric_limits<std::int32_t>::max())) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Studio seam 双精度舍入结果超出 32 位范围");
        }
        return static_cast<std::int32_t>(rounded);
    };
    const auto floor_to_i32 = [](float value) -> Result<std::int32_t> {
        if (!std::isfinite(value) || value < 0.0F) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Studio seam 向下舍入输入超出 32 位范围");
        }
        const float floored = std::floor(value);
        if (static_cast<double>(floored) > static_cast<double>(
                std::numeric_limits<std::int32_t>::max())) {
            return Status::error(
                ErrorCode::out_of_bounds,
                "Studio seam 向下舍入结果超出 32 位范围");
        }
        return static_cast<std::int32_t>(floored);
    };

    DjiStudioSeamGeometry geometry;
    geometry.width = static_cast<std::size_t>(width_value);
    if (options.high_precision) {
        const float height_value = static_cast<float>(
            options.half_size *
            static_cast<double>(options.high_precision_ratio));
        auto height = nearest_even(height_value);
        if (!height || height.value() <= 0) {
            return height ? Status::error(
                                ErrorCode::invalid_argument,
                                "HighPrecision seam 高度舍入后为零")
                          : height.status();
        }
        geometry.extracted_height =
            static_cast<std::size_t>(height.value());
        geometry.core_height = geometry.extracted_height;
        return geometry;
    }

    if (options.stitch_type != 3 && options.stitch_type != 5) {
        const float doubled_ratio = options.seam_overlap_ratio * 2.0F;
        const float height_value = static_cast<float>(
            options.half_size * static_cast<double>(doubled_ratio));
        auto height = nearest_even(height_value);
        if (!height || height.value() <= 0) {
            return height ? Status::error(
                                ErrorCode::invalid_argument,
                                "普通 seam 高度舍入后为零")
                          : height.status();
        }
        geometry.extracted_height =
            static_cast<std::size_t>(height.value());
        geometry.core_height = geometry.extracted_height;
        return geometry;
    }

    geometry.uses_ai_wide_height = true;
    auto inner = away_from_zero_f64(
        options.half_size * static_cast<double>(options.ai_inner_ratio));
    if (!inner || inner.value() <= 0) {
        return inner ? Status::error(
                           ErrorCode::invalid_argument,
                           "AI seam inner 尺寸舍入后为零")
                     : inner.status();
    }
    const float crop_sum =
        options.ai_crop_ratio_top + options.ai_crop_ratio_bottom;
    auto wide0 = floor_to_i32(
        crop_sum * static_cast<float>(inner.value()));
    if (!wide0 || wide0.value() <= 0) {
        return wide0 ? Status::error(
                           ErrorCode::invalid_argument,
                           "AI seam Hwide 中间尺寸舍入后为零")
                     : wide0.status();
    }
    const float wide_ratio = static_cast<float>(
        static_cast<double>(wide0.value()) / options.half_size);
    const float wide_value = static_cast<float>(
        options.half_size * static_cast<double>(wide_ratio));
    auto wide = nearest_even(wide_value);
    if (!wide || wide.value() <= 0) {
        return wide ? Status::error(
                          ErrorCode::invalid_argument,
                          "AI seam Hwide 最终舍入后为零")
                    : wide.status();
    }
    geometry.extracted_height = static_cast<std::size_t>(wide.value());

    const double top_truncated = std::trunc(
        static_cast<double>(options.ai_crop_ratio_top));
    const double bottom_truncated = std::trunc(
        static_cast<double>(options.ai_crop_ratio_bottom));
    if (top_truncated < 1.0 || bottom_truncated < 1.0 ||
        top_truncated > static_cast<double>(
                            std::numeric_limits<std::int32_t>::max()) ||
        bottom_truncated > static_cast<double>(
                               std::numeric_limits<std::int32_t>::max())) {
        return Status::error(
            ErrorCode::invalid_argument,
            "AI seam 截断后的 top/bottom 必须是正的 32 位整数");
    }
    const std::int32_t top = static_cast<std::int32_t>(top_truncated);
    const std::int32_t bottom = static_cast<std::int32_t>(bottom_truncated);
    if (top > std::numeric_limits<std::int32_t>::max() - bottom) {
        return Status::error(
            ErrorCode::out_of_bounds,
            "AI seam 截断后的 top/bottom 之和超出 32 位范围");
    }
    const float factor =
        2.0F * static_cast<float>(std::min(top, bottom)) /
        static_cast<float>(top + bottom);
    auto core = away_from_zero_f32(
        static_cast<float>(wide.value()) * factor);
    if (!core || core.value() <= 0) {
        return core ? Status::error(
                          ErrorCode::invalid_argument,
                          "AI seam 内部 H 舍入后为零")
                    : core.status();
    }
    std::int32_t core_height = core.value();
    if (std::abs(factor - 1.0F) > 1.0e-6F) {
        core_height &= ~1;
    }
    if (core_height <= 0) {
        return Status::error(
            ErrorCode::invalid_argument,
            "AI seam 强制偶数后的内部 H 为零");
    }
    geometry.core_height = static_cast<std::size_t>(core_height);
    return geometry;
}

Result<DjiStudioSeamStitchResult>
stitchExtractedDjiSeamsWithDjiStudioDispatch(
    const ConstImageView& upper,
    const ConstImageView& lower,
    const DjiStudioStitchOptions& options,
    const DjiWarpedMaskBoundaries* static_boundaries) {
    DjiStudioSeamStitchResult result;
    result.resolved_type = resolveDjiStudioStitchType(options.stitch_type);
    result.device_type = resolveDjiStudioDeviceType(options.product_version);

    // 应用先检查独立 HighPrecision 标志，随后才查看 stitch_type。
    if (options.high_precision) {
        if (options.exposure_gains != nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "HighPrecision 产品入口不接收外部 exposure_gains，不能用普通"
                "增益场替代内部 AI 补偿");
        }
        const unsigned high_precision_backends =
            unsigned(options.high_precision_pipeline != nullptr) +
            unsigned(options.high_precision_host != nullptr) +
            unsigned(options.high_precision_compensation_host != nullptr);
        if (high_precision_backends > 1) {
            return Status::error(
                ErrorCode::invalid_argument,
                "HighPrecision 源码管线与旧 Host 必须唯一选择");
        }
        if (options.high_precision_pipeline != nullptr) {
            if (options.compensate) {
                return Status::error(
                    ErrorCode::unsupported,
                    "HighPrecision 源码管线的补偿分发尚未接通");
            }
            auto stitched = options.high_precision_pipeline->stitch(upper, lower);
            if (!stitched) return stitched.status();
            result.seam = std::move(stitched).value();
            result.used_high_precision = true;
            return result;
        }
        if (options.high_precision_compensation_host != nullptr) {
            DjiHighPrecisionCompensationHost& host =
                *options.high_precision_compensation_host;
            if (upper.format != PixelFormat::bgra8 ||
                lower.format != PixelFormat::bgra8) {
                return Status::error(
                    ErrorCode::unsupported,
                    "HighPrecision 补偿 seam 只接受物理字节顺序为 BGRA8 的两张"
                    "输入");
            }
            if (upper.width != lower.width || upper.height != lower.height) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "HighPrecision 补偿的两张 seam 输入尺寸必须完全相同");
            }
            // product 会在 Host 初始化时写入 setup 并决定 DEVICE_TYPE/补偿器。
            // 不能让按另一种素材产品初始化的 Host 接管本次严格分发。
            const std::uint64_t generation_before =
                host.configurationGeneration();
            const bool host_matches =
                host.state() == DjiHighPrecisionCompensationState::ready &&
                host.seamWidth() == upper.width &&
                host.seamHeight() == upper.height &&
                host.product() == options.product_version;
            const std::uint64_t generation_after =
                host.configurationGeneration();
            if (generation_before != generation_after) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "HighPrecision 补偿 Host 的初始化配置在分发检查期间改变");
            }
            if (!host_matches) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "HighPrecision 补偿 Host 未就绪，或其产品字符串、尺寸与本次 "
                    "Studio 分发不一致");
            }
            // Studio 主程序只调用三参数重载，底层 useLSC 固定为 NO；顶层
            // use_lsc 在该分支无论真假都不得改变产品调用。
            auto stitched = host.stitchAtConfigurationGeneration(
                {upper.data, upper.width, upper.height, upper.row_stride},
                {lower.data, lower.width, lower.height, lower.row_stride},
                generation_after,
                options.compensate,
                false);
            if (!stitched) {
                return stitched.status();
            }
            DjiHighPrecisionCompensationResult product =
                std::move(stitched).value();
            result.seam.width = product.blended.width;
            result.seam.height = product.blended.height;
            result.seam.row_stride = product.blended.row_stride;
            result.seam.format = PixelFormat::bgra8;
            result.seam.pixels = std::move(product.blended.pixels);
            result.used_high_precision = true;
            result.high_precision_compensated = product.compensated;
            result.high_precision_stitch_status = product.stitch_status;
            return result;
        }
        if (options.high_precision_host == nullptr) {
            return Status::error(
                ErrorCode::invalid_argument,
                "HighPrecision 分发需要调用方提供已初始化的产品 Host");
        }
        if (options.compensate) {
            return Status::error(
                ErrorCode::unsupported,
                "HighPrecision compensate=true 需要完整产品补偿 Host，不能用"
                "仅含 StepA/StepB 的旧 Host 替代");
        }
        auto stitched = stitchDjiHighPrecisionSeams(
            upper, lower, *options.high_precision_host);
        if (!stitched) {
            return stitched.status();
        }
        result.seam = std::move(stitched).value();
        result.used_high_precision = true;
        return result;
    }

    if (isDjiStudioParallelStitchingEnabled(
            options.stitch_type,
            options.product_version,
            options.high_precision,
            options.enable_parallel_stitching,
            options.parallel_stitching_mask)) {
        const char* backend = options.stitch_type == 3
            ? "PISFlowAi_Sep"
            : "PISFlowAB_Sep";
        if (options.stitch_type == 0 &&
            (options.product_version == "00.1.0" ||
             options.product_version == "10.1.0" ||
             options.product_version == "10.2.0")) {
            if (options.pis_flow_ab_sep_host == nullptr) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "Studio 并行 dynamic 分发需要已初始化的 PISFlowAB_Sep Host");
            }
            if (options.exposure_gains != nullptr) {
                return Status::error(
                    ErrorCode::unsupported,
                    "PISFlowAB_Sep 产品入口不接收外部 exposure_gains");
            }
            if (static_boundaries != nullptr) {
                return Status::error(
                    ErrorCode::unsupported,
                    "PISFlowAB_Sep 使用产品上下文中的 mask，不能注入非并行"
                    "路径的静态边界");
            }
            DjiPisFlowAbSepHost& host = *options.pis_flow_ab_sep_host;
            const std::uint64_t generation_before =
                host.configurationGeneration();
            const bool host_matches =
                host.state() == DjiPisFlowAbSepState::ready &&
                host.seamWidth() == upper.width &&
                host.seamHeight() == upper.height &&
                host.pixelFormat() == upper.format &&
                host.productVersion() == options.product_version &&
                host.sunGlareLowLevel() == options.sun_glare_low_level &&
                host.lowLevelColorAdjust() == options.low_level_color_adjust &&
                host.lowLevelColorBlend() == options.low_level_color_blend;
            const std::uint64_t generation_after =
                host.configurationGeneration();
            if (generation_before != generation_after) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "PISFlowAB_Sep Host 的初始化配置在分发检查期间改变");
            }
            if (!host_matches) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "PISFlowAB_Sep Host 未就绪，或其产品、尺寸、格式、low-level "
                    "初始化属性与本次 Studio 分发不一致");
            }
            DjiPisFlowAbSepFrameOptions frame;
            frame.enable_sun_glare = options.enable_sun_glare;
            frame.sun_glare_gamma = options.sun_glare_gamma;
            frame.compensate = options.compensate;
            frame.use_lsc = options.use_lsc;
            auto stitched = host.stitchAtConfigurationGeneration(
                upper, lower, generation_after, frame);
            if (!stitched) {
                return stitched.status();
            }
            DjiPisFlowAbSepResult parallel = std::move(stitched).value();
            result.seam = std::move(parallel.blended);
            result.sun_glare_gamma = std::move(parallel.sun_glare_gamma);
            result.used_parallel_stitching = true;
            result.parallel_stitch_status = parallel.stitch_status;
            result.used_nn_color_adjustment =
                options.compensate &&
                result.device_type == DjiStudioDeviceType::type_4 &&
                options.low_level_color_adjust;
            return result;
        }
        if (options.stitch_type == 3 &&
            (options.product_version == "00.1.0" ||
             options.product_version == "10.1.0" ||
             options.product_version == "10.2.0")) {
            if (options.pis_flow_ai_sep_host == nullptr) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "Studio 并行 AI 分发需要已初始化的 PISFlowAi_Sep Host");
            }
            if (options.exposure_gains != nullptr) {
                return Status::error(
                    ErrorCode::unsupported,
                    "PISFlowAi_Sep 产品入口不接收外部 exposure_gains");
            }
            if (static_boundaries != nullptr) {
                return Status::error(
                    ErrorCode::unsupported,
                    "PISFlowAi_Sep 使用产品上下文中的 mask，不能注入非并行"
                    "路径的静态边界");
            }
            DjiPisFlowAiSepHost& host = *options.pis_flow_ai_sep_host;
            const float crop_top = options.ai_flow.seam_crop_ratio_top;
            const float crop_bottom = options.ai_flow.seam_crop_ratio_bottom;
            const std::uint64_t generation_before =
                host.configurationGeneration();
            const bool host_matches =
                host.state() == DjiPisFlowAiSepState::ready &&
                host.seamWidth() == upper.width &&
                host.seamHeightWide() == upper.height &&
                host.pixelFormat() == upper.format &&
                host.productVersion() == options.product_version &&
                host.cropRatioTop() == crop_top &&
                host.cropRatioBottom() == crop_bottom &&
                host.formalUseDInfer() == options.ai_sep_use_dinfer &&
                host.sunGlareLowLevel() == options.sun_glare_low_level &&
                host.lowLevelColorAdjust() ==
                    options.low_level_color_adjust &&
                host.lowLevelColorBlend() == options.low_level_color_blend;
            const std::uint64_t generation_after =
                host.configurationGeneration();
            if (generation_before != generation_after) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "PISFlowAi_Sep Host 的初始化配置在分发检查期间改变");
            }
            if (!host_matches) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "PISFlowAi_Sep Host 未就绪，或其产品、wide/core 几何、"
                    "crop ratio、格式、dInfer/low-level 初始化属性与本次 "
                    "Studio 分发不一致");
            }
            DjiPisFlowAiSepFrameOptions frame;
            frame.enable_sun_glare = options.enable_sun_glare;
            frame.sun_glare_gamma = options.pis_flow_ai_sep_gamma;
            frame.compensate = options.compensate;
            frame.use_lsc = options.use_lsc;
            auto stitched = host.stitchAtConfigurationGeneration(
                upper, lower, generation_after, frame);
            if (!stitched) {
                return stitched.status();
            }
            DjiPisFlowAiSepResult parallel = std::move(stitched).value();
            result.seam = std::move(parallel.blended);
            if (parallel.sun_glare_gamma) {
                result.ai_sep_gamma =
                    std::move(*parallel.sun_glare_gamma);
                result.has_ai_sep_gamma = true;
            }
            result.ai_sep_internal_flow =
                std::move(parallel.internal_flow);
            result.ai_sep_warped_boundaries =
                std::move(parallel.warped_boundaries);
            result.ai_sep_blend_seam_y =
                std::move(parallel.blend_seam_y);
            result.has_ai_sep_replay_geometry =
                parallel.has_replay_geometry;
            result.ai_sep_compensation_replay =
                std::move(parallel.compensation_replay);
            result.has_ai_sep_compensated_replay =
                parallel.has_compensated_replay;
            result.ai_sep_cylinder_cpst =
                std::move(parallel.cylinder_cpst);
            result.has_ai_sep_cylinder_cpst =
                parallel.has_cylinder_cpst;
            result.used_parallel_stitching = true;
            result.parallel_stitch_status = parallel.stitch_status;
            result.used_nn_color_adjustment =
                options.compensate &&
                result.device_type == DjiStudioDeviceType::type_4 &&
                options.low_level_color_adjust;
            return result;
        }
        return Status::error(
            ErrorCode::unsupported,
            std::string("Studio 并行分发已选择 ") + backend +
                " 两阶段后端；该后端尚无对应的版本锁定 Host，不能静默改走"
                "其他实现");
    }

    const auto run_traditional_product_host = [&result,
                                                &options,
                                                &upper,
                                                &lower,
                                                static_boundaries](
        DjiTraditionalCompensationBackend backend,
        float crop_ratio_top,
        float crop_ratio_bottom,
        bool update_dynamic_boundaries) -> Status {
        if (options.traditional_compensation_host == nullptr) {
            return Status::error(
                ErrorCode::invalid_argument,
                "该 traditional 补偿组合需要已初始化的完整产品 Host");
        }
        if (options.exposure_gains != nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "traditional 产品 selector 不接收外部 exposure_gains");
        }
        if (static_boundaries != nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "traditional 产品 selector 使用内部 mask/边界，不能注入 portable "
                "static_boundaries");
        }

        std::size_t expected_core_height = upper.height;
        std::size_t expected_output_height = upper.height;
        if (backend == DjiTraditionalCompensationBackend::ai_flow) {
            auto geometry = calculateDjiAiRuntimeSeamGeometry(
                upper.height, crop_ratio_top, crop_ratio_bottom);
            if (!geometry) {
                return geometry.status();
            }
            expected_core_height = geometry.value().core_height;
            expected_output_height = geometry.value().output_height;
        }

        DjiTraditionalCompensationHost& host =
            *options.traditional_compensation_host;
        const std::uint64_t generation_before =
            host.configurationGeneration();
        const bool host_matches =
            host.state() == DjiTraditionalCompensationState::ready &&
            host.backend() == backend &&
            host.seamWidth() == upper.width &&
            host.seamHeightWide() == upper.height &&
            host.coreSeamHeight() == expected_core_height &&
            host.outputSeamHeight() == expected_output_height &&
            host.pixelFormat() == upper.format &&
            host.productVersion() == options.product_version &&
            host.cropRatioTop() == crop_ratio_top &&
            host.cropRatioBottom() == crop_ratio_bottom &&
            host.sunGlareLowLevel() == options.sun_glare_low_level &&
            host.lowLevelColorAdjust() == options.low_level_color_adjust &&
            host.lowLevelColorBlend() == options.low_level_color_blend;
        const std::uint64_t generation_after =
            host.configurationGeneration();
        if (generation_before != generation_after) {
            return Status::error(
                ErrorCode::invalid_argument,
                "traditional Host 的初始化配置在分发检查期间改变");
        }
        if (!host_matches) {
            return Status::error(
                ErrorCode::invalid_argument,
                "traditional Host 未就绪，或其 backend、产品、wide/core/output "
                "几何、crop ratio、格式及 low-level 初始化属性与本次分发不一致");
        }

        DjiTraditionalCompensationFrameOptions frame;
        frame.update_dynamic_boundaries = update_dynamic_boundaries;
        frame.compensate = options.compensate;
        frame.use_lsc = options.use_lsc;
        if (backend == DjiTraditionalCompensationBackend::dynamic_flow) {
            frame.enable_sun_glare = options.enable_sun_glare;
            frame.sun_glare_gamma = options.sun_glare_gamma;
        }
        auto stitched = host.stitchAtConfigurationGeneration(
            upper, lower, generation_after, frame);
        if (!stitched) {
            return stitched.status();
        }
        DjiTraditionalCompensationResult product =
            std::move(stitched).value();
        result.seam = std::move(product.blended);
        result.sun_glare_gamma = std::move(product.sun_glare_gamma);
        result.used_traditional_product_host = true;
        result.used_product_compensator = product.used_product_compensator;
        result.traditional_stitch_status = product.stitch_status;
        result.used_nn_color_adjustment =
            product.used_nn_color_adjustment;
        return Status::success();
    };

    if (result.resolved_type == DjiStudioStitchType::dynamic_flow) {
        const bool use_nn_color =
            options.compensate &&
            result.device_type == DjiStudioDeviceType::type_4 &&
            options.low_level_color_adjust;
        // 只要 compensate=true，产品都会进入完整 compensateWarpedSeams 或
        // NNColor selector；useLSC=false 也仍包含产品统计、Metal apply 和专用
        // blend。portable gain/NNColor 只保留给底层兼容 API，严格 seam 分派器
        // 不能把它静默标成产品 selector。
        const bool requires_product_host = options.compensate;
        if (options.traditional_compensation_host != nullptr ||
            requires_product_host) {
            Status product_status = run_traditional_product_host(
                DjiTraditionalCompensationBackend::dynamic_flow,
                1.0F,
                1.0F,
                options.flow.update_dynamic_boundaries);
            if (!product_status) {
                return product_status;
            }
            return result;
        }
        if (use_nn_color && options.exposure_gains != nullptr) {
            return Status::error(
                ErrorCode::invalid_argument,
                "DEVICE_TYPE 4 的 NNColor 分支会跳过普通增益补偿，不能同时"
                "注入 exposure_gains");
        }
        DjiFlowStitchOptions flow = options.flow;
        // MLT method=0 的构造分支由 product type 固定该值：2/4 用 1，
        // 53.0.0 的 type 3 用 2；不是由 seam 尺寸或调用方默认值决定。
        flow.flow.coarsest_scale =
            result.device_type == DjiStudioDeviceType::type_3 ? 2 : 1;
        flow.enable_sun_glare = options.enable_sun_glare;
        flow.sun_glare_gamma = options.sun_glare_gamma;
        flow.sun_glare_low_level = options.sun_glare_low_level;
        flow.sun_glare_device_type =
            static_cast<std::int32_t>(result.device_type);
        if (use_nn_color) {
            flow.blend.mode = options.low_level_color_blend
                ? BlendMode::novel_linear_ai_color
                : BlendMode::multiband_ai_color;
            flow.compensated_coverage_without_exposure_gains = true;
        } else {
            flow.blend.mode = options.low_level_color_blend
                ? BlendMode::novel_linear
                : BlendMode::multiband_low_high;
        }
        if (options.compensate && !use_nn_color) {
            flow.compensate = true;
            flow.exposure = options.exposure;
        }
        if (options.exposure_gains != nullptr) {
            flow.exposure_gains = options.exposure_gains;
        }
        auto stitched = stitchDjiSeamsWithDjiPisFlow(
            upper, lower, flow, static_boundaries);
        if (!stitched) {
            return stitched.status();
        }
        DjiFlowSeamStitchResult flow_result = std::move(stitched).value();
        result.seam = std::move(flow_result.seam);
        result.sun_glare_gamma = std::move(flow_result.sun_glare_gamma);
        result.used_nn_color_adjustment = use_nn_color;
        return result;
    }

    if (result.resolved_type == DjiStudioStitchType::ai_flow) {
        if (static_boundaries != nullptr) {
            return Status::error(
                ErrorCode::unsupported,
                "AI selector 每帧刷新产品内部边界，不能注入 dynamic portable "
                "static_boundaries");
        }
        if (result.device_type == DjiStudioDeviceType::type_3) {
            if (options.ai_ab_host == nullptr) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "53.0.0 的 AI 分发需要已初始化的版本锁定 PISFlowAiAB Host");
            }
            const float crop_top = options.ai_flow.seam_crop_ratio_top;
            const float crop_bottom = options.ai_flow.seam_crop_ratio_bottom;
            DjiPisFlowAiAbHost& host = *options.ai_ab_host;
            const std::uint64_t generation_before =
                host.configurationGeneration();
            const bool host_matches =
                host.state() == DjiPisFlowAiAbState::ready &&
                host.seamWidth() == upper.width &&
                host.seamHeight() == upper.height &&
                host.cropRatioTop() == crop_top &&
                host.cropRatioBottom() == crop_bottom &&
                host.sunGlareLowLevel() == options.sun_glare_low_level;
            const std::uint64_t generation_after =
                host.configurationGeneration();
            if (generation_before != generation_after) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "PISFlowAiAB Host 的初始化配置在分发检查期间改变");
            }
            if (!host_matches) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "PISFlowAiAB Host 未就绪，或其尺寸、crop ratio、SunGlare "
                    "档位与本次 DJI Studio 分发不一致");
            }
            // 该 selector 的 isCompensate 参数在 PISFlowAiAB 分支不读取；
            // exposure_gains 也不能插入产品内部旋转/AIAB/Shrink 链，故按产品忽略。
            auto stitched = host.stitchAtConfigurationGeneration(
                upper,
                lower,
                generation_after,
                options.enable_sun_glare,
                options.ai_ab_gamma);
            if (!stitched) {
                return stitched.status();
            }
            DjiPisFlowAiAbResult ai_ab = std::move(stitched).value();
            result.seam = std::move(ai_ab.blended);
            result.ai_ab_gamma = std::move(ai_ab.gamma);
            result.has_ai_ab_gamma = ai_ab.has_gamma;
            result.ai_ab_internal_flow = std::move(ai_ab.internal_flow);
            result.has_ai_ab_internal_flow = ai_ab.has_internal_flow;
            result.ai_ab_stitch_status = ai_ab.stitch_status;
            return result;
        }
        // DEVICE_TYPE 2/4 进入普通 PISFlowAi，其函数签名不接收 SG/gamma；
        // 因此 enable_sun_glare 在该产品分支没有可观察作用。
        // 普通 portable PISFlowAi 只有 MNN 数值误差级 oracle，不是产品 runtime
        // 的逐位替身。严格 Studio dispatcher 的非并行分支因此无条件要求完整
        // selector Host；研究/便携实现只从 stitchDjiSeamsWithDjiPisFlowAi
        // 直接入口开放。
        Status product_status = run_traditional_product_host(
            DjiTraditionalCompensationBackend::ai_flow,
            options.ai_flow.seam_crop_ratio_top,
            options.ai_flow.seam_crop_ratio_bottom,
            true);
        if (!product_status) {
            return product_status;
        }
        return result;
    }

    DjiSimpleStitchOptions simple;
    simple.blend = options.simple_blend;
    simple.exposure = options.exposure;
    switch (result.resolved_type) {
        case DjiStudioStitchType::simple:
            simple.blend.mode = BlendMode::novel_linear;
            simple.enable_sun_glare = options.enable_sun_glare;
            simple.sun_glare_gamma = options.sun_glare_gamma;
            simple.sun_glare_device_type =
                static_cast<std::int32_t>(result.device_type);
            simple.compensate = options.compensate;
            simple.exposure_gains = options.exposure_gains;
            break;
        case DjiStudioStitchType::equal_weights:
            // 产品 equal selector 只有两张纹理参数，不接收补偿或 SG。
            simple.run_sun_glare_host = false;
            simple.blend.mode = BlendMode::equal_weights;
            break;
        case DjiStudioStitchType::equal_weights_with_mask:
            simple.run_sun_glare_host = false;
            simple.blend.mode = BlendMode::equal_weights_with_mask;
            break;
        case DjiStudioStitchType::dynamic_flow:
        case DjiStudioStitchType::ai_flow:
        case DjiStudioStitchType::raw:
            return Status::error(
                ErrorCode::invalid_format,
                "Studio seam 分发进入了不可能的简单路径状态");
    }
    auto stitched = stitchDjiSimpleSeams(upper, lower, simple);
    if (!stitched) {
        return stitched.status();
    }
    DjiSimpleSeamStitchResult simple_result = std::move(stitched).value();
    result.seam = std::move(simple_result.seam);
    result.sun_glare_gamma = std::move(simple_result.sun_glare_gamma);
    return result;
}

Result<DjiStudioStitchResult> stitchDualFisheyeWithDjiStudioDispatch(
    const ConstImageView& master,
    const ConstImageView& slave,
    const PanoramaCalibration& calibration,
    const RemapOptions& remap_options,
    const ViewHoldOptions& view_hold,
    const DjiStudioStitchOptions& options) {
    if (options.high_precision) {
        return Status::error(
            ErrorCode::unsupported,
            "HighPrecision seam 内核已有精确 Host，但整图便捷入口缺少产品的 "
            "CSV/EIS PanoRectPass，不能以中央裁剪替代");
    }
    const DjiStudioStitchType resolved =
        resolveDjiStudioWholeImageStitchType(options.stitch_type);
    if (resolved == DjiStudioStitchType::raw) {
        return Status::error(
            ErrorCode::unsupported,
            "stitch_type=5 需要产品 RawStitcher 的四张 seam；双鱼眼便捷入口"
            "不能用两视图 simple 或 dynamic 路径替代");
    }
    if (options.traditional_compensation_host != nullptr &&
        (resolved == DjiStudioStitchType::dynamic_flow ||
         resolved == DjiStudioStitchType::ai_flow)) {
        return Status::error(
            ErrorCode::unsupported,
            "traditional 完整 selector Host 只接收产品已提取 seam；整图便捷"
            "入口缺少 CSV/EIS PanoRectPass 与 PanoSpherePass，不能把中央裁剪"
            "送入 Host 后宣称产品整图行为");
    }
    DjiStudioStitchResult result;
    result.resolved_type = resolved;
    const DjiStudioDeviceType device_type =
        resolveDjiStudioDeviceType(options.product_version);

    if (isDjiStudioParallelStitchingEnabled(
            options.stitch_type,
            options.product_version,
            options.high_precision,
            options.enable_parallel_stitching,
            options.parallel_stitching_mask)) {
        const char* backend = options.stitch_type == 3
            ? "PISFlowAi_Sep"
            : "PISFlowAB_Sep";
        return Status::error(
            ErrorCode::unsupported,
            std::string("Studio 并行分发已选择 ") + backend +
                "，但整图便捷入口既没有该版本锁定 Host，也没有产品的"
                "PanoRectPass/PanoSpherePass；不能改走非并行近似链");
    }

    if (resolved == DjiStudioStitchType::ai_flow &&
        device_type == DjiStudioDeviceType::type_3) {
        return Status::error(
            ErrorCode::unsupported,
            "53.0.0 的 PISFlowAiAB seam Host 已接入，但整图便捷入口缺少"
            "产品 CSV/EIS PanoRectPass 与 PanoSpherePass，不能用普通 "
            "PISFlowAi 或中央裁剪冒充产品结果");
    }

    if (!options.allow_approximate_pano_passes) {
        return Status::error(
            ErrorCode::unsupported,
            "整图便捷入口缺少 DJI Studio 的 CSV/EIS/mask PanoRectPass 与 "
            "PanoSpherePass；严格模式默认拒绝。若只需便携中央裁剪近似，须显式"
            "设置 allow_approximate_pano_passes=true");
    }

    if (resolved == DjiStudioStitchType::dynamic_flow) {
        const bool use_nn_color =
            options.compensate &&
            device_type == DjiStudioDeviceType::type_4 &&
            options.low_level_color_adjust;
        if (options.compensate && !use_nn_color &&
            (options.use_lsc || options.low_level_color_adjust)) {
            return Status::error(
                ErrorCode::unsupported,
                "整图便捷入口无法接入 traditional 产品 Compensator 的 useLSC/"
                "color-adjust apply 路由；请在产品已提取 seam 上使用完整 Host");
        }
        if (use_nn_color && options.exposure_gains != nullptr) {
            return Status::error(
                ErrorCode::invalid_argument,
                "DEVICE_TYPE 4 的 NNColor 分支会跳过普通增益补偿，不能同时"
                "注入 exposure_gains");
        }
        DjiFlowStitchOptions flow = options.flow;
        flow.flow.coarsest_scale =
            device_type == DjiStudioDeviceType::type_3 ? 2 : 1;
        flow.enable_sun_glare = options.enable_sun_glare;
        flow.sun_glare_gamma = options.sun_glare_gamma;
        flow.sun_glare_low_level = options.sun_glare_low_level;
        flow.sun_glare_device_type =
            static_cast<std::int32_t>(device_type);
        if (use_nn_color) {
            flow.blend.mode = options.low_level_color_blend
                ? BlendMode::novel_linear_ai_color
                : BlendMode::multiband_ai_color;
            flow.compensated_coverage_without_exposure_gains = true;
        } else {
            flow.blend.mode = options.low_level_color_blend
                ? BlendMode::novel_linear
                : BlendMode::multiband_low_high;
        }
        if (options.compensate && !use_nn_color) {
            flow.compensate = true;
            flow.exposure = options.exposure;
        }
        if (options.exposure_gains != nullptr) {
            flow.exposure_gains = options.exposure_gains;
        }
        auto stitched = stitchDualFisheyeWithDjiPisFlow(
            master, slave, calibration, remap_options, view_hold, flow);
        if (!stitched) {
            return stitched.status();
        }
        DjiFlowStitchResult flow_result = std::move(stitched).value();
        result.panorama = std::move(flow_result.panorama);
        result.sun_glare_gamma = std::move(flow_result.sun_glare_gamma);
        result.used_nn_color_adjustment = use_nn_color;
        return result;
    }

    if (resolved == DjiStudioStitchType::ai_flow) {
        DjiAiFlowStitchOptions ai = options.ai_flow;
        // DEVICE_TYPE 2/4 的 ordinary AI 签名不接收 SG；该标志无可观察作用。
        const bool use_nn_color =
            options.compensate &&
            device_type == DjiStudioDeviceType::type_4 &&
            options.low_level_color_adjust;
        if (options.use_lsc && options.compensate && !use_nn_color) {
            return Status::error(
                ErrorCode::unsupported,
                "整图便捷入口无法接入 ordinary AI 产品 Compensator 的 useLSC；"
                "请在产品已提取 seam 上使用完整 Host");
        }
        if (use_nn_color && options.exposure_gains != nullptr) {
            return Status::error(
                ErrorCode::invalid_argument,
                "DEVICE_TYPE 4 的 AI NNColor 分支会跳过普通增益补偿，不能同时"
                "注入 exposure_gains");
        }
        ai.blend.mode = use_nn_color ? BlendMode::seam_linear_ai_color
                                     : BlendMode::seam_linear;
        ai.compensated_coverage_without_exposure_gains = use_nn_color;
        if (options.compensate && !use_nn_color) {
            ai.compensate = true;
            ai.exposure = options.exposure;
        }
        if (options.exposure_gains != nullptr) {
            ai.exposure_gains = options.exposure_gains;
        }
        auto stitched = stitchDualFisheyeWithDjiPisFlowAi(
            master, slave, calibration, remap_options, view_hold, ai);
        if (!stitched) {
            return stitched.status();
        }
        result.panorama = std::move(stitched).value().panorama;
        result.used_nn_color_adjustment = use_nn_color;
        return result;
    }

    DjiSimpleStitchOptions simple;
    simple.blend = options.simple_blend;
    simple.exposure = options.exposure;
    switch (resolved) {
        case DjiStudioStitchType::simple:
            simple.blend.mode = BlendMode::novel_linear;
            simple.enable_sun_glare = options.enable_sun_glare;
            simple.sun_glare_gamma = options.sun_glare_gamma;
            simple.sun_glare_device_type =
                static_cast<std::int32_t>(device_type);
            simple.compensate = options.compensate;
            simple.exposure_gains = options.exposure_gains;
            break;
        case DjiStudioStitchType::equal_weights:
            // 产品 selector 只接收两张纹理，完全忽略补偿与 SG。
            simple.run_sun_glare_host = false;
            simple.blend.mode = BlendMode::equal_weights;
            break;
        case DjiStudioStitchType::equal_weights_with_mask:
            simple.run_sun_glare_host = false;
            simple.blend.mode = BlendMode::equal_weights_with_mask;
            break;
        case DjiStudioStitchType::dynamic_flow:
        case DjiStudioStitchType::ai_flow:
        case DjiStudioStitchType::raw:
            return Status::error(
                ErrorCode::invalid_format,
                "Studio 拼接分发进入了不可能的简单路径状态");
    }
    auto stitched = stitchDualFisheyeSimpleDji(
        master, slave, calibration, remap_options, view_hold, simple);
    if (!stitched) {
        return stitched.status();
    }
    DjiSimpleStitchResult simple_result = std::move(stitched).value();
    result.panorama = std::move(simple_result.panorama);
    result.sun_glare_gamma = std::move(simple_result.sun_glare_gamma);
    return result;
}

Result<ViewHoldOptions> makeDngViewHold(
    const DngMetadata& current_frame,
    const Quaternion& reference_imu_to_world) {
    if (!current_frame.calibration) {
        return Status::error(ErrorCode::invalid_format,
                             "DNG has no DJI panorama calibration");
    }
    if (!current_frame.attitude || current_frame.attitude->imu_to_world.empty()) {
        return Status::error(ErrorCode::invalid_format,
                             "DNG has no DJI device-attitude samples");
    }
    if (!finiteQuaternion(reference_imu_to_world)) {
        return Status::error(ErrorCode::invalid_argument,
                             "reference IMU attitude is not a valid quaternion");
    }

    const FactoryLensCalibration& master = current_frame.calibration->master;
    const Quaternion panorama_to_raw = djiExtrinsicQuaternion(
        master.pitch, master.yaw, master.roll);
    if (!finiteQuaternion(master.camera_imu_extrinsic)) {
        return Status::error(ErrorCode::invalid_format,
                             "master camera-to-IMU extrinsic quaternion is invalid");
    }

    ViewHoldOptions output;
    output.enabled = true;
    output.reference_imu_to_world = normalized(reference_imu_to_world);
    output.current_imu_to_world = current_frame.attitude->imu_to_world;
    output.panorama_to_imu = normalized(
        multiply(master.camera_imu_extrinsic, panorama_to_raw));
    output.reverse_scan = current_frame.xmp.sensor_direction &&
                          *current_frame.xmp.sensor_direction < 0;
    return output;
}

Result<ViewHoldOptions> makeVideoViewHold(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const PanoramaCalibration& calibration,
    const Quaternion& reference_imu_to_world) {
    const TimedVideoAttitude* attitude = current_frame.preferredAttitude();
    if (attitude == nullptr || attitude->imu_to_world.empty()) {
        return Status::error(ErrorCode::invalid_format,
                             "video frame has no fused DJI IMU attitude samples");
    }
    if (!finiteQuaternion(reference_imu_to_world)) {
        return Status::error(ErrorCode::invalid_argument,
                             "reference IMU attitude is not a valid quaternion");
    }
    for (const Quaternion& quaternion : attitude->imu_to_world) {
        if (!finiteQuaternion(quaternion)) {
            return Status::error(ErrorCode::invalid_format,
                                 "video IMU stream contains an invalid quaternion");
        }
    }

    const FactoryLensCalibration& master = calibration.master;
    if (!finiteQuaternion(master.camera_imu_extrinsic)) {
        return Status::error(ErrorCode::invalid_format,
                             "master camera-to-IMU extrinsic quaternion is invalid");
    }
    const Quaternion panorama_to_raw = djiExtrinsicQuaternion(
        master.pitch, master.yaw, master.roll);

    ViewHoldOptions output;
    output.enabled = true;
    output.reference_imu_to_world = normalized(reference_imu_to_world);
    output.current_imu_to_world = attitude->imu_to_world;
    output.panorama_to_imu = normalized(
        multiply(master.camera_imu_extrinsic, panorama_to_raw));
    output.reverse_scan = metadata.sensor_direction &&
                          *metadata.sensor_direction < 0;
    return output;
}

Result<Quaternion> djiVideoPanoramaToImu(
    const DjiVideoMetadata& metadata) {
    if (!metadata.calibration) {
        return Status::error(
            ErrorCode::invalid_format,
            "视频 ProductMeta 缺少 OQ101 PanoDewarpParams 静态标定");
    }
    const FactoryLensCalibration& master = metadata.calibration->master;
    if (!finiteQuaternion(master.camera_imu_extrinsic) ||
        !std::isfinite(master.pitch) || !std::isfinite(master.yaw) ||
        !std::isfinite(master.roll)) {
        return Status::error(
            ErrorCode::invalid_format,
            "视频 master Innate 的相机到 IMU 外参或欧拉角无效");
    }
    const Quaternion panorama_to_raw = djiExtrinsicQuaternion(
        master.pitch, master.yaw, master.roll);
    return normalized(multiply(master.camera_imu_extrinsic,
                               panorama_to_raw));
}

Result<ViewHoldOptions> makeVideoViewHold(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const Quaternion& reference_imu_to_world) {
    if (!metadata.calibration) {
        return Status::error(
            ErrorCode::invalid_format,
            "视频 ViewHold 需要 ProductMeta 内嵌的 OQ101 静态标定");
    }
    return makeVideoViewHold(metadata, current_frame, *metadata.calibration,
                             reference_imu_to_world);
}

Result<ViewHoldOptions> makeVideoViewHold(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const PanoramaCalibration& calibration,
    const Quaternion& reference_imu_to_world,
    const VideoSliceTiming& timing,
    const VideoImuFrame* previous_frame,
    const VideoImuFrame* next_frame) {
    auto sampled = sampleVideoSliceAttitudes(
        metadata, current_frame, timing, previous_frame, next_frame);
    if (!sampled) {
        return sampled.status();
    }
    auto output = makeVideoViewHold(metadata, current_frame, calibration,
                                    reference_imu_to_world);
    if (!output) {
        return output.status();
    }
    output.value().current_imu_to_world = std::move(sampled.value());
    output.value().sample_layout = ViewHoldSampleLayout::slice_centers;
    return std::move(output.value());
}

Result<ViewHoldOptions> makeVideoViewHold(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const Quaternion& reference_imu_to_world,
    const VideoSliceTiming& timing,
    const VideoImuFrame* previous_frame,
    const VideoImuFrame* next_frame) {
    if (!metadata.calibration) {
        return Status::error(
            ErrorCode::invalid_format,
            "视频滚动快门 ViewHold 需要 OQ101 内嵌静态标定");
    }
    return makeVideoViewHold(metadata, current_frame, *metadata.calibration,
                             reference_imu_to_world, timing,
                             previous_frame, next_frame);
}

Result<ViewHoldOptions> makeVideoViewHoldFromPanoramaToImu(
    const DjiVideoMetadata& metadata,
    const VideoImuFrame& current_frame,
    const Quaternion& reference_imu_to_world,
    const Quaternion& panorama_to_imu,
    const VideoSliceTiming& timing,
    const VideoImuFrame* previous_frame,
    const VideoImuFrame* next_frame) {
    if (!finiteQuaternion(reference_imu_to_world) ||
        !finiteQuaternion(panorama_to_imu)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "静态 remap ViewHold 需要有效的参考姿态和 panorama_to_imu");
    }
    auto sampled = sampleVideoSliceAttitudes(
        metadata, current_frame, timing, previous_frame, next_frame);
    if (!sampled) {
        return sampled.status();
    }

    ViewHoldOptions output;
    output.enabled = true;
    output.reference_imu_to_world = normalized(reference_imu_to_world);
    output.current_imu_to_world = std::move(sampled).value();
    output.panorama_to_imu = normalized(panorama_to_imu);
    output.reverse_scan = metadata.sensor_direction &&
                          *metadata.sensor_direction < 0;
    output.sample_layout = ViewHoldSampleLayout::slice_centers;
    return output;
}

}  // namespace panostitchkit
