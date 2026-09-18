// 传统 PISFlowAB 路径的去眩光。逐位复刻，按机械变换搬运。

#include "pano/recipes/studio1211/ab_sun_glare.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "optical_flow_image.hpp"
#include "pano/platforms/host/parallel_for.hpp"

namespace pano::recipes::studio1211 {
namespace {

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

platforms::host::ImageSpan toSpan(const View& view) noexcept {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(view.width);
    descriptor.height = static_cast<std::uint32_t>(view.height);
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = view.format;
    descriptor.hasAlpha = hasAlpha(view.format);
    return platforms::host::ImageSpan{view.data, view.row_stride, descriptor};
}

Result<View> toView(const platforms::host::ImageSpan& span) {
    if (Status status = span.validate(); !status) {
        return std::move(status).error();
    }
    return View{span.data, span.descriptor.width, span.descriptor.height,
                span.rowStride, span.descriptor.channels};
}

}  // namespace
}  // namespace pano::recipes::studio1211


namespace pano::recipes::studio1211 {
namespace {

constexpr std::size_t kBaseFlowHeight = 15;

// gaussianBlur_Sigma1_5_RenderShader 中写死的 binary16 系数；总和故意不是 1。
constexpr std::array<std::array<float, 5>, 5> kGaussianKernel{{
    {{0.0144195556640625F, 0.0280914306640625F, 0.035064697265625F,
      0.0280914306640625F, 0.0144195556640625F}},
    {{0.0280914306640625F, 0.0546875F, 0.06829833984375F,
      0.0546875F, 0.0280914306640625F}},
    {{0.035064697265625F, 0.06829833984375F, 0.0853271484375F,
      0.06829833984375F, 0.035064697265625F}},
    {{0.0280914306640625F, 0.0546875F, 0.06829833984375F,
      0.0546875F, 0.0280914306640625F}},
    {{0.0144195556640625F, 0.0280914306640625F, 0.035064697265625F,
      0.0280914306640625F, 0.0144195556640625F}},
}};

std::uint16_t floatToHalfBits(float value) noexcept {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    const std::uint32_t mantissa = bits & 0x7fffffU;
    if (exponent == 0xffU) {
        return static_cast<std::uint16_t>(
            sign | (mantissa == 0U ? 0x7c00U : 0x7e00U));
    }

    int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00U);
    }
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        const std::uint32_t significand = mantissa | 0x800000U;
        const unsigned shift = static_cast<unsigned>(14 - half_exponent);
        std::uint32_t rounded = significand >> shift;
        const std::uint32_t remainder =
            significand & ((1U << shift) - 1U);
        const std::uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway ||
            (remainder == halfway && (rounded & 1U) != 0U)) {
            ++rounded;
        }
        return static_cast<std::uint16_t>(sign | rounded);
    }

    std::uint32_t rounded_mantissa = mantissa >> 13U;
    const std::uint32_t remainder = mantissa & 0x1fffU;
    if (remainder > 0x1000U ||
        (remainder == 0x1000U && (rounded_mantissa & 1U) != 0U)) {
        ++rounded_mantissa;
        if (rounded_mantissa == 0x400U) {
            rounded_mantissa = 0U;
            ++half_exponent;
            if (half_exponent >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7c00U);
            }
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(half_exponent) << 10U) |
        rounded_mantissa);
}

float halfBitsToFloat(std::uint16_t value) noexcept {
    const std::uint32_t sign =
        static_cast<std::uint32_t>(value & 0x8000U) << 16U;
    std::uint32_t exponent = (value >> 10U) & 0x1fU;
    std::uint32_t mantissa = value & 0x3ffU;
    std::uint32_t bits = 0U;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            bits = sign;
        } else {
            int unbiased = -14;
            while ((mantissa & 0x400U) == 0U) {
                mantissa <<= 1U;
                --unbiased;
            }
            mantissa &= 0x3ffU;
            bits = sign |
                (static_cast<std::uint32_t>(unbiased + 127) << 23U) |
                (mantissa << 13U);
        }
    } else if (exponent == 0x1fU) {
        bits = sign | 0x7f800000U | (mantissa << 13U);
    } else {
        exponent = exponent - 15U + 127U;
        bits = sign | (exponent << 23U) | (mantissa << 13U);
    }
    float output = 0.0F;
    std::memcpy(&output, &bits, sizeof(output));
    return output;
}

float halfRound(float value) noexcept {
    return halfBitsToFloat(floatToHalfBits(value));
}

std::uint8_t quantizeUnorm8(float normalized) noexcept {
    return static_cast<std::uint8_t>(std::nearbyint(
        std::clamp(normalized, 0.0F, 1.0F) * 255.0F));
}

// Apple RGBA8 纹理单元先把双线性结果量化到 8.4 定点，再以
// RNE 把精确比值 N/4080 转成 normalized binary32。必须直接做除法；
// `N * (1/4080)` 会多一次常量舍入，实机探针中最多会高 1 ULP。
float normalizeUnorm8Fixed4(float byte_value) noexcept {
    constexpr float kFixedScale = 16.0F;
    constexpr float kNormalizedDenominator = 255.0F * kFixedScale;
    const float numerator = std::floor(byte_value * kFixedScale + 0.5F);
    return numerator / kNormalizedDenominator;
}

// sampleLinear produces exactly N/16, N in [0, 4080]. Cache the original
// conversion for that complete domain, including the half round used only by
// resizeHalf. Construct once before launching row workers, not per pixel.
struct SampleConversions {
    std::array<float, 4081> normalized;
    std::array<std::uint8_t, 4081> halfBytes;
    SampleConversions() {
        for (std::size_t i = 0; i < normalized.size(); ++i) {
            normalized[i] = normalizeUnorm8Fixed4(float(i) / 16.0F);
            halfBytes[i] = quantizeUnorm8(halfRound(normalized[i]));
        }
    }
};

const SampleConversions& sampleConversions() {
    static const SampleConversions conversions;
    return conversions;
}

std::size_t sampleIndex(float value) noexcept {
    return static_cast<std::size_t>(value * 16.0F);
}

std::array<float, 4> sampleLinear(const View& image,
                                  float source_x,
                                  float source_y) noexcept {
    const float floor_x = std::floor(source_x);
    const float floor_y = std::floor(source_y);
    const std::int64_t raw_x0 = static_cast<std::int64_t>(floor_x);
    const std::int64_t raw_y0 = static_cast<std::int64_t>(floor_y);
    const std::int64_t last_x = static_cast<std::int64_t>(image.width - 1U);
    const std::int64_t last_y = static_cast<std::int64_t>(image.height - 1U);
    const std::size_t x0 = static_cast<std::size_t>(
        std::clamp(raw_x0, std::int64_t{0}, last_x));
    const std::size_t x1 = static_cast<std::size_t>(
        std::clamp(raw_x0 + 1, std::int64_t{0}, last_x));
    const std::size_t y0 = static_cast<std::size_t>(
        std::clamp(raw_y0, std::int64_t{0}, last_y));
    const std::size_t y1 = static_cast<std::size_t>(
        std::clamp(raw_y0 + 1, std::int64_t{0}, last_y));
    const auto hardware_weight = [](float value) noexcept {
        return std::floor(value * 256.0F + 0.5F) * (1.0F / 256.0F);
    };
    const float tx = hardware_weight(source_x - floor_x);
    const float ty = hardware_weight(source_y - floor_y);
    std::array<float, 4> output{};
    for (std::size_t channel = 0; channel < 4U; ++channel) {
        const auto read = [&](std::size_t x, std::size_t y) {
            return static_cast<float>(
                image.data[y * image.row_stride + x * 4U + channel]);
        };
        const float top = read(x0, y0) +
                          (read(x1, y0) - read(x0, y0)) * tx;
        const float bottom = read(x0, y1) +
                             (read(x1, y1) - read(x0, y1)) * tx;
        const float filtered = top + (bottom - top) * ty;
        // Apple 对 RGBA8/BGRA8 的线性过滤结果落在 8.4 定点网格：Metal
        // 探针读回 float 后乘 255，总是 1/16 的整数倍。
        output[channel] =
            std::floor(filtered * 16.0F + 0.5F) * (1.0F / 16.0F);
    }
    return output;
}

Result<Image> copyImage(const View& source) {
    auto allocated = Image::allocate(source.width, source.height, source.format);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();
    const std::size_t row_bytes = source.width * 4U;
    for (std::size_t y = 0; y < source.height; ++y) {
        std::copy_n(source.data + y * source.row_stride, row_bytes,
                    output.pixels.data() + y * output.row_stride);
    }
    return output;
}

Result<Image> resizeHalf(const View& source,
                         std::size_t width,
                         std::size_t height) {
    auto allocated = Image::allocate(width, height, source.format);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();
    const auto& conversions = sampleConversions();
    platforms::host::parallelForRows(height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const float texture_y =
                (static_cast<float>(y) + 0.5F) / static_cast<float>(height);
            const float source_y = texture_y * static_cast<float>(source.height) - 0.5F;
            for (std::size_t x = 0; x < width; ++x) {
                const float texture_x =
                    (static_cast<float>(x) + 0.5F) / static_cast<float>(width);
                const float source_x =
                    texture_x * static_cast<float>(source.width) - 0.5F;
                const auto pixel = sampleLinear(source, source_x, source_y);
                std::uint8_t* destination =
                    output.pixels.data() + y * output.row_stride + x * 4U;
                for (std::size_t channel = 0; channel < 4U; ++channel) {
                    destination[channel] =
                        conversions.halfBytes[sampleIndex(pixel[channel])];
                }
            }
        }
    });
    return output;
}

Result<Image> gaussianResize(const View& source,
                             std::size_t width,
                             std::size_t height) {
    auto allocated = Image::allocate(width, height, source.format);
    if (!allocated) {
        return std::move(allocated).error();
    }
    Image output = std::move(allocated).value();
    const auto& conversions = sampleConversions();
    const float source_width = static_cast<float>(source.width);
    const float source_height = static_cast<float>(source.height);
    platforms::host::parallelForRows(height, [&](std::size_t begin, std::size_t end) {
        for (std::size_t y = begin; y < end; ++y) {
            const float texture_y =
                (static_cast<float>(y) + 0.5F) / static_cast<float>(height);
            for (std::size_t x = 0; x < width; ++x) {
                const float texture_x =
                    (static_cast<float>(x) + 0.5F) / static_cast<float>(width);
                std::array<float, 3> rgb{};
                for (int ky = -2; ky <= 2; ++ky) {
                    for (int kx = -2; kx <= 2; ++kx) {
                        // AIR 先在归一化纹理坐标中计算 offset/srcSize，再由
                        // sampler 转换为 texel 坐标；保留该运算顺序可避免阈值处
                        // 出现另一种代数等价但舍入不同的结果。
                        const float sample_x =
                            (static_cast<float>(kx) / source_width + texture_x) *
                                source_width -
                            0.5F;
                        const float sample_y =
                            (static_cast<float>(ky) / source_height + texture_y) *
                                source_height -
                            0.5F;
                        const auto sample = sampleLinear(source, sample_x, sample_y);
                        const float weight =
                            kGaussianKernel[static_cast<std::size_t>(ky + 2)]
                                           [static_cast<std::size_t>(kx + 2)];
                        for (std::size_t channel = 0; channel < 3U; ++channel) {
                            rgb[channel] = std::fma(
                                conversions.normalized[sampleIndex(sample[channel])],
                                weight, rgb[channel]);
                        }
                    }
                }
                const auto center =
                    sampleLinear(source, texture_x * source_width - 0.5F,
                                 texture_y * source_height - 0.5F);
                std::uint8_t* destination =
                    output.pixels.data() + y * output.row_stride + x * 4U;
                for (std::size_t channel = 0; channel < 3U; ++channel) {
                    destination[channel] = quantizeUnorm8(rgb[channel]);
                }
                destination[3] = quantizeUnorm8(
                    conversions.normalized[sampleIndex(center[3])]);
            }
        }
    });
    return output;
}

Result<Image> antiAliasingDownsample(const View& source,
                                     std::size_t target_width,
                                     std::size_t target_height) {
    // The first resize only reads its input; borrow it until an intermediate
    // exists instead of allocating and copying a full-resolution seam.
    Image current;
    View currentView = source;

    // prepareDownsampleBuffers 在 H/2 >= 4*targetH 时至少创建一个二分层；
    // 之后只要当前层仍大于四倍目标高度，就继续二分。
    const std::size_t half_height = currentView.height / 2U;
    if (half_height >= target_height * 4U) {
        do {
            const std::size_t next_width = currentView.width / 2U;
            const std::size_t next_height = currentView.height / 2U;
            if (next_width == 0U || next_height == 0U) {
                return makeError(domain::contracts, ErrorCode::unsupported,
                    "PISFlowAB 二分预处理产生了空纹理");
            }
            auto next = resizeHalf(currentView, next_width, next_height);
            if (!next) {
                return std::move(next).error();
            }
            current = std::move(next).value();
            currentView = current.view();
        } while (currentView.height > target_height * 4U);
    }
    return gaussianResize(currentView, target_width, target_height);
}

Status validateInputs(const View& upper,
                      const View& lower,
                      const View* gamma,
                      const AbSunGlareOptions& options) {
    const Status upper_status = upper.validate();
    if (!upper_status) {
        return std::move(upper_status).error();
    }
    const Status lower_status = lower.validate();
    if (!lower_status) {
        return std::move(lower_status).error();
    }
    if (upper.width != lower.width || upper.height != lower.height) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "PISFlowAB SunGlare 的 U/D 尺寸必须一致");
    }
    if (upper.format != lower.format ||
        (upper.format != ChannelOrder::rgba &&
         upper.format != ChannelOrder::bgra)) {
        return makeError(domain::contracts, ErrorCode::invalidFormat,
            "PISFlowAB SunGlare 要求同格式的 RGBA8/BGRA8 U/D 纹理");
    }
    if (options.entry == DjiPisFlowAbSunGlareEntry::flow_stitch &&
        options.coarsest_scale != 1 && options.coarsest_scale != 2) {
        return makeError(domain::contracts, ErrorCode::unsupported,
            "当前只确认 flow_stitch 的 coarsest_scale=1 或 2");
    }
    if (gamma != nullptr) {
        const Status gamma_status = gamma->validate();
        if (!gamma_status) {
            return std::move(gamma_status).error();
        }
        if (gamma->format != upper.format) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                "gamma 必须与 U/D 使用相同的 RGBA8/BGRA8 格式");
        }
    }
    return success();
}

Result<std::pair<Image, Image>> makeLowPair(
    View upper,
    View lower,
    std::size_t target_width,
    std::size_t target_height) {
    auto upper_low =
        antiAliasingDownsample(upper, target_width, target_height);
    if (!upper_low) {
        return std::move(upper_low).error();
    }
    auto lower_low =
        antiAliasingDownsample(lower, target_width, target_height);
    if (!lower_low) {
        return std::move(lower_low).error();
    }
    return std::make_pair(std::move(upper_low).value(),
                          std::move(lower_low).value());
}

}  // 匿名命名空间

Result<AbLowImagePair> prepareAbLowImages(
    platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
    std::size_t width, std::size_t height) {
    auto a = toView(upper), b = toView(lower);
    if (!a) return std::move(a).error();
    if (!b) return std::move(b).error();
    if (width == 0 || height == 0 || height > std::numeric_limits<std::size_t>::max()/4)
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "Invalid low-image geometry");
    auto valid = validateInputs(a.value(), b.value(), nullptr, {});
    if (!valid) return std::move(valid).error();
    auto pair = makeLowPair(a.value(), b.value(), width, height);
    if (!pair) return std::move(pair).error();
    return AbLowImagePair{toImageBuffer(std::move(pair.value().first)),
                          toImageBuffer(std::move(pair.value().second))};
}

AbSunGlare::AbSunGlare(
    AbSunGlareOptions options)
    : options_(options),
      pass_(platforms::host::SunGlareOptions{
          options.entry == DjiPisFlowAbSunGlareEntry::flow_stitch &&
              options.low_level,
          false,
          1.0F,
          0.001F,
      }) {}

Result<AbSunGlareResult> AbSunGlare::process(
    platforms::host::ImageSpan upperSpan,
    platforms::host::ImageSpan lowerSpan,
    const platforms::host::ImageSpan* gammaSpan) {
    Result<View> upperView = toView(upperSpan);
    if (!upperView) return std::move(upperView).error();
    Result<View> lowerView = toView(lowerSpan);
    if (!lowerView) return std::move(lowerView).error();
    View upper = upperView.value();
    View lower = lowerView.value();
    View gammaStorage{};
    const View* gamma = nullptr;
    if (gammaSpan != nullptr) {
        Result<View> gammaView = toView(*gammaSpan);
        if (!gammaView) return std::move(gammaView).error();
        gammaStorage = gammaView.value();
        gamma = &gammaStorage;
    }
    const Status validation = validateInputs(upper, lower, gamma, options_);
    if (!validation) {
        return std::move(validation).error();
    }

    const int scale =
        options_.entry == DjiPisFlowAbSunGlareEntry::simple_stitch
        ? 2
        : options_.coarsest_scale;
    const std::size_t target_height =
        kBaseFlowHeight << static_cast<unsigned>(scale);
    if (upper.width >
        std::numeric_limits<std::size_t>::max() / target_height) {
        return makeError(domain::contracts, ErrorCode::outOfBounds,
                             "PISFlowAB low 宽度计算溢出");
    }
    const std::size_t target_width =
        upper.width * target_height / upper.height;
    if (target_width == 0U ||
        target_height > std::numeric_limits<std::size_t>::max() / 4U) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                             "PISFlowAB low 纹理尺寸无效");
    }

    // calcSunGlare/calcBidirection 无条件先刷新 low 纹理，随后才判断开关与 gamma。
    auto low_pair = options_.low_preparer
        ? options_.low_preparer->prepareLow(upperSpan, lowerSpan, target_width, target_height)
        : prepareAbLowImages(upperSpan, lowerSpan, target_width, target_height);
    if (!low_pair) {
        return std::move(low_pair).error();
    }
    auto lows = std::move(low_pair).value();

    if (options_.enable_sun_glare && gamma != nullptr) {
        auto rendered = pass_.render(toSpan(upper), toSpan(lower),
                                     lows.first.span(),
                                     lows.second.span(),
                                     gamma->width, gamma->height);
        if (!rendered) {
            return std::move(rendered).error();
        }
        platforms::host::SunGlareResult result = std::move(rendered).value();
        return AbSunGlareResult{
            std::move(result.upper),
            std::move(result.lower),
            std::optional<platforms::host::ImageBuffer>(
                std::move(result.gamma)),
            std::move(lows.first),
            std::move(lows.second),
            true,
        };
    }

    auto upper_copy = options_.copy_unmodified_full ? copyImage(upper)
                                                   : Result<Image>{Image{}};
    if (!upper_copy) {
        return std::move(upper_copy).error();
    }
    auto lower_copy = options_.copy_unmodified_full ? copyImage(lower)
                                                   : Result<Image>{Image{}};
    if (!lower_copy) {
        return std::move(lower_copy).error();
    }
    std::optional<Image> gamma_copy;
    if (gamma != nullptr) {
        auto copied = copyImage(*gamma);
        if (!copied) {
            return std::move(copied).error();
        }
        gamma_copy.emplace(std::move(copied).value());
    }
    std::optional<platforms::host::ImageBuffer> gammaOut;
    if (gamma_copy.has_value()) {
        gammaOut.emplace(toImageBuffer(std::move(*gamma_copy)));
    }
    return AbSunGlareResult{
        toImageBuffer(std::move(upper_copy).value()),
        toImageBuffer(std::move(lower_copy).value()),
        std::move(gammaOut),
        std::move(lows.first),
        std::move(lows.second),
        false,
    };
}

void AbSunGlare::reset() noexcept {
    pass_.reset();
}

const AbSunGlareOptions&
AbSunGlare::options() const noexcept {
    return options_;
}

Result<AbSunGlareResult> applyAbSunGlare(
    platforms::host::ImageSpan upper, platforms::host::ImageSpan lower,
    const platforms::host::ImageSpan* gamma, AbSunGlareOptions options) {
    AbSunGlare pass(options);
    return pass.process(upper, lower, gamma);
}

}  // namespace pano::recipes::studio1211
