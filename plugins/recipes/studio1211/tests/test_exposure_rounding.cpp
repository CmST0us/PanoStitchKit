#include "../src/exposure_rounding.hpp"
#include "pano/core/half.hpp"
#include "pano/recipes/studio1211/exposure_field.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <algorithm>

// Independent scalar pixel oracle for the layout-specialized application path.
// Use the public color transforms but retain per-pixel normalization/half steps.
bool checkExposurePixels() {
    using namespace pano;
    namespace s = pano::recipes::studio1211;
    const auto half = [](float v) { return decodeBinary16(encodeBinary16(v)); };
    const auto byte = [](float v) {
        return static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0F, 1.0F) * 255.0F));
    };
    for (unsigned alpha = 0; alpha < 256; ++alpha)
        if (byte(half(float(alpha) / 255.0F)) != alpha) return false;
    for (auto order : {ChannelOrder::rgb, ChannelOrder::rgba, ChannelOrder::bgra}) {
        for (unsigned height : {1U, 7U, 19U}) {
            ImageDescriptor d;
            d.width = 37; d.height = height; d.channels = order;
            d.sample = SampleType::unorm8; d.bitsPerSample = 8;
            d.hasAlpha = order != ChannelOrder::rgb;
            const auto channels = bytesPerPixel(d.sample, order);
            const auto stride = d.width * channels + 17;
            std::vector<std::uint8_t> a(stride * height), b(a.size());
            for (std::size_t i = 0; i < a.size(); ++i) {
                a[i] = static_cast<std::uint8_t>(i * 19U + 31U);
                b[i] = static_cast<std::uint8_t>(i * 43U + 17U);
            }
            platforms::host::ImageSpan upper{a.data(), stride, d}, lower{b.data(), stride, d};
            for (int device : {1, 2}) for (bool curves : {false, true}) {
                s::ExposureGainField gains;
                gains.device_type = device;
                gains.upper.resize(d.width); gains.lower.resize(d.width);
                for (unsigned x = 0; x < d.width; ++x) {
                    gains.upper[x] = {float(x % 7) * .37F, float(x % 5) * .6F, 1.0F};
                    gains.lower[x] = {1.0F, float(x % 3) * .7F, float(x % 11) * .29F};
                }
                if (curves) {
                    for (unsigned y = 0; y < height; ++y) {
                        gains.upper_vertical_alpha.push_back(float(y % 9) / 7.0F);
                        gains.lower_vertical_alpha.push_back(float(y % 7) / 9.0F);
                    }
                }
                auto actual = s::applyExposureCompensation(upper, lower, gains);
                if (!actual) return false;
                for (unsigned eye = 0; eye < 2; ++eye) {
                    const auto& input = eye ? lower : upper;
                    const auto& output = eye ? actual.value().lower : actual.value().upper;
                    const auto& records = eye ? gains.lower : gains.upper;
                    const auto& alphaCurve = eye ? gains.lower_vertical_alpha : gains.upper_vertical_alpha;
                    for (unsigned y = 0; y < height; ++y) for (unsigned x = 0; x < d.width; ++x) {
                        const auto* p = input.row(y) + x * channels;
                        const auto* q = output.span().row(y) + x * channels;
                        const float alpha = channels == 4 ? half(float(p[3]) / 255.0F) : 1.0F;
                        if (device == 1 && encodeBinary16(alpha) < 0x3b33U) {
                            for (unsigned c = 0; c < channels; ++c) if (q[c]) return false;
                            continue;
                        }
                        std::array<float, 3> rgb{};
                        for (unsigned c = 0; c < 3; ++c)
                            rgb[c] = half(float(p[platforms::host::channelIndex(order, c)]) / 255.0F);
                        auto color = s::rgbToYCrCb100(rgb[0], rgb[1], rgb[2]);
                        color.y = std::min(records[x].y_gain * color.y, 100.0F);
                        color.cr = std::min(records[x].cr_gain * color.cr, 100.0F);
                        color.cb = std::min(records[x].cb_gain * color.cb, 100.0F);
                        const auto corrected = s::yCrCb100ToRgb(color);
                        float v = alphaCurve.empty() ? 1.0F : alphaCurve[y];
                        if (eye) v = half(v);
                        for (unsigned c = 0; c < 3; ++c) {
                            const float mixed = rgb[c] + v * (corrected[c] - rgb[c]);
                            if (q[platforms::host::channelIndex(order, c)] != byte(half(mixed))) return false;
                        }
                        if (channels == 4 && q[3] != byte(alpha)) return false;
                    }
                }
            }
        }
    }
    return true;
}

// Identical logical pixels must produce identical statistics regardless of
// byte layout. Include padding, all byte values and alpha threshold edges.
bool checkStatisticsLayouts() {
    using namespace pano;
    namespace s = pano::recipes::studio1211;
    for (bool opaque : {true, false}) {
        s::ExposureHistogramPrepass reference;
        std::vector<s::ExposureColumnStatistics> referenceStats;
        bool first = true;
        for (auto order : {ChannelOrder::rgba, ChannelOrder::bgra, ChannelOrder::rgb}) {
            if (!opaque && order == ChannelOrder::rgb) continue;
            ImageDescriptor d;
            d.width = 137; d.height = 39; d.channels = order;
            d.sample = SampleType::unorm8; d.bitsPerSample = 8;
            d.hasAlpha = order != ChannelOrder::rgb;
            const auto channels = bytesPerPixel(d.sample, order);
            const auto stride = d.width * channels + 17;
            std::vector<std::uint8_t> a(stride * d.height), b(a.size());
            for (unsigned y = 0; y < d.height; ++y)
                for (unsigned x = 0; x < d.width; ++x) {
                    const auto offset = y * stride + x * channels;
                    for (unsigned c = 0; c < 3; ++c) {
                        const auto physical = platforms::host::channelIndex(order, c);
                        a[offset + physical] = std::uint8_t(x * 19 + y * 31 + c * 73);
                        b[offset + physical] = std::uint8_t(x * 17 + y * 29 + c * 67);
                    }
                    if (d.hasAlpha) {
                        a[offset + 3] = opaque ? 255 : std::uint8_t(251 + (x + y) % 5);
                        b[offset + 3] = opaque ? 255 : std::uint8_t(251 + (x + 2*y) % 5);
                    }
                }
            platforms::host::ImageSpan upper{a.data(), stride, d}, lower{b.data(), stride, d};
            auto histogram = s::computeExposureHistogramPrepass(upper, lower);
            if (!histogram) return false;
            s::ExposureStatisticsOptions options;
            options.upper_valid_height.assign(d.width, d.height);
            options.lower_valid_height.assign(d.width, d.height);
            // Include every pixel in the statistics comparison, independently
            // of whether the histogram rejects the pair's color difference.
            std::vector<std::uint8_t> mask(d.width * d.height, 255);
            auto stats = s::computeExposureColumnStatistics(
                upper, lower, {mask.data(), d.width, d.height, d.width}, options);
            if (!stats) return false;
            if (first) {
                reference = std::move(histogram).value();
                referenceStats = std::move(stats).value();
                first = false;
                continue;
            }
            if (reference.comparison_mask != histogram.value().comparison_mask) return false;
            for (unsigned x = 0; x < d.width; ++x) {
                const auto& l = reference.columns[x];
                const auto& r = histogram.value().columns[x];
                const auto& ls = referenceStats[x];
                const auto& rs = stats.value()[x];
                if (l.upper_valid_height != r.upper_valid_height ||
                    l.lower_valid_height != r.lower_valid_height ||
                    l.valid_pair_count != r.valid_pair_count || l.gray_info != r.gray_info ||
                    l.upper_histogram != r.upper_histogram || l.lower_histogram != r.lower_histogram ||
                    ls.sample_count != rs.sample_count || ls.sum_y != rs.sum_y ||
                    ls.sum_cr != rs.sum_cr || ls.sum_cb != rs.sum_cb) return false;
            }
        }
    }
    return true;
}

int main() {
    if (!checkStatisticsLayouts()) {
        std::puts("Exposure statistics layout mismatch");
        return 1;
    }
    if (!checkExposurePixels()) {
        std::puts("Exposure pixel layout/reference mismatch");
        return 1;
    }
    std::size_t tested = 0;
    const auto check = [&](float value) {
        float actual = 0;
        if (!pano::recipes::studio1211::detail::roundNormalExposureHalf(value, actual))
            return true;
        ++tested;
        const auto expected = pano::decodeBinary16(pano::encodeBinary16(value));
        if (std::bit_cast<std::uint32_t>(expected) ==
            std::bit_cast<std::uint32_t>(actual))
            return true;
        std::printf("half mismatch input=%08x actual=%08x expected=%08x\n",
                    std::bit_cast<std::uint32_t>(value),
                    std::bit_cast<std::uint32_t>(actual),
                    std::bit_cast<std::uint32_t>(expected));
        return false;
    };
    // Every finite positive half value and the adjacent rounding boundary,
    // including ties-to-even, subnormal transition and finite overflow.
    for (std::uint32_t h = 0; h < 0x7c00; ++h) {
        const float value = pano::decodeBinary16(static_cast<std::uint16_t>(h));
        const float next =
            h == 0x7bff ? 65536.0F
                        : pano::decodeBinary16(static_cast<std::uint16_t>(h + 1));
        const float midpoint = (value + next) * 0.5F;
        for (float f :
             {value, midpoint, std::nextafter(midpoint, 0.0F),
              std::nextafter(midpoint, std::numeric_limits<float>::infinity())})
            if (!check(f) || !check(-f))
                return 1;
    }
    std::uint32_t random = 19;
    for (std::size_t i = 0; i < 4000000; ++i) {
        random = random * 1664525U + 1013904223U;
        if (!check(std::bit_cast<float>(random)))
            return 1;
    }
    for (std::uint32_t bits : {0U, 0x80000000U, 0x7f800000U, 0xff800000U, 0x7f800001U,
                               0x7fc01234U, 0x00000001U}) {
        float result;
        if (pano::recipes::studio1211::detail::roundNormalExposureHalf(
                std::bit_cast<float>(bits), result))
            return 1;
    }
    std::printf("Exact normal-half conversions checked: %zu\n", tested);
    // Tile lanes and the final partial tile must behave exactly like independent
    // one-column images, including padded row stride and non-overlap windows.
    using namespace pano;
    namespace s = pano::recipes::studio1211;
    for (auto order : {ChannelOrder::rgb, ChannelOrder::rgba, ChannelOrder::bgra}) {
        for (unsigned width : {1U, 7U, 8U, 9U, 65U, 137U}) {
            ImageDescriptor d;
            d.width = width;
            d.height = 37;
            d.channels = order;
            d.sample = SampleType::unorm8;
            d.bitsPerSample = 8;
            d.hasAlpha = order != ChannelOrder::rgb;
            const auto channels = bytesPerPixel(d.sample, order);
            const auto stride = width * channels + 17;
            std::vector<std::uint8_t> a(stride * d.height), b(a.size());
            for (unsigned y = 0; y < d.height; ++y)
                for (unsigned x = 0; x < width; ++x) {
                    const auto i = y * stride + x * channels;
                    for (unsigned c = 0; c < channels; ++c) {
                        random = random * 1664525U + 1013904223U;
                        a[i + c] = std::uint8_t(random >> 24);
                        b[i + c] = std::uint8_t((random >> 24) + (x % 3) * 12);
                    }
                    if (d.hasAlpha) {
                        a[i + 3] =
                            y < d.height - x % 17 ? std::uint8_t(252 + x % 4) : 0;
                        b[i + 3] = y > x % 13 ? std::uint8_t(252 + x % 4) : 0;
                    }
                }
            platforms::host::ImageSpan upper{a.data(), stride, d},
                lower{b.data(), stride, d};
            for (float threshold : {0.0F, 0.22F, 1.0F}) {
                s::ExposureHistogramPrepassOptions options;
                options.valid_difference_threshold = threshold;
                auto full = s::computeExposureHistogramPrepass(upper, lower, options);
                if (!full)
                    return 1;
                auto narrow = d;
                narrow.width = 1;
                for (unsigned x = 0; x < width; ++x) {
                    auto single = s::computeExposureHistogramPrepass(
                        {a.data() + x * channels, stride, narrow},
                        {b.data() + x * channels, stride, narrow}, options);
                    if (!single)
                        return 1;
                    const auto& actual = full.value().columns[x];
                    const auto& expected = single.value().columns[0];
                    if (actual.upper_valid_height != expected.upper_valid_height ||
                        actual.lower_valid_height != expected.lower_valid_height ||
                        actual.valid_pair_count != expected.valid_pair_count ||
                        actual.gray_info != expected.gray_info ||
                        actual.upper_histogram != expected.upper_histogram ||
                        actual.lower_histogram != expected.lower_histogram)
                        return 1;
                    for (unsigned y = 0; y < d.height; ++y)
                        if (full.value().comparison_mask[y * width + x] !=
                            single.value().comparison_mask[y])
                            return 1;
                }
            }
        }
    }
    return tested > 500000 ? 0 : 1;
}
