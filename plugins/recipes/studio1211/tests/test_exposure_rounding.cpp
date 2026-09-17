#include "../src/exposure_rounding.hpp"
#include "pano/core/half.hpp"
#include "pano/recipes/studio1211/exposure_field.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>

int main() {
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
