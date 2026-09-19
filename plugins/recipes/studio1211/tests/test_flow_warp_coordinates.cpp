#include "pano/recipes/studio1211/optical_flow.hpp"
#if defined(PANO_TEST_METAL_WARP) && defined(__APPLE__)
#include "pano/recipes/traditional/metal_blend.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>

using namespace pano;
namespace h = pano::platforms::host;
namespace s = pano::recipes::studio1211;

// Scalar reference deliberately recomputes coordinates at every pixel. Keep
// each interpolation in the old top/bottom/result order, with no axis cache.
template <class Read>
float bilinear(float x, float y, std::size_t width, std::size_t height, Read read) {
    x = std::clamp(x, 0.0F, float(width - 1));
    y = std::clamp(y, 0.0F, float(height - 1));
    const auto x0 = std::size_t(std::floor(x)), y0 = std::size_t(std::floor(y));
    const auto x1 = std::min(x0 + 1, width - 1), y1 = std::min(y0 + 1, height - 1);
    const float tx = x - float(x0), ty = y - float(y0);
    const float a = read(x0, y0), b = read(x1, y0), c = read(x0, y1), d = read(x1, y1);
    const float top = std::fma(b - a, tx, a), bottom = std::fma(d - c, tx, c);
    return std::fma(bottom - top, ty, top);
}

int main() {
#if defined(PANO_TEST_METAL_WARP) && !defined(__APPLE__)
    return 77;
#endif
#if defined(PANO_TEST_METAL_WARP) && defined(__APPLE__)
    auto gpu = pano::recipes::traditional::makeMetalFlowSeamBlending();
    if (!gpu)
        return 1;
#endif
    std::uint32_t random = 37;
    unsigned cases = 0;
    for (auto size :
         {std::pair{1U, 1U}, {7U, 3U}, {37U, 19U}, {257U, 63U}, {541U, 83U},
          {513U, 129U}})
        for (auto order : {ChannelOrder::rgb, ChannelOrder::rgba, ChannelOrder::bgra}) {
            ImageDescriptor d;
            d.width = size.first;
            d.height = size.second;
            d.sample = SampleType::unorm8;
            d.bitsPerSample = 8;
            d.channels = order;
            d.hasAlpha = order != ChannelOrder::rgb;
            const auto channels = bytesPerPixel(d.sample, order),
                       stride = d.width * channels + 13;
            std::vector<std::uint8_t> a(stride * d.height), b(a.size());
            for (auto* bytes : {&a, &b})
                for (auto& byte : *bytes) {
                    random = random * 1664525U + 1013904223U;
                    byte = std::uint8_t(random >> 24);
                }
            h::ImageSpan upper{a.data(), stride, d}, lower{b.data(), stride, d};
            for (auto grid : {std::pair{1U, 1U}, {11U, 5U}, {17U, 13U}}) {
                h::FlowBuffer field;
                field.width = grid.first;
                field.height = grid.second;
                field.rowStride = field.width * 2 + 6;
                field.values.resize(field.rowStride * field.height);
                for (auto& value : field.values) {
                    random = random * 1664525U + 1013904223U;
                    value = float(int(random % 2001) - 1000) / 37.0F;
                }
                for (auto scales : {s::FlowWarpOptions{1, 1}, {0.75F, 2.0F}, {9, 13}}) {
                    auto actual =
                        s::warpFlowAlignedPair(upper, lower, field.span(), scales);
                    if (!actual)
                        return 1;
#if defined(PANO_TEST_METAL_WARP) && defined(__APPLE__)
                    s::BidirectionalFlow product;
                    product.alignmentGrid = field;
                    product.computationWidth = field.width;
                    product.computationHeight = field.height;
                    product.flowScaleW = scales.scaleFactorW;
                    product.flowScaleH = scales.scaleFactorH;
                    auto metal = gpu.value()->warp(upper, lower, product);
                    if (!metal)
                        return 1;
                    if (metal.value().upper.pixels != actual.value().upper.pixels ||
                        metal.value().lower.pixels != actual.value().lower.pixels) {
                        std::printf(
                            "Metal warp mismatch %ux%u grid=%ux%u scales=%g,%g\n",
                            d.width, d.height, grid.first, grid.second,
                            double(scales.scaleFactorW), double(scales.scaleFactorH));
                        for (unsigned eye = 0; eye < 2; ++eye) {
                            const auto& c = eye ? actual.value().lower.pixels
                                                : actual.value().upper.pixels;
                            const auto& m = eye ? metal.value().lower.pixels
                                                : metal.value().upper.pixels;
                            for (std::size_t i = 0; i < c.size(); ++i)
                                if (c[i] != m[i]) {
                                    std::printf("eye=%u x=%zu y=%zu channel=%zu cpu=%u "
                                                "gpu=%u\n",
                                                eye, (i / 4) % d.width, i / 4 / d.width,
                                                i % 4, c[i], m[i]);
                                    break;
                                }
                        }
                        return 1;
                    }
#endif
                    for (unsigned y = 0; y < d.height; ++y)
                        for (unsigned x = 0; x < d.width; ++x) {
                            const float w = float(d.width), ht = float(d.height);
                            const float u = (float(x) + 0.5F) / w,
                                        t = (float(y) + 0.5F) / ht;
                            std::array<float, 2> flow;
                            for (unsigned c = 0; c < 2; ++c)
                                flow[c] = bilinear(
                                    std::fma(u, float(field.width), -0.5F),
                                    std::fma(t, float(field.height), -0.5F), field.width,
                                    field.height, [&](auto sx, auto sy) {
                                        return field.span().at(sx, sy, c);
                                    });
                            for (unsigned eye = 0; eye < 2; ++eye) {
                                float cy, cx;
                                if (eye == 0) {
                                    cy = std::fma(-scales.scaleFactorH, flow[1], ht) * t;
                                    cx = std::fma(w, u, (scales.scaleFactorH * flow[0]) * (-t));
                                } else {
                                    const float remaining = 1.0F - t;
                                    cy = std::fma(ht, t, (scales.scaleFactorW * flow[1]) * remaining);
                                    cx = std::fma(w, u, (scales.scaleFactorW * flow[0]) * remaining);
                                }
                                if (cx < 0)
                                    cx += w;
                                if (cx >= w)
                                    cx -= w;
                                const auto source = eye == 0 ? upper : lower;
                                const auto output = eye == 0
                                                        ? actual.value().upper.span()
                                                        : actual.value().lower.span();
                                for (std::size_t c = 0; c < channels; ++c) {
                                    std::uint8_t expected = 0;
                                    if (cy >= 0 && cy < ht) {
                                        const float value =
                                            bilinear(cx - 0.5F, cy - 0.5F, d.width,
                                                     d.height, [&](auto sx, auto sy) {
                                                         return float(source.row(
                                                             sy)[sx * channels + c]);
                                                     });
                                        expected = std::uint8_t(std::lround(
                                            std::clamp(value, 0.0F, 255.0F)));
                                    }
                                    if (output.row(y)[x * channels + c] != expected) {
                                        std::printf("Warp mismatch size=%ux%u "
                                                    "grid=%ux%u at %u,%u eye=%u\n",
                                                    d.width, d.height, grid.first,
                                                    grid.second, x, y, eye);
                                        return 1;
                                    }
                                }
                            }
                        }
                    ++cases;
                }
                std::fill(field.values.begin(), field.values.end(),
                          std::numeric_limits<float>::quiet_NaN());
                if (s::warpFlowAlignedPair(upper, lower, field.span()))
                    return 1;
#if defined(PANO_TEST_METAL_WARP) && defined(__APPLE__)
                s::BidirectionalFlow invalid;
                invalid.alignmentGrid = field;
                invalid.computationWidth = field.width;
                invalid.computationHeight = field.height;
                invalid.flowScaleW = invalid.flowScaleH = 1.0F;
                if (gpu.value()->warp(upper, lower, invalid))
                    return 1;
                // Extreme finite samples must retain the host overflow/validation
                // behavior instead of silently producing undefined GPU indices.
                std::fill(invalid.alignmentGrid.values.begin(),
                          invalid.alignmentGrid.values.end(),
                          std::numeric_limits<float>::max());
                invalid.flowScaleW = invalid.flowScaleH = 13.0F;
                auto hostExtreme = s::warpFlowAlignedPair(upper, lower, invalid);
                auto metalExtreme = gpu.value()->warp(upper, lower, invalid);
                if (bool(hostExtreme) != bool(metalExtreme))
                    return 1;
                if (hostExtreme && (hostExtreme.value().upper.pixels !=
                                        metalExtreme.value().upper.pixels ||
                                    hostExtreme.value().lower.pixels !=
                                        metalExtreme.value().lower.pixels))
                    return 1;
#endif
            }
        }
    std::printf("Scalar-reference warp cases: %u\n", cases);
    return 0;
}
