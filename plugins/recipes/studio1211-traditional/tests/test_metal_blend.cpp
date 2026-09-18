#include "pano/platforms/metal/resource_pool.hpp"
#include "pano/recipes/traditional/metal_blend.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <future>
#include <limits>
#include <vector>

using namespace pano;
namespace s = pano::recipes::studio1211;
namespace h = pano::platforms::host;

// An external statistics callback is allowed to re-enter the same Metal helper.
struct StatisticsProxy final : s::ExposureStatisticsComputing {
    s::ExposureStatisticsComputing* target;
    bool threaded;
    explicit StatisticsProxy(s::ExposureStatisticsComputing* value, bool inWorker = false)
        : target(value), threaded(inWorker) {}
    Result<s::ExposureHistogramPrepass>
    histogram(h::ImageSpan upper, h::ImageSpan lower,
              const s::ExposureHistogramPrepassOptions& options) override {
        if (threaded) return std::async(std::launch::async, [&] {
            return target->histogram(upper, lower, options);
        }).get();
        return target->histogram(upper, lower, options);
    }
    Result<std::vector<s::ExposureColumnStatistics>>
    columns(h::ImageSpan upper, h::ImageSpan lower, const s::MaskView& mask,
              const s::ExposureStatisticsOptions& options) override {
        if (threaded) return std::async(std::launch::async, [&] {
            return target->columns(upper, lower, mask, options);
        }).get();
        return target->columns(upper, lower, mask, options);
    }
};

int main() {
#if !defined(__APPLE__)
    return 77;
#endif
    auto gpu = pano::recipes::traditional::makeMetalFlowSeamBlending();
    if (!gpu) {
        std::printf("%s\n", gpu.error().message().c_str());
        return 1;
    }
    std::uint32_t random = 17;
    int failures = 0;
    auto* histogram = gpu.value()->exposureStatisticsComputer();
    if (!histogram)
        return 1;
    unsigned histogramCases = 0;
    for (auto size : {std::pair{1U, 1U},
                      {7U, 3U},
                      {33U, 17U},
                      {256U, 64U},
                      {1537U, 117U},
                      {7680U, 584U}})
        for (auto order : {ChannelOrder::rgba, ChannelOrder::bgra}) {
            ImageDescriptor d;
            d.width = size.first;
            d.height = size.second;
            d.channels = order;
            d.sample = SampleType::unorm8;
            d.bitsPerSample = 8;
            d.hasAlpha = true;
            const std::size_t stride = d.width * 4 + 12;
            std::vector<std::uint8_t> a(stride * d.height), b(a.size());
            for (unsigned pattern = 0; pattern < 3; ++pattern) {
                for (unsigned y = 0; y < d.height; ++y)
                    for (unsigned x = 0; x < d.width; ++x) {
                        const auto i = y * stride + x * 4;
                        for (unsigned c = 0; c < 3; ++c) {
                            random = random * 1664525U + 1013904223U;
                            a[i + c] = std::uint8_t(random >> 24);
                            b[i + c] = std::uint8_t((random >> 24) + (x % 7) * 3);
                            if (x % 11 == 0)
                                a[i + c] = b[i + c] = 0;
                            if (x % 11 == 1)
                                a[i + c] = b[i + c] = 255;
                        }
                        a[i + 3] = pattern == 0   ? 255
                                   : pattern == 1 ? (y < d.height - x % 17 ? 255 : 0)
                                                  : std::uint8_t(252 + x % 4);
                        b[i + 3] = pattern == 0   ? 255
                                   : pattern == 1 ? (y > x % 13 ? 255 : 0)
                                                  : std::uint8_t(252 + (x + 1) % 4);
                    }
                h::ImageSpan upper{a.data(), stride, d}, lower{b.data(), stride, d};
                for (float threshold : {0.0F, 0.22F, 1.0F}) {
                    s::ExposureHistogramPrepassOptions options;
                    options.valid_difference_threshold = threshold;
                    auto cpu =
                        s::computeExposureHistogramPrepass(upper, lower, options);
                    auto metal = histogram->histogram(upper, lower, options);
                    if (!cpu || !metal)
                        return 1;
                    if (cpu.value().comparison_mask != metal.value().comparison_mask) {
                        std::printf("Histogram mask differs %ux%u order=%d pattern=%u "
                                    "threshold=%g\n",
                                    d.width, d.height, int(order), pattern,
                                    double(threshold));
                        return 1;
                    }
                    for (unsigned x = 0; x < d.width; ++x) {
                        const auto& c = cpu.value().columns[x];
                        const auto& m = metal.value().columns[x];
                        if (c.upper_valid_height != m.upper_valid_height ||
                            c.lower_valid_height != m.lower_valid_height ||
                            c.valid_pair_count != m.valid_pair_count ||
                            c.gray_info != m.gray_info ||
                            c.upper_histogram != m.upper_histogram ||
                            c.lower_histogram != m.lower_histogram) {
                            std::printf("Histogram column differs %ux%u x=%u order=%d "
                                        "pattern=%u threshold=%g\n",
                                        d.width, d.height, x, int(order), pattern,
                                        double(threshold));
                            for (unsigned cidx = 0; cidx < 4; ++cidx)
                                std::printf("gray[%u]: %.9g %.9g\n", cidx,
                                            c.gray_info[cidx], m.gray_info[cidx]);
                            return 1;
                        }
                    }
                    s::ExposureStatisticsOptions statistics;
                    for (const auto& column : cpu.value().columns) {
                        statistics.upper_valid_height.push_back(
                            column.upper_valid_height);
                        statistics.lower_valid_height.push_back(
                            column.lower_valid_height);
                    }
                    const std::size_t maskStride = d.width + 5;
                    std::vector<std::uint8_t> paddedMask(maskStride * d.height, 255);
                    for (unsigned y = 0; y < d.height; ++y)
                        for (unsigned x = 0; x < d.width; ++x)
                            paddedMask[y * maskStride + x] =
                                cpu.value().comparison_mask[y * d.width + x] ? 128
                                                                             : 127;
                    s::MaskView maskView{paddedMask.data(), d.width, d.height,
                                         maskStride};
                    for (unsigned mode = 0; mode < 3; ++mode) {
                        if (mode > 0) {
                            statistics.column_to_block.assign(d.width, 0);
                            statistics.histogram_blocks = {
                                {1.0F, 1.0F, 0.5F, 0.5F, mode == 2 ? 4 : 0}};
                        }
                        auto cpuColumns = s::computeExposureColumnStatistics(
                            upper, lower, maskView, statistics);
                        auto gpuColumns =
                            histogram->columns(upper, lower, maskView, statistics);
                        if (!cpuColumns || !gpuColumns)
                            return 1;
                        for (unsigned x = 0; x < d.width; ++x) {
                            const auto& c = cpuColumns.value()[x];
                            const auto& m = gpuColumns.value()[x];
                            if (c.sample_count != m.sample_count ||
                                c.sum_y != m.sum_y || c.sum_cr != m.sum_cr ||
                                c.sum_cb != m.sum_cb) {
                                std::printf("Color statistics differ %ux%u x=%u "
                                            "pattern=%u mode=%u\n",
                                            d.width, d.height, x, pattern, mode);
                                for (unsigned lane = 0; lane < 4; ++lane)
                                    std::printf("lane %u Y %.9g/%.9g Cr %.9g/%.9g Cb "
                                                "%.9g/%.9g\n",
                                                lane, c.sum_y[lane], m.sum_y[lane],
                                                c.sum_cr[lane], m.sum_cr[lane],
                                                c.sum_cb[lane], m.sum_cb[lane]);
                                return 1;
                            }
                        }
                    }
                    ++histogramCases;
                }
            }
        }
    std::printf("Exact histogram cases: %u; color statistics cases: %u\n",
                histogramCases, histogramCases * 3);
    for (auto size : {std::pair{1U, 1U},
                      {7U, 3U},
                      {33U, 17U},
                      {256U, 64U},
                      {1537U, 117U},
                      {7680U, 584U}}) {
        for (auto order : {ChannelOrder::rgba, ChannelOrder::bgra}) {
            ImageDescriptor d;
            d.width = size.first;
            d.height = size.second;
            d.channels = order;
            d.sample = SampleType::unorm8;
            d.bitsPerSample = 8;
            d.hasAlpha = true;
            // Padded input rows also verify upload stride handling.
            const std::size_t stride = d.width * 4 + 12;
            std::vector<std::uint8_t> a(stride * d.height), b(a.size());
            for (auto* v : {&a, &b})
                for (auto& byte : *v) {
                    random = random * 1664525U + 1013904223U;
                    byte = static_cast<std::uint8_t>(random >> 24);
                }
            h::ImageSpan upper{a.data(), stride, d}, lower{b.data(), stride, d};
            s::BidirectionalFlow product;
            product.computationWidth = product.alignmentGrid.width = 11;
            product.computationHeight = product.alignmentGrid.height = 5;
            product.alignmentGrid.rowStride = 26;
            product.alignmentGrid.values.resize(26 * 5);
            for (auto& value : product.alignmentGrid.values) {
                random = random * 1664525U + 1013904223U;
                value = float(int(random % 2001) - 1000) / 317.0F;
            }
            product.flowScaleW = 7;
            product.flowScaleH = 9;
            auto hostWarp = s::warpFlowAlignedPair(upper, lower, product);
            auto metalWarp = gpu.value()->warp(upper, lower, product);
            if (!hostWarp || !metalWarp ||
                hostWarp.value().upper.pixels != metalWarp.value().upper.pixels ||
                hostWarp.value().lower.pixels != metalWarp.value().lower.pixels) {
                std::printf("Full-size warp differs %ux%u\n", d.width, d.height);
                return 1;
            }
            h::WarpedMaskBoundaries bounds;
            // Transactions must match split calls, discard staging on errors,
            // and re-upload mutated pixels even when the host address is reused.
            if (d.width >= 256) {
                s::ExposurePipelineOptions exposure;
                exposure.block_analysis.block_count = 8;
                exposure.statisticsComputer = gpu.value()->exposureStatisticsComputer();
                for (unsigned iteration = 0; iteration < 2; ++iteration) {
                    auto invalid = exposure;
                    invalid.block_analysis.block_count = 0;
                    if (gpu.value()->composeWithExposure(upper, lower, invalid, 0.99F,
                                                         2))
                        return 1;
                    const auto originalA = a, originalB = b;
                    auto gains = s::computeExposureGainField(upper, lower, exposure);
                    if (!gains) {
                        std::printf("Staging reference gains failed %ux%u: %s\n",
                                    d.width, d.height, gains.error().message().c_str());
                        return 1;
                    }
                    auto split =
                        gpu.value()->compose(upper, lower, &gains.value(), 0.99F, 2);
                    auto combined = gpu.value()->composeWithExposure(
                        upper, lower, exposure, 0.99F, 2);
                    if (!split || !combined || a != originalA || b != originalB ||
                        split.value().seam.pixels != combined.value().seam.pixels ||
                        split.value().boundaries.firstImageLastValidRow !=
                            combined.value().boundaries.firstImageLastValidRow ||
                        split.value().boundaries.secondImageFirstValidRow !=
                            combined.value().boundaries.secondImageFirstValidRow) {
                        std::printf("Staging transaction differs %ux%u iteration=%u\n",
                                    d.width, d.height, iteration);
                        return 1;
                    }
                    if (d.width == 256) {
                        StatisticsProxy proxy(exposure.statisticsComputer);
                        auto external = exposure;
                        external.statisticsComputer = &proxy;
                        auto fallback = gpu.value()->composeWithExposure(
                            upper, lower, external, 0.99F, 2);
                        auto concurrent = std::async(std::launch::async, [&] {
                            return gpu.value()->composeWithExposure(upper, lower,
                                                                    exposure, 0.99F, 2);
                        });
                        auto current = gpu.value()->composeWithExposure(
                            upper, lower, exposure, 0.99F, 2);
                        auto other = concurrent.get();
                        if (!fallback || !current || !other ||
                            fallback.value().seam.pixels != split.value().seam.pixels ||
                            current.value().seam.pixels != split.value().seam.pixels ||
                            other.value().seam.pixels != split.value().seam.pixels)
                            return 1;
                    }
                    for (auto& byte : a)
                        byte ^= 0x5a;
                    for (auto& byte : b)
                        byte ^= 0xa5;
                }
            }
            for (unsigned x = 0; x < d.width; ++x) {
                bounds.firstImageLastValidRow.push_back(int(x % (d.height + 2)) - 1);
                bounds.secondImageFirstValidRow.push_back(
                    int((x * 7) % (d.height + 2)) - 1);
            }
            for (int step : {1, 2, 7}) {
                s::BlendOptions options;
                options.mode = s::BlendMode::multibandLowHigh;
                options.multibandStep = step;
                auto cpu = s::blendWarpedByMode(upper, lower, bounds, options);
                auto metal = gpu.value()->multiband(upper, lower, bounds, step);
                if (!cpu || !metal) {
                    std::printf("blend failed %s\n",
                                !cpu ? cpu.error().message().c_str()
                                     : metal.error().message().c_str());
                    return 1;
                }
                std::size_t different = 0;
                int maximum = 0;
                for (std::size_t i = 0; i < cpu.value().pixels.size(); ++i) {
                    const int error = std::abs(int(cpu.value().pixels[i]) -
                                               int(metal.value().pixels[i]));
                    if (error)
                        ++different;
                    maximum = std::max(maximum, error);
                }
                std::printf("%ux%u %s step=%d: differing=%zu max=%d\n", d.width,
                            d.height, order == ChannelOrder::rgba ? "RGBA" : "BGRA",
                            step, different, maximum);
                if (different)
                    ++failures;
            }
            if (d.width > 1537)
                continue;
            // Exercise the fused path against its three independent CPU stages.
            // Include half-rounding, arbitrary gains/curves, alpha gates and BGRA.
            for (int device : {0, 1})
                for (bool curves : {false, true}) {
                    s::ExposureGainField gains;
                    gains.device_type = device;
                    for (unsigned x = 0; x < d.width; ++x) {
                        gains.upper.push_back({0.5F + float(x % 17) * 0.091F,
                                               0.8F + float(x % 11) * 0.037F,
                                               1.2F - float(x % 13) * 0.031F, 0.5F});
                        gains.lower.push_back({1.4F - float(x % 19) * 0.047F,
                                               1.1F - float(x % 7) * 0.041F,
                                               0.7F + float(x % 9) * 0.067F, 0.5F});
                    }
                    if (curves)
                        for (unsigned y = 0; y < d.height; ++y) {
                            gains.upper_vertical_alpha.push_back(float(y % 23) *
                                                                 0.0437F);
                            gains.lower_vertical_alpha.push_back(float(y % 29) *
                                                                 0.0341F);
                        }
                    auto compensated =
                        s::applyExposureCompensation(upper, lower, gains);
                    if (!compensated)
                        return 1;
                    for (float threshold : {0.0F, 0.5F, 0.99F, 1.0F}) {
                        auto limits = s::updateWarpedMaskBoundaries(
                            compensated.value().upper.span(),
                            compensated.value().lower.span(), threshold);
                        if (!limits)
                            return 1;
                        s::BlendOptions options;
                        options.mode = s::BlendMode::multibandLowHigh;
                        auto cpu = s::blendWarpedByMode(
                            compensated.value().upper.span(),
                            compensated.value().lower.span(), limits.value(), options);
                        auto metal = gpu.value()->compose(
                            upper, lower, &gains, threshold, options.multibandStep);
                        if (!cpu || !metal)
                            return 1;
                        if (cpu.value().pixels != metal.value().seam.pixels ||
                            limits.value().firstImageLastValidRow !=
                                metal.value().boundaries.firstImageLastValidRow ||
                            limits.value().secondImageFirstValidRow !=
                                metal.value().boundaries.secondImageFirstValidRow) {
                            std::printf(
                                "compose differs: %ux%u order=%d device=%d curves=%d "
                                "threshold=%g\n",
                                d.width, d.height, int(order), device, int(curves),
                                double(threshold));
                            ++failures;
                        }
                    }
                }
        }
    }
    // Integrated temporal chain, including exposure compensation and borders.
    ImageDescriptor d;
    d.width = 256;
    d.height = 64;
    d.channels = ChannelOrder::rgba;
    d.sample = SampleType::unorm8;
    d.bitsPerSample = 8;
    d.hasAlpha = true;
    auto a = h::ImageBuffer::allocate(d), b = h::ImageBuffer::allocate(d);
    if (!a || !b)
        return 1;
    s::PisTemporalState cpuState, gpuState, bgraState;
    s::ExposureTemporalState cpuExposure, gpuExposure, bgraExposure;
    for (unsigned frame = 0; frame < 3; ++frame) {
        for (unsigned y = 0; y < d.height; ++y)
            for (unsigned x = 0; x < d.width; ++x) {
                auto i = (y * d.width + x) * 4;
                for (unsigned c = 0; c < 3; ++c) {
                    a.value().pixels[i + c] =
                        std::uint8_t(x * 7 + y * 13 + c * 19 + frame * 3);
                    b.value().pixels[i + c] =
                        std::uint8_t((x + 3) * 7 + y * 13 + c * 19 + frame * 3);
                }
                a.value().pixels[i + 3] = y > 59 ? 0 : 255;
                b.value().pixels[i + 3] = y < 4 ? 0 : 255;
            }
        s::FlowStitchOptions options;
        options.compensate = true;
        options.temporalState = &cpuState;
        options.exposure.temporal_state = &cpuExposure;
        auto cpu = s::stitchFlowSeams(a.value().span(), b.value().span(), options);
        options.temporalState = &gpuState;
        options.exposure.temporal_state = &gpuExposure;
        options.acceleratedBlend = gpu.value().get();
        auto metal = s::stitchFlowSeams(a.value().span(), b.value().span(), options);
        if (!cpu || !metal)
            return 1;
        if (cpu.value().seam.pixels != metal.value().seam.pixels) {
            std::printf("Integrated frame %u differs\n", frame);
            ++failures;
        }
        auto bgraA = h::reorderRedBlue(a.value().span(), ChannelOrder::bgra);
        auto bgraB = h::reorderRedBlue(b.value().span(), ChannelOrder::bgra);
        if (!bgraA || !bgraB)
            return 1;
        options.temporalState = &bgraState;
        options.exposure.temporal_state = &bgraExposure;
        auto bgra =
            s::stitchFlowSeams(bgraA.value().span(), bgraB.value().span(), options);
        if (!bgra)
            return 1;
        auto rgba = h::reorderRedBlue(bgra.value().seam.span(), ChannelOrder::rgba);
        if (!rgba || rgba.value().pixels != cpu.value().seam.pixels) {
            std::printf("BGRA integration differs at frame %u\n", frame);
            return 1;
        }
        // The combined transaction borrows private warp buffers, including on
        // errors and concurrent/reentrant use. Public inputs remain unchanged.
        if (frame == 0) {
            const auto savedA = a.value().pixels, savedB = b.value().pixels;
            s::ExposurePipelineOptions exposure;
            exposure.statisticsComputer = histogram;
            auto warped = gpu.value()->warp(a.value().span(), b.value().span(),
                                            metal.value().flow);
            if (!warped)
                return 1;
            auto split = gpu.value()->composeWithExposure(warped.value().upper.span(),
                                                          warped.value().lower.span(),
                                                          exposure, 0.99F, 2);
            if (!split)
                return 1;
            if (gpu.value()->warpAndComposeWithExposure(
                    a.value().span(), b.value().span(), metal.value().flow, exposure,
                    2.0F, 2))
                return 1;
            auto invalidExposure = exposure;
            invalidExposure.histogram_prepass.valid_difference_threshold =
                std::numeric_limits<float>::quiet_NaN();
            if (gpu.value()->warpAndComposeWithExposure(
                    a.value().span(), b.value().span(), metal.value().flow,
                    invalidExposure, 0.99F, 2))
                return 1;
            auto combined = [&] {
                return gpu.value()->warpAndComposeWithExposure(
                    a.value().span(), b.value().span(), metal.value().flow, exposure,
                    0.99F, 2);
            };
            auto concurrent = std::async(std::launch::async, combined);
            auto first = combined();
            auto second = concurrent.get();
            StatisticsProxy proxy{histogram};
            exposure.statisticsComputer = &proxy;
            auto external = combined();
            for (const auto* result : {&first, &second, &external}) {
                if (!*result ||
                    result->value().seam.pixels != split.value().seam.pixels ||
                    result->value().boundaries.firstImageLastValidRow !=
                        split.value().boundaries.firstImageLastValidRow ||
                    result->value().boundaries.secondImageFirstValidRow !=
                        split.value().boundaries.secondImageFirstValidRow)
                    return 1;
            }
            if (a.value().pixels != savedA || b.value().pixels != savedB)
                return 1;
        }
    }
    h::WarpedMaskBoundaries missing;
    // Invalid requests keep the CPU validation contract, and RGB callers use
    // the existing host fallback rather than being rejected by the accelerator.
    s::ExposureHistogramPrepassOptions invalidHistogram;
    invalidHistogram.valid_difference_threshold =
        std::numeric_limits<float>::quiet_NaN();
    if (histogram->histogram(a.value().span(), b.value().span(), invalidHistogram))
        ++failures;
    s::ExposureStatisticsOptions invalidStatistics;
    auto prepass = histogram->histogram(a.value().span(), b.value().span(), {});
    if (!prepass)
        return 1;
    if (histogram->columns(a.value().span(), b.value().span(),
                           prepass.value().maskView(), invalidStatistics))
        ++failures;
    ImageDescriptor rgb = d;
    rgb.channels = ChannelOrder::rgb;
    rgb.hasAlpha = false;
    rgb.width = 7;
    rgb.height = 9;
    auto rgbImage = h::ImageBuffer::allocate(rgb);
    if (!rgbImage)
        return 1;
    auto rgbCpu = s::computeExposureHistogramPrepass(rgbImage.value().span(),
                                                     rgbImage.value().span(), {});
    auto rgbGpu =
        histogram->histogram(rgbImage.value().span(), rgbImage.value().span(), {});
    if (!rgbCpu || !rgbGpu ||
        rgbCpu.value().comparison_mask != rgbGpu.value().comparison_mask)
        ++failures;
    for (bool compensate : {false, true})
        for (bool dynamic : {false, true})
            for (bool scalarGain : {false, true}) {
                s::FlowStitchOptions options;
                options.compensate = compensate;
                options.updateDynamicBoundaries = dynamic;
                if (scalarGain)
                    options.blend.masterGain = 1.1;
                h::WarpedMaskBoundaries bounds;
                bounds.firstImageLastValidRow.assign(d.width, 59);
                bounds.secondImageFirstValidRow.assign(d.width, 4);
                auto cpu = s::stitchFlowSeams(a.value().span(), b.value().span(),
                                              options, &bounds);
                options.acceleratedBlend = gpu.value().get();
                auto metal = s::stitchFlowSeams(a.value().span(), b.value().span(),
                                                options, &bounds);
                if (!cpu || !metal)
                    return 1;
                if (cpu.value().seam.pixels != metal.value().seam.pixels ||
                    cpu.value().boundaries.firstImageLastValidRow !=
                        metal.value().boundaries.firstImageLastValidRow ||
                    cpu.value().boundaries.secondImageFirstValidRow !=
                        metal.value().boundaries.secondImageFirstValidRow) {
                    std::printf("Routing differs compensate=%d dynamic=%d scalar=%d\n",
                                int(compensate), int(dynamic), int(scalarGain));
                    ++failures;
                }
            }
    if (gpu.value()->multiband(a.value().span(), b.value().span(), missing, 2))
        ++failures;
    // Native read-only input borrowing: contiguous and padded rows, recycled
    // leases and temporal frames. Neither warp nor compensation may mutate inputs.
    platforms::metal::MetalContext context;
    if (!context.initialize(""))
        return 1;
    auto pool = platforms::metal::MetalResourcePool::create(context);
    if (!pool)
        return 1;
    pool.value()->setLinearBgraImageLimit(1024, 128);
    for (auto width : {256U, 257U}) {
        s::PisTemporalState cpuState, nativeState;
        ImageDescriptor descriptor = d;
        descriptor.width = width;
        descriptor.channels = ChannelOrder::bgra;
        for (unsigned frame = 0; frame < 3; ++frame) {
            auto wa = pool.value()->acquireImage(descriptor);
            auto wb = pool.value()->acquireImage(descriptor);
            if (!wa || !wb)
                return 1;
            auto ma = pool.value()->linearImage(wa.value().descriptor(), descriptor);
            auto mb = pool.value()->linearImage(wb.value().descriptor(), descriptor);
            if (!ma || !mb)
                return 1;
            const auto bytes = ma.value().rowStride * descriptor.height;
            std::memset(ma.value().data, 0, bytes);
            std::memset(mb.value().data, 0, bytes);
            for (unsigned y = 0; y < descriptor.height; ++y)
                for (unsigned x = 0; x < width; ++x) {
                    const auto i = y * ma.value().rowStride + x * 4;
                    for (unsigned c = 0; c < 3; ++c) {
                        ma.value().data[i + c] =
                            std::uint8_t(x * 7 + y * 13 + c * 19 + frame * 3);
                        mb.value().data[i + c] =
                            std::uint8_t((x + 3) * 7 + y * 13 + c * 19 + frame * 3);
                    }
                    ma.value().data[i + 3] = y > 59 ? 0 : 255;
                    mb.value().data[i + 3] = y < 4 ? 0 : 255;
                }
            std::vector<std::uint8_t> savedA(ma.value().data, ma.value().data + bytes);
            std::vector<std::uint8_t> savedB(mb.value().data, mb.value().data + bytes);
            auto la = std::move(wa).value().publish(immediateCompletion());
            auto lb = std::move(wb).value().publish(immediateCompletion());
            if (!la || !lb)
                return 1;
            ImageSurface first{descriptor, la.value()}, second{descriptor, lb.value()};
            s::FlowStitchOptions options;
            options.compensate = true;
            options.temporalState = &cpuState;
            auto reference = s::stitchFlowSeams(
                {savedA.data(), ma.value().rowStride, descriptor},
                {savedB.data(), mb.value().rowStride, descriptor}, options);
            options.temporalState = &nativeState;
            options.acceleratedBlend = gpu.value().get();
            auto result = recipes::traditional::stitchMetalFlowSeams(
                first, second, *pool.value(), options);
            if (!reference || !result ||
                reference.value().seam.pixels != result.value().seam.pixels ||
                reference.value().boundaries.firstImageLastValidRow !=
                    result.value().boundaries.firstImageLastValidRow ||
                reference.value().boundaries.secondImageFirstValidRow !=
                    result.value().boundaries.secondImageFirstValidRow ||
                std::memcmp(savedA.data(), ma.value().data, bytes) ||
                std::memcmp(savedB.data(), mb.value().data, bytes))
                return 1;
            if (frame == 0) {
                auto independent = options;
                independent.temporalState = nullptr;
                auto invoke = [&] {
                    return recipes::traditional::stitchMetalFlowSeams(
                        first, second, *pool.value(), independent);
                };
                auto async = std::async(std::launch::async, invoke);
                auto one = invoke();
                auto two = async.get();
                if (!one || !two || one.value().seam.pixels != two.value().seam.pixels)
                    return 1;
                auto failedWrite = pool.value()->acquireImage(descriptor);
                if (!failedWrite)
                    return 1;
                auto failed = std::make_shared<CompletionSource>();
                failed->signalFailed(
                    makeError(domain::platform, ErrorCode::deviceLost, "test"));
                auto failedLease =
                    std::move(failedWrite).value().publish(Completion{failed});
                if (!failedLease)
                    return 1;
                if (recipes::traditional::stitchMetalFlowSeams(
                        ImageSurface{descriptor, failedLease.value()}, second,
                        *pool.value(), independent))
                    return 1;
                auto after = invoke();
                if (!after || after.value().seam.pixels != one.value().seam.pixels)
                    return 1;
                StatisticsProxy proxy{histogram, true};
                independent.exposure.statisticsComputer = &proxy;
                auto external = invoke();
                if (!external || external.value().seam.pixels != one.value().seam.pixels ||
                    std::memcmp(savedA.data(), ma.value().data, bytes) ||
                    std::memcmp(savedB.data(), mb.value().data, bytes)) return 1;
            }
        }
    }
    return failures ? 1 : 0;
}
