#include "pano/platforms/gles/context.hpp"
#include "pano/recipes/studio1211/multiband.hpp"
#include "pano/recipes/traditional/gles_blend.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
using namespace pano;
namespace s = pano::recipes::studio1211;
int main() {
    platforms::gles::GlesContext probe;
    auto ready = probe.initialize();
    if (!ready || probe.deviceInfo().softwareRasterizer)
        return 77;
    auto current = reinterpret_cast<platforms::gles::EglContext (*)()>(
        probe.api().procAddress("eglGetCurrentContext"));
    if (!current)
        return 1;
    const auto previous = current();
    auto gpu = recipes::traditional::makeGlesFlowSeamBlending();
    if (!gpu) {
        std::printf("%s\n", gpu.error().message().c_str());
        return 1;
    }
    if (current() != previous)
        return 1;
    unsigned seed = 17;
    for (auto size :
         {std::pair{1U, 1U}, {7U, 3U}, {33U, 17U}, {256U, 64U}, {1537U, 117U}, {7680U, 584U}})
        for (auto order : {ChannelOrder::rgba, ChannelOrder::bgra}) {
            ImageDescriptor d;
            d.width = size.first;
            d.height = size.second;
            d.channels = order;
            d.sample = SampleType::unorm8;
            d.bitsPerSample = 8;
            d.hasAlpha = true;
            auto a = platforms::host::ImageBuffer::allocate(d).value(), b = a;
            a.rowStride = b.rowStride = std::size_t(d.width) * 4 + 13;
            a.pixels.resize(a.rowStride * d.height);
            b.pixels.resize(b.rowStride * d.height);
            for (std::size_t i = 0; i < a.pixels.size(); ++i) {
                seed = seed * 1664525U + 1013904223U;
                a.pixels[i] = seed >> 24;
                seed = seed * 1664525U + 1013904223U;
                b.pixels[i] = seed >> 24;
            }
            platforms::host::WarpedMaskBoundaries bounds;
            for (unsigned x = 0; x < d.width; ++x) {
                bounds.firstImageLastValidRow.push_back((x * 13) % d.height);
                bounds.secondImageFirstValidRow.push_back((x * 7) % d.height);
            }
            auto start = std::chrono::steady_clock::now();
            auto actual = gpu.value()->multiband(a.span(), b.span(), bounds, 2);
            if (current() != previous)
                return 1;
            auto mid = std::chrono::steady_clock::now();
            auto expected =
                s::blendMultiBandLowHigh(a.span(), b.span(), bounds.firstImageLastValidRow,
                                         bounds.secondImageFirstValidRow);
            auto end = std::chrono::steady_clock::now();
            if (!actual || !expected) {
                std::puts("blend failed");
                return 1;
            }
            std::size_t errors = 0;
            unsigned maxError = 0;
            for (std::size_t i = 0; i < expected.value().pixels.size(); ++i)
                if (actual.value().pixels[i] != expected.value().pixels[i]) {
                    if (errors < 3)
                        std::printf("pixel %zu actual=%u expected=%u\n", i,
                                    actual.value().pixels[i], expected.value().pixels[i]);
                    ++errors;
                    maxError = std::max(maxError,
                                        unsigned(std::abs(int(actual.value().pixels[i]) -
                                                          int(expected.value().pixels[i]))));
                }
            std::printf("%ux%u errors=%zu max=%u GPU=%.2f CPU=%.2f ms\n", d.width, d.height,
                        errors, maxError,
                        std::chrono::duration<double, std::milli>(mid - start).count(),
                        std::chrono::duration<double, std::milli>(end - mid).count());
            if (errors)
                return 1;
            if (d.width == 33) {
                auto tightA = platforms::host::ImageBuffer::allocate(d).value(),
                     tightB = tightA;
                for (unsigned row = 0; row < d.height; ++row) {
                    std::memcpy(tightA.row(row), a.row(row), std::size_t(d.width) * 4);
                    std::memcpy(tightB.row(row), b.row(row), std::size_t(d.width) * 4);
                }
                auto tight = gpu.value()->multiband(tightA.span(), tightB.span(), bounds, 2);
                if (!tight || tight.value().pixels != expected.value().pixels)
                    return 1;
                for (int step : {1, 7}) {
                    s::MultiBandOptions options;
                    options.band_step = step;
                    auto ref = s::blendMultiBandLowHigh(
                        a.span(), b.span(), bounds.firstImageLastValidRow,
                        bounds.secondImageFirstValidRow, options);
                    auto result = gpu.value()->multiband(a.span(), b.span(), bounds, step);
                    if (!ref || !result || ref.value().pixels != result.value().pixels)
                        return 1;
                }
                // The shared helper must release EGL ownership between threads.
                auto work = [&] {
                    return gpu.value()->multiband(a.span(), b.span(), bounds, 2);
                };
                auto one = std::async(std::launch::async, work),
                     two = std::async(std::launch::async, work);
                auto x = one.get(), y = two.get();
                if (!x || !y || x.value().pixels != expected.value().pixels ||
                    y.value().pixels != expected.value().pixels)
                    return 1;
                if (gpu.value()->multiband(a.span(), b.span(), bounds, 0))
                    return 1;
                auto shortBounds = bounds;
                shortBounds.firstImageLastValidRow.pop_back();
                if (gpu.value()->multiband(a.span(), b.span(), shortBounds, 2))
                    return 1;
                for (float threshold : {0.5F, 0.99F})
                    for (bool compensate : {false, true}) {
                        s::ExposureGainField gains;
                        gains.upper.resize(d.width);
                        gains.lower.resize(d.width);
                        for (unsigned i = 0; i < d.width; ++i) {
                            gains.upper[i] = {.8F, 1.1F, 1.05F};
                            gains.lower[i] = {1.2F, .9F, .95F};
                        }
                        auto corrected =
                            s::applyExposureCompensation(a.span(), b.span(), gains);
                        if (!corrected)
                            return 1;
                        auto left = compensate ? corrected.value().upper.span() : a.span();
                        auto right = compensate ? corrected.value().lower.span() : b.span();
                        auto edges = s::updateWarpedMaskBoundaries(left, right, threshold);
                        if (!edges)
                            return 1;
                        auto reference = s::blendMultiBandLowHigh(
                            left, right, edges.value().firstImageLastValidRow,
                            edges.value().secondImageFirstValidRow);
                        auto composed = gpu.value()->compose(
                            a.span(), b.span(), compensate ? &gains : nullptr, threshold, 2);
                        if (!reference || !composed ||
                            reference.value().pixels != composed.value().seam.pixels ||
                            edges.value().firstImageLastValidRow !=
                                composed.value().boundaries.firstImageLastValidRow ||
                            edges.value().secondImageFirstValidRow !=
                                composed.value().boundaries.secondImageFirstValidRow)
                            return 1;
                    }
            }
        }
    gpu.value().reset();
    if (current() != previous)
        return 1;
}
