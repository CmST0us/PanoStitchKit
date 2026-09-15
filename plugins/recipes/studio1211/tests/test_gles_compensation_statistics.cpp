#include <cstring>
#include <cstdio>
#include "pano/recipes/studio1211/gles_compensation_statistics.hpp"

using namespace pano;
int main() {
    platforms::gles::GlesContext context;
    if (!context.initialize()) return 77;
    auto statistics = recipes::studio1211::makeGlesCompensationStatistics(context);
    for (auto channels : {ChannelOrder::rgba, ChannelOrder::bgra}) {
        ImageDescriptor d;
        d.width = 321; d.height = 129; d.channels = channels;
        d.sample = SampleType::unorm8; d.bitsPerSample = 8; d.hasAlpha = true;
        auto a = platforms::host::ImageBuffer::allocate(d);
        auto b = platforms::host::ImageBuffer::allocate(d);
        if (!a || !b) return 1;
        for (size_t i = 0; i < a.value().pixels.size(); ++i) {
            a.value().pixels[i] = static_cast<std::uint8_t>(i * 17 + i / 83);
            b.value().pixels[i] = static_cast<std::uint8_t>(i * 7 + i / 61);
        }
        auto full = statistics->prepare(a.value().span(), b.value().span(), 7, 108, 480, 48);
        auto views = statistics->prepareViews(a.value().span(), b.value().span(), 7, 108, 480, 48);
        if (!full || !views) return 1;
        // Retained views must remain valid while another frame reuses GPU scratch.
        a.value().pixels[0] ^= 255;
        auto next = statistics->prepareViews(a.value().span(), b.value().span(), 7, 108, 480, 48);
        if (!next) return 1;
        for (unsigned eye = 0; eye < 2; ++eye) {
            if (full.value().cropped[eye].pixels.empty()) return 1;
            for (unsigned y = 0; y < 48; ++y)
                if (std::memcmp(full.value().statistics[eye].span().row(y),
                    views.value().statistics[eye].row(y), 480 * 4)) {
                    std::puts("statistics-only preparation differs or view was overwritten");
                    return 1;
                }
        }
        if (statistics->prepareViews(a.value().span(), b.value().span(), 128, 2, 480, 48)) return 1;
    }
    std::puts("GLES statistics-only preparation parity and retained ownership passed");
    return 0;
}
