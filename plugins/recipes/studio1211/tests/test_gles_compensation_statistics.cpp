#include <cstring>
#include <cstdio>
#include "pano/recipes/studio1211/gles_compensation_statistics.hpp"

using namespace pano;
template <class T> bool same(const std::vector<T> &a, const std::vector<T> &b, const char *name) {
    if (a.size() != b.size()) {
        std::printf("%s size mismatch %zu %zu\n", name, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T))) {
            std::printf("%s[%zu]: host=%.10g gpu=%.10g\n", name, i, double(a[i]), double(b[i]));
            return false;
        }
    return true;
}
bool reductions(recipes::studio1211::AiCompensationStatistics &stats, ChannelOrder channels,
                unsigned seed) {
    namespace host = platforms::host;
    ImageDescriptor d;
    d.width = seed == 3 ? 1920 : seed % 2 ? 193 : 960;
    d.height = seed == 3 ? 384 : 129;
    d.channels = channels;
    d.sample = SampleType::unorm8;
    d.bitsPerSample = 8;
    d.hasAlpha = true;
    auto a = host::ImageBuffer::allocate(d), b = host::ImageBuffer::allocate(d);
    if (!a || !b)
        return false;
    unsigned rng = seed + 1;
    for (unsigned y = 0; y < d.height; ++y)
        for (unsigned x = 0; x < d.width; ++x) {
            for (unsigned c = 0; c < 3; ++c) {
                rng = rng * 1664525 + 1013904223;
                unsigned v = (rng >> 24);
                a.value().pixels[(y * d.width + x) * 4 + c] = v;
                b.value().pixels[(y * d.width + x) * 4 + c] =
                    seed % 3 == 0 ? v : std::uint8_t(v + (x % 7));
            }
            a.value().pixels[(y * d.width + x) * 4 + 3] = (seed % 3 == 0 || y < 115) ? 255 : 0;
            b.value().pixels[(y * d.width + x) * 4 + 3] = (seed % 3 == 0 || y > 12) ? 255 : 0;
        }
    const unsigned outputHeight = seed == 3 ? 384 : 96;
    auto full =
        stats.prepare(a.value().span(), b.value().span(), 0, d.height, d.width, outputHeight);
    auto gpu = stats.prepareAnalysis(a.value().span(), b.value().span(), 0, d.height, d.width,
                                     outputHeight, .18f, .22f, .08f);
    if (!full || !gpu) {
        std::puts((!full ? full.error() : gpu.error()).describe().c_str());
        return false;
    }
    auto first = full.value().statistics[0].span(), second = full.value().statistics[1].span();
    auto hist = host::collectHistogramStatistics(first, second, .18f, .22f);
    auto edge = host::collectEdgeFrameInput(first, second, .08f);
    if (!hist || !edge)
        return false;
    const auto &gh = gpu.value().collected.histogram;
    const auto &ge = gpu.value().collected.edge;
    bool ok = same(hist.value().validLeft, gh.validLeft, "validLeft") &&
              same(hist.value().validRight, gh.validRight, "validRight") &&
              same(hist.value().matches, gh.matches, "matches") &&
              same(hist.value().histogram, gh.histogram, "histogram") &&
              same(hist.value().gray, gh.gray, "gray");
    for (unsigned i = 0; i < 3; ++i)
        ok = same(edge.value().columns[i], ge.columns[i], "edge columns") && ok;
    for (unsigned i = 0; i < 4; ++i)
        ok = same(edge.value().curves[i], ge.curves[i], "edge curves") && ok;
    for (unsigned i = 0; i < 2; ++i)
        ok = same(edge.value().lightInfos[i], ge.lightInfos[i], "edge infos") &&
             same(edge.value().histogram[i], ge.histogram[i], "edge hist") && ok;
    host::ColorColumnGeometry geometry;
    geometry.validLeft = hist.value().validLeft;
    geometry.validRight = hist.value().validRight;
    geometry.columnBlocks.resize(d.width);
    for (unsigned x = 0; x < d.width; ++x)
        geometry.columnBlocks[x] = x % 64;
    for (unsigned x = 0; x < 64; ++x)
        geometry.blockTrusted[x] = x % 2;
    auto color =
        host::collectColorStatistics(first, second, hist.value().comparison.span(), geometry);
    auto gc = gpu.value().collected.collectColor(geometry);
    if (!color || !gc)
        return false;
    ok = same(color.value().counts, gc.value().counts, "color counts") &&
         same(color.value().y, gc.value().y, "color y") &&
         same(color.value().cr, gc.value().cr, "color cr") &&
         same(color.value().cb, gc.value().cb, "color cb") && ok;
    // An outstanding callback retains its textures and mask across a later frame.
    std::fill(a.value().pixels.begin(), a.value().pixels.end(), 255);
    auto later = stats.prepareAnalysis(a.value().span(), b.value().span(), 0, d.height, d.width,
                                       outputHeight, .18f, .22f, .08f);
    auto retained = gpu.value().collected.collectColor(geometry);
    if (!later || !retained)
        return false;
    ok = same(gc.value().y, retained.value().y, "retained color") && ok;
    geometry.columnBlocks[0] = 64;
    if (gpu.value().collected.collectColor(geometry))
        return false;
    return ok;
}
int main() {
    platforms::gles::GlesContext context;
    if (!context.initialize())
        return 77;
    auto statistics = recipes::studio1211::makeGlesCompensationStatistics(context);
    for (auto channels : {ChannelOrder::rgba, ChannelOrder::bgra}) {
        ImageDescriptor d;
        d.width = 321;
        d.height = 129;
        d.channels = channels;
        d.sample = SampleType::unorm8;
        d.bitsPerSample = 8;
        d.hasAlpha = true;
        auto a = platforms::host::ImageBuffer::allocate(d);
        auto b = platforms::host::ImageBuffer::allocate(d);
        if (!a || !b)
            return 1;
        for (size_t i = 0; i < a.value().pixels.size(); ++i) {
            a.value().pixels[i] = static_cast<std::uint8_t>(i * 17 + i / 83);
            b.value().pixels[i] = static_cast<std::uint8_t>(i * 7 + i / 61);
        }
        auto full = statistics->prepare(a.value().span(), b.value().span(), 7, 108, 480, 48);
        auto views = statistics->prepareViews(a.value().span(), b.value().span(), 7, 108, 480, 48);
        if (!full || !views)
            return 1;
        // Retained views must remain valid while another frame reuses GPU scratch.
        a.value().pixels[0] ^= 255;
        auto next = statistics->prepareViews(a.value().span(), b.value().span(), 7, 108, 480, 48);
        if (!next)
            return 1;
        for (unsigned eye = 0; eye < 2; ++eye) {
            if (full.value().cropped[eye].pixels.empty())
                return 1;
            for (unsigned y = 0; y < 48; ++y)
                if (std::memcmp(full.value().statistics[eye].span().row(y),
                                views.value().statistics[eye].row(y), 480 * 4)) {
                    std::puts("statistics-only preparation differs or view was overwritten");
                    return 1;
                }
        }
        if (statistics->prepareViews(a.value().span(), b.value().span(), 128, 2, 480, 48))
            return 1;
    }
    for (auto channels : {ChannelOrder::rgba, ChannelOrder::bgra})
        for (unsigned seed = 0; seed < 4; ++seed)
            if (!reductions(*statistics, channels, seed))
                return 1;
    std::puts("GLES statistics-only preparation parity and retained ownership passed");
    return 0;
}
