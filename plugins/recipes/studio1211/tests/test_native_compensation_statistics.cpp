#include <cstdio>
#include <cstring>
#include <random>
#include "pano/recipes/studio1211/gles_compensation_statistics.hpp"

using namespace pano;
namespace h = pano::platforms::host;
template<class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)));
}
int main() {
    // Pixel collectors do not require a GL context; exercise the exact adapter
    // selected in the board pipeline on CPU-only test hosts as well.
    platforms::gles::GlesContext context;
    auto fast = recipes::studio1211::makeGlesCompensationStatistics(context);
    std::mt19937 rng(48712);
    for (unsigned test = 0; test < 8; ++test) {
        ImageDescriptor d;
        d.width = test < 4 ? 193 : 960; d.height = test < 4 ? 97 : 96;
        d.sample = SampleType::unorm8; d.bitsPerSample = 8; d.hasAlpha = true;
        d.channels = test % 2 ? ChannelOrder::rgba : ChannelOrder::bgra;
        auto a = h::ImageBuffer::allocate(d), b = h::ImageBuffer::allocate(d);
        if (!a || !b) return 1;
        for (unsigned y = 0; y < d.height; ++y) for (unsigned x = 0; x < d.width; ++x) {
            auto* p = a.value().pixels.data() + y * a.value().rowStride + x * 4;
            auto* q = b.value().pixels.data() + y * b.value().rowStride + x * 4;
            for (unsigned c = 0; c < 3; ++c) {
                p[c] = static_cast<std::uint8_t>(rng());
                q[c] = test % 3 ? p[c] : static_cast<std::uint8_t>(rng());
            }
            p[3] = test % 4 == 0 ? 255 : (y < d.height - 3 ? 255 : 252);
            q[3] = test % 4 == 0 ? 255 : (y > 2 ? 255 : 252);
        }
        auto hist = h::collectHistogramStatistics(a.value().span(), b.value().span(), 0.3F, 0.95F);
        auto native = fast->histogram(a.value().span(), b.value().span(), 0.3F, 0.95F);
        if (!hist || !native) return 1;
        const auto& u = hist.value(); const auto& v = native.value();
        if (!same(u.histogram,v.histogram) || !same(u.gray,v.gray) || !same(u.matches,v.matches) ||
            !same(u.validLeft,v.validLeft) || !same(u.validRight,v.validRight) ||
            !same(u.comparison.pixels,v.comparison.pixels)) {
            std::puts("native histogram differs"); return 1;
        }
        auto edge = h::collectEdgeFrameInput(a.value().span(), b.value().span(), 0.08F);
        auto ne = fast->edge(a.value().span(), b.value().span(), 0.08F);
        if (!edge || !ne) return 1;
        for (unsigned i = 0; i < 4; ++i) if (!same(edge.value().curves[i],ne.value().curves[i])) return 1;
        for (unsigned i = 0; i < 3; ++i) if (!same(edge.value().columns[i],ne.value().columns[i])) return 1;
        for (unsigned i = 0; i < 2; ++i)
            if (!same(edge.value().histogram[i],ne.value().histogram[i]) ||
                !same(edge.value().lightInfos[i],ne.value().lightInfos[i])) return 1;
        h::ColorColumnGeometry geometry;
        geometry.validLeft=u.validLeft; geometry.validRight=u.validRight;
        geometry.columnBlocks.resize(d.width);
        for (unsigned x=0;x<d.width;++x) geometry.columnBlocks[x]=x*64/d.width;
        geometry.blockTrusted.fill(test % 2);
        auto color=h::collectColorStatistics(a.value().span(),b.value().span(),u.comparison.span(),geometry);
        auto nc=fast->color(a.value().span(),b.value().span(),u.comparison.span(),geometry);
        if (!color || !nc || !same(color.value().counts,nc.value().counts) || !same(color.value().y,nc.value().y) ||
            !same(color.value().cb,nc.value().cb) || !same(color.value().cr,nc.value().cr)) {
            std::puts("native color differs"); return 1;
        }
    }
    std::puts("Guarded native half collectors match portable output bit-for-bit");
    return 0;
}
