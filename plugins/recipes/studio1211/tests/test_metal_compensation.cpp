#include "pano/platforms/host/compensation_correct.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/recipes/studio1211/metal_compensation.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
using namespace pano;
namespace host = pano::platforms::host;
using pano::recipes::studio1211::MetalCompensation;
int main() {
    auto gpu = MetalCompensation::create();
    if (!gpu) {
        std::puts(gpu.error().describe().c_str());
#if defined(__APPLE__)
        return 1;
#else
        return 77;
#endif
    }
    std::mt19937 rng(628);
    unsigned errors = 0;
    auto compare = [&](const host::ImageBuffer &a, const host::ImageBuffer &b, const char *label) {
        std::size_t diff = 0, first = 0;
        for (std::size_t i = 0; i < a.pixels.size(); i++)
            if (a.pixels[i] != b.pixels[i]) {
                if (!diff)
                    first = i;
                diff++;
            }
        if (diff) {
            std::printf("%s %ux%u: %zu differences; first %zu: CPU %u GPU %u\n", label,
                        a.descriptor.width, a.descriptor.height, diff, first, a.pixels[first],
                        b.pixels[first]);
            std::printf("pixel CPU %u,%u,%u,%u GPU %u,%u,%u,%u\n", a.pixels[first / 4 * 4],
                        a.pixels[first / 4 * 4 + 1], a.pixels[first / 4 * 4 + 2],
                        a.pixels[first / 4 * 4 + 3], b.pixels[first / 4 * 4],
                        b.pixels[first / 4 * 4 + 1], b.pixels[first / 4 * 4 + 2],
                        b.pixels[first / 4 * 4 + 3]);
            ++errors;
        }
    };
    auto sameVector = [&](const auto &a, const auto &b, const char *label) {
        if (a.size() != b.size()) {
            std::printf("%s size differs\n", label);
            ++errors;
            return;
        }
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] != b[i]) {
                if (diff++ < 3)
                    std::printf("%s[%zu] CPU %.9g GPU %.9g\n", label, i, double(a[i]),
                                double(b[i]));
            }
        if (diff) {
            std::printf("%s: %zu differences\n", label, diff);
            ++errors;
        }
    };
    for (unsigned iter = 0; iter < 16; ++iter) {
        ImageDescriptor d;
        d.width = iter == 15 ? 1920 : 32 + iter * 31;
        d.height = iter == 15 ? 146 : 19 + iter * 11;
        d.sample = SampleType::unorm8;
        d.bitsPerSample = 8;
        d.channels = iter % 2 ? ChannelOrder::rgba : ChannelOrder::bgra;
        d.hasAlpha = true;
        auto a = host::ImageBuffer::allocate(d).value(), b = host::ImageBuffer::allocate(d).value();
        for (unsigned y = 0; y < d.height; ++y)
            for (unsigned x = 0; x < d.width; ++x) {
                for (unsigned k = 0; k < 3; ++k) {
                    a.row(y)[4 * x + k] = uint8_t(rng());
                    b.row(y)[4 * x + k] =
                        iter % 3 ? uint8_t(std::clamp(
                                       int(a.row(y)[4 * x + k]) + int(rng() % 21) - 10, 0, 255))
                                 : uint8_t(rng());
                }
                a.row(y)[4 * x + 3] = iter == 0                ? 0
                                      : iter == 1              ? 255
                                      : y < d.height - (x % 7) ? uint8_t(252 + rng() % 4)
                                                               : 0;
                b.row(y)[4 * x + 3] = iter == 0   ? 0
                                      : iter == 1 ? 255
                                      : y > x % 9 ? uint8_t(252 + rng() % 4)
                                                  : 0;
            }
        float masked = iter % 2 ? .18f : .0f, valid = iter % 2 ? .22f : 1.0f;
        auto ch = host::collectHistogramStatistics(a.span(), b.span(), masked, valid),
             gh = gpu.value()->histogram(a.span(), b.span(), masked, valid);
        if (!ch || !gh) {
            std::puts((!ch ? ch.error() : gh.error()).describe().c_str());
            return 1;
        }
        compare(ch.value().comparison, gh.value().comparison, "histogram mask");
        sameVector(ch.value().validLeft, gh.value().validLeft, "valid left");
        sameVector(ch.value().validRight, gh.value().validRight, "valid right");
        sameVector(ch.value().matches, gh.value().matches, "matches");
        sameVector(ch.value().gray, gh.value().gray, "gray");
        sameVector(ch.value().histogram, gh.value().histogram, "histogram");
        host::ColorColumnGeometry geom;
        geom.validLeft = ch.value().validLeft;
        geom.validRight = ch.value().validRight;
        geom.columnBlocks.resize(d.width);
        for (auto &block : geom.columnBlocks)
            block = rng() % 64;
        for (auto &trust : geom.blockTrusted)
            trust = rng() % 2;
        auto cc = host::collectColorStatistics(a.span(), b.span(), ch.value().comparison.span(),
                                               geom),
             gc = gpu.value()->color(a.span(), b.span(), ch.value().comparison.span(), geom);
        if (!cc || !gc) {
            std::puts((!cc ? cc.error() : gc.error()).describe().c_str());
            return 1;
        }
        sameVector(cc.value().counts, gc.value().counts, "color counts");
        sameVector(cc.value().y, gc.value().y, "color Y");
        sameVector(cc.value().cr, gc.value().cr, "color Cr");
        sameVector(cc.value().cb, gc.value().cb, "color Cb");
        auto ce = host::collectEdgeFrameInput(a.span(), b.span(), .08f),
             ge = gpu.value()->edge(a.span(), b.span(), .08f);
        if (!ce || !ge) {
            std::puts((!ce ? ce.error() : ge.error()).describe().c_str());
            return 1;
        }
        for (unsigned i = 0; i < 3; ++i)
            sameVector(ce.value().columns[i], ge.value().columns[i], "edge columns");
        for (unsigned i = 0; i < 4; ++i)
            sameVector(ce.value().curves[i], ge.value().curves[i], "edge curves");
        for (unsigned i = 0; i < 2; ++i) {
            sameVector(ce.value().histogram[i], ge.value().histogram[i], "edge histogram");
            sameVector(ce.value().lightInfos[i], ge.value().lightInfos[i], "edge infos");
        }
    }
    for (unsigned iteration = 0; iteration < 20; iteration++) {
        ImageDescriptor d;
        d.width = iteration == 0 ? 1 : 128 + iteration * 7;
        d.height = iteration == 0 ? 2 : 63 + iteration * 3;
        if (iteration == 16) { d.width = 7680; d.height = 1536; }
        d.channels = iteration % 2 ? ChannelOrder::bgra : ChannelOrder::rgba;
        d.sample = SampleType::unorm8;
        d.bitsPerSample = 8;
        d.hasAlpha = true;
        d.color.transfer = ColorSpec::Transfer::linear;
        auto a = host::ImageBuffer::allocate(d), b = host::ImageBuffer::allocate(d);
        if (!a || !b)
            return 1;
        for (auto *image : {&a.value(), &b.value()})
            for (auto &value : image->pixels)
                value = std::uint8_t(rng());
        for (std::size_t i = 3; i < a.value().pixels.size(); i += 4) {
            a.value().pixels[i] = 251 + (rng() % 5);
            b.value().pixels[i] = 251 + (rng() % 5);
        }
        if (iteration >= 17) {
            for (auto* image : {&a.value(), &b.value()}) {
                std::fill(image->pixels.begin(), image->pixels.end(), iteration == 18 ? 255 : 0);
                if (iteration == 19)
                    for (std::size_t index = 0; index < image->pixels.size(); index += 251)
                        image->pixels[index] = 1;
            }
        }
        // Padded host rows must be unpacked correctly before GPU dispatch.
        std::size_t stride = std::size_t(d.width) * 4 + 12;
        std::vector<std::uint8_t> padded(stride * d.height, 0xFF);
        for (unsigned y = 0; y < d.height; y++)
            std::copy_n(a.value().row(y), d.width * 4, padded.data() + y * stride);
        host::ImageSpan first{padded.data(), stride, d};
        const unsigned top = iteration == 16 ? 476 : 1;
        const unsigned roi = iteration == 16 ? 584 : d.height - 1;
        const unsigned dw = iteration == 16 ? 1920 : (iteration ? 97 + iteration * 3 : 1);
        const unsigned dh = iteration == 16 ? 146 : (iteration ? 37 + iteration : 1);
        auto x = host::prepareCompensationImages(first, b.value().span(), top, roi, dw, dh);
        auto y = gpu.value()->prepare(first, b.value().span(), top, roi, dw, dh);
        if (!x || !y) {
            std::puts((!x ? x.error() : y.error()).describe().c_str());
            return 1;
        }
        for (unsigned eye = 0; eye < 2; eye++) {
            compare(x.value().cropped[eye], y.value().cropped[eye], "crop");
            compare(x.value().statistics[eye], y.value().statistics[eye], "blur");
        }
        {
            auto views = gpu.value()->prepareViews(first, b.value().span(), top, roi, dw, dh);
            if (!views)
                return 1;
            for (unsigned eye = 0; eye < 2; ++eye)
                for (unsigned row = 0; row < dh; ++row)
                    if (std::memcmp(views.value().statistics[eye].row(row),
                                    y.value().statistics[eye].row(row), dw * 4))
                        return 1;
            // Shared provider returns independently owned images for concurrent sessions.
            auto other=gpu.value()->prepareViews(first,b.value().span(),top,roi,dw,dh);
            if(!other)return 1;
            auto hist = gpu.value()->histogram(views.value().statistics[0],
                                               views.value().statistics[1], .18f, .22f);
            auto expected = host::collectHistogramStatistics(
                y.value().statistics[0].span(), y.value().statistics[1].span(), .18f, .22f);
            if (!hist || !expected)
                return 1;
            sameVector(hist.value().gray, expected.value().gray, "resident statistics");
            std::thread release(
                [owner = std::move(views.value().owner)]() mutable { owner.reset(); });
            release.join();
        }
        host::AiCompensation gains;
        for (unsigned eye = 0; eye < 2; eye++) {
            gains.verticalAlpha[eye].resize(d.height);
            gains.horizontalFactors[eye].resize(d.width * 4);
            gains.edgeGains[eye].resize(d.width * 3);
            for (auto &f : gains.verticalAlpha[eye])
                f = float(rng() % 1001) / 1000;
            for (auto &f : gains.horizontalFactors[eye])
                f = float(rng() % 2500) / 1000;
            for (auto &f : gains.edgeGains[eye])
                f = float(int(rng() % 1001) - 500) / 1000;
        }
        host::WarpedMaskBoundaries bounds;
        bounds.firstImageLastValidRow.resize(d.width);
        bounds.secondImageFirstValidRow.resize(d.width);
        std::vector<std::int32_t> seam(d.width);
        for(unsigned col=0;col<d.width;col++) {
            bounds.firstImageLastValidRow[col]=rng()%d.height;
            bounds.secondImageFirstValidRow[col]=rng()%(d.height+1);
            seam[col]=rng()%d.height;
        }
        for(auto device:{host::CompensationDevice::keepTranslucent,host::CompensationDevice::suppressTranslucent}) {
            auto expected=host::blendCompensatedSeam(first,b.value().span(),bounds,seam,gains,device);
            auto actual=gpu.value()->blend(first,b.value().span(),bounds,seam,gains,device);
            if(!expected||!actual){std::puts((!expected?expected.error():actual.error()).describe().c_str());return 1;}
            compare(expected.value(),actual.value(),"compensated blend");
        }
        auto c = host::correctCompensation(first, b.value().span(), gains,
                                           host::CompensationDevice::keepTranslucent);
        auto e = gpu.value()->correct(first, b.value().span(), gains);
        if (!c || !e) {
            std::puts((!c ? c.error() : e.error()).describe().c_str());
            return 1;
        }
        for (unsigned eye = 0; eye < 2; eye++)
            compare(c.value()[eye], e.value()[eye], "correct");
        if (iteration == 16) {
            auto pool = host::HostResourcePool::create();
            auto left = pool->acquireImage(d), right = pool->acquireImage(d);
            if (!left || !right) return 1;
            auto l = pool->bytesFor(left.value().descriptor()), r = pool->bytesFor(right.value().descriptor());
            if (!l || !r || !gpu.value()->correctInto(first, b.value().span(), gains,
                    {l.value(), r.value()}, {d.width*4U, d.width*4U})) return 1;
            if (std::memcmp(l.value().data(), c.value()[0].pixels.data(), l.value().size()) ||
                std::memcmp(r.value().data(), c.value()[1].pixels.data(), r.value().size())) return 1;
            host::ImageSpan nativeLeft{l.value().data(), d.width*4U, d}, nativeRight{r.value().data(), d.width*4U, d};
            auto resident=MetalCompensation::create(true);if(!resident)return 1;
            auto held=resident.value()->prepareViews(nativeLeft,nativeRight,top,roi,dw,dh);
            if(!held){std::puts(held.error().describe().c_str());return 1;}
            if(resident.value()->prepareViews(nativeLeft,nativeRight,top,roi,dw,dh))return 1;
            auto stats=resident.value()->histogram(held.value().statistics[0],held.value().statistics[1],.18f,.22f);
            auto expectedStats=host::collectHistogramStatistics(held.value().statistics[0],held.value().statistics[1],.18f,.22f);
            if(!stats||!expectedStats)return 1;
            sameVector(stats.value().gray,expectedStats.value().gray,"resident GPU histogram");
            std::thread release([owner=std::move(held.value().owner)]() mutable {owner.reset();});release.join();
            if(!resident.value()->prepareViews(nativeLeft,nativeRight,top,roi,dw,dh))return 1;
            auto batch=resident.value()->prepareAnalysis(nativeLeft,nativeRight,top,roi,dw,dh,.18f,.22f,.08f);
            if(!batch){std::puts(batch.error().describe().c_str());return 1;}
            if(!batch.value().collected.histogram.comparison.pixels.empty())return 1;
            if(resident.value()->prepareAnalysis(nativeLeft,nativeRight,top,roi,dw,dh,.18f,.22f,.08f))return 1;
            auto va=batch.value().prepared.statistics[0],vb=batch.value().prepared.statistics[1];
            auto expectedHist=host::collectHistogramStatistics(va,vb,.18f,.22f);
            auto expectedEdge=host::collectEdgeFrameInput(va,vb,.08f);
            if(!expectedHist||!expectedEdge)return 1;
            sameVector(batch.value().collected.histogram.histogram,expectedHist.value().histogram,"batch histogram");
            sameVector(batch.value().collected.histogram.gray,expectedHist.value().gray,"batch gray");
            for(unsigned eye=0;eye<2;++eye)sameVector(batch.value().collected.edge.lightInfos[eye],expectedEdge.value().lightInfos[eye],"batch edge");
            host::ColorColumnGeometry geometry;geometry.validLeft=expectedHist.value().validLeft;geometry.validRight=expectedHist.value().validRight;
            geometry.columnBlocks.resize(dw);for(size_t x=0;x<dw;++x)geometry.columnBlocks[x]=int(x%64);
            auto expectedColor=host::collectColorStatistics(va,vb,expectedHist.value().comparison.span(),geometry);
            auto actualColor=resident.value()->color(va,vb,batch.value().collected.comparison(),geometry);
            if(!expectedColor||!actualColor)return 1;
            sameVector(expectedColor.value().y,actualColor.value().y,"batch mask to color");
            // The mask's own owner keeps the frame scratch pinned after prepared views leave.
            batch.value().prepared.owner.reset();
            if(resident.value()->prepareViews(nativeLeft,nativeRight,top,roi,dw,dh))return 1;
            batch.value().collected.owner.reset();
            if(!resident.value()->prepareViews(nativeLeft,nativeRight,top,roi,dw,dh))return 1;

            auto ref = host::prepareCompensationImages(nativeLeft, nativeRight, top, roi, dw, dh);
            auto native = gpu.value()->prepare(nativeLeft, nativeRight, top, roi, dw, dh);
            if (!ref || !native) return 1;
            for (unsigned eye=0; eye<2; ++eye) {
                compare(ref.value().cropped[eye], native.value().cropped[eye], "shared crop");
                compare(ref.value().statistics[eye], native.value().statistics[eye], "shared blur");
            }
        }
        gains.verticalAlpha[0][0] = 2;
        if (gpu.value()->correct(first, b.value().span(), gains))
            return 1;
        if (gpu.value()->prepare(first, b.value().span(), d.height, 1, 1, 1))
            return 1;
    }
    std::printf("Metal compensation mismatching comparisons: %u\n", errors);
    return errors ? 1 : 0;
}
