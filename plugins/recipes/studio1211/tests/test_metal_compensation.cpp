#include "pano/platforms/host/compensation_correct.hpp"
#include "pano/recipes/studio1211/metal_compensation.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include <cstdio>
#include <cstring>
#include <random>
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
