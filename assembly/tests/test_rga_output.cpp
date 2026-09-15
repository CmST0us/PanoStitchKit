#include <array>
#include <cstdio>
#include <cmath>
#include <vector>
#include <future>
#include "pano/platforms/gles/fence.hpp"
#include "pano/interop/dmabuf/heap.hpp"
#include "pano/platforms/gles/dmabuf_import.hpp"
#include "pano/platforms/gles/kernels/rgba8.hpp"
#include "pano/platforms/gles/transfer.hpp"
#include "pano/platforms/rockchip/rga.hpp"

using namespace pano;
namespace gl = pano::platforms::gles;
namespace dma = pano::interop::dmabuf;

Status verify(gl::GlesContext& context) {
    constexpr std::uint32_t width = 1280, height = 720;
    // Asymmetric stripes exercise orientation, saturation, NaN/Inf and reuse.
    constexpr std::array<std::uint16_t, 8> half{0, 0x3c00, 0x3800, 0xbc00, 0x7c00, 0x7e00, 0xfc00, 0x3400};
    constexpr std::array<std::uint8_t, 8> bytes{0, 255, 128, 0, 255, 0, 0, 64};
    auto rgba = dma::allocateFromHeap(width, height, dma::PixelFormat::rgba8);
    auto nv12 = dma::allocateFromHeap(width, height, dma::PixelFormat::nv12);
    if (!rgba) return rgba.error();
    if (!nv12) return nv12.error();
    gl::GlesResourceCache cache(context.api());
    gl::DmaBufImportCache imports(context);
    std::vector<std::uint16_t> pixels(width * height * 4);
    for (unsigned frame = 0; frame < 3; ++frame) {
        for (unsigned y = 0; y < height; ++y) for (unsigned x = 0; x < width; ++x) {
            unsigned stripe = (y / 90 + frame) % 8;
            for (unsigned c = 0; c < 3; ++c) pixels[(y * width + x) * 4 + c] = half[(stripe + (x >= width / 2 ? c : 0)) % 8];
            pixels[(y * width + x) * 4 + 3] = 0x3c00;
        }
        auto source = gl::uploadRgba16Float(context.api(), cache, "input", {pixels.data(), width, height, width * 8});
        auto target = imports.import("output", rgba.value());
        if (!source) return source.error();
        if (!target) return target.error();
        auto status = gl::kernels::encodeRgba8Into(context, source.value(), target.value().texture, width, height);
        if (!status) { context.api().glFinish(); return status; }
        auto fence = gl::publishFence(context.api(), context.display());
        if (!fence) { context.api().glFinish(); return fence.error(); }
        // The conversion worker has no GL context. Only the native completion
        // crosses threads; pixel contents must still match the synchronous path.
        auto converted = std::async(std::launch::async, [&, ready = fence.value()]() -> Status {
            if (auto ok = ready.wait(); !ok) return ok;
            return platforms::rockchip::convertDmaBuf(rgba.value(), nv12.value());
        });
        if (auto ok = converted.get(); !ok) return ok;
        auto rgbMap = dma::HeapMapping::map(rgba.value());
        auto yuvMap = dma::HeapMapping::map(nv12.value());
        if (!rgbMap) return rgbMap.error();
        if (!yuvMap) return yuvMap.error();
        if (auto ok = rgbMap.value().beginCpuAccess(); !ok) return ok;
        if (auto ok = yuvMap.value().beginCpuAccess(); !ok) { (void)rgbMap.value().endCpuAccess(); return ok; }
        bool valid = true;
        for (unsigned y = 0; y < height; ++y) for (unsigned x = 0; x < width; ++x) {
            std::array<unsigned, 3> expected{};
            for (unsigned c = 0; c < 3; ++c)
                expected[c] = bytes[(y / 90 + frame + (x >= width / 2 ? c : 0)) % 8];
            auto* rgb = rgbMap.value().data() + y * rgba.value().strideBytes + x * 4;
            const auto* yuv = yuvMap.value().data();
            unsigned luma = yuv[y * nv12.value().strideBytes + x];
            double l = 0.2126 * expected[0] + 0.7152 * expected[1] + 0.0722 * expected[2];
            int expectedY = std::lround(16 + 219 * l / 255);
            int expectedU = std::lround(128 + 224 * (expected[2] - l) / (255 * 1.8556));
            int expectedV = std::lround(128 + 224 * (expected[0] - l) / (255 * 1.5748));
            const auto* uv = yuv + nv12.value().strideBytes * nv12.value().storageHeight +
                (y / 2) * nv12.value().strideBytes + (x / 2) * 2;
            valid &= rgb[0] == expected[0] && rgb[1] == expected[1] && rgb[2] == expected[2] && rgb[3] == 255;
            valid &= std::abs(int(luma) - expectedY) <= 2;
            valid &= std::abs(int(uv[0]) - expectedU) <= 2 && std::abs(int(uv[1]) - expectedV) <= 2;
        }
        auto rgbEnd = rgbMap.value().endCpuAccess();
        auto yuvEnd = yuvMap.value().endCpuAccess();
        if (!rgbEnd) return rgbEnd;
        if (!yuvEnd) return yuvEnd;
        if (!valid) return makeError(domain::platform, ErrorCode::internalError, "Quantization, row order or RGA range mismatch");
    }
    if (imports.importCount() != 1 || imports.hitCount() != 2)
        return makeError(domain::platform, ErrorCode::internalError, "DMA-BUF import not reused");
    return success();
}
int main() {
    gl::GlesContext context;
    if (!context.initialize() || !gl::queryDmaBufImportSupport(context).basicImport ||
        !dma::heapAvailable(dma::HeapKind::systemUncached) || !platforms::rockchip::queryRgaSupport().available) return 77;
    auto result = verify(context);
    if (!result) { std::puts(result.error().describe().c_str()); return 1; }
    std::puts("GPU quantization, shared DMA-BUF, RGA range and buffer reuse passed");
    return 0;
}
