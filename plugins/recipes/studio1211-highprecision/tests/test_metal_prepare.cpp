#include "pano/recipes/highprecision/metal_prepare.hpp"
#include "pano/recipes/highprecision/tensor.hpp"
#include "pano/platforms/host/resource_pool.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include <bit>
#include <cstdio>
#include <cstring>
#include <random>
using namespace pano;
using namespace pano::recipes::highprecision;
int main() {
#if !defined(__APPLE__)
    return 77;
#else
    auto gpu = MetalPrepare::create();
    if (!gpu) {
        std::fprintf(stderr, "%s\n", gpu.error().message().c_str());
        return 1;
    }
    // Whole-page lease storage: GPU pack/unpack must use the exact backing,
    // preserve byte quantization, and never wrap partial/unaligned pages.
    {
        namespace host = platforms::host; namespace metal = platforms::metal;
        auto pool = host::HostResourcePool::create();
        ImageDescriptor d; d.width = 512; d.height = 128;
        d.sample = SampleType::unorm8; d.channels = ChannelOrder::bgra;
        d.bitsPerSample = 8; d.hasAlpha = true;
        auto lease = pool->acquireImage(d);
        if (!lease) return 1;
        auto bytes = pool->bytesFor(lease.value().descriptor());
        if (!bytes || reinterpret_cast<std::uintptr_t>(bytes.value().data()) % 65536) return 1;
        metal::MetalContext ctx;
        if (!ctx.initialize("#include <metal_stdlib>\nusing namespace metal;", false)) return 1;
        metal::AutoreleasePool autorelease(ctx.runtime());
        auto borrowed = metal::borrowSharedBuffer(ctx.runtime(), ctx.device(), bytes.value().data(), bytes.value().size());
        if (!borrowed || ctx.runtime().send<void*>(borrowed, "contents") != bytes.value().data() ||
            metal::borrowSharedBuffer(ctx.runtime(), ctx.device(), bytes.value().data()+1, bytes.value().size()-1) ||
            metal::borrowSharedBuffer(ctx.runtime(), ctx.device(), bytes.value().data(), bytes.value().size()-1)) return 1;
        for (std::size_t i=0; i<bytes.value().size(); ++i) bytes.value()[i] = i * 13;
        host::ImageSpan source{bytes.value().data(), d.width * 4, d};
        auto expected = packTensor(source);
        auto packed = gpu.value()->pack(source, 0);
        if (!expected || !packed || std::memcmp(expected.value().data(), packed.value().data(), expected.value().size()*4)) return 1;
        {
            auto ticket = gpu.value()->startPackPair({source, source});
            if (!ticket || gpu.value()->startPackPair({source, source}) || gpu.value()->pack(source, 0)) return 1;
            auto finished = ticket.value()->wait();
            if (!finished || std::memcmp(expected.value().data(), finished.value()[0].data(), expected.value().size()*4)) return 1;
            if (!ticket.value()->wait()) return 1; // idempotent completion
        }
        { // Early return/model failure path: destructor drains before source release.
            auto ticket = gpu.value()->startPackPair({source, source});
            if (!ticket) return 1;
        }
        if (!gpu.value()->pack(source, 0)) return 1;
        {
            auto owner = MetalPrepare::create();
            if (!owner) return 1;
            auto ticket = owner.value()->startPackPair({source, source});
            if (!ticket) return 1;
            owner.value().reset(); // ticket pins context and scratch storage
            auto finished = ticket.value()->wait();
            if (!finished || std::memcmp(expected.value().data(), finished.value()[1].data(), expected.value().size()*4)) return 1;
        }
        auto invalid = source; invalid.descriptor.width = 0;
        if (gpu.value()->startPackPair({source, invalid}) || !gpu.value()->pack(source, 0)) return 1;
        platforms::apple::CoreMlTensor tensor{"image", {1,3,d.height,d.width}};
        std::array<std::size_t,4> strides{3*d.width*d.height,d.width*d.height,d.width,1};
        platforms::apple::CoreMlOutputView view{expected.value().data(), &tensor, strides};
        auto reference = unpackTensor(expected.value(), d.width, d.height);
        if (!reference || !gpu.value()->unpackTo(view, bytes.value(), d.width*4) ||
            std::memcmp(reference.value().pixels.data(), bytes.value().data(), bytes.value().size())) return 1;
        if (gpu.value()->unpackTo(view, bytes.value().first(4), d.width*4)) return 1;
    }
    std::mt19937 random(1701);
    for (auto size :
         {std::pair{1536U, 192U}, {1539U, 197U}, {3840U, 384U}, {6000U, 600U}, {7680U, 768U}}) {
        for (auto order : {ChannelOrder::rgba, ChannelOrder::bgra}) {
            ImageDescriptor d;
            d.width = size.first;
            d.height = size.second;
            d.sample = SampleType::unorm8;
            d.bitsPerSample = 8;
            d.channels = order;
            d.hasAlpha = true;
            std::size_t stride = d.width * 4 + 28;
            std::vector<std::uint8_t> data(stride * d.height);
            for (auto &v : data)
                v = static_cast<std::uint8_t>(random());
            platforms::host::ImageSpan image{data.data(), stride, d};
            auto reference = packTensor(image);
            auto packed = gpu.value()->pack(image, 0);
            if (!reference || !packed ||
                std::memcmp(reference.value().data(), packed.value().data(),
                            reference.value().size() * 4)) {
                std::fprintf(stderr, "pack mismatch\n");
                return 1;
            }
            // A second slot must not overwrite the first borrowed tensor.
            auto second = gpu.value()->pack(image, 1);
            if (!second || std::memcmp(reference.value().data(), packed.value().data(),
                                       reference.value().size() * 4))
                return 1;
            auto different = data;
            for (auto &v : different)
                v ^= 0xff;
            platforms::host::ImageSpan other{different.data(), stride, d};
            auto otherReference = packTensor(other);
            auto pair = gpu.value()->packPair({image, other});
            if (!pair || !otherReference ||
                std::memcmp(reference.value().data(), pair.value()[0].data(),
                            reference.value().size() * 4) ||
                std::memcmp(otherReference.value().data(), pair.value()[1].data(),
                            otherReference.value().size() * 4))
                return 1;
            auto cpu = prepareImage(image), metal = gpu.value()->prepare(image);
            if (!cpu || !metal) {
                std::fprintf(stderr, "prepare failed\n");
                return 1;
            }
            if (cpu.value().image.pixels != metal.value().image.pixels ||
                std::memcmp(cpu.value().color.data(), metal.value().color.data(),
                            cpu.value().color.size() * 4) ||
                std::memcmp(cpu.value().mask.data(), metal.value().mask.data(),
                            cpu.value().mask.size() * 4)) {
                std::fprintf(stderr, "mismatch %u x %u\n", d.width, d.height);
                return 1;
            }
        }
    }

    for (bool half : {false, true}) {
        for (std::size_t strideX : {1U, 2U}) {
            platforms::apple::CoreMlTensor tensor{"image",
                                                  {1, 3, 32, 64},
                                                  half ? platforms::apple::CoreMlDataType::float16
                                                       : platforms::apple::CoreMlDataType::float32};
            std::vector<std::size_t> strides{1, 32 * (64 * strideX + 7) + 13, 64 * strideX + 7,
                                             strideX};
            std::size_t extent = 2 * strides[1] + 31 * strides[2] + 63 * strides[3] + 1;
            std::vector<float> floats(extent, std::bit_cast<float>(0x7fc00000U));
            std::vector<std::uint16_t> halves(extent, 0x7e00);
            for (unsigned c = 0; c < 3; ++c)
                for (unsigned y = 0; y < 32; ++y)
                    for (unsigned x = 0; x < 64; ++x) {
                        auto at = c * strides[1] + y * strides[2] + x * strides[3];
                        std::uint32_t bits = random();
                        if ((bits & 0x7f800000U) == 0x7f800000U)
                            bits ^= 0x00800000;
                        floats[at] = std::bit_cast<float>(bits);
                        halves[at] = random();
                        if ((halves[at] & 0x7c00) == 0x7c00)
                            halves[at] ^= 0x0400;
                    }
            platforms::apple::CoreMlOutputView view{
                half ? static_cast<void *>(halves.data()) : floats.data(), &tensor, strides};
            auto dense = view.copy();
            if (!dense)
                return 1;
            auto cpu = unpackTensor(dense.value(), 64, 32), actual = gpu.value()->unpack(view);
            if (!actual || !cpu || actual.value().pixels != cpu.value().pixels) {
                std::fprintf(stderr, "unpack mismatch half=%d stride=%zu\n", half, strideX);
                return 1;
            }
            floats[extent - 1] = std::bit_cast<float>(0x7fc00000U);
            halves[extent - 1] = 0x7e00;
            if (gpu.value()->unpack(view)) {
                std::fprintf(stderr, "accepted nonfinite output\n");
                return 1;
            }
        }
    }
    std::puts("Metal preparation matches CPU bytes and float bits across all geometries");
    return 0;
#endif
}
