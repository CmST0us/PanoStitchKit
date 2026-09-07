#pragma once
#include "ai_metal_cache.hpp"
#include <array>
#include <vector>
namespace panostitchkit::internal {
// One upload -> compute/render -> readback submission. No intermediate CPU fences.
class AiTransferBatch {
    struct Buffers {
        std::array<id<MTLBuffer>, 16> slots{};
        ~Buffers() {
            for (auto b : slots)
                [b release];
        }
    };
    struct Readback {
        id<MTLBuffer> buffer;
        void *output;
        std::size_t stride, row_bytes, height;
    };
    id<MTLDevice> device_;
    unsigned next_ = 0;
    std::vector<Readback> reads_;
    id<MTLBuffer> buffer(std::size_t length) {
        static thread_local Buffers cache;
        if (next_ >= cache.slots.size())
            return nil;
        auto &b = cache.slots[next_++];
        if (!b || b.device != device_ || b.length < length) {
            [b release];
            b = [device_ newBufferWithLength:length options:MTLResourceStorageModeShared];
        }
        return b;
    }
    std::size_t stride(id<MTLTexture> texture, std::size_t row_bytes) {
        auto alignment = std::max<std::size_t>(
            256, [device_ minimumLinearTextureAlignmentForPixelFormat:texture.pixelFormat]);
        return (row_bytes + alignment - 1) / alignment * alignment;
    }

  public:
    id<MTLCommandBuffer> command;
    AiTransferBatch(id<MTLDevice> device, id<MTLCommandQueue> queue)
        : device_(device), command([queue commandBuffer]) {}
    bool upload(id<MTLTexture> texture, const void *input, std::size_t source_stride) {
        if (!command)
            return false;
        const auto row_bytes = texture.width * 4, pitch = stride(texture, row_bytes),
                   length = pitch * texture.height;
        auto b = buffer(length);
        if (!b)
            return false;
        auto *dst = static_cast<unsigned char *>(b.contents);
        auto *src = static_cast<const unsigned char *>(input);
        for (std::size_t y = 0; y < texture.height; ++y)
            std::memcpy(dst + y * pitch, src + y * source_stride, row_bytes);
        auto encoder = [command blitCommandEncoder];
        if (!encoder)
            return false;
        [encoder copyFromBuffer:b
                   sourceOffset:0
              sourceBytesPerRow:pitch
            sourceBytesPerImage:length
                     sourceSize:MTLSizeMake(texture.width, texture.height, 1)
                      toTexture:texture
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
        [encoder endEncoding];
        return true;
    }
    bool readback(id<MTLTexture> texture, void *output, std::size_t row_bytes) {
        if (!command)
            return false;
        const auto pitch = stride(texture, row_bytes), length = pitch * texture.height;
        auto b = buffer(length);
        if (!b)
            return false;
        auto encoder = [command blitCommandEncoder];
        if (!encoder)
            return false;
        [encoder copyFromTexture:texture
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(texture.width, texture.height, 1)
                            toBuffer:b
                   destinationOffset:0
              destinationBytesPerRow:pitch
            destinationBytesPerImage:length];
        [encoder endEncoding];
        reads_.push_back({b, output, pitch, row_bytes, texture.height});
        return true;
    }
    bool finish() {
        if (!command)
            return false;
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            return false;
        for (const auto &read : reads_) {
            auto *dst = static_cast<unsigned char *>(read.output);
            auto *src = static_cast<const unsigned char *>(read.buffer.contents);
            for (std::size_t y = 0; y < read.height; ++y)
                std::memcpy(dst + y * read.row_bytes, src + y * read.stride, read.row_bytes);
        }
        return true;
    }
};
} // namespace panostitchkit::internal
