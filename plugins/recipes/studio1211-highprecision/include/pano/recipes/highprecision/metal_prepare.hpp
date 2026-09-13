#pragma once
#include "pano/platforms/apple/coreml.hpp"
#include "pano/recipes/highprecision/prepare.hpp"
#include <array>
#include <memory>

namespace pano::recipes::highprecision {
// Per-session fixed-slot scratch storage. Calls and consumption of borrowed
// tensors must be serial. Calls are synchronous; no temporal state.
class MetalPrepare {
  public:
    static Result<std::unique_ptr<MetalPrepare>> create();
    ~MetalPrepare();
    Result<PreparedImage> prepare(platforms::host::ImageSpan image);
    // Borrowed shared Metal tensor, valid until this slot is packed again or destruction.
    Result<std::span<const float>> pack(platforms::host::ImageSpan image, unsigned slot);
    Result<std::array<std::span<const float>, 2>>
    packPair(const std::array<platforms::host::ImageSpan, 2> &images);
    // Writes quantized BGRA bytes directly to a mapped writable stage lease.
    Status unpackTo(const platforms::apple::CoreMlOutputView&, std::span<std::uint8_t> destination,
                    std::size_t rowStride);
    Result<platforms::host::ImageBuffer> unpack(const platforms::apple::CoreMlOutputView &view);

  private:
    Result<std::span<const float>> packInto(platforms::host::ImageSpan image, unsigned slot,
                                            void *command);
    struct State;
    explicit MetalPrepare(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};
} // namespace pano::recipes::highprecision
