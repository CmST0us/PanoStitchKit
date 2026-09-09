#pragma once
#include <cstddef>
#include <memory>

namespace panostitchkit {
namespace internal {
struct GpuBgra8FrameStorage;
struct GpuBgra8FrameAccess;
}
// Opaque BGRA8 image in one GpuComputeSession. Copying a frame retains a
// bounded texture-pool slot. Releasing it never calls GL, so release may occur
// on any thread. Rendering/readback and session reset remain caller-thread
// operations. Reset invalidates every old frame, even if its lease survives.
// Use readBgra8Frame for an explicit CPU copy; no native GL names are exposed.
class GpuBgra8Frame {
public:
    bool valid() const noexcept;
    std::size_t width() const noexcept { return width_; }
    std::size_t height() const noexcept { return height_; }
private:
    friend struct internal::GpuBgra8FrameAccess;
    std::size_t width_=0,height_=0;
    std::shared_ptr<internal::GpuBgra8FrameStorage> storage_;
};
struct DjiPanoRectGpuBgra8Pair {
    GpuBgra8Frame upper,lower;
};
} // namespace panostitchkit
