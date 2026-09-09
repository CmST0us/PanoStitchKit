#pragma once
#include "panostitchkit/gpu_bgra8_frame.hpp"
#include <utility>

namespace panostitchkit::internal {
// Backend payloads contain only leases and immutable descriptors. Their
// destructors must never issue GPU calls, since clients may release anywhere.
struct GpuBgra8FrameStorage {
    virtual ~GpuBgra8FrameStorage() = default;
    virtual bool valid() const noexcept = 0;
};
struct GpuBgra8FrameAccess {
    static GpuBgra8Frame make(std::size_t width,std::size_t height,
                             std::shared_ptr<GpuBgra8FrameStorage> storage) {
        GpuBgra8Frame frame;
        frame.width_=width;frame.height_=height;frame.storage_=std::move(storage);
        return frame;
    }
    static const std::shared_ptr<GpuBgra8FrameStorage>& storage(const GpuBgra8Frame& frame) noexcept {
        return frame.storage_;
    }
};
} // namespace panostitchkit::internal
