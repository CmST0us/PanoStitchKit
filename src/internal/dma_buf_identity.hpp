#pragma once
#include "panostitchkit/dma_buf_image.hpp"

namespace panostitchkit::internal {
// fd values may be recycled. Both the allocation address and shared ownership
// must match, together with every descriptor field used for EGL/RGA import.
// Include compressed storage and crop fields as well as implicit plane layout.
inline bool sameDmaBufImageIdentity(const DmaBufImage& a,const DmaBufImage& b) noexcept {
    return a.lease && b.lease && a.lease.use_count()>0 && b.lease.use_count()>0 &&
        a.lease.get()==b.lease.get() &&
        !a.lease.owner_before(b.lease) && !b.lease.owner_before(a.lease) &&
        a.fd==b.fd && a.width==b.width && a.height==b.height &&
        a.stride_bytes==b.stride_bytes && a.storage_height==b.storage_height &&
        a.size_bytes==b.size_bytes && a.format==b.format &&
        a.storage_width==b.storage_width && a.crop_left==b.crop_left && a.crop_top==b.crop_top;
}
} // namespace panostitchkit::internal
