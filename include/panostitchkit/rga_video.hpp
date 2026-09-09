#pragma once
#include "panostitchkit/dma_buf_image.hpp"
namespace panostitchkit {
// Allocates system-uncached DMA heap storage. No CPU mapping or pixel copies.
Result<DmaBufImage> allocateDmaBufImage(std::uint32_t width,std::uint32_t height,DmaBufPixelFormat format);
// Blocking RGA conversion/resize with explicit BT.709 limited YUV color space.
// Source must be device-complete. Destination is device-complete on return.
Status convertRgaDmaBuf(const DmaBufImage& source,const DmaBufImage& destination);
}
