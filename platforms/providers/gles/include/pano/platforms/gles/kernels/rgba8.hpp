#pragma once
#include "pano/platforms/gles/context.hpp"

namespace pano::platforms::gles::kernels {
// Quantize a same-size RGBA texture into writable RGBA8 (including an imported
// linear DMA-BUF). Preserve row order; NaN becomes zero, finite values saturate.
// Enqueues GPU work. Caller must complete it before another device reads target.
Status encodeRgba8Into(GlesContext& context, GlUint source, GlUint target,
                      std::uint32_t width, std::uint32_t height);
}
