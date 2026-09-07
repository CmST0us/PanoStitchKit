#pragma once
#include "panostitchkit/image.hpp"
namespace panostitchkit {
// 1.2.11 ImageStitcher::ConvertMatToTensor, CV_8UC4 branch only.
// Returns planar [1,3,H,W] RGB normalized to [-1,1], or three copies of
// alpha normalized to [0,1] when alpha_mask=true. No resize or history update.
// RGBA describes this converter's channel-order switch, not acceptance by
// the complete native HighPrecision entry (which uses BGRA).
Result<std::vector<float>> packDjiHighPrecisionTensor(
    ConstImageView image, bool alpha_mask = false);
// 1.2.11 ConvertTensorToBuffer CV_8UC4 branch, planar RGB -> opaque BGRA/RGBA.
// Pixel count must be a multiple of eight: the original SIMD kernel has no
// bounded remainder. Values use native truncation/uint32 saturation followed
// by low-byte narrowing, including out-of-range values; this is not a clamp
// to [0,255]. No inverse alpha-mask operation is implied.
Result<Image> unpackDjiHighPrecisionTensor(
    const std::vector<float>& tensor, std::size_t width, std::size_t height,
    PixelFormat format = PixelFormat::bgra8);
}
