#pragma once

#include <cstddef>
#include <span>

namespace pano::platforms::apple::detail {

bool allFinite(std::span<const float> values);

// Internal Core ML adapter: shape/strides must be positive and match output.size().
// Source is owned by MLMultiArray and covers its declared strided layout; output
// is separate storage. Returns false for a non-finite logical element.
bool readTensor(const void* source, bool half,
                std::span<const std::size_t> shape,
                std::span<const std::size_t> strides, std::span<float> output);

}  // namespace pano::platforms::apple::detail
