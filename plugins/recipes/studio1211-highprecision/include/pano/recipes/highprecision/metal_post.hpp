#pragma once
#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/highprecision/models.hpp"
#include <memory>

namespace pano::recipes::highprecision {
// Experimental native postprocessing. Synchronous publication; scratch is per
// session.
class MetalPost {
public:
  static Result<std::unique_ptr<MetalPost>> create();
  ~MetalPost();
  Result<ImageTensors>
  warp(const std::array<platforms::host::ImageSpan, 2> &images,
       const Flows &flows, const ImageTensors &masks,
       const std::array<std::span<std::uint8_t>, 2> &output,
       const std::array<std::size_t, 2> &strides);
  Status blend(const std::array<platforms::host::ImageSpan, 2> &images,
               const ImageTensors &masks, std::span<std::uint8_t> output,
               std::size_t stride);

private:
  struct State;
  explicit MetalPost(std::unique_ptr<State>);
  std::unique_ptr<State> state_;
};
} // namespace pano::recipes::highprecision
