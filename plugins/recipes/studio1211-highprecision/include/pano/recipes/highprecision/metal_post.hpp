#pragma once
#include "pano/platforms/host/image_view.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/recipes/highprecision/models.hpp"
#include <functional>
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
  // Producer invokes the consumer exactly once with packed GPU image buffers,
  // then commits/waits before returning. No CPU readback between correction and
  // blend; the command and buffers belong to the producer for the entire call.
  using ImageConsumer = std::function<Status(
      platforms::metal::MetalContext &, void *, const std::array<void *, 2> &)>;
  using ImageProducer = std::function<Status(const ImageConsumer &)>;
  Status
  blendProduced(const std::array<platforms::host::ImageSpan, 2> &sourceImages,
                const ImageTensors &, std::span<std::uint8_t>, std::size_t,
                const ImageProducer &);

private:
  Status blendImpl(const std::array<platforms::host::ImageSpan, 2> &,
                   const ImageTensors &, std::span<std::uint8_t>, std::size_t,
                   const ImageProducer &);
  struct State;
  explicit MetalPost(std::unique_ptr<State>);
  std::unique_ptr<State> state_;
};
} // namespace pano::recipes::highprecision
