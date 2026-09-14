#pragma once
#include "pano/recipes/studio1211/ai_images.hpp"
namespace pano::recipes::studio1211 {
// Native textures and shared buffers remain on the GPU. Only reduced masks,
// column bounds and model grids are returned to CPU consumers.
class MetalAiImages : public AiImageProcessing {
public:
  virtual Result<AiWarpedViews> importTextures(void *, void *,
                                               ImageDescriptor) = 0;
  virtual Result<platforms::host::WarpedMaskBoundaries>
  bounds(platforms::host::ImageSpan, platforms::host::ImageSpan, float) = 0;
  virtual Result<std::vector<std::uint8_t>> mask(platforms::host::ImageSpan,
                                                 std::size_t, std::size_t) = 0;
  virtual Status writeTexture(platforms::host::ImageSpan, void *) = 0;
  virtual Result<platforms::host::ImageBuffer>
  readSmallTexture(void *, ImageDescriptor) = 0;
  virtual Status blendTexture(platforms::host::ImageSpan,
                              platforms::host::ImageSpan,
                              const platforms::host::WarpedMaskBoundaries &,
                              const std::vector<std::int32_t> &,
                              const platforms::host::AiCompensation &,
                              platforms::host::CompensationDevice, void *) = 0;
};
Result<std::shared_ptr<MetalAiImages>> makeResidentMetalAiImages();
Result<std::shared_ptr<AiImageProcessing>> makeMetalAiImages();
} // namespace pano::recipes::studio1211
