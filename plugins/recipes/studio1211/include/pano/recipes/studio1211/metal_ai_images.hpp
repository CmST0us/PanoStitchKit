#pragma once
#include "pano/platforms/metal/command_batch.hpp"
#include "pano/recipes/studio1211/ai_images.hpp"
namespace pano::recipes::studio1211 {
// Native textures and shared buffers remain on the GPU. Only reduced masks,
// column bounds and model grids are returned to CPU consumers.
struct NativeSeamInspection { platforms::host::WarpedMaskBoundaries bounds; std::array<std::vector<uint8_t>,2> masks; };
struct NativePreparation { AiWarpedViews views; NativeSeamInspection inspection; };
struct NativeWarp { AiWarpedViews views; platforms::host::WarpedMaskBoundaries bounds; };
class MetalAiImages : public AiImageProcessing {
public:
  virtual Result<std::shared_ptr<platforms::metal::MetalCommandBatch>> blendTextureBatch(
      platforms::host::ImageSpan, platforms::host::ImageSpan,
      const platforms::host::WarpedMaskBoundaries&, const std::vector<std::int32_t>&,
      const platforms::host::AiCompensation&, platforms::host::CompensationDevice, void*) = 0;
  // One completed command: import source textures, model pyramid and seam inspection.
  // Returned views retain the resident storage until compose releases them.
  virtual Result<NativePreparation> prepareNative(
      void *, void *, ImageDescriptor, bool, const std::array<void *, 2> &,
      std::size_t motionWidth, std::size_t motionHeight) = 0;
  virtual Status motionTextures(const std::array<platforms::host::ImageSpan, 2> &,
      std::size_t, std::size_t, const std::array<void *, 2> &targets,
      const std::array<void *, 2> &inputBuffers) = 0;
  virtual Result<AiWarpedViews> importTextures(void *, void *,
                                               ImageDescriptor) = 0;
  virtual Result<platforms::host::WarpedMaskBoundaries>
  bounds(platforms::host::ImageSpan, platforms::host::ImageSpan, float) = 0;
  virtual Result<std::vector<std::uint8_t>> mask(platforms::host::ImageSpan,
                                                 std::size_t, std::size_t) = 0;
  virtual Result<NativeSeamInspection> inspect(platforms::host::ImageSpan,platforms::host::ImageSpan,std::size_t,std::size_t)=0;
  // The consumer appends statistics and waits before reading them. Source views
  // and the actual Metal buffers remain valid throughout this synchronous call.
  using WarpedConsumer = std::function<Status(
      const std::shared_ptr<platforms::metal::MetalCommandBatch>&,
      platforms::host::ImageSpan,platforms::host::ImageSpan,const std::array<void*,2>&)>;
  virtual Result<NativeWarp> warpBoundsAndConsume(platforms::host::ImageSpan,
      platforms::host::ImageSpan,const AiFlowResult&,const WarpedConsumer&)=0;
  virtual Result<NativeWarp> warpBounds(platforms::host::ImageSpan,platforms::host::ImageSpan,const AiFlowResult&)=0;
  virtual Status prepareTextures(platforms::host::ImageSpan,platforms::host::ImageSpan,
      bool,const std::array<void*,2>&) = 0;
  virtual Status motionTexture(platforms::host::ImageSpan, std::size_t, std::size_t, void *,
                               void *inputBuffer = nullptr) = 0;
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
