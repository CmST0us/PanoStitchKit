#pragma once
#include <optional>
#include "pano/platforms/metal/resource_pool.hpp"
#include "pano/recipes/studio1211/ai_compute.hpp"
#include "pano/recipes/studio1211/metal_ai_images.hpp"
#include "pano/recipes/studio1211/metal_compensation.hpp"
namespace pano::recipes::studio1211 {
class Studio1211MetalAiCompute final : public Studio1211AiCompute {
public:
  Studio1211MetalAiCompute(
      std::shared_ptr<platforms::metal::MetalResourcePool> pool,
      std::shared_ptr<MetalAiImages> images,
      std::shared_ptr<AiCompensationStatistics> statistics)
      : Studio1211AiCompute(nullptr, platforms::metal::kMetalDomain, false,
                            statistics, images),
        pool_(std::move(pool)), native_(std::move(images)),
        metalStatistics_(std::dynamic_pointer_cast<MetalCompensation>(statistics)) {}
  ~Studio1211MetalAiCompute() override { if(pendingPostprocess_)(void)pendingPostprocess_->finish(); }
  Result<std::vector<ResourceLease>> submit(const ComputeRequest &,
                                            std::span<const ImageSurface>,
                                            std::span<const BufferSurface>,
                                            std::span<const std::byte>,
                                            std::span<WritableLease>) override;

  std::unique_ptr<ComputePreparation> takeFramePreparation() override;
  Result<std::vector<ResourceLease>> submitPrepared(const ComputeRequest&,
      std::span<const ImageSurface>, std::span<const BufferSurface>,
      std::span<const std::byte>, std::span<WritableLease>,
      std::unique_ptr<ComputePreparation>) override;
private:
  struct PreparedSource {
    std::array<ImageSurface,2> inputs;
    AiWarpedViews views;
    NativeSeamInspection inspection;
    bool matches(std::span<const ImageSurface> images) const {
      if(images.size()<2)return false;
      for(unsigned eye=0;eye<2;++eye)
        if(inputs[eye].descriptor()!=images[eye].descriptor() ||
           !inputs[eye].lease().matches(images[eye].lease().descriptor()))return false;
      return true;
    }
  };
  struct PreparedPacket : ComputePreparation {
    PreparedSource source;
    std::shared_ptr<MetalAiImages> images;
    std::shared_ptr<void> reservation;
  };
  // Two bounded backend slots; a frame reserves its slot through GPU completion.
  std::array<std::shared_ptr<MetalAiImages>,2> preparationImages_;
  std::array<std::weak_ptr<void>,2> reservations_;
  std::size_t preparationSlot_ = 0;
  // Direct execution consumes locally; isolated execution moves this into its frame.
  std::optional<PreparedSource> preparedSource_;
  std::shared_ptr<platforms::metal::MetalCommandBatch> pendingPostprocess_;
  std::shared_ptr<platforms::metal::MetalResourcePool> pool_;
  std::shared_ptr<MetalAiImages> native_;
  std::shared_ptr<MetalCompensation> metalStatistics_;
};
} // namespace pano::recipes::studio1211
