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
  // Per-session only. The isolated prefetch producer may replace its own cache;
  // consumer compose imports independently when it has no matching preparation.
  std::optional<PreparedSource> preparedSource_;
  std::shared_ptr<platforms::metal::MetalCommandBatch> pendingPostprocess_;
  std::shared_ptr<platforms::metal::MetalResourcePool> pool_;
  std::shared_ptr<MetalAiImages> native_;
  std::shared_ptr<MetalCompensation> metalStatistics_;
};
} // namespace pano::recipes::studio1211
