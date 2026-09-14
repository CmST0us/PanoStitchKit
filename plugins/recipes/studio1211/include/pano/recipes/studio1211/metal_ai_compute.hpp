#pragma once
#include "pano/platforms/metal/resource_pool.hpp"
#include "pano/recipes/studio1211/ai_compute.hpp"
#include "pano/recipes/studio1211/metal_ai_images.hpp"
namespace pano::recipes::studio1211 {
class Studio1211MetalAiCompute final : public Studio1211AiCompute {
public:
  Studio1211MetalAiCompute(
      std::shared_ptr<platforms::metal::MetalResourcePool> pool,
      std::shared_ptr<MetalAiImages> images,
      std::shared_ptr<AiCompensationStatistics> statistics)
      : Studio1211AiCompute(nullptr, platforms::metal::kMetalDomain, false,
                            std::move(statistics), images),
        pool_(std::move(pool)), native_(std::move(images)) {}
  Result<std::vector<ResourceLease>> submit(const ComputeRequest &,
                                            std::span<const ImageSurface>,
                                            std::span<const BufferSurface>,
                                            std::span<const std::byte>,
                                            std::span<WritableLease>) override;

private:
  std::shared_ptr<platforms::metal::MetalResourcePool> pool_;
  std::shared_ptr<MetalAiImages> native_;
};
} // namespace pano::recipes::studio1211
