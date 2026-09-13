#pragma once
#include "pano/recipes/studio1211/ai_compensation.hpp"

namespace pano::recipes::studio1211 {
// GPU image work with host-visible boundaries for Core ML warp/blend. The
// statistical solvers and their temporal history remain in AiCompensationDriver.
class MetalCompensation final : public AiCompensationStatistics {
  public:
    static Result<std::shared_ptr<MetalCompensation>> create();
    ~MetalCompensation();
    Result<platforms::host::CompensationPreparedImages>
    prepare(const platforms::host::ImageSpan &, const platforms::host::ImageSpan &,
            std::uint32_t top, std::uint32_t roiHeight, std::uint32_t width,
            std::uint32_t height) override;
    Status correctInto(platforms::host::ImageSpan, platforms::host::ImageSpan,
                       const platforms::host::AiCompensation&,
                       const std::array<std::span<std::uint8_t>, 2>& destinations,
                       const std::array<std::size_t, 2>& rowStrides);
    Result<std::array<platforms::host::ImageBuffer, 2>>
    correct(platforms::host::ImageSpan, platforms::host::ImageSpan,
            const platforms::host::AiCompensation &);

  private:
    struct State;
    explicit MetalCompensation(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
};
} // namespace pano::recipes::studio1211
