#pragma once
#include <functional>
#include "pano/platforms/host/seam_blend.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/command_batch.hpp"
#include "pano/recipes/studio1211/ai_compensation.hpp"

namespace pano::recipes::studio1211 {
// GPU image work with host-visible boundaries for Core ML warp/blend. The
// statistical solvers and their temporal history remain in AiCompensationDriver.
class MetalCompensation final : public AiCompensationStatistics,
                                public std::enable_shared_from_this<MetalCompensation> {
  public:
    static Result<std::shared_ptr<MetalCompensation>> create(bool requireSharedInputs = false,
                                                             bool gpuStatistics = true);
    ~MetalCompensation();
    Result<platforms::host::CompensationPreparedImages>
    prepare(const platforms::host::ImageSpan &, const platforms::host::ImageSpan &,
            std::uint32_t top, std::uint32_t roiHeight, std::uint32_t width,
            std::uint32_t height) override;
    Result<AiCompensationPreparedViews> prepareViews(platforms::host::ImageSpan,
                                                     platforms::host::ImageSpan, std::uint32_t,
                                                     std::uint32_t, std::uint32_t,
                                                     std::uint32_t) override;
    Result<AiCompensationAnalysisInputs> prepareAnalysis(
        platforms::host::ImageSpan,platforms::host::ImageSpan,
        std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t,float,float,float) override;
    bool canBatchAnalysis() const noexcept;
    // Append reductions to the upstream batch and complete before CPU reads.
    Result<AiCompensationAnalysisInputs> prepareAnalysisInBatch(
        platforms::host::ImageSpan,platforms::host::ImageSpan,
        std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t,float,float,float,
        const std::shared_ptr<platforms::metal::MetalCommandBatch>&,
        const std::array<void*,2>&);
    Result<platforms::host::HistogramStatistics>
    histogram(platforms::host::ImageSpan, platforms::host::ImageSpan, float, float) override;
    Result<platforms::host::ColorStatistics>
    color(platforms::host::ImageSpan, platforms::host::ImageSpan, platforms::host::ImageSpan,
          const platforms::host::ColorColumnGeometry &) override;
    Result<platforms::host::EdgeFrameInput> edge(platforms::host::ImageSpan,
                                                 platforms::host::ImageSpan, float) override;
    Result<platforms::host::ImageBuffer> blend(
        platforms::host::ImageSpan, platforms::host::ImageSpan,
        const platforms::host::WarpedMaskBoundaries&, const std::vector<std::int32_t>&,
        const platforms::host::AiCompensation&, platforms::host::CompensationDevice);
    using BlendedConsumer = std::function<Status(platforms::metal::MetalContext&, void*, void*)>;
    // With an external command, the caller owns submission and must retain the
    // source storage and this instance, without reusing its scratch until done.
    Status blendAndConsume(platforms::host::ImageSpan, platforms::host::ImageSpan,
        const platforms::host::WarpedMaskBoundaries&, const std::vector<std::int32_t>&,
        const platforms::host::AiCompensation&, platforms::host::CompensationDevice,
        const BlendedConsumer&, void* commandBuffer = nullptr);
    Status correctInto(platforms::host::ImageSpan, platforms::host::ImageSpan,
                       const platforms::host::AiCompensation&,
                       const std::array<std::span<std::uint8_t>, 2>& destinations,
                       const std::array<std::size_t, 2>& rowStrides);
    // Consumer encodes into the same command, without committing/waiting. The
    // corrected packed BGRA/RGBA buffers live until the synchronous call returns.
    using CorrectedConsumer = std::function<Status(platforms::metal::MetalContext&,
        void*, const std::array<void*, 2>&)>;
    Status correctAndConsume(platforms::host::ImageSpan, platforms::host::ImageSpan,
                             const platforms::host::AiCompensation&, const CorrectedConsumer&);
    Result<std::array<platforms::host::ImageBuffer, 2>>
    correct(platforms::host::ImageSpan, platforms::host::ImageSpan,
            const platforms::host::AiCompensation &);

  private:
    using PreparedConsumer=std::function<Status(platforms::metal::MetalContext&,void*,const std::array<void*,2>&)>;
    Result<platforms::host::CompensationPreparedImages>
    prepareImpl(platforms::host::ImageSpan, platforms::host::ImageSpan, std::uint32_t,
                std::uint32_t, std::uint32_t, std::uint32_t, AiCompensationPreparedViews *, const PreparedConsumer& = {},
                const std::shared_ptr<platforms::metal::MetalCommandBatch>& = {},
                const std::array<void*,2>* = nullptr);
    Result<platforms::host::ImageBuffer> blendImpl(
        platforms::host::ImageSpan, platforms::host::ImageSpan,
        const platforms::host::WarpedMaskBoundaries&, const std::vector<std::int32_t>&,
        const platforms::host::AiCompensation&, platforms::host::CompensationDevice,
        const BlendedConsumer&, void* commandBuffer = nullptr);
    Status correctImpl(platforms::host::ImageSpan, platforms::host::ImageSpan,
        const platforms::host::AiCompensation&,
        const std::array<std::span<std::uint8_t>, 2>&,
        const std::array<std::size_t, 2>&, const CorrectedConsumer&);
    struct State;
    explicit MetalCompensation(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
};
} // namespace pano::recipes::studio1211
