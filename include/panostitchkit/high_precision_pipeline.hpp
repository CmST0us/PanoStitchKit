#pragma once
#include "panostitchkit/high_precision_coreml.hpp"
#include "panostitchkit/image.hpp"
#include "panostitchkit/edge_compensation.hpp"

namespace panostitchkit {
// Source-only 1.2.11 image pipeline. Model data is supplied independently of
// DJI Studio. Compute policies are explicit because parity is policy-specific.
struct DjiHighPrecisionPipelineOptions {
    std::string model_root;
    std::size_t width = 0;
    std::size_t height = 0;
    DjiCoreMlComputeUnits cnn_units = DjiCoreMlComputeUnits::all;
    DjiCoreMlComputeUnits post_units = DjiCoreMlComputeUnits::cpu_and_gpu;
};
struct DjiHighPrecisionAnalyzedFrame {
    Image image;
    DjiAiCompensationRenderFrame compensation;
    float flow_min = 0.0f, flow_max = 0.0f;
};
// Synchronous, thread-confined. StepA returns opaque BGRA bytes for external
// compensation. StepB repacks those bytes and uses the retained float masks.
// History commits only on successful StepB. The split stages and stitch() do
// not apply compensation; stitchWithCompensationParameters() applies it to
// the warped images and exports the matching parameters for outer rendering.
class DjiHighPrecisionPipeline {
public:
    DjiHighPrecisionPipeline();
    ~DjiHighPrecisionPipeline();
    DjiHighPrecisionPipeline(const DjiHighPrecisionPipeline&) = delete;
    DjiHighPrecisionPipeline& operator=(const DjiHighPrecisionPipeline&) = delete;
    Status initialize(const DjiHighPrecisionPipelineOptions& options);
    Result<std::array<Image, 2>> stepA(ConstImageView first, ConstImageView second);
    Result<Image> stepB(ConstImageView first, ConstImageView second);
    Result<Image> stitch(ConstImageView first, ConstImageView second);
    // Analyze Warp bytes, correct both images before StepB, and retain the
    // matching CPST for outer rendering. The caller supplies a same-geometry
    // analyzer and owns its clip/reset policy. Both
    // histories commit only when the whole frame succeeds.
    Result<DjiHighPrecisionAnalyzedFrame> stitchWithCompensationParameters(
        ConstImageView first, ConstImageView second,
        DjiAiCompensationAnalyzer& analyzer);
    // Discard a pending frame and all temporal history, retaining the models.
    void resetHistory() noexcept;
    void reset() noexcept;
    bool ready() const noexcept;
    bool pending() const noexcept;
    std::uint64_t frameCount() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
