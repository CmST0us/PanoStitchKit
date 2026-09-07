#pragma once
#include "panostitchkit/flow.hpp"
namespace panostitchkit {
// Native ResizeRescaleSeparateShader. Pixel-center coordinates; out-of-range
// base samples use clamped nearest reads. Scale factors apply to displacement.
Result<FlowField> resizeDjiAiFlow(const FlowField& flow, std::size_t width,
                                std::size_t height, float scale_x, float scale_y);

// The post-temporal ordinary AI stage: system MPS 5x5 equal-weight convolution
// followed by the native 10-column wrap-edge algorithm. No temporal state changes.
// Requires width >=10 and height >=3; returns a new owned field.
Result<FlowField> finishDjiAiFusedFlow(const FlowField& temporal_flow);

// 1.2.11 ordinary AI Sep prepareMotion + fused EMA stage. Inputs are the
// already resized/filtered motion images and pre-EMA fused displacement field.
// process() accepts pre-fused input; processBidirectional() adds fusion.
// Downstream box/edge processing is exposed separately by finishDjiAiFusedFlow.
// First frame seeds history unchanged, matching the 1.2.11 calcFlow branch.
// Each instance is one clip, serially called; reset starts a new clip.
class DjiAiFusedTemporalFilter {
public:
    DjiAiFusedTemporalFilter();
    ~DjiAiFusedTemporalFilter();
    DjiAiFusedTemporalFilter(const DjiAiFusedTemporalFilter&) = delete;
    DjiAiFusedTemporalFilter& operator=(const DjiAiFusedTemporalFilter&) = delete;
    Result<FlowField> process(ConstImageView first, ConstImageView second, const FlowField& fused);
    // Bidirectional fields must already use the motion-image grid. Applies the
    // native fixed maxclip=7 fusion before the same stateful temporal stage.
    Result<FlowField> processBidirectional(ConstImageView first, ConstImageView second,
                                          const FlowField& first_to_second,
                                          const FlowField& second_to_first);
    void reset() noexcept;
    std::size_t frameCount() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace panostitchkit
