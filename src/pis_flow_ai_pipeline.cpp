#include "panostitchkit/pis_flow_ai_pipeline.hpp"
#include <cmath>
#include "internal/stage_profile.hpp"
namespace panostitchkit {
Result<DjiAiFlowFrame> DjiAiFlowPostprocessor::process(
    const DjiAiPreparedImages& images, const DjiPisFlowAiModelOutput& model,
    std::size_t render_width, std::size_t render_height) {
    internal::StageProfile profile;
    const auto w = images.motion[0].width, h = images.motion[0].height;
    if (w < 10 || h < 42 || w > 16384 || h > 16384 ||
        !render_width || !render_height || render_width > 16384 || render_height > 16384 ||
        (width_ && (width_ != w || height_ != h)))
        return Status::error(ErrorCode::invalid_argument, "Invalid or changed AI flow geometry; reset before changing clips");
    for (unsigned eye = 0; eye < 2; ++eye) {
        const auto& motion = images.motion[eye];
        const auto& auxiliary = images.seam[eye];
        if (!motion.view().validate() || !auxiliary.view().validate() ||
            motion.width != w || motion.height != h || !hasAlpha(motion.format) ||
            auxiliary.width != 480 || auxiliary.height != 48 ||
            auxiliary.format != motion.format || motion.format != images.motion[0].format)
            return Status::error(ErrorCode::invalid_argument, "Invalid AI motion or auxiliary images");
    }
    const FlowField* inputs[] = {&model.first_to_second, &model.second_to_first};
    for (const auto* input : inputs) {
        if (!input->validate() || input->width != 480 || input->height != 48)
            return Status::error(ErrorCode::invalid_argument, "AI model flow must be 480x48");
        for (auto value : input->values)
            if (!std::isfinite(value))
                return Status::error(ErrorCode::invalid_argument, "Nonfinite AI model flow");
    }
    // calcFlow 0x4c9d4 branches on height. Equal height uses model textures.
    if (h == 48 && w != 480)
        return Status::error(ErrorCode::invalid_argument, "Equal-height native flow route requires model width");
    std::array<FlowField,2> resized;
    if (h != 48) {
        // initializeDInfer 0x47500..0x47518: context +0x70 = width ratio,
        // +0x74 = height ratio. Kernel buffers retain that order.
        for (unsigned eye = 0; eye < 2; ++eye) {
            auto result = resizeDjiAiFlow(*inputs[eye], w, h,
                static_cast<float>(w) / 480.0F, static_cast<float>(h) / 48.0F);
            if (!result) return result.status();
            resized[eye] = std::move(result).value();
            inputs[eye] = &resized[eye];
        }
    }
    profile.mark("ai_post.validate_resize");
    auto masks = prepareDjiAiSeamMasks(images.seam[0].view(), images.seam[1].view(), w, h);
    if (!masks) return masks.status();
    profile.mark("ai_post.masks");
    auto next_seam = seam_;
    auto result = next_seam.compute(
        {inputs[0]->values.data(), w, h, inputs[0]->row_stride},
        {inputs[1]->values.data(), w, h, inputs[1]->row_stride},
        {masks.value()[0].pixels.data(), w, h, w},
        {masks.value()[1].pixels.data(), w, h, w});
    if (!result) return result.status();
    profile.mark("ai_post.seam");
    auto render = upscaleDjiAiSeamToBuffer(result.value().seam_y, render_width, render_height);
    if (!render) return render.status();
    profile.mark("ai_post.upscale");
    auto filtered = temporal_.processBidirectional(images.motion[0].view(), images.motion[1].view(),
        *inputs[0], *inputs[1]);
    if (!filtered) { reset(); return filtered.status(); }
    profile.mark("ai_post.temporal");
    auto finished = finishDjiAiFusedFlow(filtered.value());
    profile.mark("ai_post.finish");
    // A downstream device failure invalidates both histories; callers can retry
    // as a new clip without keeping a half-advanced temporal state.
    if (!finished) { reset(); return finished.status(); }
    seam_ = std::move(next_seam);
    width_ = w; height_ = h;
    return DjiAiFlowFrame{std::move(finished).value(), std::move(result).value(),
                          std::move(render).value()};
}
void DjiAiFlowPostprocessor::reset() noexcept {
    temporal_.reset(); seam_.resetTemporalState(); width_ = height_ = 0;
}
}
