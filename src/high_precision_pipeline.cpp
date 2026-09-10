#include "panostitchkit/high_precision_pipeline.hpp"
#include "panostitchkit/high_precision_prepare.hpp"
#include "panostitchkit/high_precision_tensor.hpp"
#include <filesystem>
#include <algorithm>
#include <limits>

namespace panostitchkit {
namespace {
Status invalid(const char* message) {
    return Status::error(ErrorCode::invalid_argument, message);
}
Status validate(ConstImageView image, std::size_t w, std::size_t h) {
    auto status = image.validate();
    if (!status) return status;
    if (image.width != w || image.height != h || image.format != PixelFormat::bgra8)
        return invalid("HighPrecision pipeline requires configured-size BGRA8 images");
    return Status::success();
}
}
struct DjiHighPrecisionPipeline::Impl {
    DjiHighPrecisionPipelineOptions options;
    DjiHighPrecisionBackboneModel backbone;
    DjiHighPrecisionFlowModel flow;
    DjiHighPrecisionPostModels post;
    struct Frame {
        DjiHighPrecisionFlowInputs inputs;
        DjiHighPrecisionFlows flows;
        DjiHighPrecisionImageTensors masks;
    };
    std::unique_ptr<Frame> previous, pending;
    std::uint64_t frames = 0;
};
DjiHighPrecisionPipeline::DjiHighPrecisionPipeline() = default;
DjiHighPrecisionPipeline::~DjiHighPrecisionPipeline() = default;
void DjiHighPrecisionPipeline::reset() noexcept { impl_.reset(); }
bool DjiHighPrecisionPipeline::ready() const noexcept { return bool(impl_); }
bool DjiHighPrecisionPipeline::pending() const noexcept { return impl_ && bool(impl_->pending); }
std::uint64_t DjiHighPrecisionPipeline::frameCount() const noexcept { return impl_ ? impl_->frames : 0; }
void DjiHighPrecisionPipeline::resetHistory() noexcept {
    if (impl_) {
        impl_->previous.reset();
        impl_->pending.reset();
        impl_->frames = 0;
    }
}
Status DjiHighPrecisionPipeline::initialize(const DjiHighPrecisionPipelineOptions& options) {
    reset();
    auto next = std::make_unique<Impl>();
    next->options = options;
    // Validate the size/root and load the inexpensive post models before NNFlow.
    auto status = next->post.initialize(options.model_root, options.width, options.height, options.post_units);
    if (!status) return status;
    const auto root = std::filesystem::path(options.model_root);
    status = next->backbone.initialize((root / "NNBackbone.mlmodelc").string(), options.cnn_units);
    if (!status) return status;
    status = next->flow.initialize((root / "NNFlow.mlmodelc").string(), options.cnn_units);
    if (!status) return status;
    impl_ = std::move(next);
    return Status::success();
}
Result<std::array<Image, 2>> DjiHighPrecisionPipeline::stepA(ConstImageView first, ConstImageView second) {
    if (!ready()) return invalid("HighPrecision pipeline not initialized");
    if (pending()) return invalid("Finish StepB or reset history before another StepA");
    for (auto view : {first, second}) {
        auto status = validate(view, impl_->options.width, impl_->options.height);
        if (!status) return status;
    }
    auto a = prepareDjiHighPrecisionImage(first);
    if (!a) return a.status();
    auto b = prepareDjiHighPrecisionImage(second);
    if (!b) return b.status();
    auto features = impl_->backbone.predict(a.value().color, b.value().color);
    if (!features) return features.status();
    auto previous = impl_->previous.get();
    auto inputs = prepareDjiHighPrecisionFlowInputs(features.value(),
        previous ? &previous->inputs : nullptr, previous ? &previous->flows : nullptr);
    if (!inputs) return inputs.status();
    auto flows = impl_->flow.predict(a.value().color, b.value().color, inputs.value());
    if (!flows) return flows.status();
    DjiHighPrecisionImageTensors images;
    unsigned eye = 0;
    for (auto view : {first, second}) {
        auto tensor = packDjiHighPrecisionTensor(view);
        if (!tensor) return tensor.status();
        images[eye++] = std::move(tensor).value();
    }
    auto warped = impl_->post.warp(images, flows.value(), {a.value().mask, b.value().mask});
    if (!warped) return warped.status();
    std::array<Image, 2> result;
    for (unsigned i = 0; i < 2; ++i) {
        auto bytes = unpackDjiHighPrecisionTensor(warped.value().images[i], impl_->options.width, impl_->options.height);
        if (!bytes) return bytes.status();
        result[i] = std::move(bytes).value();
    }
    auto frame = std::make_unique<Impl::Frame>();
    frame->inputs = std::move(inputs).value();
    frame->flows = std::move(flows).value();
    frame->masks = std::move(warped.value().masks);
    impl_->pending = std::move(frame);
    return result;
}
Result<Image> DjiHighPrecisionPipeline::stepB(ConstImageView first, ConstImageView second) {
    if (!pending()) return invalid("HighPrecision StepB requires successful StepA");
    DjiHighPrecisionImageTensors images;
    unsigned eye = 0;
    for (auto view : {first, second}) {
        auto status = validate(view, impl_->options.width, impl_->options.height);
        if (!status) return status;
        auto tensor = packDjiHighPrecisionTensor(view);
        if (!tensor) return tensor.status();
        images[eye++] = std::move(tensor).value();
    }
    auto blended = impl_->post.blend(images, impl_->pending->masks);
    if (!blended) return blended.status();
    auto bytes = unpackDjiHighPrecisionTensor(blended.value(), impl_->options.width, impl_->options.height);
    if (!bytes) return bytes.status();
    impl_->previous = std::move(impl_->pending);
    // Previous masks are not temporal inputs; only the pending StepB needs them.
    impl_->previous->masks = {};
    ++impl_->frames;
    return bytes;
}
Result<DjiHighPrecisionAnalyzedFrame>
DjiHighPrecisionPipeline::stitchWithCompensationParameters(
    ConstImageView first, ConstImageView second, DjiAiCompensationAnalyzer& analyzer) {
    if (!analyzer.ready()) return invalid("HighPrecision compensation analyzer not initialized");
    auto warped = stepA(first, second);
    if (!warped) return warped.status();
    auto candidate = analyzer;
    auto compensation = candidate.processForRender(
        warped.value()[0].view(), warped.value()[1].view(), false);
    if (!compensation) {
        impl_->pending.reset();
        return compensation.status();
    }
    // Cylinder applies the exported gains immediately outside this strip. Apply
    // the matching in-strip gains before blending too, so its two boundaries
    // meet the same colour field instead of switching to uncorrected pixels.
    auto corrected = correctDjiAiSeamImages(
        warped.value()[0].view(), warped.value()[1].view(),
        compensation.value().parameters, 2);
    if (!corrected) {
        impl_->pending.reset();
        return corrected.status();
    }
    auto image = stepB(corrected.value()[0].view(), corrected.value()[1].view());
    if (!image) {
        impl_->pending.reset();
        return image.status();
    }
    analyzer = std::move(candidate);
    float low = std::numeric_limits<float>::infinity(), high = -low;
    for (const auto& flow : impl_->previous->flows) for (float value : flow) {
        low = std::min(low, value); high = std::max(high, value);
    }
    return DjiHighPrecisionAnalyzedFrame{
        std::move(image).value(), std::move(compensation).value(), low, high};
}
Result<Image> DjiHighPrecisionPipeline::stitch(ConstImageView first, ConstImageView second) {
    // Do not insert ordinary processAndCorrect here: 1.2.11 HP's compensation
    // helper calls calc(use_edge=true), which corrects its DSP images rather
    // than these full-size Warp inputs. Full helper/CPST routing is separate.
    auto warped = stepA(first, second);
    if (!warped) return warped.status();
    return stepB(warped.value()[0].view(), warped.value()[1].view());
}
}
