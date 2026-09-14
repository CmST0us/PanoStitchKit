#include "pano/recipes/highprecision/inference.hpp"

#include "pano/recipes/highprecision/metal_prepare.hpp"
#include "pano/recipes/highprecision/metal_post.hpp"
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

#include "pano/platforms/host/image_view.hpp"
#include "pano/recipes/highprecision/prepare.hpp"
#include "pano/recipes/highprecision/temporal.hpp"
#include "pano/recipes/highprecision/tensor.hpp"

namespace pano::recipes::highprecision {
namespace {

using platforms::host::ImageBuffer;
using platforms::host::ImageSpan;

// 这条链的图像面：BGRA8，带 alpha。alpha 是**有效性掩码**——预处理从它算出
// 模型要的那张遮罩，没有它整条链都没有重叠区的概念。
bool isChainImage(const ImageDescriptor& descriptor) {
    return descriptor.sample == SampleType::unorm8 &&
        descriptor.bitsPerSample == 8 &&
        descriptor.channels == ChannelOrder::bgra && descriptor.hasAlpha;
}

Result<ResourceLease> publishImage(ResourceAccess& access, WritableLease lease,
                                   const ImageDescriptor& descriptor,
                                   const ImageSpan& source) {
    auto view = access.mapOutput(lease, descriptor);
    if (!view) return std::move(view).error();
    auto plane = view.value()->plane(0U);
    if (!plane) return std::move(plane).error();
    const std::size_t rowBytes = static_cast<std::size_t>(descriptor.width) * 4U;
    for (std::uint32_t row = 0; row < descriptor.height; ++row) {
        std::memcpy(plane.value().data + row * plane.value().rowStride,
                    source.data + row * source.rowStride, rowBytes);
    }
    view.value().reset();
    return std::move(lease).publish(immediateCompletion());
}

Status unpackToLease(MetalPrepare& prepare, ResourceAccess& access, const WritableLease& lease,
                     const ImageDescriptor& descriptor,
                     const platforms::apple::CoreMlOutputView& tensor) {
    auto mapped = access.mapOutput(lease, descriptor);
    if (!mapped) return std::move(mapped).error();
    auto plane = mapped.value()->plane(0);
    if (!plane) return std::move(plane).error();
    return prepare.unpackTo(tensor, {plane.value().data, plane.value().rowStride * descriptor.height},
                            plane.value().rowStride);
}

ImageDescriptor chainDescriptor(std::size_t width, std::size_t height) {
    ImageDescriptor descriptor;
    descriptor.width = static_cast<std::uint32_t>(width);
    descriptor.height = static_cast<std::uint32_t>(height);
    descriptor.sample = SampleType::unorm8;
    descriptor.channels = ChannelOrder::bgra;
    descriptor.bitsPerSample = 8;
    descriptor.hasAlpha = true;
    descriptor.validRegion = Rect{0, 0, descriptor.width, descriptor.height};
    descriptor.color.primaries = ColorSpec::Primaries::bt709;
    descriptor.color.transfer = ColorSpec::Transfer::bt709;
    descriptor.color.matrix = ColorSpec::Matrix::identity;
    descriptor.color.range = ColorSpec::Range::full;
    return descriptor;
}

bool supportedGeometry(std::size_t width, std::size_t height) {
    for (const PostGeometry& geometry : postGeometries()) {
        if (geometry.width == width && geometry.height == height) return true;
    }
    return false;
}

}  // namespace

struct HighPrecisionInference::State {
    std::shared_ptr<ResourceAccess> access;
    ResourceDomainID domain;
    std::size_t width = 0;
    std::size_t height = 0;
    std::unique_ptr<BackboneModel> backbone;
    std::unique_ptr<FlowModel> flow;
    std::unique_ptr<PostModels> post;
    std::unique_ptr<MetalPost> nativePost;
    CompensatedBlend compensatedBlend;
    std::unique_ptr<MetalPrepare> prepare;
    std::string modelRoot;
    CoreMlComputeUnits cnnUnits;
    // Producer-only objects are initialized lazily by the serial prepare caller.
    std::unique_ptr<MetalPrepare> prefetchPrepare;
    std::unique_ptr<BackboneModel> prefetchBackbone;
    struct Prepared : InferencePreparation {
        const State* owner = nullptr;
        std::array<ImageSurface, 2> sources;
        std::array<PreparedImage, 2> images;
        Features features;
    };
    bool metalPreparation = false, metalTensorIO = false;
    bool overlapModelPreparation = true;

    // 一帧的时序输入与结果。历史只在 blend 成功之后才滚动。
    struct Frame {
        Flows flows;
        ImageTensors masks;
    };
    FlowHistory history;
    std::optional<Frame> pendingFrame;
    std::uint64_t frames = 0;
};

HighPrecisionInference::HighPrecisionInference(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

HighPrecisionInference::~HighPrecisionInference() = default;

Status HighPrecisionInference::setCompensatedBlend(CompensatedBlend callback) {
    if (!state_->nativePost || !callback || state_->frames || state_->pendingFrame ||
        state_->compensatedBlend)
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "Compensated blend requires an unused native Metal session");
    state_->compensatedBlend = std::move(callback);
    return success();
}

std::uint64_t HighPrecisionInference::frameCount() const noexcept {
    return state_->frames;
}

bool HighPrecisionInference::pending() const noexcept {
    return state_->pendingFrame.has_value();
}

void HighPrecisionInference::resetHistory() noexcept {
    state_->history.reset();
    state_->pendingFrame.reset();
    state_->frames = 0;
}

Result<std::unique_ptr<HighPrecisionInference>>
HighPrecisionInference::create(const std::string &modelRoot, std::size_t width, std::size_t height,
                               CoreMlComputeUnits cnnUnits, CoreMlComputeUnits postUnits,
                               std::shared_ptr<ResourceAccess> access, ResourceDomainID domain,
                               bool metalPreparation, bool metalTensorIO,
                               std::optional<CoreMlComputeUnits> flowUnits, bool overlapModelPreparation, bool nativeMetalPost, bool gatherFlowResamples) {
    if (access == nullptr || !domain.valid()) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "推理需要一个资源域和它的访问器来读输入、写输出");
    }
    if (!supportedGeometry(width, height)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "HighPrecision 只有三套 PostProcesser 包的几何");
    }
    auto state = std::make_unique<State>();
    state->modelRoot = modelRoot;
    state->cnnUnits = cnnUnits;
    state->access = std::move(access);
    state->domain = domain;
    state->metalPreparation = metalPreparation;
    state->metalTensorIO = metalTensorIO;
    state->overlapModelPreparation = overlapModelPreparation;
    if (metalPreparation || metalTensorIO) {
        auto prepare = MetalPrepare::create();
        if (!prepare)
            return std::move(prepare).error();
        state->prepare = std::move(prepare).value();
    }
    if (nativeMetalPost) {
        auto native = MetalPost::create();
        if (!native) return native.error();
        state->nativePost = std::move(native).value();
    }
    state->width = width;
    state->height = height;

    // **先开便宜的后处理包。** 它会先把几何与模型根校验掉；NNFlow 是最贵的
    // 一个，装它之前先让能早失败的失败。
    auto post = PostModels::open(modelRoot, width, height, postUnits);
    if (!post) return std::move(post).error();
    state->post = std::move(post).value();
    auto backbone = BackboneModel::open(modelRoot, cnnUnits);
    if (!backbone) return std::move(backbone).error();
    state->backbone = std::move(backbone).value();
    auto flow = FlowModel::open(modelRoot, flowUnits.value_or(cnnUnits), gatherFlowResamples);
    if (!flow) return std::move(flow).error();
    state->flow = std::move(flow).value();

    return std::unique_ptr<HighPrecisionInference>{
        new HighPrecisionInference{std::move(state)}};
}

bool HighPrecisionInference::supports(const InferenceRequest& request) const {
    // **不看待定状态。** "现在能不能跑"是时序的事，属于 submit；supports 回答
    // 的是"这个形状我接不接"，那与第几帧无关。计划编译在第一帧之前就问它。
    if (request.batch != 1U) return false;
    const ImageDescriptor expected =
        chainDescriptor(state_->width, state_->height);
    if (!(request.input == expected) || !(request.output == expected)) {
        return false;
    }
    if (request.inputCount != 2U) return false;
    if (request.model == kWarpModel) return request.outputCount == 2U;
    if (request.model == kBlendModel ||
        (request.model == kCompensatedBlendModel && state_->nativePost))
        return request.outputCount == 1U;
    return false;
}

bool HighPrecisionInference::supportsPreparation(const InferenceRequest& request) const {
    return supports(request) && request.model == kWarpModel;
}
Result<std::unique_ptr<InferencePreparation>> HighPrecisionInference::prepare(
    const InferenceRequest& request, std::span<const ImageSurface> inputs) {
    if (!supportsPreparation(request) || inputs.size()!=2)
        return makeError(domain::contracts,ErrorCode::invalidArgument,"Invalid preparation request");
    if (!state_->prefetchBackbone) {
        auto model=BackboneModel::open(state_->modelRoot,state_->cnnUnits);
        if (!model) return model.error();
        state_->prefetchBackbone=std::move(model).value();
    }
    if (state_->metalPreparation && !state_->prefetchPrepare) {
        auto p=MetalPrepare::create(); if (!p) return p.error();
        state_->prefetchPrepare=std::move(p).value();
    }
    auto result=std::make_unique<State::Prepared>(); result->owner=state_.get();
    for (unsigned i=0;i<2;++i) {
        if (!inputs[i].valid() || inputs[i].domain()!=state_->domain || inputs[i].descriptor()!=request.input)
            return makeError(domain::contracts,ErrorCode::invalidArgument,"Invalid preparation image");
        if (auto status=inputs[i].ready().wait();!status) return status.error();
        auto view=state_->access->mapRead(inputs[i]); if (!view) return view.error();
        auto plane=view.value()->plane(0); if (!plane) return plane.error();
        ImageSpan image{plane.value().data,plane.value().rowStride,inputs[i].descriptor()};
        auto p=state_->metalPreparation?state_->prefetchPrepare->prepare(image):prepareImage(image);
        if (!p) return p.error();
        result->images[i]=std::move(p).value(); result->sources[i]=inputs[i];
    }
    auto features=state_->prefetchBackbone->predict(result->images[0].color,result->images[1].color);
    if (!features) return features.error(); result->features=std::move(features).value();
    return std::unique_ptr<InferencePreparation>(std::move(result));
}
Result<std::vector<ResourceLease>> HighPrecisionInference::submit(
    const InferenceRequest& request, std::span<const ImageSurface> inputs,
    std::span<WritableLease> outputs) {
    return submitPrepared(request,inputs,outputs,{});
}
Result<std::vector<ResourceLease>> HighPrecisionInference::submitPrepared(
    const InferenceRequest& request, std::span<const ImageSurface> inputs,
    std::span<WritableLease> outputs, std::unique_ptr<InferencePreparation> preparation) {
    auto* prefetched = dynamic_cast<State::Prepared*>(preparation.get());
    if (preparation && (!prefetched || prefetched->owner!=state_.get() || request.model!=kWarpModel || inputs.size()!=2))
        return makeError(domain::contracts,ErrorCode::invalidArgument,"Foreign preparation");
    if (prefetched) for(unsigned i=0;i<2;++i) {
        const auto& a=prefetched->sources[i].lease().descriptor();
        const auto& b=inputs[i].lease().descriptor();
        if (a.domain!=b.domain || a.allocation!=b.allocation || a.generation!=b.generation ||
            prefetched->sources[i].descriptor()!=inputs[i].descriptor())
            return makeError(domain::contracts,ErrorCode::invalidArgument,"Preparation belongs to different inputs");
    }
    if (!supports(request)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "HighPrecision 不支持这次请求：" + request.model);
    }
    if (inputs.size() != request.inputCount ||
        outputs.size() != request.outputCount) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "提交的输入或输出数量与请求声明不一致");
    }
    for (const ImageSurface& input : inputs) {
        if (!input.valid() || input.domain() != state_->domain) {
            return makeError(domain::contracts, ErrorCode::incompatibleSurface,
                             "输入面无效或不在本 provider 的资源域上");
        }
        if (!isChainImage(input.descriptor()) ||
            !(input.descriptor() == request.input)) {
            return makeError(domain::contracts, ErrorCode::incompatibleSurface,
                             "输入面的描述与请求不一致");
        }
        if (Status ready = input.ready().wait(); !ready) {
            return std::move(ready).error();
        }
    }
    for (const WritableLease& output : outputs) {
        if (!output.valid() || output.descriptor().domain != state_->domain) {
            return makeError(domain::contracts, ErrorCode::incompatibleSurface,
                             "输出写租约无效或不在本 provider 的资源域上");
        }
    }
    // 两路输出不能是同一块：第二次会覆盖第一次，下游拿到的两眼完全相同。
    if (outputs.size() == 2U &&
        outputs[0].descriptor().allocation ==
            outputs[1].descriptor().allocation) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "两路输出必须是两块不同的分配");
    }

    // Keep mapping owners alive until the synchronous model calls finish.
    // Both stages consume read-only spans; copying whole images here is redundant.
    std::unique_ptr<MappedImageView> views[2];
    ImageSpan eyes[2];
    for (unsigned slot = 0; slot < 2U; ++slot) {
        auto view = state_->access->mapRead(inputs[slot]);
        if (!view) return std::move(view).error();
        views[slot] = std::move(view).value();
        auto plane = views[slot]->plane(0U);
        if (!plane) return std::move(plane).error();
        eyes[slot] = {plane.value().data, plane.value().rowStride, inputs[slot].descriptor()};
    }

    if (request.model == kWarpModel) {
        // **一次 warp 之后必须先 blend。** 允许连续两次 warp 会让第一次的遮罩
        // 被悄悄丢掉，而那一帧的补偿已经按它算过了。
        if (state_->pendingFrame.has_value()) {
            return makeError(domain::contracts, ErrorCode::notReady,
                             "上一帧的 blend 还没做；先 blend 或 resetHistory");
        }
        std::array<PreparedImage,2> prepared;
        Features featureValues;
        if (prefetched) {
            prepared=std::move(prefetched->images);
            featureValues=std::move(prefetched->features);
        } else {
            for (unsigned slot=0;slot<2;++slot) {
                auto result=state_->metalPreparation?state_->prepare->prepare(eyes[slot]):prepareImage(eyes[slot]);
                if (!result) return result.error(); prepared[slot]=std::move(result).value();
            }
            auto features=state_->backbone->predict(prepared[0].color,prepared[1].color);
            if (!features) return features.error(); featureValues=std::move(features).value();
        }
        auto flowInputs = state_->history.prepare(std::move(featureValues));
        if (!flowInputs) return std::move(flowInputs).error();
        struct HistoryGuard {
            FlowHistory& history;
            bool keep = false;
            ~HistoryGuard() { if (!keep) history.discard(); }
        } historyGuard{state_->history};

        std::unique_ptr<MetalPrepare::PendingPack> pendingPack;
        if (state_->metalTensorIO && state_->overlapModelPreparation && !state_->nativePost) {
            auto started = state_->prepare->startPackPair({eyes[0], eyes[1]});
            if (!started) return std::move(started).error();
            pendingPack = std::move(started).value();
        }
        // Ticket destruction drains on every failure before the mapped inputs
        // leave scope. Only the pack is concurrent; temporal inference stays serial.
        auto flows = state_->flow->predict(prepared[0].color,
                                            prepared[1].color,
                                            flowInputs.value());
        if (!flows) return std::move(flows).error();

        if (state_->nativePost) {
            std::unique_ptr<MappedImageView> mapped[2];
            std::array<std::span<std::uint8_t>, 2> destinations;
            std::array<std::size_t, 2> strides;
            for (unsigned i=0;i<2;++i) {
                auto view=state_->access->mapOutput(outputs[i], request.output);
                if (!view) return view.error();
                auto plane=view.value()->plane(0); if (!plane) return plane.error();
                strides[i]=plane.value().rowStride;
                destinations[i]={plane.value().data,strides[i]*state_->height};
                mapped[i]=std::move(view).value();
            }
            ImageTensors masks={prepared[0].mask,prepared[1].mask};
            auto result=state_->nativePost->warp({eyes[0],eyes[1]},flows.value(),masks,destinations,strides);
            if (!result) return result.error();
            mapped[0].reset(); mapped[1].reset();
            std::vector<ResourceLease> published;
            for (auto& output:outputs) {
                auto lease=std::move(output).publish(immediateCompletion());
                if (!lease) return lease.error();
                published.push_back(std::move(lease).value());
            }
            state_->pendingFrame=State::Frame{std::move(flows).value(),std::move(result).value()};
            historyGuard.keep=true;
            return published;
        }
        ImageTensors images;
        ImageTensorViews imageViews;
        if (state_->metalTensorIO) {
            auto packed = pendingPack ? pendingPack->wait() : state_->prepare->packPair({eyes[0], eyes[1]});
            if (!packed)
                return std::move(packed).error();
            imageViews = packed.value();
        } else {
            for (unsigned slot = 0; slot < 2; ++slot) {
                auto tensor = packTensor(eyes[slot]);
                if (!tensor)
                    return std::move(tensor).error();
                images[slot] = std::move(tensor).value();
                imageViews[slot] = images[slot];
            }
        }
        const ImageTensors masks = {prepared[0].mask, prepared[1].mask};
        platforms::apple::CoreMlOutputReader reader;
        if (state_->metalTensorIO) {
            reader =
                [&](const platforms::apple::CoreMlOutputView &view) -> Result<std::vector<float>> {
                const auto &name = view.tensor->name;
                if (name != "warped_image_00" && name != "warped_image_01")
                    return view.copy();
                const unsigned slot = name == "warped_image_00" ? 0U : 1U;
                auto status = unpackToLease(*state_->prepare, *state_->access, outputs[slot],
                                            request.output, view);
                if (!status) return std::move(status).error();
                return std::vector<float>{};
            };
        }
        auto warped = state_->post->warpViews(imageViews, flows.value(), masks, reader);
        if (!warped) return std::move(warped).error();

        std::vector<ResourceLease> published;
        published.reserve(2);
        for (unsigned slot = 0; slot < 2U; ++slot) {
            Result<ResourceLease> lease = [&]() -> Result<ResourceLease> {
                if (state_->metalTensorIO)
                    return std::move(outputs[slot]).publish(immediateCompletion());
                auto bytes = unpackTensor(warped.value().images[slot], state_->width, state_->height);
                if (!bytes) return std::move(bytes).error();
                return publishImage(*state_->access, std::move(outputs[slot]), request.output, bytes.value().span());
            }();
            if (!lease) return std::move(lease).error();
            published.push_back(std::move(lease).value());
        }

        State::Frame frame;
        frame.flows = std::move(flows).value();
        frame.masks = std::move(warped.value().masks);
        state_->pendingFrame = std::move(frame);
        historyGuard.keep = true;
        return published;
    }

    // ---- blend ----
    if (!state_->pendingFrame.has_value()) {
        return makeError(domain::contracts, ErrorCode::notReady,
                         "blend 之前必须有一次成功的 warp：遮罩来自那一步");
    }
    if (state_->nativePost) {
        auto fail=[&](Error error)->Result<std::vector<ResourceLease>> {
            state_->pendingFrame.reset(); state_->history.discard(); return error;
        };
        auto view=state_->access->mapOutput(outputs[0],request.output);
        if (!view) return fail(view.error());
        auto plane=view.value()->plane(0); if (!plane) return fail(plane.error());
        if (request.model == kCompensatedBlendModel && !state_->compensatedBlend)
            return fail(makeError(domain::contracts, ErrorCode::notReady,
                                  "Compensated blend callback not attached"));
        const std::span<std::uint8_t> destination{plane.value().data,
                                                 plane.value().rowStride*state_->height};
        auto status = request.model == kCompensatedBlendModel
            ? state_->compensatedBlend(*state_->nativePost, {eyes[0], eyes[1]},
                state_->pendingFrame->masks, destination, plane.value().rowStride)
            : state_->nativePost->blend({eyes[0],eyes[1]},state_->pendingFrame->masks,
                destination,plane.value().rowStride);
        if (!status) return fail(status.error());
        view.value().reset();
        auto lease=std::move(outputs[0]).publish(immediateCompletion());
        if (!lease) return fail(lease.error());
        if (auto committed=state_->history.commit(std::move(state_->pendingFrame->flows));!committed)
            return fail(committed.error());
        state_->pendingFrame.reset(); ++state_->frames;
        std::vector<ResourceLease> published; published.push_back(std::move(lease).value());
        return published;
    }
    ImageTensors images;
    ImageTensorViews imageViews;
    if (state_->metalTensorIO) {
        auto packed = state_->prepare->packPair({eyes[0], eyes[1]});
        if (!packed)
            return std::move(packed).error();
        imageViews = packed.value();
    } else {
        for (unsigned slot = 0; slot < 2; ++slot) {
            auto tensor = packTensor(eyes[slot]);
            if (!tensor)
                return std::move(tensor).error();
            images[slot] = std::move(tensor).value();
            imageViews[slot] = images[slot];
        }
    }
    platforms::apple::CoreMlOutputReader reader;
    if (state_->metalTensorIO) {
        reader = [&](const platforms::apple::CoreMlOutputView &view) -> Result<std::vector<float>> {
            auto status = unpackToLease(*state_->prepare, *state_->access, outputs[0], request.output, view);
            if (!status) return std::move(status).error();
            return std::vector<float>{};
        };
    }
    auto blended = state_->post->blendViews(imageViews, state_->pendingFrame.value().masks, reader);
    if (!blended) {
        // 失败时丢掉待定帧。留着它会让下一帧拿一个半成品当历史。
        state_->pendingFrame.reset();
        state_->history.discard();
        return std::move(blended).error();
    }
    Result<ResourceLease> lease = [&]() -> Result<ResourceLease> {
        if (state_->metalTensorIO) return std::move(outputs[0]).publish(immediateCompletion());
        auto bytes = unpackTensor(blended.value(), state_->width, state_->height);
        if (!bytes) return std::move(bytes).error();
        return publishImage(*state_->access, std::move(outputs[0]), request.output, bytes.value().span());
    }();
    if (!lease) {
        state_->pendingFrame.reset();
        state_->history.discard();
        return std::move(lease).error();
    }

    // **历史只在这里滚动。** 遮罩不是时序输入，只有这一帧的 blend 要它，
    // 所以提交时清掉——留着会让下一帧的内存里多两张用不上的张量。
    if (auto status = state_->history.commit(std::move(state_->pendingFrame->flows)); !status) {
        state_->pendingFrame.reset();
        state_->history.discard();
        return std::move(status).error();
    }
    state_->pendingFrame.reset();
    ++state_->frames;

    std::vector<ResourceLease> published;
    published.push_back(std::move(lease).value());
    return published;
}

Result<StageGraph> buildHighPrecisionStageGraph(std::size_t width,
                                                std::size_t height,
                                                bool requireAcceleration) {
    if (!supportedGeometry(width, height)) {
        return makeError(domain::contracts, ErrorCode::unsupported,
                         "HighPrecision 只有三套 PostProcesser 包的几何");
    }
    const ImageDescriptor descriptor = chainDescriptor(width, height);

    StageGraph graph;

    StageRequirement warp;
    warp.stage = kWarpStage;
    warp.name = "HighPrecision Warp";
    warp.capability = capabilities::inferenceProviding;
    warp.output = descriptor;
    // 两张已对齐的图。**补偿发生在这两张上**，所以它们必须各自出来，
    // 不能在这一步就合成一张。
    warp.outputCount = 2;
    InferenceRequest warpProbe;
    warpProbe.model = kWarpModel;
    warpProbe.input = descriptor;
    warpProbe.inputCount = 2;
    warp.inferenceProbe = warpProbe;
    warp.requiresAcceleration = requireAcceleration;
    graph.stages.push_back(std::move(warp));

    StageRequirement blend;
    blend.stage = kBlendStage;
    blend.name = "HighPrecision Blend";
    blend.capability = capabilities::inferenceProviding;
    blend.output = descriptor;
    InferenceRequest blendProbe;
    blendProbe.model = kBlendModel;
    blendProbe.input = descriptor;
    blendProbe.inputCount = 2;
    blend.inferenceProbe = blendProbe;
    blend.requiresAcceleration = requireAcceleration;
    // **blend 必须在 warp 之后。** 这条约束不体现在数据流上：blend 要用 warp 留下
    // 的遮罩，而那是 `[1,3,96,768]` 的张量，`ImageDescriptor` 表达不了，于是它不
    // 出现在 blend 的输入里。声明出来让**编译期**核对；此前它只在 provider 内部
    // 检查，图搭反了要到第一帧才失败，而那时诊断说的是"没有待定帧"——一个看起来
    // 与顺序无关的原因。
    blend.dependsOn = {kWarpStage};
    graph.stages.push_back(std::move(blend));

    return graph;
}

}  // namespace pano::recipes::highprecision
