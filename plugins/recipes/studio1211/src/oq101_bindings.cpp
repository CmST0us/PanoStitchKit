#include "pano/recipes/studio1211/oq101_bindings.hpp"

#include <cstring>

#include "pano/recipes/studio1211/ai_compute.hpp"

namespace pano::recipes::studio1211 {
namespace {

// colorAdjust 那条分支要的补偿表张数。三张图 + 七张表 = 十张输入，
// 与 `buildOq101StageGraph` 里的 `imageInputCount = 10` 是同一个事实。
constexpr std::size_t kCompensationTableCount = 7U;

template <typename Parameters>
void writeParameters(StageInputs& inputs, const Parameters& parameters) {
    inputs.parameters.resize(sizeof(parameters));
    std::memcpy(inputs.parameters.data(), &parameters, sizeof(parameters));
}

}  // namespace

bool Oq101BindingResources::valid() const noexcept {
    // 两只眼的相机号必须不同。相同不会报错，只会让两路都取到同一只眼——
    // 那时画面是对称的，看起来"有结果"。
    if (masterCamera == slaveCamera) return false;
    // **0 是"未指定"。** 用它取观测永远取不到，而 `FrameSet::observation()` 只会
    // 返回 nullptr，报出来是"本帧缺一只眼"——那句话指不出真正的原因。
    if (!masterCamera.valid() || !slaveCamera.valid()) return false;
    return masterMesh.valid() && slaveMesh.valid() && masterMask.valid() &&
        slaveMask.valid() && masterTexcoord.valid() && slaveTexcoord.valid();
}

bool Oq101FrameParameters::valid() const noexcept {
    // 行区间必须非空且有序。倒过来的区间在 kernel 里表现为一行都不画，
    // 而那看起来像"这一帧的接缝没了"。
    if (masterRowEnd <= masterRowBegin) return false;
    if (slaveRowEnd <= slaveRowBegin) return false;
    return stitchWidth > 0.0F && stitchWidth < 1.0F;
}

struct Oq101Bindings::State {
    Oq101Configuration configuration;
    Oq101BindingResources resources;
    bool colorAdjust = false;
    Oq101FrameParameters frame;
};

namespace {

// 每个绑定都拿着**同一份** State 的指针：六步读的是同一份每帧参数。
// 各自存一份副本的话，"PanoRect 用了新的行区间而 Cylinder 用了旧的"这种错位
// 只会表现成接缝错开一点。
using SharedState = std::shared_ptr<Oq101Bindings::State>;

class PanoRectBinding : public StageBinding {
public:
    explicit PanoRectBinding(SharedState state) : state_(std::move(state)) {}

    Result<StageInputs> bind(const FrameSet& frames,
                             const StageOutputs& produced) override {
        if (!produced.previous().empty()) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "PanoRect 是第一个 stage，不该有上游输出");
        }
        const CameraObservation* master =
            frames.observation(state_->resources.masterCamera);
        const CameraObservation* slave =
            frames.observation(state_->resources.slaveCamera);
        if (master == nullptr || slave == nullptr) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "本帧缺一只眼");
        }

        PanoRectKernelParameters params;
        params.outputWidth =
            static_cast<std::uint32_t>(state_->configuration.seamWidth);
        params.outputHeight =
            static_cast<std::uint32_t>(state_->configuration.seamHeight);
        params.meshWidth =
            static_cast<std::uint32_t>(state_->configuration.meshWidth);
        params.meshHeight =
            static_cast<std::uint32_t>(state_->configuration.meshHeight);
        params.masterRowBegin = state_->frame.masterRowBegin;
        params.masterRowEnd = state_->frame.masterRowEnd;
        params.slaveRowBegin = state_->frame.slaveRowBegin;
        params.slaveRowEnd = state_->frame.slaveRowEnd;

        StageInputs inputs;
        inputs.images = {master->image, slave->image,
                         state_->resources.masterMask,
                         state_->resources.slaveMask};
        inputs.buffers = {state_->resources.masterMesh,
                          state_->resources.slaveMesh};
        writeParameters(inputs, params);
        return inputs;
    }

private:
    SharedState state_;
};

// 降采样接的是 PanoRect 的**两张 MRT**。
class AiPrepareBinding : public StageBinding {
public:
    explicit AiPrepareBinding(SharedState state) : state_(std::move(state)) {}

    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        const auto seams = produced.of(kOq101PanoRectStage);
        if (seams.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "PanoRect 还没有产出两张 seam");
        }
        AiPrepareKernelParameters params{};
        StageInputs inputs;
        inputs.images = {seams[0], seams[1]};
        writeParameters(inputs, params);
        return inputs;
    }

private:
    SharedState state_;
};

// motion 接降采样的两张模型输入。它不要参数字节。
class AiMotionBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        const auto models = produced.of(kOq101AiPrepareStage);
        if (models.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "降采样还没有产出两张模型输入");
        }
        StageInputs inputs;
        inputs.images = {models[0], models[1]};
        return inputs;
    }
};

// **推理接的是降采样，不是上一个 stage。**
//
// 上一个是 motion，形状完全不同（产品网格，不是 960×96）。接错了不会报错，
// 只会让模型吃到错尺寸的图。
class AiInferenceBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        const auto models = produced.of(kOq101AiPrepareStage);
        if (models.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "降采样还没有产出两张模型输入");
        }
        StageInputs inputs;
        inputs.images = {models[0], models[1]};
        return inputs;
    }
};

class AiComposeBinding : public StageBinding {
public:
    explicit AiComposeBinding(SharedState state) : state_(std::move(state)) {}

    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        const auto seams = produced.of(kOq101PanoRectStage);
        const auto motion = produced.of(kOq101AiMotionStage);
        const auto flows = produced.of(kOq101SeamStage);
        if (seams.size() != 2U || motion.size() != 2U || flows.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "合成的输入不齐");
        }
        AiComposeKernelParameters params{};
        // motion 的尺寸**从面上读**，不从配置推：产品网格由 motion 那一步的
        // 输出描述决定，而那一步的输出描述来自计划。两处各算一遍会分叉。
        params.motionWidth = motion[0].descriptor().width;
        params.motionHeight = motion[0].descriptor().height;

        StageInputs inputs;
        inputs.images = {seams[0],  seams[1], motion[0],
                         motion[1], flows[0], flows[1]};
        writeParameters(inputs, params);
        return inputs;
    }

private:
    SharedState state_;
};

class CylinderBinding : public StageBinding {
public:
    explicit CylinderBinding(SharedState state) : state_(std::move(state)) {}

    Result<StageInputs> bind(const FrameSet& frames,
                             const StageOutputs& produced) override {
        const CameraObservation* master =
            frames.observation(state_->resources.masterCamera);
        const CameraObservation* slave =
            frames.observation(state_->resources.slaveCamera);
        const auto composed = produced.of(kOq101AiComposeStage);
        if (master == nullptr || slave == nullptr) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "本帧缺一只眼");
        }
        if (composed.size() != 1U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "AI 合成还没有产出拼好的 seam");
        }

        StageInputs inputs;
        // **顺序是 slave、master、seam。** 与 PanoRect 那一步相反，而这是
        // kernel 的契约；接反不会报错，只会让两只眼换位。
        inputs.images = {slave->image, master->image, composed[0]};
        inputs.buffers = {state_->resources.masterTexcoord,
                          state_->resources.slaveTexcoord};

        if (state_->colorAdjust) {
            if (state_->resources.compensationTables.size() !=
                kCompensationTableCount) {
                return makeError(domain::runtime, ErrorCode::invalidArgument,
                                 "colorAdjust 需要七张逐列补偿表")
                    .with("count",
                          std::to_string(
                              state_->resources.compensationTables.size()));
            }
            for (const ImageSurface& table :
                 state_->resources.compensationTables) {
                inputs.images.push_back(table);
            }
            CylinderCpstKernelParameters params;
            params.outputWidth =
                static_cast<std::uint32_t>(state_->configuration.outputWidth);
            params.outputHeight =
                static_cast<std::uint32_t>(state_->configuration.outputHeight);
            params.meshWidth =
                static_cast<std::uint32_t>(state_->configuration.meshWidth);
            params.meshHeight =
                static_cast<std::uint32_t>(state_->configuration.meshHeight);
            params.masterRowBegin = state_->frame.masterRowBegin;
            params.masterRowEnd = state_->frame.masterRowEnd;
            params.slaveRowBegin = state_->frame.slaveRowBegin;
            params.slaveRowEnd = state_->frame.slaveRowEnd;
            params.stitchWidth = state_->frame.stitchWidth;
            params.meshContainsIntraFrameStabilization =
                state_->frame.meshContainsIntraFrameStabilization ? 1U : 0U;
            params.cpstSourceHeight = state_->frame.cpstSourceHeight;
            params.extAlphaHeight = state_->frame.extAlphaHeight;
            params.edgeExtAlphaHeight = state_->frame.edgeExtAlphaHeight;
            writeParameters(inputs, params);
            return inputs;
        }

        CylinderKernelParameters params;
        params.outputWidth =
            static_cast<std::uint32_t>(state_->configuration.outputWidth);
        params.outputHeight =
            static_cast<std::uint32_t>(state_->configuration.outputHeight);
        params.meshWidth =
            static_cast<std::uint32_t>(state_->configuration.meshWidth);
        params.meshHeight =
            static_cast<std::uint32_t>(state_->configuration.meshHeight);
        params.masterRowBegin = state_->frame.masterRowBegin;
        params.masterRowEnd = state_->frame.masterRowEnd;
        params.slaveRowBegin = state_->frame.slaveRowBegin;
        params.slaveRowEnd = state_->frame.slaveRowEnd;
        params.stitchWidth = state_->frame.stitchWidth;
        // 特效纹理高度就是拼好的 seam 的高度——**从面上读**。
        params.effectTextureHeight =
            static_cast<std::int32_t>(composed[0].descriptor().height);
        params.meshContainsIntraFrameStabilization =
            state_->frame.meshContainsIntraFrameStabilization ? 1U : 0U;
        writeParameters(inputs, params);
        return inputs;
    }

private:
    SharedState state_;
};

}  // namespace

Oq101Bindings::Oq101Bindings(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

Oq101Bindings::~Oq101Bindings() = default;

Result<std::shared_ptr<Oq101Bindings>> Oq101Bindings::create(
    const Oq101Configuration& configuration, Oq101BindingResources resources,
    bool colorAdjust) {
    if (!resources.valid()) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "绑定缺网格、遮罩或 texcoord 表，或者两只眼用了同一个"
                         "相机号");
    }
    if (colorAdjust &&
        resources.compensationTables.size() != kCompensationTableCount) {
        // 在这里拒绝，不等到第一帧：调用方给了 colorAdjust 却少给表，说明它拿
        // 错了一套资源，而第一帧才失败时已经离现场很远了。
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "colorAdjust 需要七张逐列补偿表")
            .with("count",
                  std::to_string(resources.compensationTables.size()));
    }
    auto state = std::make_unique<State>();
    state->configuration = configuration;
    state->resources = std::move(resources);
    state->colorAdjust = colorAdjust;
    return std::shared_ptr<Oq101Bindings>{
        new Oq101Bindings{std::move(state)}};
}

Status Oq101Bindings::setFrameParameters(
    const Oq101FrameParameters& parameters) {
    if (!parameters.valid()) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "本帧参数非法：行区间必须非空且有序，重叠比例必须在"
                         "(0,1) 内");
    }
    state_->frame = parameters;
    return success();
}

const Oq101FrameParameters& Oq101Bindings::frameParameters() const noexcept {
    return state_->frame;
}

std::vector<Oq101Bindings::Attachment> Oq101Bindings::attachments() const {
    // 六个绑定共享**同一份** State。这里把 unique_ptr 里的对象借出去而不是拷贝
    // 一份：拷贝会让 `setFrameParameters` 只改到其中一份。
    const SharedState shared{state_.get(), [](State*) {}};
    return {
        {kOq101PanoRectStage, std::make_shared<PanoRectBinding>(shared)},
        {kOq101AiPrepareStage, std::make_shared<AiPrepareBinding>(shared)},
        {kOq101AiMotionStage, std::make_shared<AiMotionBinding>()},
        {kOq101SeamStage, std::make_shared<AiInferenceBinding>()},
        {kOq101AiComposeStage, std::make_shared<AiComposeBinding>(shared)},
        {kOq101CylinderStage, std::make_shared<CylinderBinding>(shared)},
    };
}

Status Oq101Bindings::attachTo(StageExecutor& executor) const {
    for (const Attachment& entry : attachments()) {
        if (Status ok = executor.bindStage(entry.stage, entry.binding); !ok) {
            return std::move(ok).error().with(
                "stage", std::to_string(entry.stage.value()));
        }
    }
    return success();
}

}  // namespace pano::recipes::studio1211
