#include "pano/recipes/studio1211/oq101_bindings.hpp"

#include "pano/recipes/studio1211/compensation_tables.hpp"

#include <cstring>

#include "pano/recipes/studio1211/ai_compute.hpp"

namespace pano::recipes::studio1211 {
namespace {

// 补偿表的张数用 `compensation_tables.hpp` 里那一个，这里**不再抄一份**：
// 三张图 + 七张表 = 十张输入，与 `buildOq101StageGraph` 里的
// `imageInputCount = 10` 是同一个事实，抄两遍就多一处可以分叉的地方。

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
    // 交接口与上传口成对。只给一个的后果是每帧的颜色补偿整段失效而不报错，
    // 所以在这里就拒。
    if ((compensationExchange == nullptr) != (compensationUploader == nullptr)) {
        return false;
    }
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
    // 图里带着解码那一步。为真时两眼从 P010 转换那一步的输出来，不从观测来。
    bool transcode = false;
    // 图里带着 Cylinder 之后那一步全局旋转。
    bool globalRotation = false;
    Oq101FrameParameters frame;
};

namespace {

// 每个绑定都拿着**同一份** State 的指针：六步读的是同一份每帧参数。
// 各自存一份副本的话，"PanoRect 用了新的行区间而 Cylinder 用了旧的"这种错位
// 只会表现成接缝错开一点。
using SharedState = std::shared_ptr<Oq101Bindings::State>;

// 转码那条图的第一步：把两只眼的 P010 观测转成 RGBA16Float。
//
// **两眼的顺序是 master、slave**，与 PanoRect 那一步一致；Cylinder 才是反的。
// 在这里换位会让下游的两次换位抵消掉，画面看起来对，只是两眼各带了另一只的
// 颜色转换舍入。
class P010DecodeBinding : public StageBinding {
public:
    explicit P010DecodeBinding(SharedState state) : state_(std::move(state)) {}

    Result<StageInputs> bind(const FrameSet& frames,
                             const StageOutputs& produced) override {
        // 它是这个执行器负责的第一步：解码那一步由会话跑，不出现在上游输出里。
        if (!produced.previous().empty()) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "P010 转换是执行器的第一步，不该有上游输出");
        }
        const CameraObservation* master =
            frames.observation(state_->resources.masterCamera);
        const CameraObservation* slave =
            frames.observation(state_->resources.slaveCamera);
        if (master == nullptr || slave == nullptr) {
            return makeError(domain::runtime, ErrorCode::invalidArgument,
                             "本帧缺一只眼");
        }
        P010DecodeKernelParameters params;
        params.width =
            static_cast<std::uint32_t>(state_->configuration.inputWidth);
        params.height =
            static_cast<std::uint32_t>(state_->configuration.inputHeight);
        StageInputs inputs;
        inputs.images = {master->image, slave->image};
        writeParameters(inputs, params);
        return inputs;
    }

private:
    SharedState state_;
};

// Cylinder 之后的全局旋转。
class GlobalRotationBinding : public StageBinding {
public:
    explicit GlobalRotationBinding(SharedState state)
        : state_(std::move(state)) {}

    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        const auto panorama = produced.of(kOq101CylinderStage);
        if (panorama.size() != 1U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "Cylinder 还没有交出全景")
                .with("count", std::to_string(panorama.size()));
        }
        GlobalRotationKernelParameters params;
        params.outputWidth =
            static_cast<std::uint32_t>(state_->configuration.outputWidth);
        params.outputHeight =
            static_cast<std::uint32_t>(state_->configuration.outputHeight);
        params.rowMajor = state_->frame.globalRotation.values;
        StageInputs inputs;
        inputs.images = {panorama[0]};
        writeParameters(inputs, params);
        return inputs;
    }

private:
    SharedState state_;
};

// 转码那条图的倒数第二步：把全景打包成 P010 交给编码器。
class P010EncodeBinding : public StageBinding {
public:
    explicit P010EncodeBinding(SharedState state) : state_(std::move(state)) {}

    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        // **吃的是最后那张全景**：图里带全局旋转时是它的输出，不是 Cylinder 的。
        // 取错会把未增稳的那张编出去——不报错，画面只是朝向不对。
        const auto rotated = produced.of(kOq101GlobalRotationStage);
        const auto panorama =
            rotated.empty() ? produced.of(kOq101CylinderStage) : rotated;
        if (panorama.size() != 1U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "还没有交出全景")
                .with("count", std::to_string(panorama.size()));
        }
        P010EncodeKernelParameters params;
        params.width =
            static_cast<std::uint32_t>(state_->configuration.outputWidth);
        params.height =
            static_cast<std::uint32_t>(state_->configuration.outputHeight);
        StageInputs inputs;
        inputs.images = {panorama[0]};
        writeParameters(inputs, params);
        return inputs;
    }

private:
    SharedState state_;
};

class PanoRectBinding : public StageBinding {
public:
    explicit PanoRectBinding(SharedState state) : state_(std::move(state)) {}

    Result<StageInputs> bind(const FrameSet& frames,
                             const StageOutputs& produced) override {
        // 两眼从哪来由图的形态决定：转码那条图里它们是 P010 转换那一步的两张
        // 输出，不转码时它们直接是观测。**这不是"顺便支持两种输入"**——转码那条
        // 路上观测是 P010，而这个 kernel 只收 RGBA16Float。
        std::vector<ImageSurface> eyes;
        if (state_->transcode) {
            const auto converted = produced.of(kOq101P010DecodeStage);
            if (converted.size() != 2U) {
                return makeError(domain::runtime, ErrorCode::notReady,
                                 "P010 转换还没交出两只眼")
                    .with("count", std::to_string(converted.size()));
            }
            eyes = {converted[0], converted[1]};
        } else {
            if (!produced.previous().empty()) {
                return makeError(domain::runtime, ErrorCode::invalidArgument,
                                 "不转码时 PanoRect 是第一个 stage，"
                                 "不该有上游输出");
            }
            const CameraObservation* master =
                frames.observation(state_->resources.masterCamera);
            const CameraObservation* slave =
                frames.observation(state_->resources.slaveCamera);
            if (master == nullptr || slave == nullptr) {
                return makeError(domain::runtime, ErrorCode::invalidArgument,
                                 "本帧缺一只眼");
            }
            eyes = {master->image, slave->image};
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
        inputs.images = {eyes[0], eyes[1], state_->resources.masterMask,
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

    Result<StageInputs> bind(const FrameSet& frames,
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
        // 逐列补偿与柱面那一步是**同一个开关**：colorAdjust。分成两个会让"合成
        // 做了补偿但柱面不认"或者反过来，而两种都不报错。
        params.columnCompensation = state_->colorAdjust ? 1U : 0U;
        if (params.columnCompensation != 0U &&
            state_->resources.compensationExchange != nullptr) {
            // 声明本帧，并清掉上一帧没被取走的那一份。见
            // `CompensationTableExchange` 的抬头。
            state_->resources.compensationExchange->expect(frames.id());
        }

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
        const auto composed = produced.of(kOq101AiComposeStage);
        if (composed.size() != 1U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "AI 合成还没有产出拼好的 seam");
        }
        // 两眼的来源与 PanoRect 那一步同一条规矩：转码那条图里观测是 P010，
        // 而这个 kernel 只收 RGBA16Float。**这一处也要换**——只改 PanoRect 会让
        // Cylinder 在转码那条路上收到 P010，报出来是"两眼原图必须是 RGBA16Float"，
        // 而那句话指向的是 kernel，不是图的形态。
        std::vector<ImageSurface> eyes;
        if (state_->transcode) {
            const auto converted = produced.of(kOq101P010DecodeStage);
            if (converted.size() != 2U) {
                return makeError(domain::runtime, ErrorCode::notReady,
                                 "P010 转换还没交出两只眼")
                    .with("count", std::to_string(converted.size()));
            }
            eyes = {converted[0], converted[1]};
        } else {
            const CameraObservation* master =
                frames.observation(state_->resources.masterCamera);
            const CameraObservation* slave =
                frames.observation(state_->resources.slaveCamera);
            if (master == nullptr || slave == nullptr) {
                return makeError(domain::runtime, ErrorCode::invalidArgument,
                                 "本帧缺一只眼");
            }
            eyes = {master->image, slave->image};
        }

        StageInputs inputs;
        // **顺序是 slave、master、seam。** 与 PanoRect 那一步相反，而这是
        // kernel 的契约；接反不会报错，只会让两只眼换位。
        inputs.images = {eyes[1], eyes[0], composed[0]};
        inputs.buffers = {state_->resources.masterTexcoord,
                          state_->resources.slaveTexcoord};

        if (state_->colorAdjust) {
            // 两条来路，见 `Oq101BindingResources::compensationTables` 的抬头：
            // 有交接口时七张表是**本帧**分析出来的，每帧都不同；没有时用写死的
            // 那七张（用例与单帧诊断）。
            std::vector<ImageSurface> tables;
            // alpha 帽的长度有两条来路，与表本身同一条：表现算的时候用分析给的
            // 那个，写死的时候用每帧参数里的那个。
            std::int32_t extAlphaHeight = state_->frame.extAlphaHeight;
            if (state_->resources.compensationExchange != nullptr) {
                auto built = buildFrameTables(frames);
                if (!built) return std::move(built).error();
                tables = std::move(built.value().images);
                extAlphaHeight = built.value().extAlphaHeight;
            } else {
                tables = state_->resources.compensationTables;
            }
            if (tables.size() != kCompensationTableCount) {
                return makeError(domain::runtime, ErrorCode::invalidArgument,
                                 "colorAdjust 需要七张逐列补偿表")
                    .with("count", std::to_string(tables.size()));
            }
            for (ImageSurface& table : tables) {
                inputs.images.push_back(std::move(table));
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
            params.extAlphaHeight = extAlphaHeight;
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
    // 本帧的七张表：从交接口取分析结果 → 打包 → 上传到柱面那一步所在的域。
    //
    // **上传发生在每一帧。** 七张表每帧都不同（它们是这一帧重叠带的统计解出来
    // 的），所以这不是"本该只做一次的事做了 N 次"。七张加起来是
    // `7 × width × 4ch × 4B` 量级——8K 宽也就几百 KB，与一帧全景面比可以忽略。
    struct FrameTables {
        std::vector<ImageSurface> images;
        // alpha 帽的长度**来自分析**，不来自调用方写的每帧参数：它是
        // `ceil((extent-1) × 源图高度)`，而 extent 是补偿构造时算出来的。
        // 让调用方再写一遍就有两份可以分叉的事实，而分叉那一刻 kernel 只会说
        // "CPST alpha 宽度不一致"。
        std::int32_t extAlphaHeight = 0;
    };

    Result<FrameTables> buildFrameTables(const FrameSet& frames) {
        auto taken = state_->resources.compensationExchange->take(frames.id());
        if (!taken) {
            // 三种情形都到这里：合成那一步没跑、跑了但没交出来、以及交接口里
            // 那一份属于别的帧。诊断里把交接口的状态原样写出来，因为三者的修法
            // 完全不同。
            return makeError(domain::runtime, ErrorCode::notReady,
                             "本帧没有可用的逐列补偿分析结果")
                .with("frame", describe(frames.id()))
                .with("held",
                      state_->resources.compensationExchange->pending()
                          ? describe(
                                state_->resources.compensationExchange->frame())
                          : std::string{"none"});
        }
        auto packed = packCompensationTables(taken.value().view());
        if (!packed) return std::move(packed).error();
        FrameTables out;
        out.extAlphaHeight = taken.value().extAlphaHeight;
        std::vector<ImageSurface>& tables = out.images;
        tables.reserve(kCompensationTableCount);
        for (std::size_t slot = 0; slot < kCompensationTableCount; ++slot) {
            const std::vector<float>& values = packed.value().values[slot];
            const auto* bytes =
                reinterpret_cast<const std::byte*>(values.data());
            auto surface = state_->resources.compensationUploader->image(
                packed.value().descriptors[slot],
                std::span<const std::byte>{bytes,
                                           values.size() * sizeof(float)});
            if (!surface) {
                return std::move(surface).error().with(
                    "table", compensationTableName(
                                 static_cast<CompensationTableSlot>(slot)));
            }
            tables.push_back(std::move(surface).value());
        }
        return out;
    }

    SharedState state_;
};

}  // namespace

Oq101Bindings::Oq101Bindings(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

Oq101Bindings::~Oq101Bindings() = default;

Result<std::shared_ptr<Oq101Bindings>> Oq101Bindings::create(
    const Oq101Configuration& configuration, Oq101BindingResources resources,
    bool colorAdjust, bool transcode, bool globalRotation) {
    if (!resources.valid()) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "绑定缺网格、遮罩或 texcoord 表，或者两只眼用了同一个"
                         "相机号");
    }
    if (colorAdjust && resources.compensationExchange == nullptr &&
        resources.compensationTables.size() != kCompensationTableCount) {
        // 在这里拒绝，不等到第一帧：调用方给了 colorAdjust 却既没给交接口也没给
        // 七张写死的表，说明它拿错了一套资源，而第一帧才失败时已经离现场很远了。
        //
        // 给了交接口时这里**不能**要求那七张——产品路径上的表是每帧现算的，
        // 构造这一刻还不存在。
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "colorAdjust 需要七张逐列补偿表或者一个补偿交接口")
            .with("count",
                  std::to_string(resources.compensationTables.size()));
    }
    if (!colorAdjust && resources.compensationExchange != nullptr) {
        // 反过来也要拒：给了交接口却没开 colorAdjust，那七张表永远不会被取走，
        // 而合成那一步也不会做补偿分析——调用方以为开了颜色补偿，其实没有。
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "给了补偿交接口却没有开 colorAdjust");
    }
    auto state = std::make_unique<State>();
    state->configuration = configuration;
    state->resources = std::move(resources);
    state->colorAdjust = colorAdjust;
    state->transcode = transcode;
    state->globalRotation = globalRotation;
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
    // 六个（转码时七个）绑定共享**同一份** State。这里把 unique_ptr 里的对象借
    // 出去而不是拷贝一份：拷贝会让 `setFrameParameters` 只改到其中一份。
    const SharedState shared{state_.get(), [](State*) {}};
    std::vector<Attachment> entries;
    if (state_->transcode) {
        entries.push_back({kOq101P010DecodeStage,
                           std::make_shared<P010DecodeBinding>(shared)});
    }
    const std::vector<Attachment> rest = {
        {kOq101PanoRectStage, std::make_shared<PanoRectBinding>(shared)},
        {kOq101AiPrepareStage, std::make_shared<AiPrepareBinding>(shared)},
        {kOq101AiMotionStage, std::make_shared<AiMotionBinding>()},
        {kOq101SeamStage, std::make_shared<AiInferenceBinding>()},
        {kOq101AiComposeStage, std::make_shared<AiComposeBinding>(shared)},
        {kOq101CylinderStage, std::make_shared<CylinderBinding>(shared)},
    };
    entries.insert(entries.end(), rest.begin(), rest.end());
    if (state_->globalRotation) {
        entries.push_back({kOq101GlobalRotationStage,
                           std::make_shared<GlobalRotationBinding>(shared)});
    }
    if (state_->transcode) {
        entries.push_back({kOq101P010EncodeStage,
                           std::make_shared<P010EncodeBinding>(shared)});
    }
    return entries;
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
