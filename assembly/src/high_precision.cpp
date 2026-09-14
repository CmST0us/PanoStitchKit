#include "pano/assembly/high_precision.hpp"

#include <algorithm>
#include <utility>

#include "pano/assembly/studio1211.hpp"
#include "pano/recipes/highprecision/inference.hpp"
#include "pano/recipes/studio1211/compensate_pair.hpp"
#include "pano/recipes/studio1211/metal_compensation.hpp"

namespace pano::assembly {
namespace {

namespace hp = pano::recipes::highprecision;
namespace recipe = pano::recipes::studio1211;

// warp 接 PanoRect 的两张 MRT。
//
// **顺序是 upper、lower，而 PanoRect 的输出是 [0]=lower/master、[1]=upper/slave。**
// 与 `AiPrepareBinding` 同一条规矩，也与旧实现同一条：
// `high_precision_.stitchWithCompensationParameters(views.upper, views.lower, …)`。
// 接反不会报错——两只眼在融合里的角色互换，成片上表现为接缝一侧的内容来自另一只眼。
class WarpBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        const auto seams = produced.of(recipe::kOq101PanoRectStage);
        if (seams.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "PanoRect 还没有产出两张 seam");
        }
        StageInputs inputs;
        inputs.images = {seams[1], seams[0]};
        return inputs;
    }
};

// 补偿接 warp 的两张已对齐的图。
//
// 它还要**声明本帧**：七张表的交接三步（`expect` → `publish` → `take`）里第一步
// 在绑定，理由与 ordinary 那条链的 `AiComposeBinding` 完全一样——帧身份只有绑定
// 手里的 `FrameSet` 知道，而 provider 只看得见面。
class CompensateBinding : public StageBinding {
public:
    explicit CompensateBinding(
        std::shared_ptr<recipe::CompensationTableExchange> exchange)
        : exchange_(std::move(exchange)) {}

    Result<StageInputs> bind(const FrameSet& frames,
                             const StageOutputs& produced) override {
        const auto warped = produced.of(kHighPrecisionWarpStage);
        if (warped.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "warp 还没有产出两张已对齐的图");
        }
        if (exchange_ != nullptr) exchange_->expect(frames.id());
        StageInputs inputs;
        inputs.images = {warped[0], warped[1]};
        return inputs;
    }

private:
    std::shared_ptr<recipe::CompensationTableExchange> exchange_;
};

// blend 接上一步的两张图，顺序照抄。
//
// 遮罩不在这里：它们是 `[1,3,96,768]` 的张量，`ImageDescriptor` 表达不了，所以它们
// 是 provider 的状态（见 `highprecision/inference.hpp` 的抬头）。这也正是图里
// blend 要声明 `dependsOn = {warp}` 的原因——顺序约束不体现在数据流上。
class BlendBinding : public StageBinding {
public:
    explicit BlendBinding(StageID upstream) : upstream_(upstream) {}

    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        // 上一步是补偿（做补偿时）还是 warp（不做时）。**由构造时定**，与图里插了
        // 哪几步是同一个事实的两侧。
        const auto ready = produced.of(upstream_);
        if (ready.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "blend 的上一步还没有产出两张图")
                .with("upstream", std::to_string(upstream_.value()));
        }
        StageInputs inputs;
        inputs.images = {ready[0], ready[1]};
        return inputs;
    }

private:
    StageID upstream_;
};

}  // namespace

Status registerHighPrecision(Machine& machine,
                             const HighPrecisionAssets& assets) {
    const std::shared_ptr<ResourceAccess>& hostAccess = machine.hostAccess();
    if (hostAccess == nullptr) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "这台机器还没有主机访问器");
    }
    if (assets.modelRoot.empty()) {
        machine.noteBackend("highprecision.inference", false,
                            "没有给模型根");
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "HighPrecision 需要显式给出模型根");
    }
    const std::size_t width = assets.bandWidth;
    const std::size_t height = assets.bandHeight;
    // 两档计算单元分开给：产品对 CNN 与后处理用的**不是同一档**（旧实现里是
    // `cnn_units = all`、`post_units = cpu_and_gpu`），而数值一致性是策略相关的。
    const auto cnnUnits = platforms::apple::CoreMlComputeUnits::all;
    const auto postUnits = platforms::apple::CoreMlComputeUnits::cpuAndGpu;
    auto factory = [modelRoot = assets.modelRoot, width, height, cnnUnits, postUnits, hostAccess,
                    metalPreparation = assets.metalPreparation,
                    metalTensorIO = assets.metalTensorIO, flowUnits = assets.flowUnits,
                    overlap = assets.overlapModelPreparation, nativePost = assets.nativeMetalPost, gatherFlow = assets.gatherFlowResamples]() -> std::shared_ptr<InferenceProviding> {
        auto made = hp::HighPrecisionInference::create(modelRoot, width, height, cnnUnits,
                                                       postUnits, hostAccess, domains::host,
                                                       metalPreparation, metalTensorIO, flowUnits, overlap, nativePost, gatherFlow);
        if (!made)
            return nullptr;
        return std::shared_ptr<InferenceProviding>{
            std::move(made).value().release()};
    };
    // 工厂先被调一次造"样板"（计划编译要问它 `supports()`）。造不出来时
    // `addPerSession` 如实失败——而**那正是要的**：Core ML 没装起来、模型包读不动、
    // 几何不是三套包之一，这几件都必须在登记那一刻说出来，而不是让计划静静落到
    // 别的 provider 上。
    if (Status added = machine.registry().addPerSession<InferenceProviding>(
            kHighPrecisionModels, machine.hostDevice(), factory);
        !added) {
        machine.noteBackend("highprecision.inference", false,
                            added.error().message());
        return added;
    }
    machine.noteBackend("highprecision.inference", true, "Core ML（每会话一个）");
    return success();
}

Result<StageGraph> buildHighPrecisionChainGraph(
    const recipe::Oq101Configuration& configuration,
    recipe::Oq101GraphOptions options, bool fuseMetalPost) {
    if (fuseMetalPost && !options.colorAdjust)
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "Fused Metal post requires color compensation");
    // 这条链的定义，不是一个选项：中间那四步由 warp + blend 代替。
    options.externalSeam = true;
    auto base = recipe::buildOq101StageGraph(configuration, options);
    if (!base) return std::move(base).error();

    auto middle = hp::buildHighPrecisionStageGraph(
        configuration.seamWidth, configuration.seamHeight,
        options.requireAcceleration);
    if (!middle) return std::move(middle).error();
    if (middle.value().stages.size() != 2U) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "HighPrecision 的图不是两步，组合的假设不成立");
    }

    StageGraph combined;
    StageRequirement warp = std::move(middle.value().stages[0]);
    StageRequirement blend = std::move(middle.value().stages[1]);
    // 换号，见抬头。`dependsOn` 也要跟着换：blend 原先依赖配方里的 warp 号。
    warp.stage = kHighPrecisionWarpStage;
    warp.dependsOn = {recipe::kOq101PanoRectStage};
    blend.stage = kHighPrecisionBlendStage;
    blend.dependsOn = {kHighPrecisionWarpStage};

    // 补偿那一步在 warp 与 blend 之间，只在 `colorAdjust` 为真时进图。
    // 输出描述与 warp 的相同（同一对图，逐路纠正之后）。
    if (fuseMetalPost) {
        blend.name = "HighPrecision Metal compensation + Blend";
        blend.inferenceProbe->model = hp::kCompensatedBlendModel;
    }
    StageRequirement compensate;
    if (options.colorAdjust && !fuseMetalPost) {
        compensate.stage = kHighPrecisionCompensateStage;
        compensate.name = "HighPrecision 逐路补偿";
        compensate.capability = capabilities::computeProviding;
        compensate.output = warp.output;
        compensate.outputCount = 2;
        ComputeRequest probe;
        probe.kernel = recipe::kCompensatePairKernel;
        probe.imageInputCount = 2;
        probe.bufferInputCount = 0;
        probe.parameterBytes = 0;
        compensate.computeProbe = probe;
        compensate.requiresAcceleration = options.requireAcceleration;
        compensate.dependsOn = {kHighPrecisionWarpStage};
        blend.dependsOn = {kHighPrecisionCompensateStage};
    }

    // 插在 Cylinder **之前**：计划是线性的，顺序就是执行顺序。
    bool inserted = false;
    for (StageRequirement& stage : base.value().stages) {
        if (!inserted && stage.stage == recipe::kOq101CylinderStage) {
            combined.stages.push_back(std::move(warp));
            if (options.colorAdjust && !fuseMetalPost) {
                combined.stages.push_back(std::move(compensate));
            }
            combined.stages.push_back(std::move(blend));
            inserted = true;
            // Cylinder 的上游因此是 blend。绑定那一侧由 `seamStage` 说同一件事。
            stage.dependsOn = {kHighPrecisionBlendStage};
        }
        combined.stages.push_back(std::move(stage));
    }
    if (!inserted) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "图里没有 Cylinder，插不进 warp 与 blend");
    }
    return combined;
}

std::vector<HighPrecisionAttachment> highPrecisionAttachments(
    std::shared_ptr<recipe::CompensationTableExchange> exchange, bool fuseMetalPost) {
    std::vector<HighPrecisionAttachment> entries;
    entries.push_back({kHighPrecisionWarpStage, std::make_shared<WarpBinding>()});
    if (fuseMetalPost) {
        entries.push_back({kHighPrecisionBlendStage,
                          std::make_shared<CompensateBinding>(exchange)});
        return entries;
    }
    if (exchange != nullptr) {
        entries.push_back({kHighPrecisionCompensateStage,
                           std::make_shared<CompensateBinding>(exchange)});
    }
    // blend 的上一步跟着补偿在不在走，见 `BlendBinding`。
    entries.push_back(
        {kHighPrecisionBlendStage,
         std::make_shared<BlendBinding>(exchange != nullptr
                                            ? kHighPrecisionCompensateStage
                                            : kHighPrecisionWarpStage)});
    return entries;
}

Status attachHighPrecisionCompensation(
    Machine& machine, BackendDeviceID device, const PanoramaSession& session,
    recipe::Oq101BindingResources& resources, bool fuseMetalPost) {
    auto provider = session.providers().acquireNamed<ComputeProviding>(
        kStudio1211PairCompensation);
    if (!provider) {
        return std::move(provider).error().with("provider",
                                                kStudio1211PairCompensation);
    }
    // 动态转换而不是静态：注册表交出来的是协议指针，而"它是不是配方那一个实现"
    // 只有这里能问。转失败说明这个名字被别的实现占了——那时静静接一个空交接口
    // 会让柱面那一步每帧都失败。
    auto pair = std::dynamic_pointer_cast<recipe::Studio1211PairCompensation>(
        provider.value());
    if (pair == nullptr) {
        return makeError(domain::runtime, ErrorCode::unsupported,
                         "会话里那个补偿 provider 不是 studio1211 的实现")
            .with("provider", kStudio1211PairCompensation);
    }
    auto uploader = machine.uploaderFor(device);
    if (!uploader) return std::move(uploader).error();
    if (fuseMetalPost) {
        if (!machine.gpu() || !machine.gpu()->usingMetal)
            return makeError(domain::platform, ErrorCode::unsupported,
                             "Fused post requires Metal");
        auto inference = session.providers().acquireNamed<InferenceProviding>(kHighPrecisionModels);
        if (!inference) return inference.error();
        auto native = std::dynamic_pointer_cast<hp::HighPrecisionInference>(inference.value());
        if (!native) return makeError(domain::platform, ErrorCode::unsupported,
                                       "Fused post requires highprecision inference");
        // Correction scratch is private to this session; statistics and their
        // history remain in the same pair provider used by the unfused graph.
        auto gpu = recipe::MetalCompensation::create();
        if (!gpu) return gpu.error();
        auto status = native->setCompensatedBlend(
            [pair, gpu = gpu.value()](hp::MetalPost& post, const auto& images,
                const auto& masks, auto output, auto stride) -> Status {
                auto gains = pair->analyzePair(images[0], images[1]);
                if (!gains) return gains.error();
                return post.blendProduced(images, masks, output, stride,
                    [&](const hp::MetalPost::ImageConsumer& consume) {
                        return gpu->correctAndConsume(images[0], images[1], gains.value(), consume);
                    });
            });
        if (!status) return status;
    }
    resources.compensationExchange = pair->compensationTables();
    resources.compensationUploader =
        std::make_shared<const DomainUploader>(std::move(uploader).value());
    // 两条来路互斥，与 `attachOq101Compensation` 同一条规矩。
    resources.compensationTables.clear();
    return success();
}

std::shared_ptr<recipe::CompensationTableExchange>
highPrecisionCompensationExchange(const PanoramaSession& session) {
    auto provider = session.providers().acquireNamed<ComputeProviding>(
        kStudio1211PairCompensation);
    if (!provider) return nullptr;
    auto pair = std::dynamic_pointer_cast<recipe::Studio1211PairCompensation>(
        provider.value());
    return pair == nullptr ? nullptr : pair->compensationTables();
}

}  // namespace pano::assembly
