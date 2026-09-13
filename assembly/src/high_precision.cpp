#include "pano/assembly/high_precision.hpp"

#include <algorithm>
#include <utility>

#include "pano/recipes/highprecision/inference.hpp"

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

// blend 接 warp 的两张已对齐的图，顺序照抄。
//
// 遮罩不在这里：它们是 `[1,3,96,768]` 的张量，`ImageDescriptor` 表达不了，所以它们
// 是 provider 的状态（见 `highprecision/inference.hpp` 的抬头）。这也正是图里
// blend 要声明 `dependsOn = {warp}` 的原因——顺序约束不体现在数据流上。
class BlendBinding : public StageBinding {
public:
    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        const auto warped = produced.of(kHighPrecisionWarpStage);
        if (warped.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "warp 还没有产出两张已对齐的图");
        }
        StageInputs inputs;
        inputs.images = {warped[0], warped[1]};
        return inputs;
    }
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
    auto factory = [modelRoot = assets.modelRoot, width, height, cnnUnits,
                    postUnits, hostAccess]() -> std::shared_ptr<InferenceProviding> {
        auto made = hp::HighPrecisionInference::create(
            modelRoot, width, height, cnnUnits, postUnits, hostAccess,
            domains::host);
        if (!made) return nullptr;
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
    recipe::Oq101GraphOptions options) {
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

    // 插在 Cylinder **之前**：计划是线性的，顺序就是执行顺序。
    bool inserted = false;
    for (StageRequirement& stage : base.value().stages) {
        if (!inserted && stage.stage == recipe::kOq101CylinderStage) {
            combined.stages.push_back(std::move(warp));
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

std::vector<HighPrecisionAttachment> highPrecisionAttachments() {
    return {{kHighPrecisionWarpStage, std::make_shared<WarpBinding>()},
            {kHighPrecisionBlendStage, std::make_shared<BlendBinding>()}};
}

}  // namespace pano::assembly
