#include "pano/assembly/traditional.hpp"

#include <cstring>
#include <cstdlib>
#include <utility>

#include "pano/recipes/traditional/compute.hpp"
#include "pano/recipes/traditional/metal_blend.hpp"
#include "pano/recipes/traditional/gles_blend.hpp"
#include "pano/platforms/metal/resource_access.hpp"

namespace pano::assembly {
namespace {

namespace oq = pano::recipes::studio1211;
namespace traditional = pano::recipes::traditional;

class SharedTraditionalCompute final : public traditional::TraditionalHostCompute {
public:
    SharedTraditionalCompute(std::shared_ptr<ResourceAccess> access,
        std::shared_ptr<oq::FlowSeamBlending> blend,
        std::shared_ptr<platforms::metal::MetalResourcePool> pool)
        : TraditionalHostCompute(std::move(access), platforms::metal::kMetalDomain,
                                 std::move(blend)), pool_(std::move(pool)) {}
    bool supports(const ComputeRequest& request) const override {
        return request.output.channels == ChannelOrder::bgra &&
            request.output.width <= 16384 && request.output.height <= 4096 &&
            TraditionalHostCompute::supports(request);
    }
protected:
    Result<oq::FlowSeamStitchResult> stitch(
        platforms::host::ImageSpan, platforms::host::ImageSpan,
        const oq::FlowStitchOptions& options,
        std::span<const ImageSurface> images) override {
        return traditional::stitchMetalFlowSeams(images[0], images[1], *pool_, options);
    }
private:
    std::shared_ptr<platforms::metal::MetalResourcePool> pool_;
};

class TraditionalFlowBinding final : public StageBinding {
public:
    explicit TraditionalFlowBinding(bool compensate)
        : compensate_(compensate) {}

    Result<StageInputs> bind(const FrameSet&,
                             const StageOutputs& produced) override {
        const auto seams = produced.of(oq::kOq101PanoRectStage);
        if (seams.size() != 2U) {
            return makeError(domain::runtime, ErrorCode::notReady,
                             "PanoRect 还没有产出两张 seam");
        }
        traditional::FlowSeamKernelParameters parameters;
        parameters.compensate = compensate_ ? 1U : 0U;

        StageInputs inputs;
        // PanoRect: [0]=lower/master, [1]=upper/slave；PISFlowAB 收 upper/lower。
        inputs.images = {seams[1], seams[0]};
        inputs.parameters.resize(sizeof(parameters));
        std::memcpy(inputs.parameters.data(), &parameters, sizeof(parameters));
        return inputs;
    }

private:
    bool compensate_ = true;
};

}  // namespace

Status registerTraditional(Machine& machine) {
    const auto& access = machine.hostAccess();
    if (access == nullptr) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "这台机器还没有主机访问器");
    }
    std::shared_ptr<oq::FlowSeamBlending> blend;
    if (machine.gpu() && machine.gpu()->usingMetal) {
        auto accelerated = traditional::makeMetalFlowSeamBlending();
        if (accelerated) {
            blend = std::move(accelerated).value();
            machine.noteBackend("recipe.traditional.multiband", true,
                                "Metal low preparation/warp/exposure statistics/compensation/coverage/multiband; CPU flow and gain solvers");
        } else {
            machine.noteBackend("recipe.traditional.multiband", false,
                                accelerated.error().message());
        }
    }
    // Auto-enable only on the validated Mali-G610. Keep an exact CPU control
    // (0) and an explicit diagnostic opt-in for other GLES hardware (1).
    const char* glesBlend = std::getenv("PANO_TRADITIONAL_GLES_BLEND");
    const bool forceGles = glesBlend && std::strcmp(glesBlend, "1") == 0;
    const bool disableGles = glesBlend && std::strcmp(glesBlend, "0") == 0;
    if (machine.gpu() && !machine.gpu()->usingMetal && !disableGles &&
        (forceGles || machine.gpu()->gles.deviceInfo().renderer == "Mali-G610")) {
        auto accelerated = traditional::makeGlesFlowSeamBlending();
        if (!accelerated) {
            if (forceGles) return std::move(accelerated).error();
            machine.noteBackend("recipe.traditional.multiband", false,
                                accelerated.error().message());
        } else {
            blend = std::move(accelerated).value();
            machine.noteBackend("recipe.traditional.multiband", true,
                                "GLES multiband; host staging/exposure/flow (no model)");
        }
    }
    const auto factory = [access, blend]() -> std::shared_ptr<ComputeProviding> {
        return std::make_shared<traditional::TraditionalHostCompute>(
            access, domains::host, blend);
    };
    if (Status added = machine.registry().addPerSession<ComputeProviding>(
            kTraditionalHostFlow, machine.hostDevice(), factory);
        !added) {
        machine.noteBackend("recipe.traditional.flow", false,
                            added.error().message());
        return added;
    }
    if (blend && machine.gpuDevice() && machine.gpu()->usingMetal) {
        auto pool = machine.gpu()->metalPool;
        pool->setLinearBgraImageLimit(16384, 4096);
        auto mapped = std::make_shared<platforms::metal::MetalResourceAccess>(pool, access);
        if (auto status = machine.registry().addPerSession<ComputeProviding>(
                "traditional.metal.shared", *machine.gpuDevice(),
                [mapped, blend, pool]() -> std::shared_ptr<ComputeProviding> {
                    return std::make_shared<SharedTraditionalCompute>(
                        mapped, blend, pool);
                }); !status) return status;
    }
    machine.noteBackend("recipe.traditional.flow", true,
                        blend ? (machine.gpu()->usingMetal
                            ? "shared Metal seams; CPU PISFlowAB + Metal image passes (no model)"
                            : "host PISFlowAB + staged GLES multiband (no model)")
                              : "host PISFlowAB（无模型）");
    return success();
}

Result<StageGraph> buildTraditionalChainGraph(
    const oq::Oq101Configuration& configuration,
    oq::Oq101GraphOptions options) {
    if (!configuration.traditionalFlow || configuration.highPrecision) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "传统链需要 traditionalFlow 几何");
    }

    // 七张 CPST 表是 AI overlap/high-precision 的交接口。传统的普通
    // Compensator 在 seam kernel 内完成，Cylinder 走基础变体。
    options.colorAdjust = false;
    options.externalSeam = true;
    auto base = oq::buildOq101StageGraph(configuration, options);
    if (!base) return std::move(base).error();

    auto recipeGraph = traditional::buildTraditionalStageGraph(
        static_cast<std::uint32_t>(configuration.seamWidth),
        static_cast<std::uint32_t>(configuration.seamHeight),
        static_cast<std::uint32_t>(configuration.outputWidth),
        static_cast<std::uint32_t>(configuration.outputHeight),
        options.requireAcceleration);
    if (!recipeGraph) return std::move(recipeGraph).error();

    StageRequirement flow;
    bool foundFlow = false;
    for (StageRequirement& stage : recipeGraph.value().stages) {
        if (stage.stage == traditional::kFlowSeamStage) {
            flow = std::move(stage);
            foundFlow = true;
            break;
        }
    }
    if (!foundFlow) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "traditional 配方没有光流 seam stage");
    }
    flow.stage = kTraditionalFlowStage;
    flow.name = "OQ101 普通 PISFlowAB";
    flow.dependsOn = {oq::kOq101PanoRectStage};

    StageGraph combined;
    bool inserted = false;
    for (StageRequirement& stage : base.value().stages) {
        if (!inserted && stage.stage == oq::kOq101CylinderStage) {
            combined.stages.push_back(std::move(flow));
            stage.dependsOn = {kTraditionalFlowStage};
            inserted = true;
        }
        combined.stages.push_back(std::move(stage));
    }
    if (!inserted) {
        return makeError(domain::runtime, ErrorCode::invalidArgument,
                         "图里没有 Cylinder，插不进传统光流");
    }
    return combined;
}

std::vector<TraditionalAttachment> traditionalAttachments(bool compensate) {
    return {{kTraditionalFlowStage,
             std::make_shared<TraditionalFlowBinding>(compensate)}};
}

}  // namespace pano::assembly
