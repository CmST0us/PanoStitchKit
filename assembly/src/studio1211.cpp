#include "pano/assembly/studio1211.hpp"

#include <memory>
#include <utility>

#include "pano/platforms/gles/resource_access.hpp"
#include "pano/platforms/metal/resource_access.hpp"
#include "pano/recipes/studio1211/ai_compute.hpp"
#include "pano/recipes/studio1211/compensate_pair.hpp"
#include "pano/recipes/studio1211/host_compute.hpp"
#include "pano/recipes/studio1211/host_inference.hpp"

#if defined(__APPLE__)
#include "pano/recipes/studio1211/coreml_inference.hpp"
#include "pano/recipes/studio1211/metal_compute.hpp"
#include "pano/recipes/studio1211/metal_compensation.hpp"
#include "pano/recipes/studio1211/metal_ai_images.hpp"
#include "pano/recipes/studio1211/metal_ai_compute.hpp"
#else
#include "pano/platforms/rockchip/rknn_inference.hpp"
#include "pano/recipes/studio1211/gles_compensation_statistics.hpp"
#include "pano/recipes/studio1211/gles_compute.hpp"
#endif

namespace pano::assembly {
namespace {

// provider 的注册名。**它们进冻结的计划**，所以改名是一次契约变更。
// 名字在头文件里，见那一段抬头：宿主要用同一份。
constexpr const char* kHostKernels = kStudio1211HostKernels;
constexpr const char* kHostAi = kStudio1211HostAi;
constexpr const char* kHostModel = kStudio1211HostModel;
constexpr const char* kGpuKernels = kStudio1211GpuKernels;
constexpr const char* kNpuModel = kStudio1211NpuModel;
constexpr const char* kCoreMlModel = kStudio1211CoreMlModel;
constexpr const char* kPairCompensation = kStudio1211PairCompensation;

}  // namespace

bool studio1211EyeRolesSwapped(std::string_view productSchema) noexcept {
    // 只有 oq102 是交换的。认不出的 schema 当作不交换——那一条由
    // `validateOq101Facts` 先拦住，这里不再替它判断一次。
    return productSchema == "oq102";
}

Status registerStudio1211(Machine& machine, const Studio1211Assets& assets) {
    const std::shared_ptr<ResourceAccess>& hostAccess = machine.hostAccess();
    if (hostAccess == nullptr) {
        return makeError(domain::platform, ErrorCode::notReady,
                         "这台机器还没有主机访问器");
    }
    ProviderRegistry& registry = machine.registry();
    const BackendDeviceID hostDevice = machine.hostDevice();

    // ---- 补偿统计量前置的那个口：**这台机器上的 GPU 决定用哪一份** ----
    //
    // 那次 σ=1.5 模糊是平台事实：Apple 那条产品用 MPS，RK3588 那条用 GLSL 的 5×5
    // 显式核，而两者是不同的滤波器（`sdk.gles_host_divergence` 钉着 40% 的字节
    // 不同、最大步数 94）。这张模糊图是逐列增益求解的输入，增益按列平滑，所以
    // 选错在成片上是整幅的低频偏色——板子上与旧实现的残差主要就是它。
    //
    // GLES 沿用自己的滤波器；Apple 优先使用与主机 MPS 参照等价的 Metal 实现。
    // gpuCompensation 只供同数值路径的 CPU 性能对照，不切换算法或历史。
    std::shared_ptr<recipes::studio1211::AiCompensationStatistics> statistics;
    recipes::studio1211::PairCorrection correction;
    recipes::studio1211::PairCorrectionInto correctionInto;
#if !defined(__APPLE__)
    if (Machine::GpuHandles* handles = machine.gpu();
        handles != nullptr && handles->usingGles) {
        statistics = recipes::studio1211::makeGlesCompensationStatistics(
            handles->gles);
        machine.noteBackend("recipe.compensation.statistics", true,
                            "GLES 的 5×5 高斯（旧实现 GLES 那条产品用的那一份）");
    } else {
        machine.noteBackend("recipe.compensation.statistics", true,
                            "主机（逐位对齐 MPS）：这台机器上没有 GLES");
    }
#else
    if (assets.gpuCompensation && machine.gpu() && machine.gpu()->usingMetal) {
        auto gpu =
            recipes::studio1211::MetalCompensation::create(false, assets.gpuCompensationStatistics);
        if (!gpu) return std::move(gpu).error();
        statistics = gpu.value();
        correction = [gpu = gpu.value()](auto first, auto second, const auto& gains) {
            return gpu->correct(first, second, gains);
        };
        correctionInto = [gpu = gpu.value()](auto first, auto second, const auto& gains,
                                             const auto& targets, const auto& strides) {
            return gpu->correctInto(first, second, gains, targets, strides);
        };
        machine.noteBackend("recipe.compensation.statistics", true,
                            assets.gpuCompensationStatistics
                                ? "Metal 裁剪/模糊、直方图/颜色/边缘统计与校正，主机增益求解"
                                : "Metal 裁剪/模糊与校正，主机统计及增益求解");
    } else {
        machine.noteBackend("recipe.compensation.statistics", true,
                            "主机（逐位对齐 MPS）");
    }
#endif

    bool residentOrdinaryActive=false;
    std::shared_ptr<recipes::studio1211::AiImageProcessing> ordinaryImages;
#if defined(__APPLE__)
    if (assets.enableAiFlow && assets.gpuOrdinaryImages && machine.gpu() && machine.gpu()->usingMetal) {
        auto images = recipes::studio1211::makeMetalAiImages();
        if (!images) return std::move(images).error();
        ordinaryImages = std::move(images).value();
        machine.noteBackend("recipe.ordinary.images", true, "Metal prepare/motion/warp");
    }
#endif
#if defined(__APPLE__)
    if(assets.enableAiFlow && assets.residentOrdinaryImages && assets.gpuOrdinaryImages && assets.gpuCompensation &&
       machine.gpu() && machine.gpu()->usingMetal && machine.gpuDevice()) {
        auto pool=machine.gpu()->metalPool;
        pool->setLinearImageLimit(960,96);
        residentOrdinaryActive=true;
        auto added = registry.addPerSession<ComputeProviding>(
            kStudio1211MetalAi, *machine.gpuDevice(),
            [pool, gpuStatistics =
                       assets.gpuCompensationStatistics]() -> std::shared_ptr<ComputeProviding> {
                auto images=recipes::studio1211::makeResidentMetalAiImages();
                auto statistics =
                    recipes::studio1211::MetalCompensation::create(true, gpuStatistics);
                if(!images||!statistics)
                    return nullptr;
                return std::make_shared<recipes::studio1211::Studio1211MetalAiCompute>(
                    pool,std::move(images).value(),std::move(statistics).value());
            });
        if(!added)return added;
        machine.noteBackend("recipe.ordinary.resident",true,"Metal大图常驻；仅小模型网格、掩码和列参数在host处理");
    }
#endif
    // ---- host：功能基线。它一定要登记上。 ----
    if (Status added = registry.add<ComputeProviding>(
            kHostKernels, hostDevice,
            std::make_shared<recipes::studio1211::Studio1211HostCompute>(
                hostAccess, domains::host));
        !added) {
        return std::move(added).error();
    }
    // **AI 的三个 kernel 带跨帧状态，所以是每会话一个。** 用 `add` 会被注册表
    // 拒绝，而那正是想要的——两条流共用一个实例会把两段历史混在一起，不报错。
    if (assets.enableAiFlow) {
        if (Status added = registry.addPerSession<ComputeProviding>(
                kHostAi, hostDevice,
                [hostAccess, statistics, ordinaryImages] {
                    return std::make_shared<recipes::studio1211::Studio1211AiCompute>(
                        hostAccess, domains::host, /*useLsc=*/false, statistics, ordinaryImages);
                });
            !added) {
            return std::move(added).error();
        }
        if (Status added = registry.add<InferenceProviding>(
                kHostModel, hostDevice,
                std::make_shared<recipes::studio1211::Studio1211HostInference>(
                    hostAccess, domains::host));
            !added) {
            return std::move(added).error();
        }
    }
    // 逐路光度补偿。**同一份统计量前置的口**：那次 σ=1.5 模糊是平台事实，两条链
    // 必须用同一份，否则高精度那条与 ordinary 那条会在同一台机器上用两个滤波器。
    // 只有高精度那条链会挑到它（ordinary 的图里没有这个 kernel），登记它不会改变
    // 任何已有计划——而**每会话一个**是它的性质，不是一个选择：补偿的历史在里面。
    if (Status added = registry.addPerSession<ComputeProviding>(
            kPairCompensation, hostDevice,
            [hostAccess, statistics, correction, correctionInto] {
                return std::make_shared<
                    recipes::studio1211::Studio1211PairCompensation>(
                    hostAccess, domains::host, /*useLsc=*/false, statistics, correction, correctionInto);
            });
        !added) {
        return std::move(added).error();
    }

    // ---- GPU 上的 kernel 派发。没有 GPU 时跳过，理由记进报告。 ----
    Machine::GpuHandles* gpu = machine.gpu();
    if (gpu == nullptr || !machine.gpuDevice()) {
        machine.noteBackend("recipe.gpu", false, "这台机器上没有可用的 GPU");
    } else {
#if defined(__APPLE__)
        if (!gpu->usingMetal) {
            machine.noteBackend("recipe.gpu", false, "Metal 没有就绪");
        } else if (Status added = registry.addPerSession<ComputeProviding>(
                       kGpuKernels, *machine.gpuDevice(),
                       [gpu, batch = assets.batchMetalCommands]() {
                           return std::make_shared<recipes::studio1211::Studio1211MetalCompute>(
                               gpu->metal, gpu->metalPool, batch);
                       });
                   !added) {
            machine.noteBackend("recipe.gpu", false, added.error().message());
        } else {
            machine.noteBackend("recipe.gpu", true, "Metal kernel");
        }
#else
        if (!gpu->usingGles) {
            machine.noteBackend("recipe.gpu", false, "GLES 没有就绪");
        } else if (Status added = registry.add<ComputeProviding>(
                       kGpuKernels, *machine.gpuDevice(),
                       std::make_shared<recipes::studio1211::Studio1211GlesCompute>(
                           gpu->gles, gpu->glesPool, machine.dmaBufSource(), assets.fisheyeSize));
                   !added) {
            machine.noteBackend("recipe.gpu", false, added.error().message());
        } else {
            // 带上 `ImageSource` 才收得下解码器的 DMA-BUF 两眼——那条零拷贝边是
            // 板子上真正的输入路径。
            machine.noteBackend("recipe.gpu", true,
                                machine.dmaBufSource() != nullptr
                                    ? "GLES kernel（收 DMA-BUF 的两眼）"
                                    : "GLES kernel（只收 GLES 的面）");
        }
#endif
    }

    // ---- 加速的推理。素材缺就如实跳过。 ----
#if defined(__APPLE__)
    if (!assets.enableAiFlow) {
        machine.noteBackend("recipe.inference", false,
                            "普通 PISFlowAB 不使用模型");
    } else if (assets.coreMlModelDirectory.empty()) {
        machine.noteBackend("recipe.inference", false, "没有给 Core ML 模型目录");
    } else {
        auto inference = recipes::studio1211::Studio1211CoreMlInference::create(
            assets.coreMlModelDirectory,
            residentOrdinaryActive ? std::static_pointer_cast<ResourceAccess>(std::make_shared<platforms::metal::MetalResourceAccess>(machine.gpu()->metalPool,hostAccess)) : hostAccess,
            residentOrdinaryActive ? platforms::metal::kMetalDomain : domains::host);
        if (!inference) {
            machine.noteBackend("recipe.inference", false,
                                inference.error().message());
        } else {
            std::shared_ptr<InferenceProviding> shared{
                std::move(inference).value().release()};
            if (Status added = registry.add<InferenceProviding>(
                    kCoreMlModel, residentOrdinaryActive ? *machine.gpuDevice() : hostDevice, std::move(shared));
                !added) {
                machine.noteBackend("recipe.inference", false,
                                    added.error().message());
            } else {
                machine.noteBackend("recipe.inference", true, "Core ML");
            }
        }
    }
#else
    if (!assets.enableAiFlow) {
        machine.noteBackend("recipe.inference", false,
                            "普通 PISFlowAB 不使用模型");
    } else if (assets.rknnModel.empty()) {
        machine.noteBackend("recipe.inference", false, "没有给 .rknn 模型");
    } else {
        auto inference = platforms::rockchip::RknnInference::create(
            recipes::studio1211::kAiOverlapModel, assets.rknnModel, hostAccess,
            domains::host);
        if (!inference) {
            machine.noteBackend("recipe.inference", false,
                                inference.error().message());
        } else {
            std::shared_ptr<InferenceProviding> shared{
                std::move(inference).value().release()};
            if (Status added = registry.add<InferenceProviding>(
                    kNpuModel, hostDevice, std::move(shared));
                !added) {
                machine.noteBackend("recipe.inference", false,
                                    added.error().message());
            } else {
                // D-7 已经修好（behavior-baseline §4.2）：那四个 align_corners
                // 上采样改成常量矩阵乘之后整张图留在 NPU 上，板子上与 ONNX 参考
                // 相关 0.999999。所以这里不再挂告警——但**模型是重建的那一份**，
                // 判据在 `sdk.migration_rknn_inference`。
                machine.noteBackend("recipe.inference", true, "RKNN");
            }
        }
    }
#endif

    if (assets.resourceRoot.empty()) {
        // 资源根不是这一层用的（配方的遮罩与 remap 表由调用方按它去加载），但把
        // "没给"记下来：缺它的后果是绑定建不起来，而那时诊断在另一层。
        machine.noteBackend("recipe.resources", false, "没有给算法资源根");
    } else {
        machine.noteBackend("recipe.resources", true, assets.resourceRoot);
    }
    return success();
}

}  // namespace pano::assembly
