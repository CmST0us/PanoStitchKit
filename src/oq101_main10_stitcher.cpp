#include "panostitchkit/oq101_main10_stitcher.hpp"

#include "internal/stage_profile.hpp"
#include "internal/gpu_image_processing.hpp"
#include "internal/serial_worker.hpp"
#include "internal/dma_buf_identity.hpp"
#include "internal/ai_estimator_stages.hpp"
#include "internal/pano_mask_snapshot.hpp"
#include "internal/compensation_scale.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "panostitchkit/eis_stabilizer.hpp"
#include "panostitchkit/pis_flow_ai_pipeline.hpp"
#include "panostitchkit/dji_studio_resources.hpp"
#include "panostitchkit/eis.hpp"
#include "panostitchkit/eis_global_render.hpp"
#include "panostitchkit/eis_mesh.hpp"
#include "panostitchkit/metal_gpu.hpp"
#include "panostitchkit/gpu_compute.hpp"
#include "panostitchkit/pano_rect.hpp"
#include "panostitchkit/pis_flow_ai_sep.hpp"
#include "panostitchkit/stitcher.hpp"

namespace panostitchkit {
namespace {

constexpr std::size_t kAiFlowHeight = 48U;

struct ResolvedInitialization {
    DjiOq101Main10StitcherOptions options;
    DjiOq101Main10StitcherConfiguration configuration;
};

Status validateOq101Metadata(const DjiVideoMetadata& metadata,
                             std::size_t input_width,
                             std::size_t input_height) {
    if (!((metadata.product_schema == "oq101" && metadata.product_name == "Osmo 360") ||
          (metadata.product_schema == "oq102" && metadata.product_name == "Osmo 360 II"))) {
        return Status::error(
            ErrorCode::unsupported,
            "该 OQ101 ordinary Main10 主链只接受 oq101 / Osmo 360 或 oq102 / Osmo 360 II 元数据");
    }
    if (!metadata.calibration || metadata.imu_frames.empty() ||
        !metadata.sensor_width || !metadata.sensor_height ||
        !metadata.readout_time || !metadata.imu_sampling_rate ||
        !metadata.sensor_frame_rate || !metadata.eis_itd_value ||
        !metadata.lro_value || !metadata.sensor_direction) {
        return Status::error(
            ErrorCode::invalid_format,
            "OQ101 元数据缺少 EIS 所需标定、时序或 IMU 字段");
    }
    if (static_cast<std::size_t>(*metadata.sensor_width) != input_width ||
        static_cast<std::size_t>(*metadata.sensor_height) != input_height) {
        return Status::error(
            ErrorCode::invalid_argument,
            "输入鱼眼尺寸与 OQ101 sensorWidth/sensorHeight 不一致");
    }
    return Status::success();
}

Result<ResolvedInitialization> resolveInitialization(
    const DjiVideoMetadata& metadata,
    const DjiOq101Main10StitcherOptions& requested) {
    if (requested.ai_backend != DjiOq101Main10AiBackend::mnn &&
        requested.ai_backend != DjiOq101Main10AiBackend::studio &&
        requested.ai_backend != DjiOq101Main10AiBackend::source) {
        return Status::error(ErrorCode::invalid_argument,
                             "OQ101 AI backend 枚举值无效");
    }
    if(requested.ordinary_inference_backend!=DjiAiInferenceBackend::platform_default &&
       requested.ordinary_inference_backend!=DjiAiInferenceBackend::opengl_es &&
       requested.ordinary_inference_backend!=DjiAiInferenceBackend::opengl_es_native_float &&
       requested.ordinary_inference_backend!=DjiAiInferenceBackend::mnn_cpu &&
       requested.ordinary_inference_backend!=DjiAiInferenceBackend::mnn_vulkan &&
       requested.ordinary_inference_backend!=DjiAiInferenceBackend::rknn_fp16 &&
       requested.ordinary_inference_backend!=DjiAiInferenceBackend::rknn_int8)
        return Status::error(ErrorCode::invalid_argument,"Invalid ordinary inference backend");
    if(requested.ordinary_inference_backend!=DjiAiInferenceBackend::platform_default &&
       (requested.high_precision || requested.ai_backend!=DjiOq101Main10AiBackend::source))
        return Status::error(ErrorCode::unsupported,"Explicit inference requires the ordinary source AI backend");
    if((requested.ordinary_inference_backend==DjiAiInferenceBackend::mnn_cpu || requested.ordinary_inference_backend==DjiAiInferenceBackend::mnn_vulkan) && requested.ordinary_mnn_model.empty())
        return Status::error(ErrorCode::invalid_argument,"MNN inference requires explicit ordinary_mnn_model");
    if((requested.ordinary_inference_backend==DjiAiInferenceBackend::rknn_fp16 || requested.ordinary_inference_backend==DjiAiInferenceBackend::rknn_int8) && requested.ordinary_rknn_model.empty())
        return Status::error(ErrorCode::invalid_argument,"RKNN inference requires explicit ordinary_rknn_model");
    if (requested.high_precision && requested.ai_backend != DjiOq101Main10AiBackend::source)
        return Status::error(ErrorCode::unsupported,"Main10 HighPrecision requires the source backend");
    if (requested.compute_backend !=
            DjiOq101Main10ComputeBackend::metal &&
        requested.compute_backend != DjiOq101Main10ComputeBackend::cpu &&
        requested.compute_backend != DjiOq101Main10ComputeBackend::opengl_es) {
        return Status::error(ErrorCode::invalid_argument,
                             "OQ101 compute backend 枚举值无效");
    }
    if (requested.input_width == 0U || requested.input_height == 0U) {
        return Status::error(ErrorCode::invalid_argument,
                             "OQ101 单颗鱼眼输入宽高必须非零");
    }
    if ((requested.output_width == 0U) !=
        (requested.output_height == 0U)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "OQ101 输出宽高必须同时省略或同时给出");
    }
    if (requested.ai_backend == DjiOq101Main10AiBackend::source && requested.resource_root.empty())
        return Status::error(ErrorCode::invalid_argument,"Source AI requires an explicit 1.2.11 resource_root");
    if (requested.ai_backend != DjiOq101Main10AiBackend::source && requested.dji_studio_application.empty()) {
        return Status::error(ErrorCode::invalid_argument,
                             "DJI Studio 应用包路径不能为空");
    }

    if (metadata.product_schema == "oq102" &&
        requested.ai_backend != DjiOq101Main10AiBackend::source) {
        return Status::error(ErrorCode::unsupported,
                             "OQ102 requires the source 1.2.11 backend");
    }

    ResolvedInitialization resolved;
    resolved.options = requested;
    if (resolved.options.output_width == 0U) {
        if (resolved.options.input_width >
            std::numeric_limits<std::size_t>::max() / 2U) {
            return Status::error(ErrorCode::out_of_bounds,
                                 "OQ101 默认输出宽度计算溢出");
        }
        resolved.options.output_width = resolved.options.input_width * 2U;
        resolved.options.output_height = resolved.options.input_height;
    }
    if (resolved.options.output_height >
            std::numeric_limits<std::size_t>::max() / 2U ||
        resolved.options.output_width != resolved.options.output_height * 2U) {
        return Status::error(ErrorCode::invalid_argument,
                             "OQ101 正式全景输出必须严格为 2:1");
    }
    if (resolved.options.input_height >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        return Status::error(ErrorCode::out_of_bounds,
                             "OQ101 输入高度超出 Cylinder EffectControl 范围");
    }

    const Status metadata_status = validateOq101Metadata(
        metadata, resolved.options.input_width,
        resolved.options.input_height);
    if (!metadata_status) {
        return metadata_status;
    }

    DjiStudioSeamGeometryOptions geometry_options;
    // Native video NN seam geometry follows the input eye width, independently
    // of the final output viewport (e.g. 8K eyes can produce a 4K panorama).
    if(requested.ordinary_seam_width &&
       (requested.compute_backend!=DjiOq101Main10ComputeBackend::opengl_es || requested.high_precision ||
        requested.ai_backend!=DjiOq101Main10AiBackend::source ||
        (requested.ordinary_seam_width!=960 && requested.ordinary_seam_width!=1920 &&
         requested.ordinary_seam_width!=3840 && requested.ordinary_seam_width!=7680)))
        return Status::error(ErrorCode::invalid_argument,"Explicit overlap width requires ordinary GLES and 960/1920/3840/7680");
    const double seam_half_size = requested.ordinary_seam_width?double(requested.ordinary_seam_width)/2:
        requested.ai_backend == DjiOq101Main10AiBackend::source
        ? static_cast<double>(resolved.options.input_width)
        : static_cast<double>(resolved.options.output_width) * 0.5;
    geometry_options.half_size = seam_half_size;
    geometry_options.stitch_type = 3;
    geometry_options.high_precision = resolved.options.high_precision;
    if (resolved.options.high_precision && resolved.options.output_width != 3840 &&
        resolved.options.output_width != 6000 && resolved.options.output_width != 7680)
        return Status::error(ErrorCode::unsupported,"Unsupported HighPrecision panorama width");
    geometry_options.ai_crop_ratio_top = 1.0F;
    geometry_options.ai_crop_ratio_bottom = 1.0F;
    auto geometry = calculateDjiStudioSeamGeometry(geometry_options);
    if (!geometry ||
        geometry.value().width != static_cast<std::size_t>(seam_half_size * 2.0) ||
        geometry.value().extracted_height == 0U ||
        geometry.value().extracted_height > geometry.value().width / 2U ||
        geometry.value().core_height != geometry.value().extracted_height) {
        return Status::error(
            !geometry ? geometry.status().code : ErrorCode::invalid_argument,
            !geometry
                ? "计算 OQ101 ordinary AI seam 几何失败: " +
                      geometry.status().message
                : "SDK 恢复的 ordinary AI seam 几何与目标全景不一致");
    }
    if (!resolved.options.high_precision && (geometry.value().width >
            std::numeric_limits<std::size_t>::max() / kAiFlowHeight ||
        (geometry.value().width * kAiFlowHeight) %
                geometry.value().core_height !=
            0U)) {
        return Status::error(
            ErrorCode::invalid_argument,
            "OQ101 AI flow 宽度不能由正式 seam 几何整除得到");
    }

    auto& configuration = resolved.configuration;
    configuration.input_width = resolved.options.input_width;
    configuration.input_height = resolved.options.input_height;
    configuration.output_width = resolved.options.output_width;
    configuration.output_height = resolved.options.output_height;
    const bool source_float_path = resolved.options.ai_backend == DjiOq101Main10AiBackend::source;
    configuration.cylinder_width = source_float_path ? 3840U : configuration.output_width;
    configuration.cylinder_height = source_float_path ? 2160U : configuration.output_height;
    configuration.mesh_width = kDjiStudio101PanoRectGridWidth1145;
    configuration.mesh_height = kDjiStudio101PanoRectGridHeight1145;
    configuration.seam_width = geometry.value().width;
    configuration.seam_height = geometry.value().extracted_height;
    configuration.seam_first_row =
        (configuration.seam_width / 2U - configuration.seam_height) / 2U;
    configuration.flow_width =
        configuration.seam_width * kAiFlowHeight /
        configuration.seam_height;
    configuration.flow_height = kAiFlowHeight;
    configuration.high_precision = resolved.options.high_precision;
    if (configuration.high_precision) { configuration.flow_width = 768; configuration.flow_height = 96; }
    configuration.ai_backend = resolved.options.ai_backend;
    configuration.compute_backend = resolved.options.compute_backend;
    configuration.ordinary_inference_backend = resolved.options.ordinary_inference_backend;
    return resolved;
}

DjiPisFlowAiSepOptions makeAiOptions(
    const std::filesystem::path& application,
    const DjiStudio1145ResourcePaths& resources,
    const DjiOq101Main10StitcherConfiguration& configuration) {
    const std::filesystem::path frameworks =
        application / "Contents/Frameworks";
    const std::filesystem::path dual =
        frameworks / "DualStitcher.framework";
    DjiPisFlowAiSepOptions options;
    options.product_version = "10.1.0";
    options.seam_width = configuration.seam_width;
    options.seam_height_wide = configuration.seam_height;
    options.cpst_source_height = configuration.input_height;
    options.pixel_format = PixelFormat::bgra8;
    options.crop_ratio_top = 1.0F;
    options.crop_ratio_bottom = 1.0F;
    options.use_dinfer =
        configuration.ai_backend == DjiOq101Main10AiBackend::studio;
    options.low_level_color_adjust = true;
    options.paths.dual_stitcher_library =
        (dual / "Versions/A/DualStitcher").string();
    options.paths.openmcv_library =
        (frameworks / "openmcv2.framework/openmcv2").string();
    options.paths.ml_fis_library =
        (frameworks / "ml_fis.framework/ml_fis").string();
    options.paths.mnn_library =
        (frameworks / "libMNN.3.1.2.dylib").string();
    options.paths.dinfer_library =
        (frameworks / "libdInfer.dylib").string();
    options.paths.default_metallib =
        (dual / "Resources/default.metallib").string();
    // 模型固定依赖 SDK 内验签快照，不能因应用升级静默切换模型。
    options.paths.model_root = resources.ai_model_root;
    return options;
}

std::uint64_t meshSignature(const DjiEisDualCameraCpuMesh& mesh) noexcept {
    std::uint64_t hash = UINT64_C(1469598103934665603);
    const auto consume = [&](const std::vector<DjiPanoMeshTexCoord>& values) {
        for (const auto& value : values) {
            std::uint32_t words[2]{};
            std::memcpy(&words[0], &value.u, sizeof(float));
            std::memcpy(&words[1], &value.v, sizeof(float));
            for (const std::uint32_t word : words) {
                hash ^= word;
                hash *= UINT64_C(1099511628211);
            }
        }
    };
    consume(mesh.master);
    consume(mesh.slave);
    return hash;
}

double matrixDifference(const std::array<double, 9U>& first,
                        const std::array<double, 9U>& second) noexcept {
    double maximum = 0.0;
    for (std::size_t index = 0U; index < first.size(); ++index) {
        maximum = std::max(maximum,
                           std::abs(first[index] - second[index]));
    }
    return maximum;
}

Status withContext(const Status& status, const std::string& context) {
    return Status::error(status.code, context + ": " + status.message);
}

// CPU selector 产品与 GPU 原生 PISFlowAi_Sep 产品先折叠到这一
// 不含像素所有权的摘要，然后共用同一套 OQ101 严格契约。
// GPU 直连入口不经过 selector，但它的静态路由仍显式写入摘要，
// 不能因为绕过分发器就丢掉 AI_FLOW/DEVICE_TYPE=2/parallel 校验。
struct Oq101SeamProductSummary {
    DjiStudioStitchType resolved_type =
        DjiStudioStitchType::dynamic_flow;
    DjiStudioDeviceType device_type = DjiStudioDeviceType::type_3;
    bool used_parallel_stitching = false;
    std::uint64_t parallel_stitch_status = 0U;

    bool seam_valid = false;
    bool seam_is_bgra8 = false;
    std::size_t seam_width = 0U;
    std::size_t seam_height = 0U;

    const DjiPisFlowAiSepCpstPayload* cylinder_cpst = nullptr;
    bool has_cylinder_cpst = false;
    std::size_t core_seam_height = 0U;
    std::size_t flow_width = 0U;
    std::size_t flow_height = 0U;
    float flow_min = 0.0F;
    float flow_max = 0.0F;
};

struct Oq101ValidatedSeamMetrics {
    std::uint64_t parallel_stitch_status = 0U;
    float flow_min = 0.0F;
    float flow_max = 0.0F;
};

Result<Oq101ValidatedSeamMetrics> validateOq101SeamProductSummary(
    const Oq101SeamProductSummary& summary,
    const DjiOq101Main10StitcherConfiguration& configuration,
    std::size_t input_height) {
    const bool source = configuration.ai_backend == DjiOq101Main10AiBackend::source;
    if (summary.resolved_type != DjiStudioStitchType::ai_flow ||
        summary.device_type != DjiStudioDeviceType::type_2 ||
        (!source && (!summary.used_parallel_stitching ||
        (summary.parallel_stitch_status & UINT64_C(0x10)) == 0U ||
        (summary.parallel_stitch_status & UINT64_C(0xa0)) != 0U)) ||
        (source && (summary.used_parallel_stitching || summary.parallel_stitch_status != 0))) {
        return Status::error(
            ErrorCode::invalid_format,
            "严格 10.1.0/DEVICE_TYPE=2 并行 AI 分发校验失败");
    }
    if (!summary.seam_valid || !summary.seam_is_bgra8 ||
        summary.seam_width != configuration.seam_width ||
        summary.seam_height != configuration.seam_height ||
        summary.core_seam_height != configuration.seam_height) {
        return Status::error(
            ErrorCode::invalid_format,
            "产品 AI seam 不是预期的 BGRA8 几何");
    }
    if (!summary.has_cylinder_cpst || summary.cylinder_cpst == nullptr) {
        return Status::error(
            ErrorCode::invalid_format,
            "compensate=true 但缺失同帧 Cylinder CPST");
    }
    const Status cpst_status = summary.cylinder_cpst->validate();
    if (!cpst_status) {
        return withContext(cpst_status, "同帧 Cylinder CPST 校验失败");
    }
    if (summary.cylinder_cpst->factor_width != configuration.seam_width ||
        summary.cylinder_cpst->factor_width != summary.seam_width) {
        return Status::error(
            ErrorCode::invalid_format,
            "Cylinder CPST factor_width 与 seam 不一致");
    }
    if (summary.cylinder_cpst->ext_alpha_h < 0 ||
        summary.cylinder_cpst->edge_ext_alpha_h < 0 ||
        static_cast<std::size_t>(summary.cylinder_cpst->ext_alpha_h) >
            input_height ||
        static_cast<std::size_t>(
            summary.cylinder_cpst->edge_ext_alpha_h) > input_height) {
        return Status::error(
            ErrorCode::invalid_format,
            "Cylinder CPST alpha 高度超过原图高度");
    }
    if (summary.flow_width != configuration.flow_width ||
        summary.flow_height != configuration.flow_height ||
        !std::isfinite(summary.flow_min) ||
        !std::isfinite(summary.flow_max) ||
        summary.flow_min > summary.flow_max) {
        return Status::error(
            ErrorCode::invalid_format,
            "产品私有 flow 几何或范围无效");
    }
    return Oq101ValidatedSeamMetrics{
        summary.parallel_stitch_status,
        summary.flow_min,
        summary.flow_max,
    };
}

// Each route populates one seam carrier with the same validated CPST/status/
// flow diagnostics; the common frame state machine does not change carriers.
struct Oq101ValidatedSeamProduct {
    Image cpu_seam;
    MetalBgra8UnormFrame metal_seam;
    GpuBgra8Frame gles_seam;
    DjiPisFlowAiSepCpstPayload cylinder_cpst;
    Oq101ValidatedSeamMetrics metrics;
};

}  // 命名空间

class DjiOq101Main10Stitcher::Impl {
public:
    Status initialize(const DjiVideoMetadata& metadata,
                      const DjiOq101Main10StitcherOptions& requested) {
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            return initializeUnlocked(metadata, requested);
        } catch (const std::exception& exception) {
            return failInitializationUnlocked(Status::error(
                ErrorCode::io_error,
                std::string("初始化 OQ101 Stitcher 时发生异常: ") +
                    exception.what()));
        } catch (...) {
            return failInitializationUnlocked(Status::error(
                ErrorCode::io_error,
                "初始化 OQ101 Stitcher 时发生未知异常"));
        }
    }

    Result<DjiOq101DmaBufFrameResult> processDmaBufFrame(
        std::size_t index,const DmaBufImage& slave,const DmaBufImage& master,const DmaBufImage& output,
        std::shared_ptr<const DjiOq101Main10DmaBufInput> next = {},bool asynchronous = false,
        std::shared_ptr<const DjiOq101Main10DmaBufInput> second = {}) {
        std::lock_guard<std::mutex> lock(mutex_);
        internal::ScopedGpuImageProcessing gpuImages;
        internal::PanoMaskSnapshotScope frozenMasks(masks_,dma_mask_identity_);
        try {
            // Snapshot descriptors as well as leases: const shared_ptr alone
            // does not prevent a caller from retaining a mutable alias.
            const auto announced = next ? std::make_shared<const DjiOq101Main10DmaBufInput>(*next) : nullptr;
            const auto announced_second = second ? std::make_shared<const DjiOq101Main10DmaBufInput>(*second) : nullptr;
            const bool staged = dma_resident_images_enabled_ || dma_ai_worker_ || announced;
            std::unique_ptr<PreparedDmaAiFrame> current;
            bool current_was_prefetched=false;
            std::shared_ptr<DmaBufCompletion> completion;
            auto validate=[&]() -> Status {
                if(configuration_.compute_backend!=DjiOq101Main10ComputeBackend::opengl_es ||
                   configuration_.ai_backend!=DjiOq101Main10AiBackend::source || configuration_.high_precision)
                    return Status::error(ErrorCode::unsupported,"DMA-BUF path requires ordinary source AI and GLES");
                for(auto frame:{&slave,&master,&output}){auto s=frame->validate();if(!s)return s;}
                if(master.format!=slave.format || output.format!=DmaBufPixelFormat::rgba8)
                    return Status::error(ErrorCode::invalid_argument,"DMA fisheyes require matching RGBA8/NV12/NV15/AFBC formats and RGBA8 output");
                if(slave.width!=configuration_.input_width || master.width!=slave.width ||
                   slave.height!=configuration_.input_height || master.height!=slave.height ||
                   output.width!=configuration_.output_width || output.height!=configuration_.output_height)
                    return Status::error(ErrorCode::invalid_argument,"DMA-BUF dimensions differ from stitcher configuration");
                if (dma_pending_ && (dma_pending_->input.frame_index != index ||
                    !internal::sameDmaBufImageIdentity(dma_pending_->input.slave,slave) ||
                    !internal::sameDmaBufImageIdentity(dma_pending_->input.master,master)))
                    return Status::error(ErrorCode::invalid_argument,"DMA input differs from the announced lookahead frame");
                if (announced) {
                    if (announced->frame_index != index + 1 || announced->frame_index >= metadata_.imu_frames.size())
                        return Status::error(ErrorCode::invalid_argument,"DMA lookahead must announce the next metadata frame");
                    for (auto frame : {&announced->slave, &announced->master}) {
                        auto s=frame->validate(); if(!s)return s;
                        if(frame->width!=slave.width || frame->height!=slave.height || frame->format!=slave.format)
                            return Status::error(ErrorCode::invalid_argument,"DMA lookahead format/geometry differs from current input");
                    }
                }
                if(dma_pending_second_ && (!announced ||
                    dma_pending_second_->input.frame_index!=announced->frame_index ||
                    !internal::sameDmaBufImageIdentity(dma_pending_second_->input.slave,announced->slave) ||
                    !internal::sameDmaBufImageIdentity(dma_pending_second_->input.master,announced->master)))
                    return Status::error(ErrorCode::invalid_argument,"Second pending DMA frame differs from the repeated announcement");
                if(announced_second){
                    if(!dma_resident_images_enabled_ || !announced || announced_second->frame_index!=index+2 ||
                       announced_second->frame_index>=metadata_.imu_frames.size())
                        return Status::error(ErrorCode::invalid_argument,"Two-frame lookahead requires resident N+1 and N+2 inputs");
                    for(auto frame:{&announced_second->slave,&announced_second->master}){
                        auto s=frame->validate();if(!s)return s;
                        if(frame->width!=slave.width || frame->height!=slave.height || frame->format!=slave.format)
                            return Status::error(ErrorCode::invalid_argument,"Second DMA lookahead format/geometry differs");
                    }
                }
                return Status::success();
            };
            auto views=[&](const DjiEisDualCameraCpuMesh& mesh)->Result<DmaAiViews>{
                if (current) return std::move(current->views);
                auto projected=gles_session_.renderPanoRectDmaBufRows(mesh,masks_,configuration_.seam_width,
                    configuration_.seam_width/2,configuration_.seam_first_row,configuration_.seam_height,
                    metadata_.product_schema=="oq102"?slave:master,metadata_.product_schema=="oq102"?master:slave);
                if(!projected)return projected.status();
                return DmaAiViews{std::move(projected).value(),{}};
            };
            auto seam=[&](DmaAiViews& images)->Result<Oq101ValidatedSeamProduct>{
                if (staged) {
                    auto prepare_next=[&]() -> Status {
                        if(!announced || dma_pending_)return Status::success();
                        // This preparation uses the caller's GLES contexts.
                        // Model/temporal work uses the stable estimation workers.
                        auto prepared=prepareDmaAiFrameUnlocked(*announced);
                        if(!prepared)return prepared.status();
                        dma_pending_=std::move(prepared).value();
                        return Status::success();
                    };
                    auto prepare_second=[&]() -> Status {
                        auto prepared=prepareDmaAiFrameUnlocked(*announced_second);
                        if(!prepared)return prepared.status();
                        dma_pending_second_=std::move(prepared).value();
                        return Status::success();
                    };
                    // Warm up N+1 before waiting for N, including the first call.
                    // A second announcement keeps that lead while preparing N+2
                    // in the compensation window. The older one-frame experiment
                    // instead moves N+1 itself into that window after warm-up.
                    const bool overlap_compensation=dma_compensation_lookahead_enabled_ &&
                        dma_resident_images_enabled_ && announced && current_was_prefetched;
                    if(!overlap_compensation || announced_second){
                        auto status=prepare_next();if(!status)return status;
                    }
                    // Temporal updates stay on one serial worker; optional
                    // independent prediction never touches temporal history.
                    internal::StageProfile estimate_wait;
                    auto inferred=current->estimate.get();estimate_wait.mark("estimate_wait");
                    if(!inferred)return inferred.status();
                    if(dma_resident_images_enabled_){
                        auto result=announced_second
                            ? source_ai_.renderEstimateWhilePreparing(gles_session_,images.gpu,
                                std::move(inferred).value(),prepare_second)
                            : overlap_compensation
                            ? source_ai_.renderEstimateWhilePreparing(gles_session_,images.gpu,
                                std::move(inferred).value(),prepare_next)
                            : source_ai_.renderEstimate(gles_session_,images.gpu,std::move(inferred).value());
                        if(!result)return result.status();
                        return validateSourceAiFrameUnlocked(result.value(),slave.height);
                    }
                    auto result=source_ai_.renderEstimate(images.cpu.upper.view(),images.cpu.lower.view(),std::move(inferred).value());
                    if(!result)return result.status();
                    return validateSourceAiFrameUnlocked(result.value(),slave.height);
                }
                return processSourceSeamUnlocked(images.cpu.upper.view(),images.cpu.lower.view(),slave.height);
            };
            auto render=[&](const DjiEisDualCameraCpuMesh& mesh,const Oq101ValidatedSeamProduct& product,
                const DjiPisFlowAiSepCpstPayload& cpst,const DjiEisGlobalRotation3& rotation,
                const DjiEisCpuCylinderOptions& options)->Result<DmaBufImage>{
                const auto& source_slave=metadata_.product_schema=="oq102"?master:slave;
                const auto& source_master=metadata_.product_schema=="oq102"?slave:master;
                auto s=dma_resident_images_enabled_
                    ? gles_session_.renderCpstCylinderGlobalDmaBuf(mesh,source_slave,source_master,
                        product.gles_seam,configuration_.cylinder_width,configuration_.cylinder_height,
                        cpst,rotation,options,output,asynchronous?&completion:nullptr)
                    : gles_session_.renderCpstCylinderGlobalDmaBuf(mesh,source_slave,source_master,
                        product.cpu_seam.view(),configuration_.cylinder_width,configuration_.cylinder_height,
                        cpst,rotation,options,output,asynchronous?&completion:nullptr);
                if(!s)return s;return output;
            };
            auto result=processFramePipelineUnlocked<DjiOq101DmaBufFrameResult>(index,true,validate,views,seam,render,
                [&](std::size_t frame)->Result<PreparedGeometry>{
                    if (!staged) return prepareGeometryUnlocked(frame);
                    if (dma_pending_) {
                        current=std::move(dma_pending_);current_was_prefetched=true;
                        dma_pending_=std::move(dma_pending_second_);
                    }
                    else {
                        auto prepared=prepareDmaAiFrameUnlocked({frame,slave,master});
                        if(!prepared)return prepared.status();
                        current=std::move(prepared).value();
                    }
                    return std::move(current->geometry);
                }, !staged);
            if(result)result.value().completion=std::move(completion);
            return result;
        }catch(const std::exception& e){return failFrameUnlocked(index,Status::error(ErrorCode::io_error,e.what()));}
        catch(...){return failFrameUnlocked(index,Status::error(ErrorCode::io_error,"DMA frame processing raised an unknown exception"));}
    }

    Result<DjiOq101Main10FrameResult> processFrame(
        std::size_t frame_index,
        ConstRgba16FloatImageView slave,
        ConstRgba16FloatImageView master) {
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            return processFrameUnlocked(frame_index, slave, master);
        } catch (const std::exception& exception) {
            if (state_ == DjiOq101Main10StitcherState::ready) {
                return failFrameUnlocked(
                    frame_index,
                    Status::error(
                        ErrorCode::io_error,
                        std::string("OQ101 每帧算法发生异常: ") +
                            exception.what()));
            }
            return Status::error(
                ErrorCode::io_error,
                std::string("OQ101 processFrame 发生异常: ") +
                    exception.what());
        } catch (...) {
            if (state_ == DjiOq101Main10StitcherState::ready) {
                return failFrameUnlocked(
                    frame_index,
                    Status::error(ErrorCode::io_error,
                                  "OQ101 每帧算法发生未知异常"));
            }
            return Status::error(ErrorCode::io_error,
                                 "OQ101 processFrame 发生未知异常");
        }
    }

    Result<DjiOq101Main10GpuFrameResult> processGpuFrame(
        std::size_t frame_index,
        const MetalRgba16FloatFrame& slave,
        const MetalRgba16FloatFrame& master,
        std::shared_ptr<const DjiOq101Main10GpuInput> lookahead_input = {}) {
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            return processGpuFrameUnlocked(frame_index, slave, master, lookahead_input);
        } catch (const std::exception& exception) {
            if (state_ == DjiOq101Main10StitcherState::ready) {
                return failFrameUnlocked(
                    frame_index,
                    Status::error(
                        ErrorCode::io_error,
                        std::string("OQ101 GPU-native 每帧算法发生异常: ") +
                            exception.what()));
            }
            return Status::error(
                ErrorCode::io_error,
                std::string("OQ101 processGpuFrame 发生异常: ") +
                    exception.what());
        } catch (...) {
            if (state_ == DjiOq101Main10StitcherState::ready) {
                return failFrameUnlocked(
                    frame_index,
                    Status::error(
                        ErrorCode::io_error,
                        "OQ101 GPU-native 每帧算法发生未知异常"));
            }
            return Status::error(
                ErrorCode::io_error,
                "OQ101 processGpuFrame 发生未知异常");
        }
    }

    Result<DjiOq101Main10GpuP010FrameResult>
    processGpuFrameToEncoderP010(
        std::size_t frame_index,
        const MetalRgba16FloatFrame& slave,
        const MetalRgba16FloatFrame& master,
        MetalP010Session& p010_session,
        const VideoToolboxHevcEncoder& encoder,
        std::shared_ptr<const DjiOq101Main10GpuInput> lookahead_input = {}) {
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            return processGpuFrameToEncoderP010Unlocked(
                frame_index, slave, master, p010_session, encoder, lookahead_input);
        } catch (const std::exception& exception) {
            if (state_ == DjiOq101Main10StitcherState::ready) {
                return failFrameUnlocked(
                    frame_index,
                    Status::error(
                        ErrorCode::io_error,
                        std::string("OQ101 GPU-native P010 每帧算法发生异常: ") +
                            exception.what()));
            }
            return Status::error(
                ErrorCode::io_error,
                std::string("OQ101 processGpuFrameToEncoderP010 发生异常: ") +
                    exception.what());
        } catch (...) {
            if (state_ == DjiOq101Main10StitcherState::ready) {
                return failFrameUnlocked(
                    frame_index,
                    Status::error(
                        ErrorCode::io_error,
                        "OQ101 GPU-native P010 每帧算法发生未知异常"));
            }
            return Status::error(
                ErrorCode::io_error,
                "OQ101 processGpuFrameToEncoderP010 发生未知异常");
        }
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        releaseResourcesUnlocked();
        state_ = DjiOq101Main10StitcherState::uninitialized;
    }

    DjiOq101Main10StitcherState state() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return state_;
    }

    DjiOq101Main10StitcherConfiguration configuration() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return configuration_;
    }

    std::size_t nextFrameIndex() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return next_frame_index_;
    }

    std::size_t metadataFrameCount() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return metadata_.imu_frames.size();
    }

    std::size_t rollingMeshChangedCount() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return changed_mesh_frames_;
    }

    std::size_t globalMatrixChangedCount() const noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        return changed_global_frames_;
    }

private:
    Status initializeUnlocked(
        const DjiVideoMetadata& metadata,
        const DjiOq101Main10StitcherOptions& requested) {
        if (state_ != DjiOq101Main10StitcherState::uninitialized) {
            return Status::error(
                ErrorCode::invalid_argument,
                "OQ101 Stitcher 已初始化或已失败，重新初始化前必须 reset()");
        }

        auto resolved = resolveInitialization(metadata, requested);
        if (!resolved) {
            return failInitializationUnlocked(resolved.status());
        }

        auto resources = resolveDjiStudio1145Resources(
            resolved.value().options.resource_root);
        if (!resources) {
            return failInitializationUnlocked(withContext(
                resources.status(), "解析 DJI 算法资源失败"));
        }
        auto masks = metadata.product_schema == "oq102"
            ? loadDjiStudio102PanoRectMasks1211(resources.value().root)
            : resolved.value().configuration.ai_backend == DjiOq101Main10AiBackend::source
            ? loadDjiStudio101PanoRectMasks1211(resources.value().root)
            : loadDjiStudio101PanoRectMasks1145(resources.value().root);
        if (!masks) {
            return failInitializationUnlocked(withContext(
                masks.status(), "读取 10.1 PanoRect mask 失败"));
        }
        auto base_cameras = makeDjiEisDualCameraParameters(
            *metadata.calibration);
        if (!base_cameras) {
            return failInitializationUnlocked(withContext(
                base_cameras.status(),
                "把 OQ101 标定转换为 EIS 相机参数失败"));
        }

        auto rolling_options = metadata.product_schema == "oq102"
            ? makeDjiOq102PanoRollingOptions(*metadata.calibration)
            : makeDjiOq101PanoRollingOptions(*metadata.calibration);
        if (!rolling_options) {
            return failInitializationUnlocked(rolling_options.status());
        }
        rolling_rotation_options_ = rolling_options.value();

        options_ = std::move(resolved.value().options);
        configuration_ = resolved.value().configuration;
        // Diagnostic A/B switch, captured once per initialize. Only the DMA
        // fast path schedules work; CPU/Metal behavior otherwise stays serial.
        const char* geometry_prefetch = std::getenv("PSK_GEOMETRY_PREFETCH");
        geometry_prefetch_enabled_ = !geometry_prefetch || std::strcmp(geometry_prefetch, "0") != 0;
        const char* resident_images = std::getenv("PSK_GLES_RESIDENT_IMAGES");
        const char* resident_overlap = std::getenv("PSK_GLES_RESIDENT_OVERLAP");
        // Resident images require the GPU overlap stage. Either diagnostic
        // opt-out restores CPU carriers, preserving the older seam switch.
        dma_resident_images_enabled_ = (!resident_images || std::strcmp(resident_images, "0") != 0) &&
            (!resident_overlap || std::strcmp(resident_overlap, "0") != 0);
        const char* gpu_model_input=std::getenv("PSK_RKNN_GPU_INPUT");
        if(gpu_model_input && std::strcmp(gpu_model_input,"0") && std::strcmp(gpu_model_input,"1"))
            return failInitializationUnlocked(Status::error(ErrorCode::invalid_argument,"PSK_RKNN_GPU_INPUT must be 0 or 1"));
        dma_model_input_enabled_=gpu_model_input && std::strcmp(gpu_model_input,"1")==0;
        const char* split_estimation=std::getenv("PSK_DMA_SPLIT_ESTIMATION");
        if(split_estimation && std::strcmp(split_estimation,"0") && std::strcmp(split_estimation,"1"))
            return failInitializationUnlocked(Status::error(ErrorCode::invalid_argument,"PSK_DMA_SPLIT_ESTIMATION must be 0 or 1"));
        dma_split_estimation_enabled_=split_estimation && std::strcmp(split_estimation,"1")==0;
        if(dma_split_estimation_enabled_ && (!dma_resident_images_enabled_ || configuration_.high_precision ||
           configuration_.compute_backend!=DjiOq101Main10ComputeBackend::opengl_es ||
           configuration_.ai_backend!=DjiOq101Main10AiBackend::source))
            return failInitializationUnlocked(Status::error(ErrorCode::unsupported,
                "Split estimation requires resident GLES and ordinary source inference"));
        if(dma_model_input_enabled_ && (!dma_resident_images_enabled_ || configuration_.high_precision ||
           configuration_.compute_backend!=DjiOq101Main10ComputeBackend::opengl_es ||
           configuration_.ai_backend!=DjiOq101Main10AiBackend::source ||
           configuration_.ordinary_inference_backend!=DjiAiInferenceBackend::rknn_fp16))
            return failInitializationUnlocked(Status::error(ErrorCode::unsupported,
                "GPU RKNN input requires resident GLES and ordinary source RKNN FP16 inference"));
        const char* compensation_lookahead=std::getenv("PSK_COMPENSATION_LOOKAHEAD");
        // Experimental scheduling only; the default keeps preparing N+1 before
        // current inference consumption. The render route checks its dependencies.
        dma_compensation_lookahead_enabled_ = compensation_lookahead &&
            std::strcmp(compensation_lookahead,"1")==0;
        metadata_ = metadata;
        masks_ = std::move(masks).value();
        const char* fixed_masks=std::getenv("PSK_DMA_FIXED_MASKS");
        if(fixed_masks && std::strcmp(fixed_masks,"0") && std::strcmp(fixed_masks,"1"))
            return failInitializationUnlocked(Status::error(ErrorCode::invalid_argument,"PSK_DMA_FIXED_MASKS must be 0 or 1"));
        // This is an owned snapshot, never exposed for mutation between frames.
        // Its identity ends only after all frame workers join during reset.
        if(!fixed_masks || std::strcmp(fixed_masks,"0")!=0)dma_mask_identity_=std::make_shared<int>(0);
        base_cameras_ = std::move(base_cameras).value();
        // OQ101 (10.1.0) initialization uses calibration temperatures, not the
        // generic intrinsic enable flags (native 0x10016a90c..0x10016a92c).
        temperature_enabled_ = metadata.product_schema == "oq102"
            ? (metadata.calibration->master.temperature_compensation_enabled &&
               metadata.calibration->slave.temperature_compensation_enabled)
            : base_cameras_.master.intrinsic.calibration_temperature >= 1.0F &&
            base_cameras_.slave.intrinsic.calibration_temperature >= 1.0F;
        for (std::size_t ordinal = 0;
             ordinal < std::min<std::size_t>(2, metadata_.metadata_track_indices.size());
             ++ordinal) {
            auto timeline = VideoTemperatureTimeline::fromMetadata(
                metadata_, metadata_.metadata_track_indices[ordinal]);
            if (!timeline) return failInitializationUnlocked(timeline.status());
            temperature_timelines_[ordinal] = std::move(timeline).value();
        }

        mesh_options_.grid_width = configuration_.mesh_width;
        mesh_options_.grid_height = configuration_.mesh_height;
        mesh_options_.sensor_width = configuration_.input_width;
        mesh_options_.sensor_height = configuration_.input_height;
        mesh_options_.camera_lens_type = DjiEisCameraLensType::ftheta_8;
        mesh_options_.pano_lens_type = 0;
        rolling_index_options_.source_height =
            static_cast<std::size_t>(kDjiPanoRollingSliceExtent);
        rolling_index_options_.slice_offset = kDjiPanoRollingSliceStart;
        rolling_index_options_.slice_count = kDjiPanoRollingSliceCount;

        const Status eis_status = eis_stabilizer_.initialize(metadata_);
        if (!eis_status) {
            return failInitializationUnlocked(withContext(
                eis_status,
                "初始化本地 OQ101 EIS D/E 算法失败"));
        }

        Status ai_status;
        if (configuration_.high_precision) {
            DjiHighPrecisionPipelineOptions hp;
            hp.model_root = resources.value().high_precision_model_root;
            hp.width = configuration_.seam_width; hp.height = configuration_.seam_height;
            ai_status = high_precision_analysis_.initialize(hp.width, hp.height, 0);
            if (ai_status) ai_status = high_precision_.initialize(hp);
        } else ai_status = configuration_.ai_backend == DjiOq101Main10AiBackend::source
            ? source_ai_.initialize((configuration_.ordinary_inference_backend==DjiAiInferenceBackend::mnn_cpu || configuration_.ordinary_inference_backend==DjiAiInferenceBackend::mnn_vulkan)?
                options_.ordinary_mnn_model:(configuration_.ordinary_inference_backend==DjiAiInferenceBackend::rknn_fp16 || configuration_.ordinary_inference_backend==DjiAiInferenceBackend::rknn_int8)?options_.ordinary_rknn_model:(std::filesystem::path(resources.value().ai_model_root)/"abc023476389def0.mlmodelc").string(),
                DjiCoreMlComputeUnits::all,configuration_.flow_width,configuration_.flow_height,
                configuration_.seam_width,configuration_.seam_height,2,0,configuration_.ordinary_inference_backend)
            : ai_host_.initialize(makeAiOptions(options_.dji_studio_application,resources.value(),configuration_));
        if (!ai_status) {
            return failInitializationUnlocked(withContext(
                ai_status, "初始化 OQ101 AI 后端失败"));
        }

        if (configuration_.compute_backend ==
            DjiOq101Main10ComputeBackend::metal) {
            const Status pool_status = metal_session_.setNativeBgraPoolCapacity(
                configuration_.ai_backend == DjiOq101Main10AiBackend::source && !configuration_.high_precision ? 4U : 3U);
            if (!pool_status) return failInitializationUnlocked(pool_status);
            const Status metal_status = metal_session_.initialize();
            if (!metal_status) {
                return failInitializationUnlocked(withContext(
                    metal_status,
                    "初始化 Metal 拼接/增稳后端失败（不会隐式回退 CPU）"));
            }
        }

        if (configuration_.compute_backend == DjiOq101Main10ComputeBackend::opengl_es) {
            const auto status = gles_session_.initialize(GpuComputeBackend::opengl_es);
            if (!status) return failInitializationUnlocked(status);
            if (gles_session_.deviceInfo().software_rasterizer)
                return failInitializationUnlocked(Status::error(ErrorCode::unsupported,
                    "Hardware GLES renderer required for the Linux stitcher"));
        }

        next_frame_index_ = 0U;
        first_mesh_signature_.reset();
        first_global_matrix_.reset();
        changed_mesh_frames_ = 0U;
        changed_global_frames_ = 0U;
        state_ = DjiOq101Main10StitcherState::ready;
        return Status::success();
    }

    Result<Oq101ValidatedSeamProduct> processSourceSeamUnlocked(ConstImageView upper,ConstImageView lower,std::size_t input_height){
                if (configuration_.high_precision) {
                    auto result = high_precision_.stitchWithCompensationParameters(upper, lower, high_precision_analysis_);
                    if (!result) return result.status();
                    auto frame = std::move(result).value();
                    Oq101SeamProductSummary summary;
                    summary.resolved_type = DjiStudioStitchType::ai_flow;
                    summary.device_type = DjiStudioDeviceType::type_2;
                    summary.seam_valid = frame.image.view().validate().ok();
                    summary.seam_is_bgra8 = frame.image.format == PixelFormat::bgra8;
                    summary.seam_width = frame.image.width; summary.seam_height = frame.image.height;
                    summary.core_seam_height = frame.image.height;
                    summary.cylinder_cpst = &frame.compensation.cylinder_cpst; summary.has_cylinder_cpst = true;
                    summary.flow_width = 768; summary.flow_height = 96;
                    summary.flow_min = frame.flow_min; summary.flow_max = frame.flow_max;
                    auto metrics = validateOq101SeamProductSummary(summary, configuration_, input_height);
                    if (!metrics) return metrics.status();
                    Oq101ValidatedSeamProduct product;
                    product.cpu_seam = std::move(frame.image);
                    product.cylinder_cpst = std::move(frame.compensation.cylinder_cpst);
                    product.metrics = std::move(metrics).value();
                    return product;
                }
                auto result=source_ai_.processForRenderer(upper,lower);if(!result)return result.status();
                return validateSourceAiFrameUnlocked(result.value(),input_height);
    }
    Result<Oq101ValidatedSeamProduct> validateSourceAiFrameUnlocked(DjiAiStitchedOverlap& frame,std::size_t input_height){
                auto& flow=frame.estimate.flow;

                if(!flow.validate())return flow.validate();
                float low=std::numeric_limits<float>::infinity(),high=-low;
                for(float value:flow.values){if(!std::isfinite(value))return Status::error(ErrorCode::invalid_format,"Nonfinite source AI flow");low=std::min(low,value);high=std::max(high,value);}
                Oq101SeamProductSummary summary;summary.resolved_type=DjiStudioStitchType::ai_flow;summary.device_type=DjiStudioDeviceType::type_2;
                summary.seam_valid=frame.blended.image.view().validate().ok();summary.seam_is_bgra8=frame.blended.image.format==PixelFormat::bgra8;
                summary.seam_width=frame.blended.image.width;summary.seam_height=frame.blended.image.height;summary.core_seam_height=summary.seam_height;
                summary.cylinder_cpst=&frame.blended.compensation.cylinder_cpst;summary.has_cylinder_cpst=true;
                summary.flow_width=flow.width;summary.flow_height=flow.height;summary.flow_min=low;summary.flow_max=high;
                auto metrics=validateOq101SeamProductSummary(summary,configuration_,input_height);if(!metrics)return metrics.status();
                Oq101ValidatedSeamProduct product;product.cpu_seam=std::move(frame.blended.image);product.cylinder_cpst=std::move(frame.blended.compensation.cylinder_cpst);product.metrics=std::move(metrics.value());return product;
    }
    Result<Oq101ValidatedSeamProduct> validateSourceAiFrameUnlocked(
        DjiAiStitchedComputeOverlap& frame,std::size_t input_height){
        const auto& flow=frame.estimate.flow;
        if(!flow.validate())return flow.validate();
        float low=std::numeric_limits<float>::infinity(),high=-low;
        for(float value:flow.values){
            if(!std::isfinite(value))return Status::error(ErrorCode::invalid_format,"Nonfinite source AI flow");
            low=std::min(low,value);high=std::max(high,value);
        }
        Oq101SeamProductSummary summary;
        summary.resolved_type=DjiStudioStitchType::ai_flow;summary.device_type=DjiStudioDeviceType::type_2;
        summary.seam_valid=frame.image.valid();summary.seam_is_bgra8=true;
        summary.seam_width=frame.image.width();summary.seam_height=frame.image.height();
        summary.core_seam_height=summary.seam_height;
        summary.cylinder_cpst=&frame.compensation.cylinder_cpst;summary.has_cylinder_cpst=true;
        summary.flow_width=flow.width;summary.flow_height=flow.height;summary.flow_min=low;summary.flow_max=high;
        auto metrics=validateOq101SeamProductSummary(summary,configuration_,input_height);
        if(!metrics)return metrics.status();
        Oq101ValidatedSeamProduct product;
        product.gles_seam=std::move(frame.image);product.cylinder_cpst=std::move(frame.compensation.cylinder_cpst);
        product.metrics=std::move(metrics).value();return product;
    }

    struct PreparedGeometry {
        DjiEisDualCameraCpuMesh mesh;
        DjiEisRuntimeFrameMatrices matrices;
        std::uint64_t signature=0;
    };
    struct PreparedAiFrame {
        PreparedGeometry geometry;
        DjiPanoRectMetalBgra8Pair views;
        DjiAiFlowFrame estimate;
    };
    // The initialized DMA mode selects exactly one carrier. Keeping both types
    // here lets the legacy A/B route use the same frame and failure machinery.
    struct DmaAiViews {
        DjiPanoRectBgra8Pair cpu;
        DjiPanoRectGpuBgra8Pair gpu;
    };
    struct PreparedDmaAiFrame {
        DjiOq101Main10DmaBufInput input;
        PreparedGeometry geometry;
        DmaAiViews views;
        // Last member joins before the input leases and projected views die.
        internal::Pending<Result<DjiAiFlowFrame>> estimate;
    };
    Result<PreparedGeometry> acquireGeometryUnlocked(std::size_t index) {
        if (!geometry_pending_) return prepareGeometryUnlocked(index);
        if (geometry_pending_index_ != index)
            return Status::error(ErrorCode::invalid_argument,"Pending geometry frame index differs");
        auto result=geometry_pending_->get();
        geometry_pending_.reset();geometry_pending_index_=0;
        return result;
    }
    void prefetchGeometryUnlocked(std::size_t index) {
        if (!geometry_prefetch_enabled_ || index >= metadata_.imu_frames.size()) return;
        if (!geometry_worker_) geometry_worker_=std::make_unique<internal::SerialWorker>();
        geometry_pending_index_=index;
        geometry_pending_.emplace(geometry_worker_->submit([this,index] {
            return prepareGeometryUnlocked(index);
        }));
    }
    Result<std::unique_ptr<PreparedDmaAiFrame>> prepareDmaAiFrameUnlocked(
        const DjiOq101Main10DmaBufInput& input) {
        internal::StageProfile profile;
        auto geometry=acquireGeometryUnlocked(input.frame_index);
        if(!geometry)return geometry.status();
        // Consuming N+1's geometry also starts N+2 metadata preparation. It is
        // independent of model, compensation and the caller's GLES resources.
        prefetchGeometryUnlocked(input.frame_index+1);
        profile.mark("dma_geometry");
        DmaAiViews views;
        const auto& master=metadata_.product_schema=="oq102"?input.slave:input.master;
        const auto& slave=metadata_.product_schema=="oq102"?input.master:input.slave;
        if(dma_resident_images_enabled_){
            auto projected=gles_session_.renderPanoRectDmaBufGpuRows(geometry.value().mesh,masks_,
                configuration_.seam_width,configuration_.seam_width/2,
                configuration_.seam_first_row,configuration_.seam_height,master,slave);
            if(!projected)return projected.status();
            views.gpu=std::move(projected).value();
        }else{
            auto projected=gles_session_.renderPanoRectDmaBufRows(geometry.value().mesh,masks_,
                configuration_.seam_width,configuration_.seam_width/2,
                configuration_.seam_first_row,configuration_.seam_height,master,slave);
            if(!projected)return projected.status();
            views.cpu=std::move(projected).value();
        }
        profile.mark("dma_pano_rect");
        DjiAiModelDmaInput model_input;
        if(dma_model_input_enabled_){
            auto acquired=source_ai_.acquireModelDmaInput();if(!acquired)return acquired.status();
            model_input=std::move(acquired).value();
        }
        auto prepared=dma_resident_images_enabled_
            ? gles_session_.prepareAiImages(views.gpu,configuration_.flow_width,configuration_.flow_height,model_input)
            : prepareDjiAiImages(views.cpu.upper.view(),views.cpu.lower.view(),
                configuration_.flow_width,configuration_.flow_height);
        if(!prepared)return prepared.status();
        profile.mark("dma_prepare");
        if (!dma_ai_worker_) dma_ai_worker_=std::make_unique<internal::SerialWorker>();
        if(dma_split_estimation_enabled_){
            // At most three prepared frames are live in the DMA scheduler.
            // The shared immutable carrier keeps CPU images and native model
            // leases alive until both prediction and postprocessing finish.
            if(!dma_prediction_worker_)dma_prediction_worker_=std::make_unique<internal::SerialWorker>();
            auto images=std::make_shared<const DjiAiPreparedImages>(std::move(prepared).value());
            auto prediction=dma_prediction_worker_->submit([this,images]{
                internal::ScopedGpuImageProcessing fast;
                return internal::AiEstimatorStages::predict(source_ai_,*images);
            });
            auto estimate=dma_ai_worker_->submit([this,images,prediction=std::move(prediction)]() mutable -> Result<DjiAiFlowFrame> {
                internal::ScopedGpuImageProcessing fast;
                auto result=prediction.get();if(!result)return result.status();
                return internal::AiEstimatorStages::finish(source_ai_,*images,result.value());
            });
            return std::unique_ptr<PreparedDmaAiFrame>(new PreparedDmaAiFrame{
                input,std::move(geometry).value(),std::move(views),std::move(estimate)});
        }
        auto estimate=dma_ai_worker_->submit([this,images=std::move(prepared).value()] {
            internal::ScopedGpuImageProcessing fast;
            return source_ai_.estimatePrepared(images);
        });
        return std::unique_ptr<PreparedDmaAiFrame>(new PreparedDmaAiFrame{
            input,std::move(geometry).value(),std::move(views),std::move(estimate)});
    }
    Result<PreparedAiFrame> prepareAiFrameUnlocked(const DjiOq101Main10GpuInput& input){
        if(input.frame_index>=metadata_.imu_frames.size()||!input.slave.valid()||!input.master.valid()||
           input.slave.width()!=configuration_.input_width||input.master.width()!=configuration_.input_width||
           input.slave.height()!=configuration_.input_height||input.master.height()!=configuration_.input_height)
            return Status::error(ErrorCode::invalid_argument,"Invalid lookahead input");
        auto geometry=prepareGeometryUnlocked(input.frame_index);if(!geometry)return geometry.status();
        // The public input slots retain OSV stream order. Product 10.1.0
        // swaps streams at the native renderer boundary; 10.2.0 does not.
        auto views=metal_session_.renderDjiPanoRectMetalBgra8Rows(
            geometry.value().mesh,masks_,configuration_.seam_width,
            configuration_.seam_width/2U,configuration_.seam_first_row,
            configuration_.seam_height,
            metadata_.product_schema == "oq102" ? input.slave : input.master,
            metadata_.product_schema == "oq102" ? input.master : input.slave,true);
        if(!views)return views.status();
        auto estimate=source_ai_.estimateGpu(views.value().upper,views.value().lower);if(!estimate)return estimate.status();
        return PreparedAiFrame{std::move(geometry).value(),std::move(views).value(),std::move(estimate).value()};
    }
    Result<PreparedGeometry> prepareGeometryUnlocked(std::size_t frame_index){
        const auto* previous = frame_index == 0U
            ? nullptr
            : &metadata_.imu_frames[frame_index - 1U];
        const auto* following =
            frame_index + 1U < metadata_.imu_frames.size()
            ? &metadata_.imu_frames[frame_index + 1U]
            : nullptr;
        auto slice_rotations = buildDjiEisVideoPanoRollingRotations(
            metadata_, metadata_.imu_frames[frame_index], rolling_rotation_options_, previous,
            following);
        if (!slice_rotations) {
            return withContext(slice_rotations.status(),"构造正式 rolling 切片旋转失败");
        }

        DjiEisCpuCameraParameters master_parameters = base_cameras_.master;
        DjiEisCpuCameraParameters slave_parameters = base_cameras_.slave;
        master_parameters.rotations =
            std::move(slice_rotations.value().master);
        slave_parameters.rotations =
            std::move(slice_rotations.value().slave);
        DjiEisCpuTemperatureFrame temperature_frame;
        temperature_frame.frame_index = static_cast<std::int32_t>(frame_index);
        // This SDK mode is ordinary panorama with direction lock disabled;
        // the native last-direction-lock index stays at its initial zero.
        temperature_frame.direction_lock_last_frame_index = 0;
        temperature_frame.both_temperature_compensation_enabled = temperature_enabled_;
        temperature_frame.slave = {temperature_timelines_[0].valid(),
            temperature_timelines_[0].atIndex(frame_index)};
        temperature_frame.master = {temperature_timelines_[1].valid(),
            temperature_timelines_[1].atIndex(frame_index)};
        const auto effective_temperature = updateDjiEisCpuTemperatures(
            temperature_state_, master_parameters.intrinsic,
            slave_parameters.intrinsic, temperature_frame);
        master_parameters.effective_sensor_temperature = effective_temperature.master;
        slave_parameters.effective_sensor_temperature = effective_temperature.slave;
        auto rolling_mesh = updateDjiEisPanoRollingCpuMesh(
            rolling_state_, mesh_options_, master_parameters,
            slave_parameters, 0, 0, rolling_index_options_);
        if (!rolling_mesh) {
            return withContext(rolling_mesh.status(),"执行三轮 rolling mesh 失败");
        }
        const std::uint64_t current_mesh_signature =
            meshSignature(rolling_mesh.value());

        auto global_matrices = eis_stabilizer_.matrices(metadata_, frame_index);
        if (!global_matrices) {
            return withContext(global_matrices.status(),"执行本地 Direction/EIS D/E 算法失败");
        }
        return PreparedGeometry{std::move(rolling_mesh).value(),std::move(global_matrices).value(),current_mesh_signature};
    }

    template <typename FrameResult,
              typename ValidateInputs,
              typename RenderViews,
              typename ProcessSeam,
              typename RenderFinal, typename PrepareGeometry>
    Result<FrameResult> processFramePipelineUnlocked(
        std::size_t frame_index,
        bool gpu_native_input_output,
        ValidateInputs&& validate_inputs,
        RenderViews&& render_views,
        ProcessSeam&& process_seam,
        RenderFinal&& render_final, PrepareGeometry&& prepare_geometry,
        bool manage_geometry_prefetch = true) {
        internal::StageProfile profile;
        if (state_ != DjiOq101Main10StitcherState::ready) {
            return Status::error(
                ErrorCode::unsupported,
                "OQ101 Stitcher 未处于 ready；失败后必须 reset()+initialize()");
        }
        if (frame_index != next_frame_index_) {
            return failFrameUnlocked(
                frame_index,
                Status::error(
                    ErrorCode::invalid_argument,
                    "frame_index 必须与 nextFrameIndex() 严格一致"));
        }
        if (frame_index >= metadata_.imu_frames.size()) {
            return failFrameUnlocked(
                frame_index,
                Status::error(ErrorCode::out_of_bounds,
                              "帧索引超过 OSV 元数据帧数"));
        }
        const Status input_status = validate_inputs();
        if (!input_status) return failFrameUnlocked(frame_index, input_status);
        if (manage_geometry_prefetch && dma_ai_worker_)
            return failFrameUnlocked(frame_index,Status::error(ErrorCode::invalid_argument,
                "An active DMA inference pipeline must continue through DMA entry points until reset"));
        if (configuration_.compute_backend ==
            DjiOq101Main10ComputeBackend::metal) {
            metal_session_.resetTransferCounters();
        } else if(configuration_.compute_backend==DjiOq101Main10ComputeBackend::opengl_es) {
            gles_session_.resetTransferCounters();
        }

        auto geometry=[&]() -> Result<PreparedGeometry> {
            if (!manage_geometry_prefetch) return prepare_geometry(frame_index);
            if (!geometry_pending_) return prepare_geometry(frame_index);
            if (geometry_pending_index_ != frame_index)
                return Status::error(ErrorCode::invalid_argument,"Pending geometry frame index differs");
            auto result = geometry_pending_->get();
            geometry_pending_.reset();
            geometry_pending_index_ = 0;
            return result;
        }();
        if(!geometry)return failFrameUnlocked(frame_index,geometry.status());
        if (geometry.value().matrices.frame_index != frame_index)
            return failFrameUnlocked(frame_index,Status::error(ErrorCode::invalid_format,"Prepared EIS frame index differs"));
        Result<DjiEisDualCameraCpuMesh> rolling_mesh(std::move(geometry.value().mesh));
        Result<DjiEisRuntimeFrameMatrices> global_matrices(std::move(geometry.value().matrices));
        const auto current_mesh_signature=geometry.value().signature;
        const auto& studio_view =
            global_matrices.value().studio_view.row_major;
        const double global_delta = first_global_matrix_
            ? matrixDifference(*first_global_matrix_, studio_view)
            : 0.0;

        if (manage_geometry_prefetch && geometry_prefetch_enabled_ && gpu_native_input_output &&
            configuration_.compute_backend == DjiOq101Main10ComputeBackend::opengl_es &&
            configuration_.ai_backend == DjiOq101Main10AiBackend::source && !configuration_.high_precision &&
            frame_index + 1 < metadata_.imu_frames.size()) {
            if (!geometry_worker_) geometry_worker_ = std::make_unique<internal::SerialWorker>();
            geometry_pending_index_ = frame_index + 1;
            // Geometry is metadata-only. Its three mutable state objects are
            // used exclusively by this serial job until the next call consumes
            // it; the current GPU/AI stages own their mesh and matrices above.
            // A speculative error belongs to the next requested frame, not to
            // the current frame (which may be the last frame of a short export).
            geometry_pending_.emplace(geometry_worker_->submit([this,next=frame_index+1] {
                return prepareGeometryUnlocked(next);
            }));
        }

        profile.mark("rolling_and_eis");
        auto views = render_views(rolling_mesh.value());
        profile.mark("pano_rect");
        if (!views) {
            return failFrameUnlocked(
                frame_index,
                withContext(views.status(),
                            "渲染 ordinary PanoRect half→BGRA8 MRT 失败"));
        }
        auto seam_product = process_seam(views.value());
        profile.mark("seam");
        if (!seam_product) {
            return failFrameUnlocked(
                frame_index,
                withContext(seam_product.status(),
                            "OQ101 AI 后端处理失败"));
        }
        auto& product = seam_product.value();
        if (configuration_.ai_backend == DjiOq101Main10AiBackend::source &&
            !configuration_.high_precision &&
            configuration_.seam_width != configuration_.input_width * 2U) {
            const auto status = internal::scaleCompensationAlphaForCylinder(
                product.cylinder_cpst, configuration_.input_width * 2U,
                configuration_.input_height);
            if (!status) return failFrameUnlocked(frame_index, status);
        }
        const auto& cylinder_cpst = product.cylinder_cpst;

        const auto padding = buildDjiPanoRectPaddingParams(
            static_cast<std::int32_t>(configuration_.input_height));
        DjiEisCpuCylinderOptions cylinder_options;
        cylinder_options.stitch_width =
            static_cast<float>(configuration_.seam_height) /
            static_cast<float>(configuration_.seam_width / 2U);
        cylinder_options.effect_control = {
            padding.texture_height,
            padding.padding,
        };
        cylinder_options.mesh_contains_intra_frame_stabilization = true;

        auto global_rotation =
            makeDjiOsmo360GlobalRotation(global_matrices.value());
        if (!global_rotation) {
            return failFrameUnlocked(
                frame_index,
                withContext(global_rotation.status(),
                            "构造正式 Cylinder 固定坐标基失败"));
        }

        auto stabilized = render_final(
            rolling_mesh.value(), product, cylinder_cpst,
            global_rotation.value(), cylinder_options);
        profile.mark("cylinder_global");
        if (!stabilized) {
            return failFrameUnlocked(
                frame_index,
                withContext(stabilized.status(),
                            "ordinary RGBA16Float Cylinder→全局 D/E 增稳失败"));
        }

        MetalGpuTransferCounters transfer_counters;
        std::size_t explicit_bgra8_readback_count=0U;
        if (configuration_.compute_backend ==
            DjiOq101Main10ComputeBackend::metal) {
            transfer_counters = metal_session_.transferCounters();
        } else if(configuration_.compute_backend==DjiOq101Main10ComputeBackend::opengl_es) {
            const auto measured=gles_session_.transferCounters();
            explicit_bgra8_readback_count=measured.explicit_bgra8_readback_count;
            transfer_counters.pano_bgra8_readback_count=measured.pano_bgra8_readback_count;
            transfer_counters.cylinder_seam_bgra8_upload_count=measured.cylinder_seam_bgra8_upload_count;
            // These counters exclude required small NN/statistics transfers.
            // A resident DMA call must not materialize PanoRect or seam images
            // on the CPU, including when preparing the announced next frame.
            if(gpu_native_input_output && dma_resident_images_enabled_ &&
               (measured.pano_bgra8_readback_count || measured.cylinder_seam_bgra8_upload_count ||
                measured.explicit_bgra8_readback_count))
                return failFrameUnlocked(frame_index,Status::error(ErrorCode::io_error,
                    "Resident GLES DMA pipeline unexpectedly transferred an overlap image through the CPU"));
        }
        const bool source_bridge=configuration_.ai_backend==DjiOq101Main10AiBackend::source;
        if (gpu_native_input_output && configuration_.compute_backend==DjiOq101Main10ComputeBackend::metal &&
            (transfer_counters.original_rgba16float_upload_count != 0U ||
             transfer_counters.final_rgba16float_readback_count != 0U ||
             transfer_counters.pano_bgra8_readback_count != (source_bridge && configuration_.high_precision?2U:0U) ||
             transfer_counters.cylinder_seam_bgra8_upload_count != (source_bridge && configuration_.high_precision?1U:0U))) {
            return failFrameUnlocked(
                frame_index,
                Status::error(
                    ErrorCode::io_error,
                    "OQ101 GPU 主链传输计数不符合所选 AI 后端契约"));
        }

        const bool mesh_differs = first_mesh_signature_ &&
            current_mesh_signature != *first_mesh_signature_;
        const bool global_differs =
            first_global_matrix_ && global_delta > 1.0e-12;

        FrameResult result;
        result.panorama = std::move(stabilized).value();
        result.diagnostics.frame_index = frame_index;
        result.diagnostics.parallel_stitch_status =
            product.metrics.parallel_stitch_status;
        result.diagnostics.rolling_mesh_signature = current_mesh_signature;
        result.diagnostics.global_delta_from_first = global_delta;
        result.diagnostics.flow_min = product.metrics.flow_min;
        result.diagnostics.flow_max = product.metrics.flow_max;
        result.diagnostics.cpst_factor_width = cylinder_cpst.factor_width;
        result.diagnostics.cpst_ext_alpha_height = cylinder_cpst.ext_alpha_h;
        result.diagnostics.cpst_edge_ext_alpha_height =
            cylinder_cpst.edge_ext_alpha_h;
        result.diagnostics.rolling_mesh_differs_from_first = mesh_differs;
        result.diagnostics.global_matrix_differs_from_first = global_differs;
        result.diagnostics.gpu_native_input_output =
            gpu_native_input_output;
        result.diagnostics.original_rgba16float_upload_count =
            transfer_counters.original_rgba16float_upload_count;
        result.diagnostics.final_rgba16float_readback_count =
            transfer_counters.final_rgba16float_readback_count;
        result.diagnostics.pano_bgra8_readback_count =
            transfer_counters.pano_bgra8_readback_count;
        result.diagnostics.cylinder_seam_bgra8_upload_count =
            transfer_counters.cylinder_seam_bgra8_upload_count;
        result.diagnostics.explicit_bgra8_readback_count = explicit_bgra8_readback_count;
        result.diagnostics.studio_view_matrix = studio_view;
        result.diagnostics.global_rotation_matrix =
            global_rotation.value().values;

        if (!first_mesh_signature_) {
            first_mesh_signature_ = current_mesh_signature;
        } else if (mesh_differs) {
            ++changed_mesh_frames_;
        }
        if (!first_global_matrix_) {
            first_global_matrix_ = studio_view;
        } else if (global_differs) {
            ++changed_global_frames_;
        }
        ++next_frame_index_;
        return result;
    }

    Result<DjiOq101Main10FrameResult> processFrameUnlocked(
        std::size_t frame_index,
        ConstRgba16FloatImageView slave,
        ConstRgba16FloatImageView master) {
        const auto validate_inputs = [&]() -> Status {
            const Status slave_status = slave.validate();
            if (!slave_status) {
                return withContext(
                    slave_status,
                    "Camera01/slave RGBA16Float 无效");
            }
            const Status master_status = master.validate();
            if (!master_status) {
                return withContext(
                    master_status,
                    "Camera00/master RGBA16Float 无效");
            }
            if (slave.width != configuration_.input_width ||
                slave.height != configuration_.input_height ||
                master.width != configuration_.input_width ||
                master.height != configuration_.input_height) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "两颗鱼眼 RGBA16Float 视图尺寸必须与 initialize() 配置一致");
            }
            return Status::success();
        };
        const auto render_views = [&](
            const DjiEisDualCameraCpuMesh& rolling_mesh)
            -> Result<DjiPanoRectBgra8Pair> {
            if (configuration_.compute_backend ==
                DjiOq101Main10ComputeBackend::metal) {
                return metal_session_.renderDjiPanoRectBgra8Rows(
                    rolling_mesh, masks_, configuration_.seam_width,
                    configuration_.seam_width / 2U,
                    configuration_.seam_first_row,
                    configuration_.seam_height,
                    metadata_.product_schema == "oq102" ? slave : master,
                    metadata_.product_schema == "oq102" ? master : slave);
            }
            if (configuration_.compute_backend == DjiOq101Main10ComputeBackend::opengl_es)
                return gles_session_.renderPanoRectBgra8Rows(
                    rolling_mesh, masks_, configuration_.seam_width,
                    configuration_.seam_width / 2U, configuration_.seam_first_row,
                    configuration_.seam_height,
                    metadata_.product_schema == "oq102" ? slave : master,
                    metadata_.product_schema == "oq102" ? master : slave);
            return renderDjiPanoRectCpuMeshBgra8Rows(
                rolling_mesh, masks_, configuration_.seam_width,
                configuration_.seam_width / 2U,
                configuration_.seam_first_row,
                configuration_.seam_height,
                    metadata_.product_schema == "oq102" ? slave : master,
                    metadata_.product_schema == "oq102" ? master : slave);
        };
        const auto process_seam = [&](DjiPanoRectBgra8Pair& views)
            -> Result<Oq101ValidatedSeamProduct> {
            if(configuration_.ai_backend == DjiOq101Main10AiBackend::source)
                return processSourceSeamUnlocked(views.upper.view(),views.lower.view(),slave.height);
            DjiStudioStitchOptions dispatch;
            dispatch.stitch_type = 3;
            dispatch.product_version = "10.1.0";
            dispatch.enable_parallel_stitching = true;
            dispatch.parallel_stitching_mask = 0xffU;
            dispatch.pis_flow_ai_sep_host = &ai_host_;
            dispatch.ai_sep_use_dinfer =
                configuration_.ai_backend ==
                DjiOq101Main10AiBackend::studio;
            dispatch.low_level_color_adjust = true;
            dispatch.compensate = true;
            dispatch.use_lsc = false;
            auto stitched = stitchExtractedDjiSeamsWithDjiStudioDispatch(
                views.upper.view(), views.lower.view(), dispatch);
            if (!stitched) return stitched.status();

            auto product = std::move(stitched).value();
            const DjiPisFlowAiResult& flow = product.ai_sep_internal_flow;
            const Status flow_grid_status = flow.alignment_grid.validate();
            if (!flow_grid_status ||
                flow.computation_width != configuration_.flow_width ||
                flow.computation_height != configuration_.flow_height ||
                flow.alignment_grid.width != configuration_.flow_width ||
                flow.alignment_grid.height != configuration_.flow_height ||
                flow.flow_thresholds.size() != configuration_.seam_width ||
                !std::isfinite(flow.flow_scale_w) ||
                !std::isfinite(flow.flow_scale_h) ||
                flow.flow_scale_w <= 0.0F || flow.flow_scale_h <= 0.0F) {
                return !flow_grid_status
                    ? withContext(flow_grid_status,
                                  "产品私有 flow grid 无效")
                    : Status::error(
                          ErrorCode::invalid_format,
                          "产品私有 flow/threshold/scale 几何无效");
            }
            if (flow.alignment_grid.values.empty()) {
                return Status::error(ErrorCode::invalid_format,
                                     "产品私有 flow grid 为空");
            }
            float flow_min = std::numeric_limits<float>::infinity();
            float flow_max = -std::numeric_limits<float>::infinity();
            for (const float value : flow.alignment_grid.values) {
                if (!std::isfinite(value)) {
                    return Status::error(ErrorCode::invalid_format,
                                         "产品私有 flow 含非有限值");
                }
                flow_min = std::min(flow_min, value);
                flow_max = std::max(flow_max, value);
            }

            const Status seam_status = product.seam.view().validate();
            Oq101SeamProductSummary summary;
            summary.resolved_type = product.resolved_type;
            summary.device_type = product.device_type;
            summary.used_parallel_stitching =
                product.used_parallel_stitching;
            summary.parallel_stitch_status =
                product.parallel_stitch_status;
            summary.seam_valid = static_cast<bool>(seam_status);
            summary.seam_is_bgra8 =
                product.seam.format == PixelFormat::bgra8;
            summary.seam_width = product.seam.width;
            summary.seam_height = product.seam.height;
            summary.cylinder_cpst = &product.ai_sep_cylinder_cpst;
            summary.has_cylinder_cpst =
                product.has_ai_sep_cylinder_cpst;
            summary.core_seam_height = product.seam.height;
            summary.flow_width = flow.computation_width;
            summary.flow_height = flow.computation_height;
            summary.flow_min = flow_min;
            summary.flow_max = flow_max;
            auto metrics = validateOq101SeamProductSummary(
                summary, configuration_, slave.height);
            if (!metrics) return metrics.status();

            Oq101ValidatedSeamProduct validated;
            validated.cpu_seam = std::move(product.seam);
            validated.cylinder_cpst =
                std::move(product.ai_sep_cylinder_cpst);
            validated.metrics = std::move(metrics).value();
            return validated;
        };
        const auto render_final = [&](
            const DjiEisDualCameraCpuMesh& rolling_mesh,
            const Oq101ValidatedSeamProduct& seam_product,
            const DjiPisFlowAiSepCpstPayload& cylinder_cpst,
            const DjiEisGlobalRotation3& global_rotation,
            const DjiEisCpuCylinderOptions& cylinder_options)
            -> Result<Rgba16FloatImage> {
            const ConstImageView seam = seam_product.cpu_seam.view();
            if (configuration_.compute_backend ==
                DjiOq101Main10ComputeBackend::metal) {
                return metal_session_
                    .renderDjiEisCpstCylinderGlobalRotationRgba16Float(
                        rolling_mesh,
                        metadata_.product_schema == "oq102" ? master : slave,
                        metadata_.product_schema == "oq102" ? slave : master, seam,
                        configuration_.cylinder_width,
                        configuration_.cylinder_height, cylinder_cpst,
                        global_rotation, cylinder_options,
                        configuration_.output_width,
                        configuration_.output_height);
            }
            if (configuration_.compute_backend == DjiOq101Main10ComputeBackend::opengl_es) {
                auto cylinder = gles_session_.renderCpstCylinderRgba16Float(
                    rolling_mesh,
                    metadata_.product_schema == "oq102" ? master : slave,
                    metadata_.product_schema == "oq102" ? slave : master, seam,
                    configuration_.cylinder_width, configuration_.cylinder_height,
                    cylinder_cpst, cylinder_options);
                if (!cylinder) return cylinder.status();
                return gles_session_.renderGlobalRotationRgba16Float(
                    cylinder.value().view(), global_rotation,
                    configuration_.output_width, configuration_.output_height);
            }
            return renderCpuBackEnd(
                rolling_mesh,
                    metadata_.product_schema == "oq102" ? master : slave,
                    metadata_.product_schema == "oq102" ? slave : master, seam, cylinder_cpst,
                global_rotation, cylinder_options);
        };
        return processFramePipelineUnlocked<DjiOq101Main10FrameResult>(
            frame_index, false, validate_inputs,
            render_views, process_seam, render_final,[&](std::size_t index)->Result<PreparedGeometry>{
                if(ai_pending_)return Status::error(ErrorCode::invalid_argument,"Announced GPU lookahead must be consumed through a GPU entry point");
                return prepareGeometryUnlocked(index);
            });
    }

    template <typename FrameResult, typename RenderFinal>
    Result<FrameResult> processGpuFramePipelineUnlocked(
        std::size_t frame_index,
        const MetalRgba16FloatFrame& slave,
        const MetalRgba16FloatFrame& master,
        RenderFinal&& render_final,
        std::shared_ptr<const DjiOq101Main10GpuInput> lookahead_input = {}) {
        internal::StageProfile profile;
        std::optional<PreparedAiFrame> prepared_ai;
        const auto validate_inputs = [&]() -> Status {
            if (configuration_.compute_backend !=
                DjiOq101Main10ComputeBackend::metal) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "processGpuFrame 只允许 compute_backend=metal");
            }
            const auto validate_frame = [&](
                const MetalRgba16FloatFrame& frame,
                const char* label) -> Status {
                if (!frame.valid() || frame.deviceIdentity() == 0U) {
                    return Status::error(
                        ErrorCode::invalid_argument,
                        std::string(label) + " GPU RGBA16Float frame 无效");
                }
                if (frame.pixelFormat() !=
                        MetalRgba16FloatPixelFormat::rgba16_float ||
                    !hasMetalRgba16FloatTextureUsage(
                        frame.usage(),
                        MetalRgba16FloatTextureUsage::shader_read)) {
                    return Status::error(
                        ErrorCode::invalid_format,
                        std::string(label) +
                            " 必须是带 ShaderRead usage 的 RGBA16Float");
                }
                if (frame.width() != configuration_.input_width ||
                    frame.height() != configuration_.input_height) {
                    return Status::error(
                        ErrorCode::invalid_argument,
                        std::string(label) +
                            " GPU frame 尺寸与 initialize() 配置不一致");
                }
                return Status::success();
            };
            Status status = validate_frame(slave, "Camera01/slave");
            if (!status) return status;
            status = validate_frame(master, "Camera00/master");
            if (!status) return status;
            if (slave.deviceIdentity() != master.deviceIdentity()) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "两颗鱼眼 GPU frame 必须来自同一 Metal device");
            }
            if(ai_pending_ && (!ai_input_||ai_input_->frame_index!=frame_index||
                MetalRgba16FloatFrameAppleBridge::borrowedAppleTexture(ai_input_->slave)!=MetalRgba16FloatFrameAppleBridge::borrowedAppleTexture(slave)||
                MetalRgba16FloatFrameAppleBridge::borrowedAppleTexture(ai_input_->master)!=MetalRgba16FloatFrameAppleBridge::borrowedAppleTexture(master)))
                return Status::error(ErrorCode::invalid_argument,"GPU frame differs from the announced lookahead");
            if(lookahead_input && (configuration_.ai_backend!=DjiOq101Main10AiBackend::source||configuration_.high_precision||
                lookahead_input->frame_index!=frame_index+1||lookahead_input->frame_index>=metadata_.imu_frames.size()))
                return Status::error(ErrorCode::invalid_argument,"Lookahead requires the next ordinary source frame");
            return Status::success();
        };
        const auto render_views = [&](
            const DjiEisDualCameraCpuMesh& rolling_mesh)
            -> Result<DjiPanoRectMetalBgra8Pair> {
            if(prepared_ai)return std::move(prepared_ai->views);
            return metal_session_.renderDjiPanoRectMetalBgra8Rows(
                rolling_mesh, masks_, configuration_.seam_width,
                configuration_.seam_width / 2U,
                configuration_.seam_first_row,
                configuration_.seam_height,
                    metadata_.product_schema == "oq102" ? slave : master,
                    metadata_.product_schema == "oq102" ? master : slave, true);
        };
        const auto process_seam = [&](DjiPanoRectMetalBgra8Pair& views)
            -> Result<Oq101ValidatedSeamProduct> {
            if(configuration_.ai_backend == DjiOq101Main10AiBackend::source){
                if(!configuration_.high_precision){
                    Result<DjiAiFlowFrame> estimate=prepared_ai?Result<DjiAiFlowFrame>(std::move(prepared_ai->estimate)):source_ai_.estimateGpu(views.upper,views.lower);
                    if(!estimate)return estimate.status();
                    if(lookahead_input){
                        if(!ai_worker_)ai_worker_=std::make_unique<internal::SerialWorker>();
                        ai_input_=lookahead_input;
                        ai_pending_.emplace(ai_worker_->submit([this,input=lookahead_input]{return prepareAiFrameUnlocked(*input);}));
                    }
                    auto result=source_ai_.renderGpuEstimate(views.upper,views.lower,std::move(estimate).value());if(!result)return result.status();
                    auto& frame=result.value();const auto& flow=frame.estimate.flow;
                    if(!flow.validate())return flow.validate();
                    float low=std::numeric_limits<float>::infinity(),high=-low;
                    for(float value:flow.values){if(!std::isfinite(value))return Status::error(ErrorCode::invalid_format,"Nonfinite source AI flow");low=std::min(low,value);high=std::max(high,value);}
                    Oq101SeamProductSummary summary;summary.resolved_type=DjiStudioStitchType::ai_flow;summary.device_type=DjiStudioDeviceType::type_2;
                    summary.seam_valid=frame.image.valid();summary.seam_is_bgra8=frame.image.pixelFormat()==MetalBgra8UnormPixelFormat::bgra8_unorm;
                    summary.seam_width=frame.image.width();summary.seam_height=frame.image.height();summary.core_seam_height=summary.seam_height;
                    summary.cylinder_cpst=&frame.compensation.cylinder_cpst;summary.has_cylinder_cpst=true;
                    summary.flow_width=flow.width;summary.flow_height=flow.height;summary.flow_min=low;summary.flow_max=high;
                    auto metrics=validateOq101SeamProductSummary(summary,configuration_,slave.height());if(!metrics)return metrics.status();
                    Oq101ValidatedSeamProduct product;product.metal_seam=std::move(frame.image);product.cylinder_cpst=std::move(frame.compensation.cylinder_cpst);product.metrics=std::move(metrics).value();return product;
                }
                auto upper=metal_session_.readbackMetalBgra8UnormFrame(views.upper);if(!upper)return upper.status();
                auto lower=metal_session_.readbackMetalBgra8UnormFrame(views.lower);if(!lower)return lower.status();
                auto product=processSourceSeamUnlocked(upper.value().view(),lower.value().view(),slave.height());if(!product)return product.status();
                auto uploaded=metal_session_.uploadMetalBgra8UnormFrame(product.value().cpu_seam.view());if(!uploaded)return uploaded.status();
                product.value().metal_seam=std::move(uploaded.value());product.value().cpu_seam={};return product;
            }
            // 与 CPU Studio dispatcher 一样，在推进产品时序前锁定
            // Host 的版本、几何、后端和 low-level 初始化属性。
            const std::uint64_t generation_before =
                ai_host_.configurationGeneration();
            const bool host_matches =
                ai_host_.state() == DjiPisFlowAiSepState::ready &&
                ai_host_.seamWidth() == configuration_.seam_width &&
                ai_host_.seamHeightWide() == configuration_.seam_height &&
                ai_host_.coreSeamHeight() == configuration_.seam_height &&
                ai_host_.flowWidth() == configuration_.flow_width &&
                ai_host_.flowHeight() == configuration_.flow_height &&
                ai_host_.pixelFormat() == PixelFormat::bgra8 &&
                ai_host_.productVersion() == "10.1.0" &&
                ai_host_.cropRatioTop() == 1.0F &&
                ai_host_.cropRatioBottom() == 1.0F &&
                ai_host_.formalUseDInfer() ==
                    (configuration_.ai_backend ==
                     DjiOq101Main10AiBackend::studio) &&
                !ai_host_.sunGlareLowLevel() &&
                ai_host_.lowLevelColorAdjust() &&
                !ai_host_.lowLevelColorBlend();
            const std::uint64_t generation_after =
                ai_host_.configurationGeneration();
            if (generation_before != generation_after) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "PISFlowAi_Sep Host 的初始化配置在 GPU 分发校验期间改变");
            }
            if (!host_matches) {
                return Status::error(
                    ErrorCode::invalid_argument,
                    "PISFlowAi_Sep Host 未就绪，或其版本、几何、"
                    "MNN/dInfer 与 low-level 属性与 GPU 分发不一致");
            }

            auto seam_output = metal_session_.acquireMetalBgra8UnormFrame(
                configuration_.seam_width, configuration_.seam_height);
            if (!seam_output) return seam_output.status();

            DjiPisFlowAiSepMetalFrameOptions frame_options;
            frame_options.compensate = true;
            frame_options.use_lsc = false;
            auto stitched = ai_host_.stitchMetalAtConfigurationGeneration(
                views.upper, views.lower, seam_output.value(),
                generation_after, frame_options);
            if (!stitched) return stitched.status();
            auto product = std::move(stitched).value();

            const MetalBgra8UnormTextureUsage required_usage =
                MetalBgra8UnormTextureUsage::shader_read |
                MetalBgra8UnormTextureUsage::shader_write |
                MetalBgra8UnormTextureUsage::render_target;
            const auto& output = seam_output.value();

            Oq101SeamProductSummary summary;
            // 这三项是直接调用 PISFlowAi_Sep Metal Host 的静态
            // 路由契约，不是用默认值跳过 CPU selector 校验。
            summary.resolved_type = DjiStudioStitchType::ai_flow;
            summary.device_type = DjiStudioDeviceType::type_2;
            summary.used_parallel_stitching = true;
            summary.parallel_stitch_status = product.stitch_status;
            summary.seam_valid = output.valid() &&
                output.deviceIdentity() != 0U &&
                output.deviceIdentity() == master.deviceIdentity() &&
                output.deviceIdentity() == slave.deviceIdentity() &&
                hasMetalBgra8UnormTextureUsage(output.usage(),
                                               required_usage);
            summary.seam_is_bgra8 = output.pixelFormat() ==
                MetalBgra8UnormPixelFormat::bgra8_unorm;
            summary.seam_width = output.width();
            summary.seam_height = output.height();
            summary.cylinder_cpst = &product.cylinder_cpst;
            summary.has_cylinder_cpst = product.has_cylinder_cpst;
            summary.core_seam_height = product.core_seam_height;
            summary.flow_width = product.flow_width;
            summary.flow_height = product.flow_height;
            summary.flow_min = product.flow_min;
            summary.flow_max = product.flow_max;
            auto metrics = validateOq101SeamProductSummary(
                summary, configuration_, slave.height());
            if (!metrics) return metrics.status();

            Oq101ValidatedSeamProduct validated;
            validated.metal_seam = std::move(seam_output).value();
            validated.cylinder_cpst = std::move(product.cylinder_cpst);
            validated.metrics = std::move(metrics).value();
            return validated;
        };
        return processFramePipelineUnlocked<FrameResult>(
            frame_index, true, validate_inputs,
            render_views, process_seam,
            std::forward<RenderFinal>(render_final),[&](std::size_t index)->Result<PreparedGeometry>{
                if(!ai_pending_)return prepareGeometryUnlocked(index);
                auto result=ai_pending_->get();ai_pending_.reset();ai_input_.reset();if(!result)return result.status();
                prepared_ai.emplace(std::move(result).value());return std::move(prepared_ai->geometry);
            });
    }

    Result<DjiOq101Main10GpuFrameResult> processGpuFrameUnlocked(
        std::size_t frame_index,
        const MetalRgba16FloatFrame& slave,
        const MetalRgba16FloatFrame& master,
        std::shared_ptr<const DjiOq101Main10GpuInput> lookahead_input = {}) {
        const auto render_final = [&](
            const DjiEisDualCameraCpuMesh& rolling_mesh,
            const Oq101ValidatedSeamProduct& seam_product,
            const DjiPisFlowAiSepCpstPayload& cylinder_cpst,
            const DjiEisGlobalRotation3& global_rotation,
            const DjiEisCpuCylinderOptions& cylinder_options)
            -> Result<MetalRgba16FloatFrame> {
            return metal_session_
                .renderDjiEisCpstCylinderGlobalRotationRgba16Float(
                    rolling_mesh,
                    metadata_.product_schema == "oq102" ? master : slave,
                    metadata_.product_schema == "oq102" ? slave : master, seam_product.metal_seam,
                    configuration_.cylinder_width,
                    configuration_.cylinder_height, cylinder_cpst,
                    global_rotation, cylinder_options,
                    configuration_.output_width,
                    configuration_.output_height);
        };
        return processGpuFramePipelineUnlocked<DjiOq101Main10GpuFrameResult>(
            frame_index, slave, master, render_final, lookahead_input);
    }

    Result<DjiOq101Main10GpuP010FrameResult>
    processGpuFrameToEncoderP010Unlocked(
        std::size_t frame_index,
        const MetalRgba16FloatFrame& slave,
        const MetalRgba16FloatFrame& master,
        MetalP010Session& p010_session,
        const VideoToolboxHevcEncoder& encoder,
        std::shared_ptr<const DjiOq101Main10GpuInput> lookahead_input = {}) {
        const auto render_final = [&](
            const DjiEisDualCameraCpuMesh& rolling_mesh,
            const Oq101ValidatedSeamProduct& seam_product,
            const DjiPisFlowAiSepCpstPayload& cylinder_cpst,
            const DjiEisGlobalRotation3& global_rotation,
            const DjiEisCpuCylinderOptions& cylinder_options)
            -> Result<VideoToolboxPixelBuffer> {
            auto cylinder = metal_session_.renderDjiEisCpstCylinderRgba16Float(
                rolling_mesh,
                    metadata_.product_schema == "oq102" ? master : slave,
                    metadata_.product_schema == "oq102" ? slave : master, seam_product.metal_seam,
                configuration_.cylinder_width,
                configuration_.cylinder_height, cylinder_cpst,
                cylinder_options);
            if (!cylinder) return cylinder.status();
            return p010_session
                .convertGlobalRotationGpuRgba16FloatToEncoderP010(
                    cylinder.value(), global_rotation,
                    configuration_.output_width,
                    configuration_.output_height, encoder);
        };
        return processGpuFramePipelineUnlocked<
            DjiOq101Main10GpuP010FrameResult>(
                frame_index, slave, master, render_final, lookahead_input);
    }

    Result<Rgba16FloatImage> renderCpuBackEnd(
        const DjiEisDualCameraCpuMesh& rolling_mesh,
        ConstRgba16FloatImageView slave,
        ConstRgba16FloatImageView master,
        ConstImageView seam,
        const DjiPisFlowAiSepCpstPayload& cylinder_cpst,
        const DjiEisGlobalRotation3& global_rotation,
        const DjiEisCpuCylinderOptions& cylinder_options) {
        auto panorama = renderDjiEisCpuCylinderRgba16Float(
            rolling_mesh, slave, master, seam, configuration_.cylinder_width,
            configuration_.cylinder_height, cylinder_cpst, cylinder_options);
        if (!panorama) {
            return panorama.status();
        }
        return renderDjiOsmo360GlobalRotationRgba16Float(
            panorama.value().view(), global_rotation,
            configuration_.output_width, configuration_.output_height);
    }

    Status failInitializationUnlocked(Status status) {
        releaseResourcesUnlocked();
        state_ = DjiOq101Main10StitcherState::initialization_failed;
        return status;
    }

    Status failFrameUnlocked(std::size_t frame_index, Status status) {
        dma_pending_second_.reset();dma_pending_.reset(); // Join inference before exposing failed state.
        geometry_pending_.reset();geometry_pending_index_=0;
        ai_pending_.reset();ai_input_.reset(); // Join before exposing failed state.
        // 只先关闭公开状态，不在仍有局部 product/texture 包装对象存活时销毁
        // Host。它们均在本次调用退栈后析构；随后实例拒绝一切
        // processFrame/processGpuFrame，reset()/析构再按 Host→metadata 顺序
        // 释放资源，因而不会发生错帧续跑。
        state_ = DjiOq101Main10StitcherState::execution_failed;
        return Status::error(
            status.code,
            "第 " + std::to_string(frame_index) + " 帧处理失败: " +
                status.message);
    }

    void releaseResourcesUnlocked() noexcept {
        dma_pending_second_.reset();dma_pending_.reset();dma_ai_worker_.reset();dma_prediction_worker_.reset();
        geometry_pending_.reset();geometry_pending_index_=0;geometry_worker_.reset();
        ai_pending_.reset();ai_input_.reset();ai_worker_.reset();
        // Runtime Host 可能持有 metadata_ 的地址，必须先销毁 Host 再清空副本。
        ai_host_.reset();
        source_ai_.reset();
        high_precision_.reset();
        high_precision_analysis_.reset();
        eis_stabilizer_.reset();
        metal_session_.reset();
        gles_session_.reset();
        resetDjiEisPanoRollingCpuMeshState(rolling_state_);
        metadata_ = {};
        options_ = {};
        configuration_ = {};
        masks_ = {};
        dma_mask_identity_.reset();
        base_cameras_ = {};
        temperature_timelines_ = {};
        temperature_state_ = {};
        temperature_enabled_ = false;
        rolling_rotation_options_ = {};
        mesh_options_ = {};
        rolling_index_options_ = {};
        next_frame_index_ = 0U;
        first_mesh_signature_.reset();
        first_global_matrix_.reset();
        changed_mesh_frames_ = 0U;
        changed_global_frames_ = 0U;
        geometry_prefetch_enabled_ = true;
        dma_resident_images_enabled_ = true;
        dma_model_input_enabled_ = false;
        dma_split_estimation_enabled_ = false;
        dma_compensation_lookahead_enabled_ = false;
    }

    mutable std::mutex mutex_;
    DjiOq101Main10StitcherState state_ =
        DjiOq101Main10StitcherState::uninitialized;
    DjiOq101Main10StitcherOptions options_;
    DjiOq101Main10StitcherConfiguration configuration_;
    DjiVideoMetadata metadata_;
    DjiPanoRectMaskPair masks_;
    std::shared_ptr<const void> dma_mask_identity_;
    DjiEisDualCameraParameters base_cameras_;
    std::array<VideoTemperatureTimeline, 2> temperature_timelines_;
    DjiEisCpuTemperatureState temperature_state_;
    bool temperature_enabled_ = false;
    DjiEisVideoPanoRollingOptions rolling_rotation_options_;
    DjiEisCpuMeshOptions mesh_options_;
    DjiEisPanoRollingIndexOptions rolling_index_options_;
    DjiEisPanoRollingCpuMeshState rolling_state_;
    DjiOq101EisStabilizer eis_stabilizer_;
    DjiPisFlowAiSepHost ai_host_;
    DjiAiOverlapStitcher source_ai_;
    DjiHighPrecisionPipeline high_precision_;
    DjiAiCompensationAnalyzer high_precision_analysis_;
    MetalGpuSession metal_session_;
    GpuComputeSession gles_session_;
    std::size_t next_frame_index_ = 0U;
    std::optional<std::uint64_t> first_mesh_signature_;
    std::optional<std::array<double, 9U>> first_global_matrix_;
    std::size_t changed_mesh_frames_ = 0U;
    std::size_t changed_global_frames_ = 0U;
    bool geometry_prefetch_enabled_ = true;
    bool dma_resident_images_enabled_ = true;
    bool dma_model_input_enabled_ = false;
    bool dma_split_estimation_enabled_ = false;
    bool dma_compensation_lookahead_enabled_ = false;
    // Declared last so pending work joins before any referenced state is destroyed.
    std::unique_ptr<internal::SerialWorker> ai_worker_;
    std::shared_ptr<const DjiOq101Main10GpuInput> ai_input_;
    std::optional<internal::Pending<Result<PreparedAiFrame>>> ai_pending_;
    // Destroy/join all geometry work before any metadata or state it references.
    std::unique_ptr<internal::SerialWorker> geometry_worker_;
    std::size_t geometry_pending_index_ = 0;
    std::optional<internal::Pending<Result<PreparedGeometry>>> geometry_pending_;
    // Pending joins first, then the post worker (which may await prediction),
    // then prediction, all before model/temporal/geometry state is destroyed.
    std::unique_ptr<internal::SerialWorker> dma_prediction_worker_;
    std::unique_ptr<internal::SerialWorker> dma_ai_worker_;
    std::unique_ptr<PreparedDmaAiFrame> dma_pending_;
    std::unique_ptr<PreparedDmaAiFrame> dma_pending_second_;
};

DjiOq101Main10Stitcher::DjiOq101Main10Stitcher()
    : impl_(std::make_unique<Impl>()) {}

DjiOq101Main10Stitcher::~DjiOq101Main10Stitcher() = default;

DjiOq101Main10Stitcher::DjiOq101Main10Stitcher(
    DjiOq101Main10Stitcher&&) noexcept = default;

DjiOq101Main10Stitcher& DjiOq101Main10Stitcher::operator=(
    DjiOq101Main10Stitcher&&) noexcept = default;

Status DjiOq101Main10Stitcher::initialize(
    const DjiVideoMetadata& metadata,
    const DjiOq101Main10StitcherOptions& options) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    return impl_->initialize(metadata, options);
}

Result<DjiOq101DmaBufFrameResult> DjiOq101Main10Stitcher::processDmaBufFrame(
    std::size_t index,const DmaBufImage& slave,const DmaBufImage& master,const DmaBufImage& output) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"Stitcher moved");
    return impl_->processDmaBufFrame(index,slave,master,output);
}

Result<DjiOq101DmaBufFrameResult> DjiOq101Main10Stitcher::processDmaBufFrame(
    std::size_t index,const DmaBufImage& slave,const DmaBufImage& master,const DmaBufImage& output,
    std::shared_ptr<const DjiOq101Main10DmaBufInput> next) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"Stitcher moved");
    return impl_->processDmaBufFrame(index,slave,master,output,std::move(next));
}

Result<DjiOq101DmaBufFrameResult> DjiOq101Main10Stitcher::submitDmaBufFrame(
    std::size_t index,const DmaBufImage& slave,const DmaBufImage& master,const DmaBufImage& output,
    std::shared_ptr<const DjiOq101Main10DmaBufInput> next) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"Stitcher moved");
    return impl_->processDmaBufFrame(index,slave,master,output,std::move(next),true);
}

Result<DjiOq101DmaBufFrameResult> DjiOq101Main10Stitcher::processDmaBufFrame(
    std::size_t index,const DmaBufImage& slave,const DmaBufImage& master,const DmaBufImage& output,
    std::shared_ptr<const DjiOq101Main10DmaBufInput> next,std::shared_ptr<const DjiOq101Main10DmaBufInput> second) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"Stitcher moved");
    return impl_->processDmaBufFrame(index,slave,master,output,std::move(next),false,std::move(second));
}
Result<DjiOq101DmaBufFrameResult> DjiOq101Main10Stitcher::submitDmaBufFrame(
    std::size_t index,const DmaBufImage& slave,const DmaBufImage& master,const DmaBufImage& output,
    std::shared_ptr<const DjiOq101Main10DmaBufInput> next,std::shared_ptr<const DjiOq101Main10DmaBufInput> second) {
    if(!impl_)return Status::error(ErrorCode::invalid_argument,"Stitcher moved");
    return impl_->processDmaBufFrame(index,slave,master,output,std::move(next),true,std::move(second));
}

Result<DjiOq101Main10FrameResult> DjiOq101Main10Stitcher::processFrame(
    std::size_t frame_index,
    ConstRgba16FloatImageView slave,
    ConstRgba16FloatImageView master) {
    if (!impl_) {
        return Status::error(ErrorCode::unsupported,
                             "已移出的 OQ101 Stitcher 未初始化");
    }
    return impl_->processFrame(frame_index, slave, master);
}

Result<DjiOq101Main10GpuFrameResult>
DjiOq101Main10Stitcher::processGpuFrame(
    std::size_t frame_index,
    const MetalRgba16FloatFrame& slave,
    const MetalRgba16FloatFrame& master) {
    if (!impl_) {
        return Status::error(ErrorCode::unsupported,
                             "已移出的 OQ101 Stitcher 未初始化");
    }
    return impl_->processGpuFrame(frame_index, slave, master);
}

Result<DjiOq101Main10GpuP010FrameResult>
DjiOq101Main10Stitcher::processGpuFrameToEncoderP010(
    std::size_t frame_index,
    const MetalRgba16FloatFrame& slave,
    const MetalRgba16FloatFrame& master,
    MetalP010Session& p010_session,
    const VideoToolboxHevcEncoder& encoder) {
    if (!impl_) {
        return Status::error(ErrorCode::unsupported,
                             "已移出的 OQ101 Stitcher 未初始化");
    }
    return impl_->processGpuFrameToEncoderP010(
        frame_index, slave, master, p010_session, encoder);
}

Result<DjiOq101Main10GpuFrameResult>
DjiOq101Main10Stitcher::processGpuFrame(std::size_t index, const MetalRgba16FloatFrame &slave,
                                        const MetalRgba16FloatFrame &master,
                                        std::shared_ptr<const DjiOq101Main10GpuInput> next) {
    if (!impl_)
        return Status::error(ErrorCode::unsupported, "Moved-from stitcher");
    return impl_->processGpuFrame(index, slave, master, std::move(next));
}
Result<DjiOq101Main10GpuP010FrameResult> DjiOq101Main10Stitcher::processGpuFrameToEncoderP010(
    std::size_t index, const MetalRgba16FloatFrame &slave, const MetalRgba16FloatFrame &master,
    MetalP010Session &p010, const VideoToolboxHevcEncoder &encoder,
    std::shared_ptr<const DjiOq101Main10GpuInput> next) {
    if (!impl_)
        return Status::error(ErrorCode::unsupported, "Moved-from stitcher");
    return impl_->processGpuFrameToEncoderP010(index, slave, master, p010, encoder,
                                               std::move(next));
}
void DjiOq101Main10Stitcher::reset() noexcept {
    if (impl_) {
        impl_->reset();
    }
}

DjiOq101Main10StitcherState DjiOq101Main10Stitcher::state() const noexcept {
    return impl_ ? impl_->state()
                 : DjiOq101Main10StitcherState::uninitialized;
}

DjiOq101Main10StitcherConfiguration
DjiOq101Main10Stitcher::configuration() const noexcept {
    return impl_ ? impl_->configuration()
                 : DjiOq101Main10StitcherConfiguration{};
}

std::size_t DjiOq101Main10Stitcher::nextFrameIndex() const noexcept {
    return impl_ ? impl_->nextFrameIndex() : 0U;
}

std::size_t DjiOq101Main10Stitcher::metadataFrameCount() const noexcept {
    return impl_ ? impl_->metadataFrameCount() : 0U;
}

std::size_t DjiOq101Main10Stitcher::rollingMeshChangedCount() const noexcept {
    return impl_ ? impl_->rollingMeshChangedCount() : 0U;
}

std::size_t DjiOq101Main10Stitcher::globalMatrixChangedCount() const noexcept {
    return impl_ ? impl_->globalMatrixChangedCount() : 0U;
}

}  // namespace panostitchkit
