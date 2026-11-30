// SPDX-License-Identifier: LicenseRef-Proprietary

//! 导出管线空时域视频降噪阶段（`Light` 轻度 / `Basic` 标准，1:1 对齐 DJI Studio `FT_DeNoise`）。
//!
//! 在 `Cylinder` / `GlobalRotation` / `DirectReframe` 产出 `RGBA16Float` 后、
//! `K_COLOR_LUT_STAGE`（3D LUT）及 `P010` / `NV12` 编码打包前执行：
//! - Apple 硬件加速路径：[`MetalDenoiseCompute`]（`MetalVideoDenoiser` + `DisOpticalFlow`）；
//! - 跨平台主机回退与单轨全景直通路径：[`HostVideoDenoiser`] / [`HostDenoiseCompute`]。

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;

use pano_camera_dji::{
    AI_MODEL_A_LIGHT_RESOURCES, AI_MODEL_A_RESOURCES, AI_MODEL_B_RESOURCES, AiComputeUnitsHint,
    AiFrameParams, AiPresetBundle, AiTemporalMetaState, BasicFrameParams, BasicPresetBundle,
    CubeLut3D, DenoiseEngineKind, DenoiseLevel, DenoiseMetaInput, LightFrameParams,
    LightPresetBundle, blind_noise_estimation, decode_dinfer_resource, device_version_for_schema,
    fps_bucket_for, is_apple_silicon_nn_denoise_supported, load_external_ai_preset,
    load_external_basic_preset, load_external_light_preset, resolve_ai_params,
    resolve_ai_params_from_bundle, resolve_basic_params, resolve_basic_params_from_bundle,
    resolve_light_params, resolve_light_params_from_bundle, select_ai_compute_units_for_chip,
};
use pano_contracts::{
    BufferSurface, ChannelOrder, Completion, CompletionSignal, CompletionSource, CompletionState,
    ComputeProviding, ComputeRequest, ImageDescriptor, ImageSurface, ResourceAccess,
    ResourceDomainId, ResourceLease, SampleType, WritableLease, capabilities, domains,
    immediate_completion, ycbcr_parameters,
};
use pano_core::{Error, ErrorCode, Result, StageId, domain};
use pano_provider_apple_coreml::{
    CoreMlComputeUnits, CoreMlDataType, CoreMlModel, CoreMlModelRequest, CoreMlResource,
    CoreMlTensor, core_ml_available,
};
use pano_provider_host::parallel_for::parallel_for_rows;
use pano_provider_metal::resource_cache::as_bytes;
use pano_provider_metal::{
    METAL_DOMAIN, MetalAiDenoiseParams, MetalBasicDenoiseParams, MetalCommandBatch,
    MetalContext, MetalDenoiseLutParams, MetalDenoiseOutput, MetalLightDenoiseParams,
    MetalObject, MetalResourceCache, MetalResourcePool, MetalVideoDenoiser, SPATIAL_WARMUP_FRAMES,
};
use pano_recipe_studio::{
    host_compute::P010EncodeKernelParameters,
    oq101_graph::{
        OQ101_CYLINDER_STAGE, OQ101_DIRECT_REFRAME_STAGE, OQ101_GLOBAL_ROTATION_STAGE,
        OQ101_NV12_ENCODE_STAGE, OQ101_P010_ENCODE_STAGE,
    },
};
use pano_runtime::{
    FrameSet, StageBinding, StageGraph, StageInputs, StageOutputs, StageRequirement,
};

use crate::color_lut::K_COLOR_LUT_STAGE;
use crate::dis_flow::DisOpticalFlow;
use crate::machine::Machine;

/// 视频降噪阶段 ID（紧接在 `K_COLOR_LUT_STAGE = 98` 之前）。
pub const K_DENOISE_STAGE: StageId = StageId::new(97);
/// 视频降噪计算 Kernel 名。
pub const K_DENOISE_KERNEL: &str = "studio.denoise";
/// Metal GPU 视频降噪提供者注册名。
pub const K_DENOISE_METAL_PROVIDER: &str = "studio.metal.denoise";
/// 主机 CPU 视频降噪提供者注册名。
pub const K_DENOISE_HOST_PROVIDER: &str = "studio.host.denoise";
/// 单帧参数字节数（小端 `u32` `frame_index`）。
pub const DENOISE_PARAM_BYTES: usize = 4;

fn canonical_schema_str(schema: &str) -> &'static str {
    if schema == "wab530" {
        "wab530"
    } else {
        "oq101"
    }
}

/// 整条片段的逐帧降噪调度表（预加载可选外部 `FT_DeNoise` 传统/AI 超参数表并缓存逐帧 `ISO`/`ADRC`/`FOV`/`eyez`）。
#[derive(Clone, Debug)]
pub struct DenoiseFrameSchedule {
    level: DenoiseLevel,
    product_schema: &'static str,
    fps: f32,
    res_width: u32,
    source_width: u32,
    has_explicit_iso: bool,
    per_frame_iso_adrc: Vec<(Option<f32>, Option<f32>)>,
    per_frame_fov_eyez: Vec<(f32, f32)>,
    default_fov_eyez: (f32, f32),
    external_dir: Option<PathBuf>,
    external_light: Option<LightPresetBundle>,
    external_basic: Option<BasicPresetBundle>,
    external_ai_light: Option<AiPresetBundle>,
    external_ai_basic: Option<AiPresetBundle>,
}

const DEFAULT_MACOS_DJI_FT_DENOISE_DIR: &str =
    "/Applications/DJI Studio.app/Contents/Resources/filter/FT_DeNoise";

impl DenoiseFrameSchedule {
    /// 构建片段级降噪参数调度表。
    #[must_use]
    pub fn new(
        level: DenoiseLevel,
        product_schema: &str,
        fps: f32,
        res_width: u32,
        per_frame_iso_adrc: Vec<(Option<f32>, Option<f32>)>,
        per_frame_fov_eyez: Vec<(f32, f32)>,
        default_fov_eyez: (f32, f32),
        external_ft_denoise_dir: Option<&Path>,
    ) -> Self {
        let schema_static = canonical_schema_str(product_schema);
        let dev_ver = device_version_for_schema(schema_static);
        let bucket = fps_bucket_for(dev_ver, fps, res_width);
        let external_dir = external_ft_denoise_dir.map(Path::to_path_buf);
        let external_light = external_ft_denoise_dir
            .and_then(|dir| load_external_light_preset(dir, dev_ver, bucket));
        let external_basic = external_ft_denoise_dir
            .and_then(|dir| load_external_basic_preset(dir, dev_ver, bucket));
        let external_ai_light =
            external_ft_denoise_dir.and_then(|dir| load_external_ai_preset(dir, DenoiseLevel::Light, dev_ver));
        let external_ai_basic =
            external_ft_denoise_dir.and_then(|dir| load_external_ai_preset(dir, DenoiseLevel::Basic, dev_ver));
        let has_explicit_iso = per_frame_iso_adrc
            .iter()
            .any(|(iso, _)| iso.is_some_and(|v| v >= 1.0));
        Self {
            level,
            product_schema: schema_static,
            fps,
            res_width,
            source_width: res_width,
            has_explicit_iso,
            per_frame_iso_adrc,
            per_frame_fov_eyez,
            default_fov_eyez,
            external_dir,
            external_light,
            external_basic,
            external_ai_light,
            external_ai_basic,
        }
    }

    /// 显式绑定源全景宽度（例如 8K 素材取景直出 4K 时，源宽仍为 `7680` 以对齐 DJI Studio `strong_list`/`weak_list` 判定）。
    #[must_use]
    pub fn with_source_width(mut self, source_width: u32) -> Self {
        if source_width == 0 || source_width == self.source_width {
            return self;
        }
        self.source_width = source_width;
        if let Some(dir) = &self.external_dir {
            let dev_ver = device_version_for_schema(self.product_schema);
            let bucket = fps_bucket_for(dev_ver, self.fps, source_width);
            self.external_light = load_external_light_preset(dir, dev_ver, bucket);
            self.external_basic = load_external_basic_preset(dir, dev_ver, bucket);
        }
        self
    }

    /// 尝试在环境变量、算法资源根或系统默认路径发现可选外部 `FT_DeNoise` 目录。
    #[must_use]
    pub fn discover_external_dir(resource_root: &str) -> Option<PathBuf> {
        if let Some(env_dir) = std::env::var_os("PANO_FT_DENOISE_DIR") {
            let p = PathBuf::from(env_dir);
            if p.is_dir() {
                return Some(p);
            }
        }
        let trimmed = resource_root.trim();
        if !trimmed.is_empty() {
            let root = Path::new(trimmed);
            for rel in [
                "FT_DeNoise",
                "filter/FT_DeNoise",
                "Resources/FT_DeNoise",
                "Resources/filter/FT_DeNoise",
                "Contents/Resources/filter/FT_DeNoise",
            ] {
                let cand = root.join(rel);
                if cand.is_dir() {
                    return Some(cand);
                }
            }
        }
        if cfg!(target_vendor = "apple") {
            let sys = Path::new(DEFAULT_MACOS_DJI_FT_DENOISE_DIR);
            if sys.is_dir() {
                return Some(sys.to_path_buf());
            }
        }
        None
    }

    /// 返回关联外部 `FT_DeNoise/nnres` 模型目录（若存在）。
    #[must_use]
    pub fn nnres_dir(&self) -> Option<PathBuf> {
        let dir = self.external_dir.as_deref()?.join("nnres");
        dir.is_dir().then_some(dir)
    }

    /// 当前激活的降噪档位。
    #[must_use]
    pub const fn level(&self) -> DenoiseLevel {
        self.level
    }

    /// 素材是否携带显式逐帧 `ISO` 元数据（若为 `false` 则启用 `blind_noise_estimation` 盲估回退）。
    #[must_use]
    pub const fn has_explicit_iso(&self) -> bool {
        self.has_explicit_iso
    }

    /// 组装指定帧号的 [`DenoiseMetaInput`]。
    #[must_use]
    pub fn meta_input_for(&self, frame_index: u32, blind_iso: Option<f32>) -> DenoiseMetaInput {
        let idx = frame_index as usize;
        let (opt_iso, opt_adrc) = if self.per_frame_iso_adrc.is_empty() {
            (None, None)
        } else {
            self.per_frame_iso_adrc[idx.min(self.per_frame_iso_adrc.len() - 1)]
        };
        let (fov_deg, eyez) = if self.per_frame_fov_eyez.is_empty() {
            self.default_fov_eyez
        } else {
            self.per_frame_fov_eyez[idx.min(self.per_frame_fov_eyez.len() - 1)]
        };
        let iso = match opt_iso {
            Some(v) if v.is_finite() && v >= 1.0 => v,
            _ if self.has_explicit_iso => 100.0,
            _ => blind_iso.unwrap_or(200.0),
        };
        let adrc_gain = opt_adrc.filter(|v| v.is_finite() && *v >= 1.0).unwrap_or(1.0);
        let _ = self.res_width;
        DenoiseMetaInput {
            product_schema: self.product_schema,
            fps: self.fps,
            res_width: self.source_width,
            iso,
            adrc_gain,
            fov_deg,
            eyez,
            idp_exp: true,
        }
    }

    /// 解算指定帧的 `Light` 传统超参数。
    #[must_use]
    pub fn light_params_for(&self, frame_index: u32, blind_iso: Option<f32>) -> LightFrameParams {
        let meta = self.meta_input_for(frame_index, blind_iso);
        if let Some(bundle) = &self.external_light {
            resolve_light_params_from_bundle(bundle, &meta, frame_index)
        } else {
            resolve_light_params(&meta, frame_index, None)
        }
    }

    /// 解算指定帧的 `Basic` 传统超参数。
    #[must_use]
    pub fn basic_params_for(&self, frame_index: u32, blind_iso: Option<f32>) -> BasicFrameParams {
        let meta = self.meta_input_for(frame_index, blind_iso);
        if let Some(bundle) = &self.external_basic {
            resolve_basic_params_from_bundle(bundle, &meta)
        } else {
            resolve_basic_params(&meta, None)
        }
    }

    /// 解算指定帧的 AI 神经网络超参数（含跨帧 `(prev + curr) / 2` 时域平滑）。
    #[must_use]
    pub fn ai_params_for(
        &self,
        frame_index: u32,
        blind_iso: Option<f32>,
        is_first_frame: bool,
        smooth: &mut AiTemporalMetaState,
    ) -> AiFrameParams {
        let meta = self.meta_input_for(frame_index, blind_iso);
        let is_light = self.level == DenoiseLevel::Light;
        let ext = if is_light {
            self.external_ai_light.as_ref()
        } else {
            self.external_ai_basic.as_ref()
        };
        if let Some(bundle) = ext {
            resolve_ai_params_from_bundle(
                bundle,
                &meta,
                self.source_width,
                self.has_explicit_iso,
                is_first_frame,
                Some(smooth),
            )
        } else {
            resolve_ai_params(
                self.level,
                &meta,
                self.source_width,
                self.has_explicit_iso,
                is_first_frame,
                Some(smooth),
                None,
            )
        }
    }
}

fn to_metal_ai(p: &AiFrameParams, is_light_mode: bool) -> MetalAiDenoiseParams {
    MetalAiDenoiseParams {
        is_light_mode,
        luma_weight: p.luma_weight,
        enhance_ratio: p.enhance_ratio,
        refine_ratio: p.refine_ratio,
        enhance_ff_ratio: p.enhance_ff_ratio,
        refine_ff_ratio: p.refine_ff_ratio,
        hf_ratio: p.hf_ratio,
        clip0_ratio: p.clip0_ratio,
        clip1_ratio: p.clip1_ratio,
        flow_sq_a: p.flow_sq_a,
        flow_sq_b: p.flow_sq_b,
        flow_gate: p.flow_gate,
        flow_th: p.flow_th,
        flow_frac_ratio: p.flow_frac_ratio,
        flow_shrink: p.flow_shrink,
        align_ratio: p.align_ratio,
    }
}

fn to_metal_light(p: &LightFrameParams) -> MetalLightDenoiseParams {
    MetalLightDenoiseParams {
        snr_enable: p.snr_enable,
        tnr_enable: p.tnr_enable,
        spe_scales: p.spe_scales,
        spe_edge_ratio: p.spe_edge_ratio,
        spe_use_tfilter: p.spe_use_tfilter,
        spe_search_length: p.spe_search_length,
        cof_base_lut: p.cof_base_lut,
        cof_base_uv: p.cof_base_uv,
        edge_protection: p.edge_protection,
        edge_protection_uv: p.edge_protection_uv,
        edge_detect_thr_lut: p.edge_detect_thr_lut,
        edge_detect_cof: p.edge_detect_cof,
        mini_sim: p.mini_sim,
        sa_l1_min: p.sa_l1_min,
        sa_l2_min: p.sa_l2_min,
        sa_l1divl2: p.sa_l1divl2,
        p1: p.p1,
        p2: p.p2,
        weight_uv_ratio: p.weight_uv_ratio,
        tpl_r0: p.tpl_r0,
        align_ratio: p.align_ratio,
        md_ratio: p.md_ratio,
        md_kernel: p.md_kernel,
        morph_enable: p.morph_enable,
        tpl_q_y: p.tpl_q_y,
        tpl_weight_2d_min: p.tpl_weight_2d_min,
        tpl_weight_2d_max: p.tpl_weight_2d_max,
        tpl_weight_2d_min_uvratio: p.tpl_weight_2d_min_uvratio,
        tpl_weight_2d_max_uvratio: p.tpl_weight_2d_max_uvratio,
        tpl_weight_3d_min: p.tpl_weight_3d_min,
        tpl_weight_3d_max: p.tpl_weight_3d_max,
        flow_adj_lowluma: p.flow_adj_lowluma,
        flow_adj_highluma: p.flow_adj_highluma,
        flow_adj_grad: p.flow_adj_grad,
        flow_adj_lowu: p.flow_adj_lowu,
        flow_adj_highu: p.flow_adj_highu,
        flow_adj_lowv: p.flow_adj_lowv,
        flow_adj_highv: p.flow_adj_highv,
        flow_adj_maxdir: p.flow_adj_maxdir,
        flow_adj_ratio: p.flow_adj_ratio,
        tpl_ratiox: p.tpl_ratiox,
        tpl_ratioy: p.tpl_ratioy,
    }
}

fn to_metal_basic(p: &BasicFrameParams) -> MetalBasicDenoiseParams {
    MetalBasicDenoiseParams {
        snr_enable: p.snr_enable,
        tnr_enable: p.tnr_enable,
        enable_pre_nlm: p.enable_pre_nlm,
        nlm_search_half: p.nlm_search_half,
        nlm_patch_half: p.nlm_patch_half,
        nlm_min_scale_value: p.nlm_min_scale_value,
        nlm_sig_noise: p.nlm_sig_noise,
        nlm_sig_h: p.nlm_sig_h,
        nlm_std_lut: p.nlm_std_lut,
        nlm_sigma_lut: p.nlm_sigma_lut,
        spe_use_tfilter: p.spe_use_tfilter,
        spe_search_length: p.spe_search_length,
        edge_detect_thr_lut: p.edge_detect_thr_lut,
        edge_detect_cof: p.edge_detect_cof,
        sa_l1_min: p.sa_l1_min,
        sa_l2_min: p.sa_l2_min,
        sa_l1divl2: p.sa_l1divl2,
        scale_weight_4x: p.scale_weight_4x,
        scale_weight_uv_4x: p.scale_weight_uv_4x,
        scale_weight_1x: p.scale_weight_1x,
        scale_weight_uv_1x: p.scale_weight_uv_1x,
        edge_protection: p.edge_protection,
        edge_protection_uv: p.edge_protection_uv,
        mini_sim: p.mini_sim,
        p1: p.p1,
        p2: p.p2,
        weight_uv_ratio: p.weight_uv_ratio,
        scale_weight_t: p.scale_weight_t,
        scale_weight_uv_t: p.scale_weight_uv_t,
        edge_protection_t: p.edge_protection_t,
        edge_protection_uv_t: p.edge_protection_uv_t,
        mini_sim_t: p.mini_sim_t,
        p1_t: p.p1_t,
        p2_t: p.p2_t,
        weight_uv_ratio_t: p.weight_uv_ratio_t,
        tpl_r0: p.tpl_r0,
        tpl_q_y: p.tpl_q_y,
        tpl_q_uv: p.tpl_q_uv,
        tpl_weight_2d_min: p.tpl_weight_2d_min,
        tpl_weight_2d_max: p.tpl_weight_2d_max,
        tpl_weight_2d_min_uvratio: p.tpl_weight_2d_min_uvratio,
        tpl_weight_2d_max_uvratio: p.tpl_weight_2d_max_uvratio,
        tpl_weight_3d_min: p.tpl_weight_3d_min,
        tpl_weight_3d_max: p.tpl_weight_3d_max,
        flow_adj_lowluma: p.flow_adj_lowluma,
        flow_adj_highluma: p.flow_adj_highluma,
        flow_adj_grad: p.flow_adj_grad,
        flow_adj_lowu: p.flow_adj_lowu,
        flow_adj_highu: p.flow_adj_highu,
        flow_adj_lowv: p.flow_adj_lowv,
        flow_adj_highv: p.flow_adj_highv,
        flow_adj_maxdir: p.flow_adj_maxdir,
        flow_adj_ratio: p.flow_adj_ratio,
        tpl_ratiox: p.tpl_ratiox,
        tpl_ratioy: p.tpl_ratioy,
    }
}

fn is_rgba16f(desc: &ImageDescriptor) -> bool {
    desc.sample == SampleType::Float16
        && desc.channels == ChannelOrder::Rgba
        && desc.bits_per_sample == 16
}

fn is_yuv420_semi_planar(desc: &ImageDescriptor) -> bool {
    desc.channels == ChannelOrder::Yuv420SemiPlanar
        && ((desc.sample == SampleType::Unorm16 && desc.bits_per_sample == 10)
            || (desc.sample == SampleType::Unorm8 && desc.bits_per_sample == 8))
}

struct AiCoreMlSession {
    model_a: CoreMlModel,
    model_b: CoreMlModel,
    smooth_state: AiTemporalMetaState,
    ai_seq_frame: u32,
    last_dims: (usize, usize),
}

fn force_traditional_denoise() -> bool {
    std::env::var_os("PANO_DENOISE_FORCE_TRADITIONAL")
        .is_some_and(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
}

fn open_ai_coreml_model(
    dir: &Path,
    package_name: &str,
    pinned: &[(&str, &str)],
    inputs: &[CoreMlTensor],
    outputs: &[CoreMlTensor],
    units: CoreMlComputeUnits,
) -> Result<CoreMlModel> {
    let dir_str = std::fs::canonicalize(dir).map_or_else(
        |_| dir.to_string_lossy().into_owned(),
        |p| p.to_string_lossy().into_owned(),
    );
    let exact_resources: Vec<CoreMlResource> = pinned
        .iter()
        .map(|&(rel, sha)| CoreMlResource {
            path: rel.to_owned(),
            sha256: sha.to_owned(),
        })
        .collect();
    let req_exact = CoreMlModelRequest {
        directory: dir_str.clone(),
        package_name: package_name.to_owned(),
        resources: exact_resources,
        inputs: inputs.to_vec(),
        outputs: outputs.to_vec(),
        units,
    };
    if let Ok(m) = CoreMlModel::open(&req_exact, &decode_dinfer_resource) {
        return Ok(m);
    }

    // 兼容未来新版 DJI Studio 更新 `.mlmodelc` 权重：仍走 dinfer 解密但跳过旧版本固定哈希。
    let relaxed_resources: Vec<CoreMlResource> = pinned
        .iter()
        .map(|&(rel, _)| CoreMlResource {
            path: rel.to_owned(),
            sha256: String::new(),
        })
        .collect();
    let req_relaxed = CoreMlModelRequest {
        directory: dir_str,
        package_name: package_name.to_owned(),
        resources: relaxed_resources,
        inputs: inputs.to_vec(),
        outputs: outputs.to_vec(),
        units,
    };
    if let Ok(m) = CoreMlModel::open(&req_relaxed, &decode_dinfer_resource) {
        return Ok(m);
    }

    // 若用户直接提供未加密的标准 `.mlmodelc` 目录，按编译目录直接打开。
    CoreMlModel::open_compiled_dir(dir, inputs, outputs, units)
}

fn try_open_ai_session(
    nnres_dir: &Path,
    level: DenoiseLevel,
    chip_brand: &str,
) -> Option<AiCoreMlSession> {
    if level == DenoiseLevel::Off
        || force_traditional_denoise()
        || !core_ml_available()
        || !is_apple_silicon_nn_denoise_supported(chip_brand, 13)
    {
        return None;
    }

    let units = match select_ai_compute_units_for_chip(chip_brand) {
        AiComputeUnitsHint::CpuAndNeuralEngine => CoreMlComputeUnits::CpuAndNeuralEngine,
        AiComputeUnitsHint::All => CoreMlComputeUnits::All,
    };

    let (model_a_dir, model_a_pkg, model_a_res, ml_h, ml_w) = if level == DenoiseLevel::Light {
        (
            nnres_dir.join("model_a_light.mlmodelc"),
            "ai_denoise_model_a_light.mlmodelc",
            &AI_MODEL_A_LIGHT_RESOURCES[..],
            216usize,
            384usize,
        )
    } else {
        (
            nnres_dir.join("model_a.mlmodelc"),
            "ai_denoise_model_a.mlmodelc",
            &AI_MODEL_A_RESOURCES[..],
            328usize,
            576usize,
        )
    };
    let model_b_dir = nnres_dir.join("model_b.mlmodelc");
    if !model_a_dir.is_dir() || !model_b_dir.is_dir() {
        return None;
    }

    let a_inputs = vec![
        CoreMlTensor {
            name: "current".to_owned(),
            shape: vec![1, 12, ml_h, ml_w],
            data_type: CoreMlDataType::Float16,
            trusted_finite: true,
        },
        CoreMlTensor {
            name: "prev".to_owned(),
            shape: vec![1, 12, ml_h, ml_w],
            data_type: CoreMlDataType::Float16,
            trusted_finite: true,
        },
        CoreMlTensor {
            name: "alpha1".to_owned(),
            shape: vec![1, 1, ml_h, ml_w],
            data_type: CoreMlDataType::Float16,
            trusted_finite: true,
        },
    ];
    let a_outputs = vec![
        CoreMlTensor {
            name: "fusion_out".to_owned(),
            shape: vec![1, 12, ml_h, ml_w],
            data_type: CoreMlDataType::Float16,
            trusted_finite: false,
        },
        CoreMlTensor {
            name: "gamma".to_owned(),
            shape: vec![1, 1, ml_h, ml_w],
            data_type: CoreMlDataType::Float16,
            trusted_finite: false,
        },
    ];
    let b_inputs = vec![
        CoreMlTensor {
            name: "fusion_in".to_owned(),
            shape: vec![1, 12, 328, 576],
            data_type: CoreMlDataType::Float16,
            trusted_finite: true,
        },
        CoreMlTensor {
            name: "alpha2".to_owned(),
            shape: vec![1],
            data_type: CoreMlDataType::Float16,
            trusted_finite: true,
        },
    ];
    let b_outputs = vec![CoreMlTensor {
        name: "denoise_out".to_owned(),
        shape: vec![1, 12, 328, 576],
        data_type: CoreMlDataType::Float16,
        trusted_finite: false,
    }];

    let model_a =
        open_ai_coreml_model(&model_a_dir, model_a_pkg, model_a_res, &a_inputs, &a_outputs, units)
            .ok()?;
    let model_b = open_ai_coreml_model(
        &model_b_dir,
        "ai_denoise_model_b.mlmodelc",
        &AI_MODEL_B_RESOURCES,
        &b_inputs,
        &b_outputs,
        units,
    )
    .ok()?;

    Some(AiCoreMlSession {
        model_a,
        model_b,
        smooth_state: AiTemporalMetaState::new(),
        ai_seq_frame: 0,
        last_dims: (0, 0),
    })
}

struct FusedLutState {
    params: MetalDenoiseLutParams,
    _cache: MetalResourceCache,
    buffer: MetalObject,
}

// SAFETY: `buffer` 由同一结构体的 `_cache` 独占持有并保活，且仅作为只读常量表绑定进同一 `MetalContext`。
unsafe impl Send for FusedLutState {}
// SAFETY: 同上，只读 `MTLBuffer` 跨线程并发绑定安全。
unsafe impl Sync for FusedLutState {}

fn build_fused_lut_state(ctx: &MetalContext, lut: &CubeLut3D) -> Result<Arc<FusedLutState>> {
    if lut.size < 2 || lut.table.len() != lut.size * lut.size * lut.size {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "融合降噪的 3D LUT 尺寸与表项数量不匹配",
        ));
    }
    let mut flat = Vec::with_capacity(lut.table.len() * 4);
    for &[r, g, b] in &lut.table {
        flat.push(r);
        flat.push(g);
        flat.push(b);
        flat.push(0.0_f32);
    }
    let mut cache = MetalResourceCache::new(ctx);
    let raw_bytes = as_bytes(&flat);
    cache.upload_buffer("dn.fused_lut_3d", raw_bytes)?;
    let buffer = cache.buffer("dn.fused_lut_3d", raw_bytes.len())?.buffer;

    let span_r = (lut.domain_max[0] - lut.domain_min[0]).max(1.0e-12);
    let span_g = (lut.domain_max[1] - lut.domain_min[1]).max(1.0e-12);
    let span_b = (lut.domain_max[2] - lut.domain_min[2]).max(1.0e-12);
    let params = MetalDenoiseLutParams {
        domain_min: [
            lut.domain_min[0],
            lut.domain_min[1],
            lut.domain_min[2],
            (lut.size - 1) as f32,
        ],
        inv_domain_span: [1.0 / span_r, 1.0 / span_g, 1.0 / span_b, 0.0],
        lut_info: [lut.size as u32, u32::from(lut.tetrahedral), 0, 0],
    };
    Ok(Arc::new(FusedLutState {
        params,
        _cache: cache,
        buffer,
    }))
}

struct AiPostWaitJob {
    batch: Arc<MetalCommandBatch>,
    done: Option<Arc<CompletionSource>>,
}

impl Drop for AiPostWaitJob {
    fn drop(&mut self) {
        if let Some(done) = self.done.take() {
            if done.state() == CompletionState::Pending {
                done.signal_failed(Error::new(
                    domain::PLATFORM,
                    ErrorCode::Cancelled,
                    "AI 降噪后处理等待线程在完成前退出",
                ));
            }
        }
    }
}

struct AiDenoiseJob {
    src_img: ImageSurface,
    out_lease: ResourceLease,
    output_desc: ImageDescriptor,
    frame_index: u32,
    done: Option<Arc<CompletionSource>>,
}

impl Drop for AiDenoiseJob {
    fn drop(&mut self) {
        if let Some(done) = self.done.take() {
            if done.state() == CompletionState::Pending {
                done.signal_failed(Error::new(
                    domain::PLATFORM,
                    ErrorCode::Cancelled,
                    "AI 降噪工作线程在完成前退出",
                ));
            }
        }
    }
}

struct AiDenoisePipeline {
    sender: Option<SyncSender<AiDenoiseJob>>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for AiDenoisePipeline {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn spawn_ai_denoise_pipeline(
    mut denoiser: MetalVideoDenoiser,
    mut ai: AiCoreMlSession,
    pool: Arc<MetalResourcePool>,
    schedule: Arc<DenoiseFrameSchedule>,
    fused_lut: Option<Arc<FusedLutState>>,
) -> std::result::Result<AiDenoisePipeline, MetalVideoDenoiser> {
    let (post_tx, post_rx) = sync_channel::<AiPostWaitJob>(2);
    let Ok(wait_worker) = std::thread::Builder::new()
        .name("pano-metal-ai-denoise-wait".to_owned())
        .spawn(move || {
            for mut post_job in post_rx {
                let res = post_job.batch.completion().wait();
                if let Some(done) = post_job.done.take() {
                    match res {
                        Ok(()) => done.signal_ready(),
                        Err(err) => done.signal_failed(err),
                    }
                }
            }
        })
    else {
        return Err(denoiser);
    };

    let (tx, rx) = sync_channel::<AiDenoiseJob>(1);
    let worker_ctx = denoiser.context().clone();
    let Ok(worker) = std::thread::Builder::new()
        .name("pano-metal-ai-denoise".to_owned())
        .spawn(move || {
            let mut cached_blind_iso: Option<f32> = None;
            let level = schedule.level();

            for mut job in rx {
                let run_res = (|| -> Result<Arc<MetalCommandBatch>> {
                    let src_tex = pool.texture_for(job.src_img.lease().descriptor(), 0)?;
                    let dst_output = if is_yuv420_semi_planar(&job.output_desc) {
                        let luma = pool.texture_for(job.out_lease.descriptor(), 0)?;
                        let chroma = pool.texture_for(job.out_lease.descriptor(), 1)?;
                        let params =
                            ycbcr_parameters(job.output_desc.color, job.output_desc.bits_per_sample);
                        let lut = fused_lut.as_ref().map(|f| (f.params, f.buffer));
                        MetalDenoiseOutput::Yuv420SemiPlanar {
                            luma,
                            chroma,
                            params,
                            lut,
                        }
                    } else {
                        let dst_tex = pool.texture_for(job.out_lease.descriptor(), 0)?;
                        MetalDenoiseOutput::Rgba16Float(dst_tex)
                    };

                    let width = job.output_desc.width as usize;
                    let height = job.output_desc.height as usize;

                    let need_blind_probe = !schedule.has_explicit_iso()
                        && (cached_blind_iso.is_none() || job.frame_index % 30 == 0);
                    if need_blind_probe {
                        if pool.batch_for(job.src_img.lease().descriptor()).is_none() {
                            job.src_img.ready().wait()?;
                        }
                        // SAFETY: `src_tex` 由 `job.src_img` 租约保活，上游批次已先提交进同一串行 `MTLCommandQueue`。
                        let (q4, qw, qh) =
                            unsafe { denoiser.extract_quarter_luma_u8(src_tex, width, height)? };
                        cached_blind_iso = Some(blind_noise_estimation(&q4, qw, qh));
                    } else if pool.batch_for(job.src_img.lease().descriptor()).is_none() {
                        job.src_img.ready().wait()?;
                    }

                    if width.min(height) >= 720 && ai.last_dims != (width, height) {
                        ai.smooth_state.reset();
                        ai.ai_seq_frame = 0;
                        ai.last_dims = (width, height);
                    }
                    let is_first = ai.ai_seq_frame == 0 || width.min(height) < 720;
                    let ai_p = to_metal_ai(
                        &schedule.ai_params_for(
                            job.frame_index,
                            cached_blind_iso,
                            is_first,
                            &mut ai.smooth_state,
                        ),
                        level == DenoiseLevel::Light,
                    );
                    if width.min(height) >= 720 {
                        ai.ai_seq_frame = ai.ai_seq_frame.saturating_add(1);
                    }

                    let fresh = MetalCommandBatch::create(
                        denoiser.context(),
                        Some("Metal AI video denoise"),
                    )?;
                    let model_a = &ai.model_a;
                    let model_b = &ai.model_b;
                    fresh.append(
                        |post_cmd| {
                            // SAFETY: `post_cmd` 存活未提交；`src_tex` 与上一帧后处理已按队列 FIFO 在前。
                            unsafe {
                                denoiser.run_ai_frame(
                                    post_cmd,
                                    src_tex,
                                    dst_output,
                                    width,
                                    height,
                                    &ai_p,
                                    |curr, prev, a1, fus, gam| {
                                        model_a.predict_f16(&[curr, prev, a1], &mut [fus, gam])
                                    },
                                    |fus_in, a2, den_out| {
                                        model_b.predict_f16(&[fus_in, a2], &mut [den_out])
                                    },
                                )
                            }
                        },
                        false,
                    )?;
                    fresh.hold(job.src_img.lease().clone());
                    fresh.hold(job.out_lease.clone());
                    fresh.commit();
                    Ok(fresh)
                })();

                match run_res {
                    Ok(fresh) => {
                        let done = job.done.take();
                        if let Err(unsent) = post_tx.send(AiPostWaitJob { batch: fresh, done }) {
                            let mut pj = unsent.0;
                            let res = pj.batch.completion().wait();
                            if let Some(d) = pj.done.take() {
                                match res {
                                    Ok(()) => d.signal_ready(),
                                    Err(err) => d.signal_failed(err),
                                }
                            }
                        }
                    }
                    Err(err) => {
                        if let Some(done) = job.done.take() {
                            done.signal_failed(err);
                        }
                    }
                }
            }

            drop(post_tx);
            let _ = wait_worker.join();
        })
    else {
        return MetalVideoDenoiser::new(&worker_ctx).map_or_else(
            |_| Err(MetalVideoDenoiser::new(&MetalContext::default()).unwrap_or_else(|_| loop {})),
            Err,
        );
    };

    Ok(AiDenoisePipeline {
        sender: Some(tx),
        worker: Some(worker),
    })
}

struct MetalDenoiseInner {
    denoiser: MetalVideoDenoiser,
    cached_blind_iso: Option<f32>,
    /// 强持有在途 `MetalCommandBatch`（避免离开 `submit` 时 `Drop` 触发同步 `commit_and_wait`），
    /// 同时保证跨帧时域历史纹理按严格 FIFO 顺序进入同一 `MTLCommandQueue`。
    active_batches: VecDeque<Arc<MetalCommandBatch>>,
}

/// Apple Metal 资源域的视频降噪计算提供者（自动优先启用异步流水线 `CoreML`+Metal AI 神经降噪，无缝回退传统 Metal 空时域降噪）。
pub struct MetalDenoiseCompute {
    pool: Arc<MetalResourcePool>,
    schedule: Arc<DenoiseFrameSchedule>,
    engine_kind: DenoiseEngineKind,
    fused_lut: Option<Arc<FusedLutState>>,
    ai_pipeline: Option<AiDenoisePipeline>,
    inner: Mutex<Option<MetalDenoiseInner>>,
}

impl MetalDenoiseCompute {
    /// 构造 Metal 视频降噪计算提供者（自动在 Apple Silicon + `nnres` 可用时激活 AI 神经网络引擎）。
    #[must_use]
    pub fn new(
        denoiser: MetalVideoDenoiser,
        pool: Arc<MetalResourcePool>,
        schedule: Arc<DenoiseFrameSchedule>,
    ) -> Self {
        Self::with_fused_lut_state(denoiser, pool, schedule, None)
    }

    /// 构造带可选同 Pass 3D LUT 融合的 Metal 视频降噪计算提供者。
    ///
    /// # Errors
    ///
    /// 3D LUT 尺寸不合法或 GPU 缓冲分配失败时返回错误。
    pub fn new_with_lut(
        denoiser: MetalVideoDenoiser,
        pool: Arc<MetalResourcePool>,
        schedule: Arc<DenoiseFrameSchedule>,
        lut: Option<&CubeLut3D>,
    ) -> Result<Self> {
        let fused_lut = match lut {
            Some(l) => Some(build_fused_lut_state(denoiser.context(), l)?),
            None => None,
        };
        Ok(Self::with_fused_lut_state(
            denoiser, pool, schedule, fused_lut,
        ))
    }

    fn with_fused_lut_state(
        denoiser: MetalVideoDenoiser,
        pool: Arc<MetalResourcePool>,
        schedule: Arc<DenoiseFrameSchedule>,
        fused_lut: Option<Arc<FusedLutState>>,
    ) -> Self {
        let chip_brand = denoiser.context().device_name();
        let ai_session = schedule
            .nnres_dir()
            .and_then(|nnres| try_open_ai_session(&nnres, schedule.level(), &chip_brand));
        let denoiser = match ai_session {
            Some(ai) => match spawn_ai_denoise_pipeline(
                denoiser,
                ai,
                Arc::clone(&pool),
                Arc::clone(&schedule),
                fused_lut.clone(),
            ) {
                Ok(ai_pipeline) => {
                    return Self {
                        pool,
                        schedule,
                        engine_kind: DenoiseEngineKind::AiNn,
                        fused_lut,
                        ai_pipeline: Some(ai_pipeline),
                        inner: Mutex::new(None),
                    };
                }
                Err(dn) => dn,
            },
            None => denoiser,
        };
        Self {
            pool,
            schedule,
            engine_kind: DenoiseEngineKind::Traditional,
            fused_lut,
            ai_pipeline: None,
            inner: Mutex::new(Some(MetalDenoiseInner {
                denoiser,
                cached_blind_iso: None,
                active_batches: VecDeque::new(),
            })),
        }
    }

    /// 返回当前实际激活的降噪引擎类型。
    #[must_use]
    pub const fn engine_kind(&self) -> DenoiseEngineKind {
        self.engine_kind
    }
}

impl ComputeProviding for MetalDenoiseCompute {
    fn supports(&self, request: &ComputeRequest) -> bool {
        request.kernel == K_DENOISE_KERNEL
            && request.image_input_count == 1
            && request.buffer_input_count == 0
            && request.output_count == 1
            && request.parameter_bytes == DENOISE_PARAM_BYTES
            && (is_rgba16f(&request.output) || is_yuv420_semi_planar(&request.output))
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request)
            || images.len() != 1
            || !buffers.is_empty()
            || parameters.len() != DENOISE_PARAM_BYTES
            || outputs.len() != 1
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "Metal 降噪阶段输入或参数形状不匹配",
            ));
        }
        let src_img = &images[0];
        let out_lease = &mut outputs[0];
        if !src_img.valid()
            || !is_rgba16f(src_img.descriptor())
            || src_img.domain() != METAL_DOMAIN
            || out_lease.descriptor().domain != METAL_DOMAIN
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "Metal 降噪阶段输入或输出表面格式/资源域不兼容",
            ));
        }

        let frame_index = u32::from_le_bytes([
            parameters[0],
            parameters[1],
            parameters[2],
            parameters[3],
        ]);

        // ---- 异步流水线 AI 神经网络降噪分支（主拼接线程 0 阻塞，ANE/GPU 多级重叠）----
        if let Some(ai_pipe) = &self.ai_pipeline {
            // 先在主线程按严格帧序提交上游拼接批次到同一串行 `MTLCommandQueue`，
            // 确保后台工作线程编码的 `pre_cmd` 在 GPU 上严格读取已完成的当前帧像素。
            if let Some(incoming) = self.pool.batch_for(src_img.lease().descriptor()) {
                incoming.commit();
            }
            let sender = ai_pipe.sender.as_ref().ok_or_else(|| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::DeviceLost,
                    "AI 降噪流水线通道已关闭",
                )
            })?;
            let done = Arc::new(CompletionSource::new());
            let completion =
                Completion::new(Arc::clone(&done) as Arc<dyn CompletionSignal>);
            let published = core::mem::take(out_lease).publish(completion)?;
            sender
                .send(AiDenoiseJob {
                    src_img: src_img.clone(),
                    out_lease: published.clone(),
                    output_desc: request.output,
                    frame_index,
                    done: Some(done),
                })
                .map_err(|_| {
                    Error::new(
                        domain::PLATFORM,
                        ErrorCode::DeviceLost,
                        "AI 降噪后台工作线程已终止",
                    )
                })?;
            return Ok(vec![published]);
        }

        // ---- 传统空时域降噪分支（Metal Light / Basic，含 `< 720p` 直通对齐）----
        let src_tex = self.pool.texture_for(src_img.lease().descriptor(), 0)?;
        let dst_output = if is_yuv420_semi_planar(&request.output) {
            let luma = self.pool.texture_for(out_lease.descriptor(), 0)?;
            let chroma = self.pool.texture_for(out_lease.descriptor(), 1)?;
            let params = ycbcr_parameters(request.output.color, request.output.bits_per_sample);
            let lut = self.fused_lut.as_ref().map(|f| (f.params, f.buffer));
            MetalDenoiseOutput::Yuv420SemiPlanar {
                luma,
                chroma,
                params,
                lut,
            }
        } else {
            let dst_tex = self.pool.texture_for(out_lease.descriptor(), 0)?;
            MetalDenoiseOutput::Rgba16Float(dst_tex)
        };
        let width = request.output.width as usize;
        let height = request.output.height as usize;

        let mut opt_guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let guard = opt_guard.as_mut().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "传统 Metal 降噪状态未初始化",
            )
        })?;
        let need_blind_probe = !self.schedule.has_explicit_iso()
            && (guard.cached_blind_iso.is_none() || frame_index % 30 == 0);

        if need_blind_probe {
            src_img.ready().wait()?;
            if let Some(batch) = self.pool.batch_for(src_img.lease().descriptor()) {
                batch.finish()?;
            }
            // SAFETY: `src_tex` 由 `src_img` 租约保活，尺寸为 `width × height`。
            let (q4, qw, qh) =
                unsafe { guard.denoiser.extract_quarter_luma_u8(src_tex, width, height)? };
            guard.cached_blind_iso = Some(blind_noise_estimation(&q4, qw, qh));
        }

        let blind_iso = guard.cached_blind_iso;
        let level = self.schedule.level();

        while let Some(front) = guard.active_batches.front() {
            if front.completion().state() != CompletionState::Pending {
                guard.active_batches.pop_front();
            } else {
                break;
            }
        }
        if let Some(prev) = guard.active_batches.back() {
            prev.commit();
        }
        if guard.active_batches.len() >= 4 {
            guard.active_batches.pop_front();
        }

        let bypass_small = width.min(height) < 720;
        let light_params = (!bypass_small && level == DenoiseLevel::Light)
            .then(|| to_metal_light(&self.schedule.light_params_for(frame_index, blind_iso)));
        let basic_params = (!bypass_small && level == DenoiseLevel::Basic)
            .then(|| to_metal_basic(&self.schedule.basic_params_for(frame_index, blind_iso)));

        let encode_into = |denoiser: &mut MetalVideoDenoiser,
                           cmd: pano_provider_metal::MetalObject| {
            if bypass_small {
                let passthrough_lp = MetalLightDenoiseParams {
                    snr_enable: false,
                    tnr_enable: false,
                    spe_scales: 8,
                    spe_edge_ratio: 2,
                    spe_use_tfilter: false,
                    spe_search_length: 2,
                    cof_base_lut: [0.0; 9],
                    cof_base_uv: 0.0,
                    edge_protection: 0.0,
                    edge_protection_uv: 0.0,
                    edge_detect_thr_lut: [0.0; 9],
                    edge_detect_cof: 0.0,
                    mini_sim: 0.0,
                    sa_l1_min: 0.0,
                    sa_l2_min: 0.0,
                    sa_l1divl2: 0.0,
                    p1: 0.0,
                    p2: 0.0,
                    weight_uv_ratio: 0.0,
                    tpl_r0: 1.0,
                    align_ratio: 8,
                    md_ratio: 4,
                    md_kernel: 1,
                    morph_enable: false,
                    tpl_q_y: [0.0; 9],
                    tpl_weight_2d_min: [0.0; 9],
                    tpl_weight_2d_max: [0.0; 9],
                    tpl_weight_2d_min_uvratio: 1.0,
                    tpl_weight_2d_max_uvratio: 1.0,
                    tpl_weight_3d_min: [0.0; 9],
                    tpl_weight_3d_max: [0.0; 9],
                    flow_adj_lowluma: 0.0,
                    flow_adj_highluma: 0.0,
                    flow_adj_grad: 0.0,
                    flow_adj_lowu: 0.0,
                    flow_adj_highu: 0.0,
                    flow_adj_lowv: 0.0,
                    flow_adj_highv: 0.0,
                    flow_adj_maxdir: 0.0,
                    flow_adj_ratio: 1.0,
                    tpl_ratiox: [1.0; 4],
                    tpl_ratioy: [1.0; 4],
                };
                // SAFETY: `cmd` 存活未提交，`snr_enable = tnr_enable = false` 仅执行拷贝或 YUV 打包且不写时域历史。
                unsafe {
                    denoiser.encode_light_into_cmd(
                        cmd,
                        src_tex,
                        dst_output,
                        width,
                        height,
                        &passthrough_lp,
                    )
                }
            } else if let Some(lp) = light_params.as_ref() {
                // SAFETY: `cmd` 存活未提交，`src_tex` 与 `dst_output` 纹理互不相同且存活。
                unsafe {
                    denoiser.encode_light_into_cmd(cmd, src_tex, dst_output, width, height, lp)
                }
            } else if let Some(bp) = basic_params.as_ref() {
                // SAFETY: `cmd` 存活未提交，`src_tex` 与 `dst_output` 纹理互不相同且存活。
                unsafe {
                    denoiser.encode_basic_into_cmd(cmd, src_tex, dst_output, width, height, bp)
                }
            } else {
                Ok(())
            }
        };

        let mut attached_batch: Option<Arc<MetalCommandBatch>> = None;
        if let Some(incoming) = self.pool.batch_for(src_img.lease().descriptor()) {
            let denoiser = &mut guard.denoiser;
            let appended = incoming.append(|cmd| encode_into(denoiser, cmd), false)?;
            if appended {
                incoming.hold(src_img.lease().clone());
                attached_batch = Some(incoming);
            }
        }

        let batch = if let Some(batch) = attached_batch {
            batch
        } else {
            src_img.ready().wait()?;
            let fresh = MetalCommandBatch::create(
                guard.denoiser.context(),
                Some("Metal video denoise"),
            )?;
            let denoiser = &mut guard.denoiser;
            fresh.append(|cmd| encode_into(denoiser, cmd), false)?;
            fresh.hold(src_img.lease().clone());
            fresh
        };

        self.pool.attach_batch(out_lease.descriptor(), &batch)?;
        let published = core::mem::take(out_lease).publish(batch.completion())?;
        batch.hold(published.clone());
        guard.active_batches.push_back(batch);
        drop(opt_guard);

        Ok(vec![published])
    }
}

// ============================================================================
// Portable Multi-Threaded CPU Denoiser (`HostVideoDenoiser` & `HostDenoiseCompute`)
// ============================================================================

#[inline]
fn eval_lut9_255(lut: &[f32; 9], val255: f32) -> f32 {
    let v = val255.clamp(0.0, 255.0);
    let idx0 = ((v as i32) / 32).clamp(0, 8) as usize;
    let idx1 = (idx0 + 1).min(8);
    let frac = (v - (idx0 * 32) as f32) * (1.0 / 32.0);
    lut[idx0] + (lut[idx1] - lut[idx0]) * frac
}

#[inline]
fn eval_lut9_01(lut: &[f32; 9], val01: f32) -> f32 {
    eval_lut9_255(lut, val01.clamp(0.0, 1.0) * 255.0)
}

#[inline]
fn eval_motion_gain(ratio: f32, rx: &[f32; 4], ry: &[f32; 4]) -> f32 {
    if ratio >= rx[0] {
        ry[0]
    } else if ratio >= rx[1] {
        let span = (rx[0] - rx[1]).max(1.0e-5);
        ry[1] + (ry[0] - ry[1]) * ((ratio - rx[1]) / span)
    } else if ratio >= rx[2] {
        let span = (rx[1] - rx[2]).max(1.0e-5);
        ry[2] + (ry[1] - ry[2]) * ((ratio - rx[2]) / span)
    } else if ratio >= rx[3] {
        let span = (rx[2] - rx[3]).max(1.0e-5);
        ry[3] + (ry[2] - ry[3]) * ((ratio - rx[3]) / span)
    } else {
        1.0
    }
}

#[inline]
fn sample_rgb_bilinear(img: &[[f32; 3]], w: usize, h: usize, u01: f32, v01: f32) -> [f32; 3] {
    let fx = (u01.clamp(0.0, 1.0) * (w as f32) - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v01.clamp(0.0, 1.0) * (h as f32) - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - (x0 as f32);
    let ty = fy - (y0 as f32);
    let p00 = img[y0 * w + x0];
    let p10 = img[y0 * w + x1];
    let p01 = img[y1 * w + x0];
    let p11 = img[y1 * w + x1];
    [
        (p00[0] + (p10[0] - p00[0]) * tx) * (1.0 - ty)
            + (p01[0] + (p11[0] - p01[0]) * tx) * ty,
        (p00[1] + (p10[1] - p00[1]) * tx) * (1.0 - ty)
            + (p01[1] + (p11[1] - p01[1]) * tx) * ty,
        (p00[2] + (p10[2] - p00[2]) * tx) * (1.0 - ty)
            + (p01[2] + (p11[2] - p01[2]) * tx) * ty,
    ]
}

#[inline]
fn sample_f32_bilinear(img: &[f32], w: usize, h: usize, u01: f32, v01: f32) -> f32 {
    let fx = (u01.clamp(0.0, 1.0) * (w as f32) - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v01.clamp(0.0, 1.0) * (h as f32) - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - (x0 as f32);
    let ty = fy - (y0 as f32);
    let p00 = img[y0 * w + x0];
    let p10 = img[y0 * w + x1];
    let p01 = img[y1 * w + x0];
    let p11 = img[y1 * w + x1];
    (p00 + (p10 - p00) * tx) * (1.0 - ty) + (p01 + (p11 - p01) * tx) * ty
}

#[inline]
fn sample_flow_bilinear(flow: &[f32], w: usize, h: usize, u01: f32, v01: f32) -> [f32; 2] {
    let fx = (u01.clamp(0.0, 1.0) * (w as f32) - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v01.clamp(0.0, 1.0) * (h as f32) - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - (x0 as f32);
    let ty = fy - (y0 as f32);
    let i00 = (y0 * w + x0) * 2;
    let i10 = (y0 * w + x1) * 2;
    let i01 = (y1 * w + x0) * 2;
    let i11 = (y1 * w + x1) * 2;
    [
        (flow[i00] + (flow[i10] - flow[i00]) * tx) * (1.0 - ty)
            + (flow[i01] + (flow[i11] - flow[i01]) * tx) * ty,
        (flow[i00 + 1] + (flow[i10 + 1] - flow[i00 + 1]) * tx) * (1.0 - ty)
            + (flow[i01 + 1] + (flow[i11 + 1] - flow[i01 + 1]) * tx) * ty,
    ]
}

/// 跨平台多线程 CPU 视频降噪器（同时支持主机回退阶段与单轨 2:1 全景直通导出）。
pub struct HostVideoDenoiser {
    schedule: Arc<DenoiseFrameSchedule>,
    dis: DisOpticalFlow,
    cached_blind_iso: Option<f32>,
    prev_guide_u8: Vec<u8>,
    history_rgb: Vec<[f32; 3]>,
    kalman_xhat_y: Vec<f32>,
    kalman_xhat_uv: Vec<[f32; 2]>,
    kalman_cov_y: Vec<f32>,
    kalman_cov_uv: Vec<[f32; 2]>,
    kalman_rmap_y: Vec<f32>,
    kalman_rmap_uv: Vec<[f32; 2]>,
    kalman_kgain_y: Vec<f32>,
    kalman_kgain_uv: Vec<[f32; 2]>,
    seq_frame: u32,
    primed: bool,
    last_width: usize,
    last_height: usize,
}

impl HostVideoDenoiser {
    /// 以片段级 [`DenoiseFrameSchedule`] 构造主机降噪器。
    #[must_use]
    pub fn new(schedule: Arc<DenoiseFrameSchedule>) -> Self {
        Self {
            schedule,
            dis: DisOpticalFlow::new_ultrafast(),
            cached_blind_iso: None,
            prev_guide_u8: Vec::new(),
            history_rgb: Vec::new(),
            kalman_xhat_y: Vec::new(),
            kalman_xhat_uv: Vec::new(),
            kalman_cov_y: Vec::new(),
            kalman_cov_uv: Vec::new(),
            kalman_rmap_y: Vec::new(),
            kalman_rmap_uv: Vec::new(),
            kalman_kgain_y: Vec::new(),
            kalman_kgain_uv: Vec::new(),
            seq_frame: 0,
            primed: false,
            last_width: 0,
            last_height: 0,
        }
    }

    /// 对紧凑 `[0, 1]` 线性/gamma `RGB` 平面就地执行一帧空时域降噪。
    pub fn process_rgb_in_place(
        &mut self,
        rgb: &mut [[f32; 3]],
        width: usize,
        height: usize,
        frame_index: u32,
    ) {
        if self.schedule.level() == DenoiseLevel::Off
            || width < 4
            || height < 4
            || rgb.len() < width * height
        {
            return;
        }
        let src = rgb[..width * height].to_vec();
        self.process_rgb(&src, &mut rgb[..width * height], width, height, frame_index);
    }

    /// 对 `[0, 1]` `RGB` 平面执行一帧空时域降噪并写入 `dst`。
    pub fn process_rgb(
        &mut self,
        src: &[[f32; 3]],
        dst: &mut [[f32; 3]],
        width: usize,
        height: usize,
        frame_index: u32,
    ) {
        let total = width * height;
        if width < 4 || height < 4 || src.len() < total || dst.len() < total {
            return;
        }
        if width != self.last_width || height != self.last_height {
            self.seq_frame = 0;
            self.primed = false;
            self.dis.reset();
            self.last_width = width;
            self.last_height = height;
        }

        if !self.schedule.has_explicit_iso()
            && (self.cached_blind_iso.is_none() || frame_index % 30 == 0)
        {
            let qw = (width / 4).max(4);
            let qh = (height / 4).max(4);
            let mut q4 = vec![0u8; qw * qh];
            for y in 0..qh {
                let v = (y as f32 + 0.5) / (qh as f32);
                for x in 0..qw {
                    let u = (x as f32 + 0.5) / (qw as f32);
                    let g = sample_rgb_bilinear(src, width, height, u, v)[1];
                    q4[y * qw + x] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
            self.cached_blind_iso = Some(blind_noise_estimation(&q4, qw, qh));
        }

        match self.schedule.level() {
            DenoiseLevel::Off => {
                dst[..total].copy_from_slice(&src[..total]);
            }
            DenoiseLevel::Light => {
                let lp = self.schedule.light_params_for(frame_index, self.cached_blind_iso);
                self.run_light(src, dst, width, height, &lp);
            }
            DenoiseLevel::Basic => {
                let bp = self.schedule.basic_params_for(frame_index, self.cached_blind_iso);
                self.run_basic(src, dst, width, height, &bp);
            }
        }
    }

    fn extract_green_guide(src: &[[f32; 3]], w: usize, h: usize, gw: usize, gh: usize) -> Vec<u8> {
        let mut out = vec![0u8; gw * gh];
        for y in 0..gh {
            let v = (y as f32 + 0.5) / (gh as f32);
            for x in 0..gw {
                let u = (x as f32 + 0.5) / (gw as f32);
                let g = sample_rgb_bilinear(src, w, h, u, v)[1];
                out[y * gw + x] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        out
    }

    fn compute_edge_half(
        luma_half: &[f32],
        w2: usize,
        h2: usize,
        search_len: i32,
        thr_lut: &[f32; 9],
        edge_cof: f32,
        is_basic: bool,
        sa_l1_min: f32,
        sa_l2_min: f32,
        sa_l1divl2: f32,
    ) -> Vec<f32> {
        // 5x5 box blur
        let mut tmp = vec![0.0_f32; w2 * h2];
        let mut blur = vec![0.0_f32; w2 * h2];
        for y in 0..h2 {
            for x in 0..w2 {
                let mut s = 0.0_f32;
                for k in -2isize..=2 {
                    let xx = (x as isize + k).clamp(0, (w2 - 1) as isize) as usize;
                    s += luma_half[y * w2 + xx];
                }
                tmp[y * w2 + x] = s * 0.2;
            }
        }
        for y in 0..h2 {
            for x in 0..w2 {
                let mut s = 0.0_f32;
                for k in -2isize..=2 {
                    let yy = (y as isize + k).clamp(0, (h2 - 1) as isize) as usize;
                    s += tmp[yy * w2 + x];
                }
                blur[y * w2 + x] = s * 0.2;
            }
        }

        let mul = if is_basic { 255.0_f32 } else { 1.0_f32 };
        let mut gx_arr = vec![0.0_f32; w2 * h2];
        let mut gy_arr = vec![0.0_f32; w2 * h2];
        for y in 0..h2 {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h2 - 1);
            for x in 0..w2 {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w2 - 1);
                let tl = blur[ym * w2 + xm];
                let tm = blur[ym * w2 + x];
                let tr = blur[ym * w2 + xp];
                let ml = blur[y * w2 + xm];
                let mr = blur[y * w2 + xp];
                let bl = blur[yp * w2 + xm];
                let bm = blur[yp * w2 + x];
                let br = blur[yp * w2 + xp];
                gx_arr[y * w2 + x] = ((-tl + tr) + 2.0 * (-ml + mr) + (-bl + br)) * mul;
                gy_arr[y * w2 + x] = ((-tl - 2.0 * tm - tr) + (bl + 2.0 * bm + br)) * mul;
            }
        }

        let l_rad = search_len.clamp(1, 8) as isize;
        let inv_n = 1.0 / ((2 * l_rad + 1) as f32);
        let g_scale = if is_basic { 1.0_f32 } else { 255.0_f32 };
        let omc = 1.0 - edge_cof;
        let mut ls_edge = vec![0.0_f32; w2 * h2];

        for y in 0..h2 {
            for x in 0..w2 {
                let (mut s0, mut s45, mut s90, mut s135) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                for k in -l_rad..=l_rad {
                    let xk = (x as isize + k).clamp(0, (w2 - 1) as isize) as usize;
                    let yk = (y as isize + k).clamp(0, (h2 - 1) as isize) as usize;
                    let ymk = (y as isize - k).clamp(0, (h2 - 1) as isize) as usize;
                    s0 += gy_arr[y * w2 + xk] * g_scale;
                    s90 += gx_arr[yk * w2 + x] * g_scale;
                    s45 += (gy_arr[yk * w2 + xk] - gx_arr[yk * w2 + xk]) * g_scale * 0.707_106_77;
                    s135 += (gx_arr[ymk * w2 + xk] + gy_arr[ymk * w2 + xk]) * g_scale * 0.707_106_77;
                }
                let v0 = (s0 * inv_n).abs();
                let v45 = (s45 * inv_n).abs();
                let v90 = (s90 * inv_n).abs();
                let v135 = (s135 * inv_n).abs();
                let diff = v0.max(v45).max(v90).max(v135) - v0.min(v45).min(v90).min(v135);
                let mc = blur[y * w2 + x];
                let thr = eval_lut9_01(thr_lut, mc);
                let luma255 = mc * 255.0;
                ls_edge[y * w2 + x] =
                    if (diff / luma255.max(1.0e-5) > thr * omc) || (diff > 30.0 * omc) {
                        1.0
                    } else {
                        0.0
                    };
            }
        }

        let cw = (w2 / 2).max(1);
        let ch = (h2 / 2).max(1);
        let mut cov_edge = vec![0.0_f32; cw * ch];
        for cy in 0..ch {
            let by = cy * 2;
            for cx in 0..cw {
                let bx = cx * 2;
                let edge = if !is_basic {
                    let (mut cxx, mut cxy, mut cyy) = (0.0_f32, 0.0_f32, 0.0_f32);
                    for dy in 0..2 {
                        let yy = (by + dy).min(h2 - 1);
                        for dx in 0..2 {
                            let xx = (bx + dx).min(w2 - 1);
                            let gx = gx_arr[yy * w2 + xx];
                            let gy = gy_arr[yy * w2 + xx];
                            cxx += gx * gx * 255.0;
                            cxy += gx * gy * 255.0;
                            cyy += gy * gy * 255.0;
                        }
                    }
                    cxx *= 0.25;
                    cxy *= 0.25;
                    cyy *= 0.25;
                    let tr = cxx * 255.0 + cyy * 255.0;
                    let dd = cxx * 255.0 - cyy * 255.0;
                    let disc = (dd * dd + cxy * cxy * 260_100.0).sqrt();
                    let lam1 = 0.5 * (tr + disc);
                    let lam2 = (0.5 * (tr - disc)).max(0.0);
                    if lam1 * 0.1 >= sa_l1_min && (lam1 / (lam2 + 1.02)) > sa_l1divl2 {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    let (mut gxx, mut gxy, mut gyy) = (0.0_f32, 0.0_f32, 0.0_f32);
                    for dy in -1isize..=1 {
                        let yy = (by as isize + dy).clamp(0, (h2 - 1) as isize) as usize;
                        for dx in -1isize..=1 {
                            let xx = (bx as isize + dx).clamp(0, (w2 - 1) as isize) as usize;
                            let gx = gx_arr[yy * w2 + xx];
                            let gy = gy_arr[yy * w2 + xx];
                            gxx += gx * gx;
                            gxy += gx * gy;
                            gyy += gy * gy;
                        }
                    }
                    gxx *= 1.0 / 9.0;
                    gxy *= 1.0 / 9.0;
                    gyy *= 1.0 / 9.0;
                    let tr = gxx + gyy;
                    let dd = gxx - gyy;
                    let disc = (dd * dd + 4.0 * gxy * gxy).sqrt();
                    let lam1 = 0.5 * (tr + disc);
                    let lam2 = (0.5 * (tr - disc)).max(0.0);
                    if lam1 * 0.05 >= sa_l1_min
                        && (lam2 * 0.05 > sa_l2_min || (lam1 / (lam2 + 1.02)) > sa_l1divl2)
                    {
                        1.0
                    } else {
                        0.0
                    }
                };
                cov_edge[cy * cw + cx] = edge;
            }
        }

        let mut edge_out = vec![0.0_f32; w2 * h2];
        for y in 0..h2 {
            let v = (y as f32 + 0.5) / (h2 as f32);
            for x in 0..w2 {
                let u = (x as f32 + 0.5) / (w2 as f32);
                edge_out[y * w2 + x] = ls_edge[y * w2 + x].max(sample_f32_bilinear(&cov_edge, cw, ch, u, v));
            }
        }
        edge_out
    }

    fn run_light_spatial(
        src: &[[f32; 3]],
        tsrc: &[[f32; 3]],
        dst: &mut [[f32; 3]],
        w: usize,
        h: usize,
        p: &LightFrameParams,
    ) {
        let sw = (w / (p.spe_scales.max(1) as usize)).max(1);
        let sh = (h / (p.spe_scales.max(1) as usize)).max(1);
        let mut small_rgb = vec![[0.0_f32; 3]; sw * sh];
        for y in 0..sh {
            let v = (y as f32 + 0.5) / (sh as f32);
            for x in 0..sw {
                let u = (x as f32 + 0.5) / (sw as f32);
                small_rgb[y * sw + x] = sample_rgb_bilinear(src, w, h, u, v);
            }
        }

        let w2 = (w / 2).max(1);
        let h2 = (h / 2).max(1);
        let edge_in = if p.spe_use_tfilter { tsrc } else { src };
        let mut half_g = vec![0.0_f32; w2 * h2];
        for y in 0..h2 {
            let v = (y as f32 + 0.5) / (h2 as f32);
            for x in 0..w2 {
                let u = (x as f32 + 0.5) / (w2 as f32);
                half_g[y * w2 + x] = sample_rgb_bilinear(edge_in, w, h, u, v)[1];
            }
        }
        let edge_final = Self::compute_edge_half(
            &half_g,
            w2,
            h2,
            p.spe_search_length,
            &p.edge_detect_thr_lut,
            p.edge_detect_cof,
            false,
            p.sa_l1_min,
            p.sa_l2_min,
            p.sa_l1divl2,
        );

        let dst_ptr = dst.as_mut_ptr() as usize;
        let step_u = 1.0 / (sw as f32);
        let step_v = 1.0 / (sh as f32);
        let k_exp = -100.0 * p.p2;
        let offsets = [(0.0_f32, -1.0_f32), (-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0)];

        parallel_for_rows(h, |r_beg, r_end| {
            for y in r_beg..r_end {
                // SAFETY: 各线程分块行区间 `[y * w .. (y + 1) * w]` 严格不重叠。
                let out_row = unsafe {
                    core::slice::from_raw_parts_mut((dst_ptr as *mut [f32; 3]).wrapping_add(y * w), w)
                };
                let v = (y as f32 + 0.5) / (h as f32);
                for (x, out_px) in out_row.iter_mut().enumerate() {
                    let [rc, gc, bc] = src[y * w + x];
                    let u = (x as f32 + 0.5) / (w as f32);
                    let sigma =
                        ((1.0 - gc.min(127.0 / 255.0) * (255.0 / 127.0)) * p.p1 + 0.01) * gc;
                    let sigma2 = sigma * sigma;
                    let mut sum_g = gc;
                    let mut w_g = 1.0_f32;
                    let mut sum_r = rc;
                    let mut sum_b = bc;
                    let mut w_rb = 1.0_f32;
                    let mut center_sg = gc;
                    for (idx, &(ox, oy)) in offsets.iter().enumerate() {
                        let s = sample_rgb_bilinear(&small_rgb, sw, sh, u + ox * step_u, v + oy * step_v);
                        if idx == 2 {
                            center_sg = s[1];
                        }
                        let dg = s[1] - gc;
                        let wt = (k_exp * (dg * dg - sigma2).max(0.0)).exp();
                        if wt > p.mini_sim {
                            w_g += wt;
                            sum_g += wt * s[1];
                            let wt_uv = wt * p.weight_uv_ratio;
                            w_rb += wt_uv;
                            sum_r += wt_uv * s[0];
                            sum_b += wt_uv * s[2];
                        }
                    }
                    let den_g = sum_g / w_g;
                    let den_r = sum_r / w_rb;
                    let den_b = sum_b / w_rb;
                    let cof_g = eval_lut9_01(&p.cof_base_lut, center_sg);
                    let edge = sample_f32_bilinear(&edge_final, w2, h2, u, v);
                    let eg = (edge * p.edge_protection).clamp(0.0, 1.0);
                    let euv = (edge * p.edge_protection_uv).clamp(0.0, 1.0);
                    let mg = den_g + (gc - den_g) * eg;
                    let mr = den_r + (rc - den_r) * euv;
                    let mb = den_b + (bc - den_b) * euv;
                    *out_px = [
                        (rc + (mr - rc) * p.cof_base_uv).clamp(0.0, 1.0),
                        (gc + (mg - gc) * cof_g).clamp(0.0, 1.0),
                        (bc + (mb - bc) * p.cof_base_uv).clamp(0.0, 1.0),
                    ];
                }
            }
        });
    }

    fn run_light(
        &mut self,
        src: &[[f32; 3]],
        dst: &mut [[f32; 3]],
        w: usize,
        h: usize,
        p: &LightFrameParams,
    ) {
        let total = w * h;
        let align_r = (p.align_ratio.max(1) as usize).max(2);
        let gw = (w / align_r).max(8);
        let gh = (h / align_r).max(8);
        let md_r = (p.md_ratio.max(1) as usize).max(1);
        let mw = (w / md_r).max(2);
        let mh = (h / md_r).max(2);

        let f_idx = self.seq_frame;
        self.seq_frame = self.seq_frame.saturating_add(1);

        if !p.tnr_enable || f_idx < SPATIAL_WARMUP_FRAMES || !self.primed {
            if p.snr_enable {
                Self::run_light_spatial(src, src, dst, w, h, p);
            } else {
                dst[..total].copy_from_slice(&src[..total]);
            }
            if p.tnr_enable && f_idx + 1 >= SPATIAL_WARMUP_FRAMES {
                self.history_rgb.clear();
                self.history_rgb.extend_from_slice(&dst[..total]);
                self.prev_guide_u8 = Self::extract_green_guide(&self.history_rgb, w, h, gw, gh);
                self.primed = true;
            }
            return;
        }

        let curr_guide = Self::extract_green_guide(src, w, h, gw, gh);
        let use_init = f_idx >= SPATIAL_WARMUP_FRAMES + 2;
        let mut flow = self.dis.calc(&curr_guide, &self.prev_guide_u8, gw, gh, use_init);

        // Post-flow damping
        for gy_i in 0..gh {
            for gx_i in 0..gw {
                let gi = gy_i * gw + gx_i;
                let c = f32::from(curr_guide[gi]);
                let mut grad = 0.0_f32;
                for dy in -1isize..=1 {
                    let yy = (gy_i as isize + dy).clamp(0, (gh - 1) as isize) as usize;
                    for dx in -1isize..=1 {
                        let xx = (gx_i as isize + dx).clamp(0, (gw - 1) as isize) as usize;
                        grad += (f32::from(curr_guide[yy * gw + xx]) - c).abs();
                    }
                }
                grad *= 1.0 / 8.0;
                let sx = (gx_i * align_r).min(w - 1);
                let sy = (gy_i * align_r).min(h - 1);
                let rgb = src[sy * w + sx];
                let r255 = rgb[0] * 255.0;
                let g255 = rgb[1] * 255.0;
                let b255 = rgb[2] * 255.0;
                let y255 = 0.299 * r255 + 0.587 * g255 + 0.114 * b255;
                let cr255 = (r255 - y255) * 0.713 + 128.0;
                let cb255 = (b255 - y255) * 0.564 + 128.0;
                let fx = flow[gi * 2];
                let fy = flow[gi * 2 + 1];
                if y255 > p.flow_adj_lowluma
                    && y255 < p.flow_adj_highluma
                    && cr255 > p.flow_adj_lowu
                    && cr255 < p.flow_adj_highu
                    && cb255 > p.flow_adj_lowv
                    && cb255 < p.flow_adj_highv
                    && grad < p.flow_adj_grad
                    && (fx.abs() + fy.abs()) < p.flow_adj_maxdir
                {
                    flow[gi * 2] = fx * p.flow_adj_ratio;
                    flow[gi * 2 + 1] = fy * p.flow_adj_ratio;
                }
            }
        }

        // Remap history
        let mut remap = vec![[0.0_f32; 3]; total];
        let f_sx = (align_r as f32) / (w as f32);
        let f_sy = (align_r as f32) / (h as f32);
        let rem_ptr = remap.as_mut_ptr() as usize;
        let hist_ref = &self.history_rgb;
        parallel_for_rows(h, |r_beg, r_end| {
            for y in r_beg..r_end {
                // SAFETY: 行区间互不重叠。
                let row = unsafe {
                    core::slice::from_raw_parts_mut((rem_ptr as *mut [f32; 3]).wrapping_add(y * w), w)
                };
                let v = (y as f32 + 0.5) / (h as f32);
                for (x, px) in row.iter_mut().enumerate() {
                    let u = (x as f32 + 0.5) / (w as f32);
                    let [fx, fy] = sample_flow_bilinear(&flow, gw, gh, u, v);
                    *px = sample_rgb_bilinear(hist_ref, w, h, u + fx * f_sx, v + fy * f_sy);
                }
            }
        });

        // Motion mask at W/4 x H/4
        let mut src_sm = vec![[0.0_f32; 3]; mw * mh];
        let mut rem_sm = vec![[0.0_f32; 3]; mw * mh];
        for y in 0..mh {
            let v = (y as f32 + 0.5) / (mh as f32);
            for x in 0..mw {
                let u = (x as f32 + 0.5) / (mw as f32);
                src_sm[y * mw + x] = sample_rgb_bilinear(src, w, h, u, v);
                rem_sm[y * mw + x] = sample_rgb_bilinear(&remap, w, h, u, v);
            }
        }
        let rad = p.md_kernel.clamp(1, 2) as isize;
        let count = ((2 * rad + 1) * (2 * rad + 1)) as f32;
        let mut motion = vec![0.0_f32; mw * mh];
        for y in 0..mh {
            for x in 0..mw {
                let c = src_sm[y * mw + x];
                let c255 = [c[0] * 255.0, c[1] * 255.0, c[2] * 255.0];
                let (mut sad_t, mut sad_s) = (0.0_f32, 0.0_f32);
                for dy in -rad..=rad {
                    let yy = (y as isize + dy).clamp(0, (mh - 1) as isize) as usize;
                    for dx in -rad..=rad {
                        let xx = (x as isize + dx).clamp(0, (mw - 1) as isize) as usize;
                        let s = src_sm[yy * mw + xx];
                        let r = rem_sm[yy * mw + xx];
                        sad_t += ((c255[0] - r[0] * 255.0).abs()
                            + (c255[1] - r[1] * 255.0).abs()
                            + (c255[2] - r[2] * 255.0).abs())
                            * (1.0 / 3.0);
                        sad_s += ((s[0] * 255.0 - c255[0]).abs()
                            + (s[1] * 255.0 - c255[1]).abs()
                            + (s[2] * 255.0 - c255[2]).abs())
                            * (1.0 / 3.0);
                    }
                }
                let denom = if sad_s > 2.0 { sad_s } else { count };
                let ratio = sad_t / denom;
                let mult = eval_motion_gain(ratio, &p.tpl_ratiox, &p.tpl_ratioy);
                let m = mult * (sad_t / count);
                let q = eval_lut9_255(&p.tpl_q_y, c255[1]);
                let v = m * m * q;
                motion[y * mw + x] = (v / (v + 1.0)).clamp(0.0, 1.0);
            }
        }
        if p.morph_enable {
            let mut eroded = vec![1.0_f32; mw * mh];
            for y in 0..mh {
                for x in 0..mw {
                    let mut mv = 1.0_f32;
                    for dy in -1isize..=1 {
                        let yy = (y as isize + dy).clamp(0, (mh - 1) as isize) as usize;
                        for dx in -1isize..=1 {
                            let xx = (x as isize + dx).clamp(0, (mw - 1) as isize) as usize;
                            mv = mv.min(motion[yy * mw + xx]);
                        }
                    }
                    eroded[y * mw + x] = mv;
                }
            }
            for y in 0..mh {
                for x in 0..mw {
                    let mut mv = 0.0_f32;
                    for dy in -1isize..=1 {
                        let yy = (y as isize + dy).clamp(0, (mh - 1) as isize) as usize;
                        for dx in -1isize..=1 {
                            let xx = (x as isize + dx).clamp(0, (mw - 1) as isize) as usize;
                            mv = mv.max(eroded[yy * mw + xx]);
                        }
                    }
                    motion[y * mw + x] = mv;
                }
            }
        }

        // 3D fusion
        let mut t_out = vec![[0.0_f32; 3]; total];
        for y in 0..h {
            let v = (y as f32 + 0.5) / (h as f32);
            for x in 0..w {
                let u = (x as f32 + 0.5) / (w as f32);
                let i = y * w + x;
                let s = src[i];
                let r = remap[i];
                let mot = sample_f32_bilinear(&motion, mw, mh, u, v);
                let w_min = eval_lut9_01(&p.tpl_weight_3d_min, s[1]);
                let w_max = eval_lut9_01(&p.tpl_weight_3d_max, s[1]);
                let wt = (if w_max > w_min {
                    w_min + mot * (w_max - w_min)
                } else {
                    w_min
                })
                .clamp(0.0, 1.0);
                t_out[i] = [
                    (r[0] + (s[0] - r[0]) * wt).clamp(0.0, 1.0),
                    (r[1] + (s[1] - r[1]) * wt).clamp(0.0, 1.0),
                    (r[2] + (s[2] - r[2]) * wt).clamp(0.0, 1.0),
                ];
            }
        }

        if p.snr_enable {
            let mut spa_out = vec![[0.0_f32; 3]; total];
            Self::run_light_spatial(&t_out, src, &mut spa_out, w, h, p);
            for y in 0..h {
                let v = (y as f32 + 0.5) / (h as f32);
                for x in 0..w {
                    let u = (x as f32 + 0.5) / (w as f32);
                    let i = y * w + x;
                    let sp = spa_out[i];
                    let tp = t_out[i];
                    let mot = sample_f32_bilinear(&motion, mw, mh, u, v);
                    let w_min = eval_lut9_01(&p.tpl_weight_2d_min, sp[1]);
                    let w_max = eval_lut9_01(&p.tpl_weight_2d_max, sp[1]);
                    let wg = (if w_max > w_min {
                        w_min + mot * (w_max - w_min)
                    } else {
                        w_min
                    })
                    .clamp(0.0, 1.0);
                    let umin = w_min * p.tpl_weight_2d_min_uvratio;
                    let umax = w_max * p.tpl_weight_2d_max_uvratio;
                    let wrb = (if umax > umin {
                        umin + mot * (umax - umin)
                    } else {
                        umin
                    })
                    .clamp(0.0, 1.0);
                    let out_px = [
                        (tp[0] + (sp[0] - tp[0]) * wrb).clamp(0.0, 1.0),
                        (tp[1] + (sp[1] - tp[1]) * wg).clamp(0.0, 1.0),
                        (tp[2] + (sp[2] - tp[2]) * wrb).clamp(0.0, 1.0),
                    ];
                    dst[i] = out_px;
                    self.history_rgb[i] = out_px;
                }
            }
        } else {
            dst[..total].copy_from_slice(&t_out);
            self.history_rgb.copy_from_slice(&t_out);
        }
        self.prev_guide_u8 = Self::extract_green_guide(&self.history_rgb, w, h, gw, gh);
    }

    fn rgb_to_nv12f(src: &[[f32; 3]], w: usize, h: usize) -> (Vec<f32>, Vec<[f32; 2]>) {
        let w2 = (w / 2).max(1);
        let h2 = (h / 2).max(1);
        let mut y_plane = vec![0.0_f32; w * h];
        let mut uv_plane = vec![[0.0_f32; 2]; w2 * h2];
        for y in 0..h {
            for x in 0..w {
                let c = src[y * w + x];
                y_plane[y * w + x] =
                    (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]).clamp(0.0, 1.0);
            }
        }
        for cy in 0..h2 {
            let y0 = (cy * 2).min(h - 1);
            let y1 = (cy * 2 + 1).min(h - 1);
            for cx in 0..w2 {
                let x0 = (cx * 2).min(w - 1);
                let x1 = (cx * 2 + 1).min(w - 1);
                let p00 = src[y0 * w + x0];
                let p10 = src[y0 * w + x1];
                let p01 = src[y1 * w + x0];
                let p11 = src[y1 * w + x1];
                let avg = [
                    0.25 * (p00[0] + p10[0] + p01[0] + p11[0]),
                    0.25 * (p00[1] + p10[1] + p01[1] + p11[1]),
                    0.25 * (p00[2] + p10[2] + p01[2] + p11[2]),
                ];
                let ya = 0.299 * avg[0] + 0.587 * avg[1] + 0.114 * avg[2];
                let cr = ((avg[0] - ya) * 0.713 + (128.0 / 255.0)).clamp(0.0, 1.0);
                let cb = ((avg[2] - ya) * 0.564 + (128.0 / 255.0)).clamp(0.0, 1.0);
                uv_plane[cy * w2 + cx] = [cr, cb];
            }
        }
        (y_plane, uv_plane)
    }

    fn nv12f_to_rgb(y_plane: &[f32], uv_plane: &[[f32; 2]], dst: &mut [[f32; 3]], w: usize, h: usize) {
        let w2 = (w / 2).max(1);
        let h2 = (h / 2).max(1);
        let dst_ptr = dst.as_mut_ptr() as usize;
        parallel_for_rows(h, |r_beg, r_end| {
            for y in r_beg..r_end {
                // SAFETY: 行区间互不重叠。
                let out_row = unsafe {
                    core::slice::from_raw_parts_mut((dst_ptr as *mut [f32; 3]).wrapping_add(y * w), w)
                };
                let fy = (((y as f32 + 0.5) / (h as f32)) * (h2 as f32) - 0.5)
                    .clamp(0.0, (h2 - 1) as f32);
                let cy0 = fy as usize;
                let cy1 = (cy0 + 1).min(h2 - 1);
                let ty = fy - (cy0 as f32);
                for (x, out_px) in out_row.iter_mut().enumerate() {
                    let fx = (((x as f32 + 0.5) / (w as f32)) * (w2 as f32) - 0.5)
                        .clamp(0.0, (w2 - 1) as f32);
                    let cx0 = fx as usize;
                    let cx1 = (cx0 + 1).min(w2 - 1);
                    let tx = fx - (cx0 as f32);
                    let u00 = uv_plane[cy0 * w2 + cx0];
                    let u10 = uv_plane[cy0 * w2 + cx1];
                    let u01 = uv_plane[cy1 * w2 + cx0];
                    let u11 = uv_plane[cy1 * w2 + cx1];
                    let cr = (u00[0] + (u10[0] - u00[0]) * tx) * (1.0 - ty)
                        + (u01[0] + (u11[0] - u01[0]) * tx) * ty;
                    let cb = (u00[1] + (u10[1] - u00[1]) * tx) * (1.0 - ty)
                        + (u01[1] + (u11[1] - u01[1]) * tx) * ty;
                    let yv = y_plane[y * w + x];
                    let dcr = cr - (128.0 / 255.0);
                    let dcb = cb - (128.0 / 255.0);
                    *out_px = [
                        (yv + 1.403 * dcr).clamp(0.0, 1.0),
                        (yv - 0.714 * dcr - 0.344 * dcb).clamp(0.0, 1.0),
                        (yv + 1.773 * dcb).clamp(0.0, 1.0),
                    ];
                }
            }
        });
    }

    fn resize_y(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; dw * dh];
        for y in 0..dh {
            let v = (y as f32 + 0.5) / (dh as f32);
            for x in 0..dw {
                let u = (x as f32 + 0.5) / (dw as f32);
                out[y * dw + x] = sample_f32_bilinear(src, sw, sh, u, v);
            }
        }
        out
    }

    fn resize_uv(src: &[[f32; 2]], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<[f32; 2]> {
        let mut out = vec![[0.0_f32; 2]; dw * dh];
        for y in 0..dh {
            let fy = (((y as f32 + 0.5) / (dh as f32)) * (sh as f32) - 0.5)
                .clamp(0.0, (sh - 1) as f32);
            let y0 = fy as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let ty = fy - (y0 as f32);
            for x in 0..dw {
                let fx = (((x as f32 + 0.5) / (dw as f32)) * (sw as f32) - 0.5)
                    .clamp(0.0, (sw - 1) as f32);
                let x0 = fx as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let tx = fx - (x0 as f32);
                let p00 = src[y0 * sw + x0];
                let p10 = src[y0 * sw + x1];
                let p01 = src[y1 * sw + x0];
                let p11 = src[y1 * sw + x1];
                out[y * dw + x] = [
                    (p00[0] + (p10[0] - p00[0]) * tx) * (1.0 - ty)
                        + (p01[0] + (p11[0] - p01[0]) * tx) * ty,
                    (p00[1] + (p10[1] - p00[1]) * tx) * (1.0 - ty)
                        + (p01[1] + (p11[1] - p01[1]) * tx) * ty,
                ];
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn scale_fusion_nv12(
        coarse_y: &[f32],
        coarse_uv: &[[f32; 2]],
        cw: usize,
        ch: usize,
        fine_y: &[f32],
        fine_uv: &[[f32; 2]],
        fw: usize,
        fh: usize,
        edge_half: &[f32],
        ew: usize,
        eh: usize,
        p1: f32,
        p2: f32,
        mini_sim: f32,
        weight_uv_ratio: f32,
        edge_prot: f32,
        edge_prot_uv: f32,
        scale_lut: &[f32; 9],
        scale_uv: f32,
    ) -> (Vec<f32>, Vec<[f32; 2]>) {
        let fuv_w = (fw / 2).max(1);
        let fuv_h = (fh / 2).max(1);
        let cuv_w = (cw / 2).max(1);
        let cuv_h = (ch / 2).max(1);
        let mut out_y = vec![0.0_f32; fw * fh];
        let mut out_uv = vec![[0.0_f32; 2]; fuv_w * fuv_h];

        let oy_ptr = out_y.as_mut_ptr() as usize;
        let step_u = 1.0 / (cw as f32);
        let step_v = 1.0 / (ch as f32);
        let k_exp = -100.0 * p2;
        let offsets = [(0.0_f32, -1.0_f32), (-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0)];

        parallel_for_rows(fh, |r_beg, r_end| {
            for y in r_beg..r_end {
                // SAFETY: 行区间互不重叠。
                let row = unsafe {
                    core::slice::from_raw_parts_mut((oy_ptr as *mut f32).wrapping_add(y * fw), fw)
                };
                let v = (y as f32 + 0.5) / (fh as f32);
                for (x, dst_y) in row.iter_mut().enumerate() {
                    let yc = fine_y[y * fw + x];
                    let u = (x as f32 + 0.5) / (fw as f32);
                    let sigma = ((1.0 - yc.min(127.0 / 255.0) * (255.0 / 127.0)) * p1 + 0.01) * yc;
                    let sigma2 = sigma * sigma;
                    let mut sum_y = yc;
                    let mut w_y = 1.0_f32;
                    let mut center_cy = yc;
                    for (idx, &(ox, oy)) in offsets.iter().enumerate() {
                        let sy = sample_f32_bilinear(coarse_y, cw, ch, u + ox * step_u, v + oy * step_v);
                        if idx == 2 {
                            center_cy = sy;
                        }
                        let dy = sy - yc;
                        let wt = (k_exp * (dy * dy - sigma2).max(0.0)).exp();
                        if wt > mini_sim {
                            w_y += wt;
                            sum_y += wt * sy;
                        }
                    }
                    let den_y = sum_y / w_y;
                    let cof_y = eval_lut9_01(scale_lut, center_cy);
                    let edge = sample_f32_bilinear(edge_half, ew, eh, u, v);
                    let my = den_y + (yc - den_y) * (edge * edge_prot).clamp(0.0, 1.0);
                    *dst_y = (yc + (my - yc) * cof_y).clamp(0.0, 1.0);
                }
            }
        });

        let step_cu = 1.0 / (cuv_w as f32);
        let step_cv = 1.0 / (cuv_h as f32);
        for cy in 0..fuv_h {
            let v = (cy as f32 + 0.5) / (fuv_h as f32);
            let ly = (cy * 2).min(fh - 1);
            for cx in 0..fuv_w {
                let u = (cx as f32 + 0.5) / (fuv_w as f32);
                let lx = (cx * 2).min(fw - 1);
                let yc = fine_y[ly * fw + lx];
                let uvc = fine_uv[cy * fuv_w + cx];
                let sigma = ((1.0 - yc.min(127.0 / 255.0) * (255.0 / 127.0)) * p1 + 0.01) * yc;
                let sigma2 = sigma * sigma;
                let mut sum_uv = uvc;
                let mut w_uv = 1.0_f32;
                for &(ox, oy) in &offsets {
                    let sy = sample_f32_bilinear(coarse_y, cw, ch, u + ox * step_u, v + oy * step_v);
                    let dy = sy - yc;
                    let wt = (k_exp * (dy * dy - sigma2).max(0.0)).exp();
                    if wt > mini_sim {
                        let wt_uv = wt * weight_uv_ratio;
                        let cu = (((u + ox * step_cu).clamp(0.0, 1.0)) * (cuv_w as f32) - 0.5)
                            .clamp(0.0, (cuv_w - 1) as f32) as usize;
                        let cv = (((v + oy * step_cv).clamp(0.0, 1.0)) * (cuv_h as f32) - 0.5)
                            .clamp(0.0, (cuv_h - 1) as f32) as usize;
                        let suv = coarse_uv[cv * cuv_w + cu];
                        w_uv += wt_uv;
                        sum_uv[0] += wt_uv * suv[0];
                        sum_uv[1] += wt_uv * suv[1];
                    }
                }
                let den_uv = [sum_uv[0] / w_uv, sum_uv[1] / w_uv];
                let edge = sample_f32_bilinear(edge_half, ew, eh, u, v);
                let euv = (edge * edge_prot_uv).clamp(0.0, 1.0);
                let m0 = den_uv[0] + (uvc[0] - den_uv[0]) * euv;
                let m1 = den_uv[1] + (uvc[1] - den_uv[1]) * euv;
                out_uv[cy * fuv_w + cx] = [
                    (uvc[0] + (m0 - uvc[0]) * scale_uv).clamp(0.0, 1.0),
                    (uvc[1] + (m1 - uvc[1]) * scale_uv).clamp(0.0, 1.0),
                ];
            }
        }
        (out_y, out_uv)
    }

    fn run_basic_spatial(
        src_y: &[f32],
        src_uv: &[[f32; 2]],
        tsrc_y: &[f32],
        w: usize,
        h: usize,
        is_temporal_step: bool,
        p: &BasicFrameParams,
    ) -> (Vec<f32>, Vec<[f32; 2]>) {
        let w2 = (w / 2).max(1);
        let h2 = (h / 2).max(1);
        let w4 = (w / 4).max(1);
        let h4 = (h / 4).max(1);
        let w8 = (w / 8).max(1);
        let h8 = (h / 8).max(1);
        let w16 = (w / 16).max(1);
        let h16 = (h / 16).max(1);
        let uv_w8 = (w8 / 2).max(1);
        let uv_h8 = (h8 / 2).max(1);
        let uv_w16 = (w16 / 2).max(1);
        let uv_h16 = (h16 / 2).max(1);

        let sy2 = Self::resize_y(src_y, w, h, w2, h2);
        let suv2 = Self::resize_uv(src_uv, w2, h2, w4, h4);
        let sy1 = Self::resize_y(&sy2, w2, h2, w8, h8);
        let suv1 = Self::resize_uv(&suv2, w4, h4, uv_w8, uv_h8);
        let sy0 = Self::resize_y(&sy1, w8, h8, w16, h16);
        let _suv0 = Self::resize_uv(&suv1, uv_w8, uv_h8, uv_w16, uv_h16);

        let edge_src = if p.spe_use_tfilter {
            Self::resize_y(tsrc_y, w, h, w2, h2)
        } else {
            sy2.clone()
        };
        let edge_half = Self::compute_edge_half(
            &edge_src,
            w2,
            h2,
            p.spe_search_length,
            &p.edge_detect_thr_lut,
            p.edge_detect_cof,
            true,
            p.sa_l1_min,
            p.sa_l2_min,
            p.sa_l1divl2,
        );

        // L0 NLM on sy0 + 5x5 blur on suv0
        let mut oy0 = sy0.clone();
        if p.enable_pre_nlm {
            let mut box0 = vec![0.0_f32; w16 * h16];
            for y in 0..h16 {
                for x in 0..w16 {
                    let mut s = 0.0_f32;
                    for dy in -1isize..=1 {
                        let yy = (y as isize + dy).clamp(0, (h16 - 1) as isize) as usize;
                        for dx in -1isize..=1 {
                            let xx = (x as isize + dx).clamp(0, (w16 - 1) as isize) as usize;
                            s += sy0[yy * w16 + xx];
                        }
                    }
                    box0[y * w16 + x] = s * (255.0 / 9.0);
                }
            }
            let s_half = p.nlm_search_half.clamp(1, 3) as isize;
            let p_half = p.nlm_patch_half.clamp(1, 2) as isize;
            let inv_p = 1.0 / (((2 * p_half + 1) * (2 * p_half + 1)) as f32);
            let nlm_mini_sim = if is_temporal_step {
                p.mini_sim_t
            } else {
                p.mini_sim
            };
            let mirror_idx = |v: isize, n: usize| -> usize {
                if n <= 1 {
                    return 0;
                }
                let ni = n as isize;
                let mut m = if v < 0 { -v } else { v };
                if m >= ni {
                    m = 2 * ni - 2 - m;
                }
                m.clamp(0, ni - 1) as usize
            };
            for y in 0..h16 {
                let v01 = (y as f32 + 0.5) / (h16 as f32);
                for x in 0..w16 {
                    let u01 = (x as f32 + 0.5) / (w16 as f32);
                    let c_box = box0[y * w16 + x];
                    let mut mad = 0.0_f32;
                    for dy in -1isize..=1 {
                        let yy = (y as isize + dy).clamp(0, (h16 - 1) as isize) as usize;
                        for dx in -1isize..=1 {
                            let xx = (x as isize + dx).clamp(0, (w16 - 1) as isize) as usize;
                            mad += (box0[yy * w16 + xx] - c_box).abs();
                        }
                    }
                    mad *= 1.0 / 9.0;
                    let smul = if mad <= p.nlm_std_lut[0] {
                        p.nlm_sigma_lut[0]
                    } else if mad >= p.nlm_std_lut[3] {
                        p.nlm_sigma_lut[3]
                    } else {
                        let mut m = p.nlm_sigma_lut[3];
                        for i in 0..3 {
                            if mad >= p.nlm_std_lut[i] && mad <= p.nlm_std_lut[i + 1] {
                                let sp = (p.nlm_std_lut[i + 1] - p.nlm_std_lut[i]).max(1.0e-5);
                                m = p.nlm_sigma_lut[i]
                                    + (p.nlm_sigma_lut[i + 1] - p.nlm_sigma_lut[i])
                                        * ((mad - p.nlm_std_lut[i]) / sp);
                                break;
                            }
                        }
                        m
                    };
                    let yc = sy0[y * w16 + x];
                    let yc255 = yc * 255.0;
                    let edge = sample_f32_bilinear(&edge_half, w2, h2, u01, v01);
                    let s_n = p.nlm_sig_noise
                        * (1.5 - edge)
                        * (yc255.min(127.5) * (1.0 / 256.0)).max(p.nlm_min_scale_value);
                    let h_eff = smul
                        * (edge + 0.5)
                        * eval_lut9_255(&p.nlm_sig_h, c_box)
                        * (yc255.min(255.0) * (1.0 / 256.0)).max(p.nlm_min_scale_value);
                    let inv_h2 = -1.0 / (h_eff * h_eff).max(1.0e-5);
                    let noise_floor = 2.0 * s_n * s_n;
                    let mut sum_w = 1.0_f32;
                    let mut sum_y = yc;
                    for sy_d in -s_half..=s_half {
                        for sx_d in -s_half..=s_half {
                            if sx_d == 0 && sy_d == 0 {
                                continue;
                            }
                            let mut dist2 = 0.0_f32;
                            for py in -p_half..=p_half {
                                let y0 = mirror_idx(y as isize + py, h16);
                                let y1 = mirror_idx(y as isize + sy_d + py, h16);
                                for px in -p_half..=p_half {
                                    let x0 = mirror_idx(x as isize + px, w16);
                                    let x1 = mirror_idx(x as isize + sx_d + px, w16);
                                    let d = (sy0[y0 * w16 + x0] - sy0[y1 * w16 + x1]) * 255.0;
                                    dist2 += d * d;
                                }
                            }
                            let wt = ((dist2 * inv_p - noise_floor).max(0.0) * inv_h2).exp();
                            if wt >= sum_w * nlm_mini_sim {
                                let qy = mirror_idx(y as isize + sy_d, h16);
                                let qx = mirror_idx(x as isize + sx_d, w16);
                                sum_w += wt;
                                sum_y += wt * sy0[qy * w16 + qx];
                            }
                        }
                    }
                    oy0[y * w16 + x] = (sum_y / sum_w).clamp(0.0, 1.0);
                }
            }
        }
        let _ = oy0;

        // L1 -> L2 (4x) starting from L1 = (sy1, suv1)
        let (oy2, ouv2) = Self::scale_fusion_nv12(
            &sy1,
            &suv1,
            w8,
            h8,
            &sy2,
            &suv2,
            w2,
            h2,
            &edge_half,
            w2,
            h2,
            p.p1,
            p.p2,
            p.mini_sim,
            p.weight_uv_ratio,
            p.edge_protection,
            p.edge_protection_uv,
            &p.scale_weight_4x,
            p.scale_weight_uv_4x,
        );

        // L2 -> L3 (1x)
        if is_temporal_step {
            let mut edge_t = vec![0.0_f32; w2 * h2];
            for y in 0..h2 {
                let v = (y as f32 + 0.5) / (h2 as f32);
                for x in 0..w2 {
                    let u = (x as f32 + 0.5) / (w2 as f32);
                    let ty = sample_f32_bilinear(tsrc_y, w, h, u, v);
                    let diff255 = (ty - oy2[y * w2 + x]).abs() * 255.0;
                    let et = 1.0 - (-0.3 * diff255).exp();
                    edge_t[y * w2 + x] = et.max(edge_half[y * w2 + x]).clamp(0.0, 1.0);
                }
            }
            Self::scale_fusion_nv12(
                &oy2,
                &ouv2,
                w2,
                h2,
                src_y,
                src_uv,
                w,
                h,
                &edge_t,
                w2,
                h2,
                p.p1_t,
                p.p2_t,
                p.mini_sim_t,
                p.weight_uv_ratio_t,
                p.edge_protection_t,
                p.edge_protection_uv_t,
                &p.scale_weight_t,
                p.scale_weight_uv_t,
            )
        } else {
            Self::scale_fusion_nv12(
                &oy2,
                &ouv2,
                w2,
                h2,
                src_y,
                src_uv,
                w,
                h,
                &edge_half,
                w2,
                h2,
                p.p1,
                p.p2,
                p.mini_sim,
                p.weight_uv_ratio,
                p.edge_protection,
                p.edge_protection_uv,
                &p.scale_weight_1x,
                p.scale_weight_uv_1x,
            )
        }
    }

    fn extract_y_guide(y_plane: &[f32], w: usize, h: usize, gw: usize, gh: usize) -> Vec<u8> {
        let mut out = vec![0u8; gw * gh];
        for y in 0..gh {
            let v = (y as f32 + 0.5) / (gh as f32);
            for x in 0..gw {
                let u = (x as f32 + 0.5) / (gw as f32);
                out[y * gw + x] =
                    (sample_f32_bilinear(y_plane, w, h, u, v).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        out
    }

    fn run_basic(
        &mut self,
        src: &[[f32; 3]],
        dst: &mut [[f32; 3]],
        w: usize,
        h: usize,
        p: &BasicFrameParams,
    ) {
        let total = w * h;
        let w2 = (w / 2).max(1);
        let h2 = (h / 2).max(1);
        let gw = (w / 4).max(8);
        let gh = (h / 4).max(8);

        let f_idx = self.seq_frame;
        self.seq_frame = self.seq_frame.saturating_add(1);

        let (src_y, src_uv) = Self::rgb_to_nv12f(src, w, h);

        if !p.tnr_enable || f_idx < SPATIAL_WARMUP_FRAMES || !self.primed {
            let (fin_y, fin_uv) = if p.snr_enable {
                let (oy, ouv) = Self::run_basic_spatial(&src_y, &src_uv, &src_y, w, h, false, p);
                Self::nv12f_to_rgb(&oy, &ouv, dst, w, h);
                (oy, ouv)
            } else {
                dst[..total].copy_from_slice(&src[..total]);
                (src_y, src_uv)
            };

            if p.tnr_enable && f_idx + 1 >= SPATIAL_WARMUP_FRAMES {
                let r0 = p.tpl_r0.max(1.0e-4);
                self.kalman_xhat_y = fin_y.iter().map(|v| v * 255.0).collect();
                self.kalman_xhat_uv = fin_uv
                    .iter()
                    .map(|uv| [uv[0] * 255.0, uv[1] * 255.0])
                    .collect();
                self.kalman_cov_y = vec![1.0_f32; total];
                self.kalman_cov_uv = vec![[1.0_f32; 2]; w2 * h2];
                self.kalman_rmap_y = vec![r0; total];
                self.kalman_rmap_uv = vec![[r0; 2]; w2 * h2];
                self.kalman_kgain_y = vec![1.0_f32; w2 * h2];
                self.kalman_kgain_uv = vec![[1.0_f32; 2]; w2 * h2];
                self.prev_guide_u8 = Self::extract_y_guide(&fin_y, w, h, gw, gh);
                self.primed = true;
            }
            return;
        }

        let curr_guide = Self::extract_y_guide(&src_y, w, h, gw, gh);
        let use_init = f_idx >= SPATIAL_WARMUP_FRAMES + 2;
        let mut flow = self.dis.calc(&curr_guide, &self.prev_guide_u8, gw, gh, use_init);

        for gy_i in 0..gh {
            for gx_i in 0..gw {
                let gi = gy_i * gw + gx_i;
                let y255 = f32::from(curr_guide[gi]);
                let mut grad = 0.0_f32;
                for dy in -1isize..=1 {
                    let yy = (gy_i as isize + dy).clamp(0, (gh - 1) as isize) as usize;
                    for dx in -1isize..=1 {
                        let xx = (gx_i as isize + dx).clamp(0, (gw - 1) as isize) as usize;
                        grad += (f32::from(curr_guide[yy * gw + xx]) - y255).abs();
                    }
                }
                grad *= 1.0 / 8.0;
                let ux = (gx_i * 2).min(w2 - 1);
                let uy = (gy_i * 2).min(h2 - 1);
                let uv255 = [
                    src_uv[uy * w2 + ux][0] * 255.0,
                    src_uv[uy * w2 + ux][1] * 255.0,
                ];
                let fx = flow[gi * 2];
                let fy = flow[gi * 2 + 1];
                if y255 > p.flow_adj_lowluma
                    && y255 < p.flow_adj_highluma
                    && uv255[0] > p.flow_adj_lowu
                    && uv255[0] < p.flow_adj_highu
                    && uv255[1] > p.flow_adj_lowv
                    && uv255[1] < p.flow_adj_highv
                    && grad < p.flow_adj_grad
                    && (fx.abs() + fy.abs()) < p.flow_adj_maxdir
                {
                    flow[gi * 2] = fx * p.flow_adj_ratio;
                    flow[gi * 2 + 1] = fy * p.flow_adj_ratio;
                }
            }
        }

        // Update adaptive measurement noise R = 1 + R / (K + 1) (`kalman_kr_comp`), then warp
        let mut rtmp_y = vec![0.0_f32; total];
        for y in 0..h {
            let v = (y as f32 + 0.5) / (h as f32);
            for x in 0..w {
                let u = (x as f32 + 0.5) / (w as f32);
                let ky_prev = sample_f32_bilinear(&self.kalman_kgain_y, w2, h2, u, v);
                rtmp_y[y * w + x] =
                    (1.0 + self.kalman_rmap_y[y * w + x] / (ky_prev + 1.0)).clamp(0.0, 65504.0);
            }
        }
        let mut rtmp_uv = vec![[0.0_f32; 2]; w2 * h2];
        for idx in 0..(w2 * h2) {
            let kprev = self.kalman_kgain_uv[idx];
            let rprev = self.kalman_rmap_uv[idx];
            rtmp_uv[idx] = [
                (1.0 + rprev[0] / (kprev[0] + 1.0)).clamp(0.0, 65504.0),
                (1.0 + rprev[1] / (kprev[1] + 1.0)).clamp(0.0, 65504.0),
            ];
        }

        // Warp Kalman state, covariance & R-map
        let mut xpred_y = vec![0.0_f32; total];
        let mut covw_y = vec![0.0_f32; total];
        let mut rwarp_y = vec![0.0_f32; total];
        let f_sx = 4.0 / (w as f32);
        let f_sy = 4.0 / (h as f32);
        for y in 0..h {
            let v = (y as f32 + 0.5) / (h as f32);
            for x in 0..w {
                let u = (x as f32 + 0.5) / (w as f32);
                let [fx, fy] = sample_flow_bilinear(&flow, gw, gh, u, v);
                let up = u + fx * f_sx;
                let vp = v + fy * f_sy;
                xpred_y[y * w + x] = sample_f32_bilinear(&self.kalman_xhat_y, w, h, up, vp);
                covw_y[y * w + x] = sample_f32_bilinear(&self.kalman_cov_y, w, h, up, vp);
                rwarp_y[y * w + x] = sample_f32_bilinear(&rtmp_y, w, h, up, vp);
            }
        }
        self.kalman_rmap_y.clone_from(&rwarp_y);

        let mut xpred_uv = vec![[0.0_f32; 2]; w2 * h2];
        let mut covw_uv = vec![[0.0_f32; 2]; w2 * h2];
        let mut rwarp_uv = vec![[0.0_f32; 2]; w2 * h2];
        for cy in 0..h2 {
            let v = (cy as f32 + 0.5) / (h2 as f32);
            for cx in 0..w2 {
                let u = (cx as f32 + 0.5) / (w2 as f32);
                let [fx, fy] = sample_flow_bilinear(&flow, gw, gh, u, v);
                let cfx = (((u + fx * f_sx).clamp(0.0, 1.0)) * (w2 as f32) - 0.5)
                    .clamp(0.0, (w2 - 1) as f32) as usize;
                let cfy = (((v + fy * f_sy).clamp(0.0, 1.0)) * (h2 as f32) - 0.5)
                    .clamp(0.0, (h2 - 1) as f32) as usize;
                xpred_uv[cy * w2 + cx] = self.kalman_xhat_uv[cfy * w2 + cfx];
                covw_uv[cy * w2 + cx] = self.kalman_cov_uv[cfy * w2 + cfx];
                rwarp_uv[cy * w2 + cx] = rtmp_uv[cfy * w2 + cfx];
            }
        }
        self.kalman_rmap_uv.clone_from(&rwarp_uv);

        // Motion & raw Kalman gain at half res
        let mut motion_y = vec![0.0_f32; w2 * h2];
        let mut kraw_y = vec![0.0_f32; w2 * h2];
        let mut ppred_y = vec![0.0_f32; w2 * h2];
        let mut kraw_uv = vec![[0.0_f32; 2]; w2 * h2];
        let mut ppred_uv = vec![[0.0_f32; 2]; w2 * h2];

        for cy in 0..h2 {
            let v = (cy as f32 + 0.5) / (h2 as f32);
            for cx in 0..w2 {
                let u = (cx as f32 + 0.5) / (w2 as f32);
                let c255 = sample_f32_bilinear(&src_y, w, h, u, v) * 255.0;
                let (mut sad_t, mut sad_s, mut box255) = (0.0_f32, 0.0_f32, 0.0_f32);
                for dy in -1isize..=1 {
                    let qv = ((cy as isize + dy).clamp(0, (h2 - 1) as isize) as f32 + 0.5)
                        / (h2 as f32);
                    for dx in -1isize..=1 {
                        let qu = ((cx as isize + dx).clamp(0, (w2 - 1) as isize) as f32 + 0.5)
                            / (w2 as f32);
                        let sy = sample_f32_bilinear(&src_y, w, h, qu, qv) * 255.0;
                        let py = sample_f32_bilinear(&xpred_y, w, h, qu, qv);
                        sad_t += (c255 - py).abs();
                        sad_s += (sy - c255).abs();
                        box255 += sy;
                    }
                }
                box255 *= 1.0 / 9.0;
                let denom = if sad_s > 2.0 { sad_s } else { 9.0 };
                let ratio = sad_t / denom;
                let mult = eval_motion_gain(ratio, &p.tpl_ratiox, &p.tpl_ratioy);
                let my_mask = if ratio < p.tpl_ratiox[3] {
                    0.0
                } else if ratio >= p.tpl_ratiox[0] {
                    1.0
                } else {
                    (1.0 - 1.0 / mult.max(1.0)).clamp(0.0, 1.0)
                };
                let m = mult * (sad_t / 9.0);
                let qy = eval_lut9_255(&p.tpl_q_y, box255);
                let ry = sample_f32_bilinear(&rwarp_y, w, h, u, v).max(p.tpl_r0);
                let py_p =
                    (sample_f32_bilinear(&covw_y, w, h, u, v) + m * m * qy).clamp(0.0, 65504.0);
                let ky = (py_p / (py_p + ry)).clamp(0.0, 1.0);

                let idx = cy * w2 + cx;
                let suv255 = [src_uv[idx][0] * 255.0, src_uv[idx][1] * 255.0];
                let puv = xpred_uv[idx];
                let duv0 = (suv255[0] - puv[0]).abs();
                let duv1 = (suv255[1] - puv[1]).abs();
                let quv = eval_lut9_255(&p.tpl_q_uv, box255);
                let ruv = [
                    rwarp_uv[idx][0].max(p.tpl_r0),
                    rwarp_uv[idx][1].max(p.tpl_r0),
                ];
                let puv0 = (covw_uv[idx][0] + duv0 * duv0 * quv).clamp(0.0, 65504.0);
                let puv1 = (covw_uv[idx][1] + duv1 * duv1 * quv).clamp(0.0, 65504.0);

                motion_y[idx] = my_mask;
                kraw_y[idx] = ky;
                ppred_y[idx] = py_p;
                ppred_uv[idx] = [puv0, puv1];
                kraw_uv[idx] = [
                    (puv0 / (puv0 + ruv[0])).clamp(0.0, 1.0),
                    (puv1 / (puv1 + ruv[1])).clamp(0.0, 1.0),
                ];
            }
        }

        // 3x3 morphological opening (`erode_rect_frag` + `dilate_rect_frag`) + `alpha_blend_comp`
        let mut ero_y = vec![0.0_f32; w2 * h2];
        let mut ero_uv = vec![[0.0_f32; 2]; w2 * h2];
        for cy in 0..h2 {
            for cx in 0..w2 {
                let mut my = 1.0_f32;
                let mut muv = [1.0_f32; 2];
                for dy in -1isize..=1 {
                    let yy = (cy as isize + dy).clamp(0, (h2 - 1) as isize) as usize;
                    for dx in -1isize..=1 {
                        let xx = (cx as isize + dx).clamp(0, (w2 - 1) as isize) as usize;
                        let qi = yy * w2 + xx;
                        my = my.min(kraw_y[qi]);
                        muv[0] = muv[0].min(kraw_uv[qi][0]);
                        muv[1] = muv[1].min(kraw_uv[qi][1]);
                    }
                }
                ero_y[cy * w2 + cx] = my;
                ero_uv[cy * w2 + cx] = muv;
            }
        }
        let mut kmorph_y = vec![0.0_f32; w2 * h2];
        let mut kmorph_uv = vec![[0.0_f32; 2]; w2 * h2];
        let mut kgain_y = vec![0.0_f32; w2 * h2];
        let mut kgain_uv = vec![[0.0_f32; 2]; w2 * h2];
        for cy in 0..h2 {
            for cx in 0..w2 {
                let mut dy_max = 0.0_f32;
                let mut duv_max = [0.0_f32; 2];
                for dy in -1isize..=1 {
                    let yy = (cy as isize + dy).clamp(0, (h2 - 1) as isize) as usize;
                    for dx in -1isize..=1 {
                        let xx = (cx as isize + dx).clamp(0, (w2 - 1) as isize) as usize;
                        let qi = yy * w2 + xx;
                        dy_max = dy_max.max(ero_y[qi]);
                        duv_max[0] = duv_max[0].max(ero_uv[qi][0]);
                        duv_max[1] = duv_max[1].max(ero_uv[qi][1]);
                    }
                }
                let idx = cy * w2 + cx;
                let m = motion_y[idx];
                kmorph_y[idx] = dy_max;
                kmorph_uv[idx] = duv_max;
                kgain_y[idx] = kraw_y[idx] + (dy_max - kraw_y[idx]) * (1.0 - m);
                kgain_uv[idx] = [
                    kraw_uv[idx][0] + (duv_max[0] - kraw_uv[idx][0]) * (1.0 - m),
                    kraw_uv[idx][1] + (duv_max[1] - kraw_uv[idx][1]) * (1.0 - m),
                ];
            }
        }
        self.kalman_kgain_y.clone_from(&kgain_y);
        self.kalman_kgain_uv.clone_from(&kgain_uv);

        // Kalman update
        let mut tfilt_y = vec![0.0_f32; total];
        let mut tfilt_uv = vec![[0.0_f32; 2]; w2 * h2];
        for y in 0..h {
            let v = (y as f32 + 0.5) / (h as f32);
            for x in 0..w {
                let u = (x as f32 + 0.5) / (w as f32);
                let i = y * w + x;
                let y255 = src_y[i] * 255.0;
                let ky = sample_f32_bilinear(&kgain_y, w2, h2, u, v);
                let ky_m = sample_f32_bilinear(&kmorph_y, w2, h2, u, v);
                let py = sample_f32_bilinear(&ppred_y, w2, h2, u, v);
                let w3_min = eval_lut9_255(&p.tpl_weight_3d_min, y255);
                let w3_max = eval_lut9_255(&p.tpl_weight_3d_max, y255);
                let wy = (w3_min + (w3_max - w3_min) * ky).clamp(0.0, 1.0);
                let xny = (xpred_y[i] + wy * (y255 - xpred_y[i])).clamp(0.0, 255.0);
                self.kalman_xhat_y[i] = xny;
                tfilt_y[i] = xny * (1.0 / 255.0);
                self.kalman_cov_y[i] = ((1.0 - ky_m) * py).max(0.0);
            }
        }
        for cy in 0..h2 {
            for cx in 0..w2 {
                let idx = cy * w2 + cx;
                let ly = (cy * 2).min(h - 1);
                let lx = (cx * 2).min(w - 1);
                let y255 = src_y[ly * w + lx] * 255.0;
                let w3_min = eval_lut9_255(&p.tpl_weight_3d_min, y255);
                let w3_max = eval_lut9_255(&p.tpl_weight_3d_max, y255);
                let kuv = kgain_uv[idx];
                let kuv_m = kmorph_uv[idx];
                let puv = ppred_uv[idx];
                let w0 = (w3_min + (w3_max - w3_min) * kuv[0]).clamp(0.0, 1.0);
                let w1 = (w3_min + (w3_max - w3_min) * kuv[1]).clamp(0.0, 1.0);
                let xn0 = (xpred_uv[idx][0] + w0 * (src_uv[idx][0] * 255.0 - xpred_uv[idx][0]))
                    .clamp(0.0, 255.0);
                let xn1 = (xpred_uv[idx][1] + w1 * (src_uv[idx][1] * 255.0 - xpred_uv[idx][1]))
                    .clamp(0.0, 255.0);
                self.kalman_xhat_uv[idx] = [xn0, xn1];
                tfilt_uv[idx] = [xn0 * (1.0 / 255.0), xn1 * (1.0 / 255.0)];
                self.kalman_cov_uv[idx] = [
                    ((1.0 - kuv_m[0]) * puv[0]).max(0.0),
                    ((1.0 - kuv_m[1]) * puv[1]).max(0.0),
                ];
            }
        }

        let (final_y, final_uv) = if p.snr_enable {
            let (spa_y, spa_uv) =
                Self::run_basic_spatial(&tfilt_y, &tfilt_uv, &src_y, w, h, true, p);
            let mut blend_y = vec![0.0_f32; total];
            let mut blend_uv = vec![[0.0_f32; 2]; w2 * h2];
            for y in 0..h {
                let v = (y as f32 + 0.5) / (h as f32);
                for x in 0..w {
                    let u = (x as f32 + 0.5) / (w as f32);
                    let i = y * w + x;
                    let ky = sample_f32_bilinear(&kgain_y, w2, h2, u, v);
                    let kmap_y = 1.0 / (1.0 + (5.0 - 10.0 * ky).exp());
                    let sy = spa_y[i];
                    let w2_min = eval_lut9_01(&p.tpl_weight_2d_min, sy);
                    let w2_max = eval_lut9_01(&p.tpl_weight_2d_max, sy);
                    let wy = (if w2_max > w2_min {
                        w2_min + kmap_y * (w2_max - w2_min)
                    } else {
                        w2_min
                    })
                    .clamp(0.0, 1.0);
                    let ty = self.kalman_xhat_y[i] * (1.0 / 255.0);
                    let oy = (ty + (sy - ty) * wy).clamp(0.0, 1.0);
                    blend_y[i] = oy;
                    self.kalman_xhat_y[i] = oy * 255.0;
                }
            }
            for cy in 0..h2 {
                for cx in 0..w2 {
                    let idx = cy * w2 + cx;
                    let kuv = kgain_uv[idx];
                    let kmap_uv0 = 1.0 / (1.0 + (5.0 - 10.0 * kuv[0]).exp());
                    let kmap_uv1 = 1.0 / (1.0 + (5.0 - 10.0 * kuv[1]).exp());
                    let ly = (cy * 2).min(h - 1);
                    let lx = (cx * 2).min(w - 1);
                    let sy = spa_y[ly * w + lx];
                    let w2_min = eval_lut9_01(&p.tpl_weight_2d_min, sy);
                    let w2_max = eval_lut9_01(&p.tpl_weight_2d_max, sy);
                    let umin = w2_min * p.tpl_weight_2d_min_uvratio;
                    let umax = w2_max * p.tpl_weight_2d_max_uvratio;
                    let wuv0 = (if umax > umin {
                        umin + kmap_uv0 * (umax - umin)
                    } else {
                        umin
                    })
                    .clamp(0.0, 1.0);
                    let wuv1 = (if umax > umin {
                        umin + kmap_uv1 * (umax - umin)
                    } else {
                        umin
                    })
                    .clamp(0.0, 1.0);
                    let tuv = [
                        self.kalman_xhat_uv[idx][0] * (1.0 / 255.0),
                        self.kalman_xhat_uv[idx][1] * (1.0 / 255.0),
                    ];
                    let suv = spa_uv[idx];
                    let ouv = [
                        (tuv[0] + (suv[0] - tuv[0]) * wuv0).clamp(0.0, 1.0),
                        (tuv[1] + (suv[1] - tuv[1]) * wuv1).clamp(0.0, 1.0),
                    ];
                    blend_uv[idx] = ouv;
                    self.kalman_xhat_uv[idx] = [ouv[0] * 255.0, ouv[1] * 255.0];
                }
            }
            (blend_y, blend_uv)
        } else {
            (tfilt_y, tfilt_uv)
        };

        Self::nv12f_to_rgb(&final_y, &final_uv, dst, w, h);
        self.prev_guide_u8 = Self::extract_y_guide(&final_y, w, h, gw, gh);
    }
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (1.0 / 16_777_216.0);
        return if sign != 0 { -val } else { val };
    }
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let f32_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let shifted = (mant | 0x0080_0000) >> (1 - half_exp);
        let half_mant = ((shifted + 0x1000) >> 13) as u16;
        return sign | half_mant;
    }
    let rounded = mant + 0x0fff + ((mant >> 13) & 1);
    let carry = (rounded >> 23) as i32;
    let final_exp = half_exp + carry;
    if final_exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((final_exp as u16) << 10) | (((rounded >> 13) & 0x03ff) as u16)
}

/// 主机域 `RGBA16Float` 视频降噪计算提供者。
pub struct HostDenoiseCompute {
    access: Arc<dyn ResourceAccess>,
    domain: ResourceDomainId,
    denoiser: Mutex<HostVideoDenoiser>,
}

impl HostDenoiseCompute {
    /// 构造主机域视频降噪计算提供者。
    #[must_use]
    pub fn new(
        access: Arc<dyn ResourceAccess>,
        domain: ResourceDomainId,
        schedule: Arc<DenoiseFrameSchedule>,
    ) -> Self {
        Self {
            access,
            domain,
            denoiser: Mutex::new(HostVideoDenoiser::new(schedule)),
        }
    }
}

impl ComputeProviding for HostDenoiseCompute {
    fn supports(&self, request: &ComputeRequest) -> bool {
        request.kernel == K_DENOISE_KERNEL
            && request.image_input_count == 1
            && request.buffer_input_count == 0
            && request.output_count == 1
            && request.parameter_bytes == DENOISE_PARAM_BYTES
            && is_rgba16f(&request.output)
    }

    fn submit(
        &self,
        request: &ComputeRequest,
        images: &[ImageSurface],
        buffers: &[BufferSurface],
        parameters: &[u8],
        outputs: &mut [WritableLease],
    ) -> Result<Vec<ResourceLease>> {
        if !self.supports(request)
            || images.len() != 1
            || !buffers.is_empty()
            || parameters.len() != DENOISE_PARAM_BYTES
            || outputs.len() != 1
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "主机降噪阶段输入或输出形状不匹配",
            ));
        }
        let src_img = &images[0];
        let out_lease = &mut outputs[0];
        if !src_img.valid()
            || !is_rgba16f(src_img.descriptor())
            || src_img.domain() != self.domain
            || out_lease.descriptor().domain != self.domain
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::IncompatibleSurface,
                "主机降噪阶段表面格式或资源域不兼容",
            ));
        }

        let width = request.output.width as usize;
        let height = request.output.height as usize;
        let row_bytes = width.checked_mul(8).ok_or_else(|| {
            Error::new(domain::PLATFORM, ErrorCode::OutOfBounds, "主机降噪行跨度溢出")
        })?;
        let frame_index = u32::from_le_bytes([
            parameters[0],
            parameters[1],
            parameters[2],
            parameters[3],
        ]);

        let mut src_rgb = vec![[0.0_f32; 3]; width * height];
        let mut alpha_bits = vec![0u16; width * height];
        {
            let read_view = self.access.map_read(src_img)?;
            let src_plane = read_view.plane(0)?;
            if src_plane.data.is_null() || src_plane.row_stride < row_bytes || height == 0 {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "主机降噪输入平面无效",
                ));
            }
            let src_stride = src_plane.row_stride;
            let src_extent = src_stride * (height - 1) + row_bytes;
            // SAFETY: `read_view` 存活期间 `src_plane.data` 覆盖 `src_extent` 可读字节。
            let src_bytes =
                unsafe { core::slice::from_raw_parts(src_plane.data.cast_const(), src_extent) };
            for row in 0..height {
                let srow = &src_bytes[row * src_stride..row * src_stride + row_bytes];
                for (x, px) in srow.chunks_exact(8).enumerate() {
                    let i = row * width + x;
                    src_rgb[i] = [
                        f16_bits_to_f32(u16::from_le_bytes([px[0], px[1]])).clamp(0.0, 1.0),
                        f16_bits_to_f32(u16::from_le_bytes([px[2], px[3]])).clamp(0.0, 1.0),
                        f16_bits_to_f32(u16::from_le_bytes([px[4], px[5]])).clamp(0.0, 1.0),
                    ];
                    alpha_bits[i] = u16::from_le_bytes([px[6], px[7]]);
                }
            }
        }

        let mut dst_rgb = vec![[0.0_f32; 3]; width * height];
        {
            let mut guard = self.denoiser.lock().unwrap_or_else(PoisonError::into_inner);
            guard.process_rgb(&src_rgb, &mut dst_rgb, width, height, frame_index);
        }

        {
            let write_view = self.access.map_output(out_lease, &request.output)?;
            let dst_plane = write_view.plane(0)?;
            if dst_plane.data.is_null() || dst_plane.row_stride < row_bytes {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "主机降噪输出平面无效",
                ));
            }
            let dst_stride = dst_plane.row_stride;
            let dst_extent = dst_stride * (height - 1) + row_bytes;
            // SAFETY: `write_view` 独占写租约，`dst_plane.data` 覆盖 `dst_extent` 可写字节。
            let dst_bytes = unsafe { core::slice::from_raw_parts_mut(dst_plane.data, dst_extent) };
            for row in 0..height {
                let drow = &mut dst_bytes[row * dst_stride..row * dst_stride + row_bytes];
                for (x, dpx) in drow.chunks_exact_mut(8).enumerate() {
                    let i = row * width + x;
                    let [r, g, b] = dst_rgb[i];
                    let rb = f32_to_f16_bits(r).to_le_bytes();
                    let gb = f32_to_f16_bits(g).to_le_bytes();
                    let bb = f32_to_f16_bits(b).to_le_bytes();
                    let ab = alpha_bits[i].to_le_bytes();
                    dpx[0] = rb[0];
                    dpx[1] = rb[1];
                    dpx[2] = gb[0];
                    dpx[3] = gb[1];
                    dpx[4] = bb[0];
                    dpx[5] = bb[1];
                    dpx[6] = ab[0];
                    dpx[7] = ab[1];
                }
            }
        }

        let published = core::mem::take(out_lease).publish(immediate_completion())?;
        Ok(vec![published])
    }
}

/// 向 [`Machine`] 注册视频降噪提供者（Apple Silicon 上自动优先启用 `CoreML`+Metal AI 神经降噪，否则使用 Metal/主机空时域降噪），
/// 并返回当前激活的 [`DenoiseEngineKind`]。
///
/// # Errors
///
/// 主机资源访问器缺失或 Metal 着色器编译失败时返回错误。
pub fn register_denoise(
    machine: &mut Machine,
    schedule: Arc<DenoiseFrameSchedule>,
    enable_gpu: bool,
) -> Result<DenoiseEngineKind> {
    register_denoise_with_lut(machine, schedule, enable_gpu, None)
}

/// 向 [`Machine`] 注册带可选同 Pass 3D LUT 融合的视频降噪提供者，并返回当前激活的 [`DenoiseEngineKind`]。
///
/// # Errors
///
/// 主机资源访问器缺失、3D LUT 尺寸不合法或 Metal 着色器编译失败时返回错误。
pub fn register_denoise_with_lut(
    machine: &mut Machine,
    schedule: Arc<DenoiseFrameSchedule>,
    enable_gpu: bool,
    fused_lut: Option<&CubeLut3D>,
) -> Result<DenoiseEngineKind> {
    let host_access = machine.host_access().cloned().ok_or_else(|| {
        Error::new(
            domain::PLATFORM,
            ErrorCode::NotReady,
            "缺少主机资源访问器，无法注册视频降噪阶段",
        )
    })?;
    let host_dev = machine.host_device();
    machine.registry().add::<dyn ComputeProviding>(
        K_DENOISE_HOST_PROVIDER,
        host_dev,
        Arc::new(HostDenoiseCompute::new(
            host_access,
            domains::HOST,
            Arc::clone(&schedule),
        )),
    )?;

    let mut active_kind = DenoiseEngineKind::Traditional;
    if enable_gpu {
        if let (Some(gpu_dev), Some(gpu)) = (machine.gpu_device(), machine.gpu_ref()) {
            if gpu.using_metal {
                if let (Some(ctx), Some(pool)) = (gpu.metal.clone(), gpu.metal_pool.clone()) {
                    let denoiser = MetalVideoDenoiser::new(&ctx)?;
                    let provider =
                        Arc::new(MetalDenoiseCompute::new_with_lut(denoiser, pool, schedule, fused_lut)?);
                    active_kind = provider.engine_kind();
                    machine.registry().add::<dyn ComputeProviding>(
                        K_DENOISE_METAL_PROVIDER,
                        gpu_dev,
                        provider,
                    )?;
                }
            }
        }
    }
    Ok(active_kind)
}

/// 在 `K_COLOR_LUT_STAGE`（若存在）或 `P010` / `NV12` 编码打包阶段之前插入视频降噪阶段。
///
/// 当 `fuse_yuv_output == true` 且下游紧接 `OQ101_P010_ENCODE_STAGE` / `OQ101_NV12_ENCODE_STAGE`
/// （无 `K_COLOR_LUT_STAGE`）时，直接用融合直出 `P010/NV12` 的 `K_DENOISE_STAGE` 替换编码打包阶段，
/// 省去整幅 `RGBA16Float` 中间纹理读写与独立转码 Pass，并返回 `Ok(true)`。
///
/// # Errors
///
/// 阶段图中未找到下游色彩/编码阶段时返回错误。
pub fn insert_denoise_stage(graph: &mut StageGraph, fuse_yuv_output: bool) -> Result<bool> {
    let Some(insert_idx) = graph.stages.iter().position(|s| {
        s.stage == K_COLOR_LUT_STAGE
            || s.stage == OQ101_P010_ENCODE_STAGE
            || s.stage == OQ101_NV12_ENCODE_STAGE
    }) else {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "阶段图中缺少 3D LUT 或 P010/NV12 编码打包阶段，无法插入视频降噪",
        ));
    };
    if insert_idx == 0 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "视频降噪阶段缺少前置 RGBA16Float 产出阶段",
        ));
    }
    let upstream_stage = graph.stages[insert_idx - 1].stage;
    let upstream_desc = graph.stages[insert_idx - 1].output;
    let target_stage = graph.stages[insert_idx].stage;
    let target_desc = graph.stages[insert_idx].output;

    if fuse_yuv_output
        && (target_stage == OQ101_P010_ENCODE_STAGE || target_stage == OQ101_NV12_ENCODE_STAGE)
    {
        let label = if target_stage == OQ101_P010_ENCODE_STAGE {
            "OQ101 空时域视频降噪 → P010"
        } else {
            "OQ101 空时域视频降噪 → NV12"
        };
        graph.stages[insert_idx] = StageRequirement {
            stage: K_DENOISE_STAGE,
            name: label.to_owned(),
            capability: capabilities::COMPUTE_PROVIDING,
            output: target_desc,
            output_count: 1,
            depends_on: vec![upstream_stage],
            compute_probe: Some(ComputeRequest {
                kernel: K_DENOISE_KERNEL.to_owned(),
                output: target_desc,
                output_count: 1,
                image_input_count: 1,
                buffer_input_count: 0,
                parameter_bytes: DENOISE_PARAM_BYTES,
            }),
            requires_acceleration: true,
            ..StageRequirement::default()
        };
        return Ok(true);
    }

    let denoise_stage = StageRequirement {
        stage: K_DENOISE_STAGE,
        name: "OQ101 空时域视频降噪".to_owned(),
        capability: capabilities::COMPUTE_PROVIDING,
        output: upstream_desc,
        output_count: 1,
        depends_on: vec![upstream_stage],
        compute_probe: Some(ComputeRequest {
            kernel: K_DENOISE_KERNEL.to_owned(),
            output: upstream_desc,
            output_count: 1,
            image_input_count: 1,
            buffer_input_count: 0,
            parameter_bytes: DENOISE_PARAM_BYTES,
        }),
        requires_acceleration: false,
        ..StageRequirement::default()
    };
    graph.stages.insert(insert_idx, denoise_stage);
    graph.stages[insert_idx + 1].depends_on = vec![K_DENOISE_STAGE];
    Ok(false)
}

/// 读取上游成图（`DirectReframe` / `GlobalRotation` / `Cylinder`）并附带帧序号送入 `K_DENOISE_STAGE` 的绑定。
pub struct DenoiseStageBinding;

impl StageBinding for DenoiseStageBinding {
    fn bind(&self, frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let reframed = produced.of(OQ101_DIRECT_REFRAME_STAGE);
        let rotated = produced.of(OQ101_GLOBAL_ROTATION_STAGE);
        let src = if !reframed.is_empty() {
            reframed
        } else if !rotated.is_empty() {
            rotated
        } else {
            produced.of(OQ101_CYLINDER_STAGE)
        };
        let [surface] = src else {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "视频降噪阶段尚未收到上游 RGBA16Float 画面",
            ));
        };
        let frame_idx = (frames.id().sequence.min(u64::from(u32::MAX))) as u32;
        Ok(StageInputs {
            images: vec![surface.clone()],
            parameters: frame_idx.to_le_bytes().to_vec(),
            ..StageInputs::default()
        })
    }
}

/// 当未启用 `K_COLOR_LUT_STAGE` 时，读取 `K_DENOISE_STAGE` 输出打包为 `P010` / `NV12` 的绑定。
pub struct DenoisePackEncodeBinding;

impl StageBinding for DenoisePackEncodeBinding {
    fn bind(&self, _frames: &FrameSet, produced: &StageOutputs) -> Result<StageInputs> {
        let denoise_out = produced.of(K_DENOISE_STAGE);
        let [panorama] = denoise_out else {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::NotReady,
                "P010/NV12 打包阶段尚未收到降噪输出画面",
            ));
        };
        let params = P010EncodeKernelParameters {
            width: panorama.descriptor().width,
            height: panorama.descriptor().height,
        };
        Ok(StageInputs {
            images: vec![panorama.clone()],
            parameters: params.to_bytes(),
            ..StageInputs::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_video_denoiser_reduces_flat_noise_and_crosses_temporal_warmup() {
        let w = 64usize;
        let h = 48usize;
        for level in [DenoiseLevel::Light, DenoiseLevel::Basic] {
            let schedule = Arc::new(DenoiseFrameSchedule::new(
                level,
                "oq101",
                30.0,
                3840,
                vec![(Some(3200.0), Some(1.0)); 28],
                Vec::new(),
                (60.0, 1.0),
                None,
            ));
            let mut denoiser = HostVideoDenoiser::new(schedule);

            let mut last_in_var = 0.0_f32;
            let mut last_out_var = 0.0_f32;
            let mut prev_mean = 0.0_f32;
            for f in 0..28u32 {
                let mut noisy = vec![[0.5_f32; 3]; w * h];
                for y in 0..h {
                    for x in 0..w {
                        let base = if x < w / 2 { 0.30_f32 } else { 0.72_f32 };
                        let seed = (f as usize)
                            .wrapping_mul(7919)
                            .wrapping_add(y * 131 + x * 17)
                            .wrapping_mul(1_103_515_245)
                            .wrapping_add(12345);
                        let n = (((seed >> 16) & 63) as f32 - 31.5) * (10.0 / (31.5 * 255.0));
                        noisy[y * w + x] = [
                            (base + n).clamp(0.0, 1.0),
                            (base + n * 0.9).clamp(0.0, 1.0),
                            (base - n * 0.8).clamp(0.0, 1.0),
                        ];
                    }
                }
                let mut out = vec![[0.0_f32; 3]; w * h];
                denoiser.process_rgb(&noisy, &mut out, w, h, f);

                let mut sum_o = 0.0_f32;
                let mut cnt = 0.0_f32;
                for y in 8..(h - 8) {
                    for x in 6..(w / 2 - 6) {
                        sum_o += out[y * w + x][1];
                        cnt += 1.0;
                    }
                }
                let mo = sum_o / cnt;
                if f >= 18 {
                    if f > 18 {
                        assert!(
                            (mo - prev_mean).abs() < 0.01,
                            "{level:?}: brightness jump at frame {f}: {prev_mean} -> {mo}"
                        );
                    }
                    prev_mean = mo;
                }

                if f == 27 {
                    let mut sum_i = 0.0_f32;
                    for y in 8..(h - 8) {
                        for x in 6..(w / 2 - 6) {
                            sum_i += noisy[y * w + x][1];
                        }
                    }
                    let mi = sum_i / cnt;
                    let mut vi = 0.0_f32;
                    let mut vo = 0.0_f32;
                    for y in 8..(h - 8) {
                        for x in 6..(w / 2 - 6) {
                            let di = noisy[y * w + x][1] - mi;
                            let do_ = out[y * w + x][1] - mo;
                            vi += di * di;
                            vo += do_ * do_;
                        }
                    }
                    last_in_var = vi / cnt;
                    last_out_var = vo / cnt;
                    let left_v = out[(h / 2) * w + (w / 2 - 4)][1];
                    let right_v = out[(h / 2) * w + (w / 2 + 4)][1];
                    assert!(
                        right_v - left_v > 0.30,
                        "{level:?}: step edge blurred: {left_v} vs {right_v}"
                    );
                }
            }
            assert!(
                last_out_var < last_in_var * 0.42,
                "{level:?}: expected strong variance reduction across frame 27: in={last_in_var}, out={last_out_var}"
            );
        }
    }

    #[test]
    fn metal_ai_neural_denoiser_runs_landscape_portrait_and_bypass() {
        let Some(ext_dir) = DenoiseFrameSchedule::discover_external_dir("") else {
            return;
        };
        if !ext_dir.join("nnres/model_a.mlmodelc").is_dir() {
            return;
        }
        let Ok(mut machine) = Machine::probe(crate::machine::MachineOptions::default()) else {
            return;
        };
        let Some(gpu) = machine.gpu_ref() else {
            return;
        };
        if !gpu.using_metal {
            return;
        }
        let (Some(ctx), Some(pool)) = (gpu.metal.clone(), gpu.metal_pool.clone()) else {
            return;
        };
        if !core_ml_available() || !is_apple_silicon_nn_denoise_supported(&ctx.device_name(), 13) {
            return;
        }

        for level in [DenoiseLevel::Light, DenoiseLevel::Basic] {
            let schedule = Arc::new(
                DenoiseFrameSchedule::new(
                    level,
                    "oq101",
                    30.0,
                    1280,
                    vec![(Some(1600.0), Some(2.0)); 6],
                    Vec::new(),
                    (90.0, 0.85),
                    Some(&ext_dir),
                )
                .with_source_width(7680),
            );
            let kind = register_denoise(&mut machine, Arc::clone(&schedule), true)
                .unwrap_or(DenoiseEngineKind::Traditional);
            let denoiser = MetalVideoDenoiser::new(&ctx).expect("MetalVideoDenoiser::new");
            let provider = MetalDenoiseCompute::new(denoiser, Arc::clone(&pool), schedule);
            if !force_traditional_denoise() {
                assert_eq!(provider.engine_kind(), DenoiseEngineKind::AiNn);
                let _ = kind;
            }

            let allocator = pano_provider_metal::MetalAllocator::new(Arc::clone(&pool), 0);
            use pano_contracts::ResourceAllocator as _;

            // Test 1280x720 landscape (4 frames), 720x1280 portrait (3 frames), and 640x360 (<720p bypass).
            for &(w, h, n_frames) in &[(1280u32, 720u32, 4u32), (720, 1280, 3), (640, 360, 2)] {
                let desc = ImageDescriptor {
                    width: w,
                    height: h,
                    sample: SampleType::Float16,
                    channels: ChannelOrder::Rgba,
                    bits_per_sample: 16,
                    valid_region: pano_contracts::Rect {
                        x: 0,
                        y: 0,
                        width: w,
                        height: h,
                    },
                    ..ImageDescriptor::default()
                };
                let req = ComputeRequest {
                    kernel: K_DENOISE_KERNEL.to_owned(),
                    output: desc,
                    output_count: 1,
                    image_input_count: 1,
                    buffer_input_count: 0,
                    parameter_bytes: DENOISE_PARAM_BYTES,
                };
                for f in 0..n_frames {
                    let in_lease = allocator
                        .allocate_image(&desc, pano_contracts::Access::DEVICE_WRITE)
                        .expect("alloc in");
                    let out_lease = allocator
                        .allocate_image(&desc, pano_contracts::Access::DEVICE_WRITE)
                        .expect("alloc out");
                    let in_surface =
                        ImageSurface::new(desc, in_lease.publish(immediate_completion()).expect("pub"));
                    let mut outputs = [out_lease];
                    let res = provider
                        .submit(
                            &req,
                            &[in_surface],
                            &[],
                            &f.to_le_bytes(),
                            &mut outputs,
                        )
                        .expect("submit AI denoise");
                    if let Some(batch) = pool.batch_for(res[0].descriptor()) {
                        batch.finish().expect("finish batch");
                    }
                    res[0].ready().wait().expect("wait completion");
                }
            }
        }
    }
}
