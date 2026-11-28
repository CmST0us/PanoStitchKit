// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 16-bit 浮点空时域视频降噪引擎（1:1 对齐 DJI Studio `Light` 与 `Basic` GPU 管线）。
//!
//! - `Light`：`RGBA16Float` 全链路（`LightSpatialDenoiserOpt` 5-tap 双边金字塔 + 双路边缘保护 +
//!   20 帧空域预热后接入 `LightTemporalDenoiserOpt` 光流运动掩码融合）；
//! - `Basic`：`RGBA16Float <-> NV12Float`（`Denoiser_V01_GpuOpt` `L0` NLM + `16/8/2/1` 四级金字塔 +
//!   20 帧空域预热后接入 `TVDenoiserGpuOpt` 卡尔曼时域滤波）。

use core::ffi::c_void;

use pano_contracts::Bt709LimitedParameters;
use pano_core::{ErrorCode, Result, Status};

use crate::compute_pass::{ComputeDispatch, encode_compute};
use crate::context::{ContextState, MetalContext};
use crate::objc_runtime::{
    AutoreleasePool, MetalObject, MtlSize, PIXEL_FORMAT_RGBA16_FLOAT, platform_error, region_2d,
    sel, send, unavailable,
};
use crate::render_pass::commit_and_wait;
use crate::resource_cache::{
    MetalResourceCache, STORAGE_MODE_PRIVATE, STORAGE_MODE_SHARED, TEXTURE_USAGE_SHADER_READ,
    TEXTURE_USAGE_SHADER_WRITE, TextureDescriptor,
};

/// 注册到 [`MetalContext`] 的降噪着色器库名。
pub const DENOISE_LIBRARY_NAME: &str = "pano.denoise";

/// 空域预热帧数（帧 `0` 执行空域降噪并初始化时域历史/卡尔曼状态，帧 `>= 1` 立即启用空时域滤波）。
pub const SPATIAL_WARMUP_FRAMES: u32 = 1;

const PIXEL_FORMAT_R8_UNORM: usize = 10;
const PIXEL_FORMAT_R16_FLOAT: usize = 25;
const PIXEL_FORMAT_R32_FLOAT: usize = 55;
const PIXEL_FORMAT_RG16_FLOAT: usize = 65;

const RW_USAGE: usize = TEXTURE_USAGE_SHADER_READ | TEXTURE_USAGE_SHADER_WRITE;

/// 内嵌降噪 MSL 着色器源码。
#[must_use]
pub const fn denoise_shader_source() -> &'static str {
    include_str!("shaders/denoise.metal")
}

/// 融合进降噪 `P010` / `NV12` 输出阶段的 3D LUT 参数（`lut_info[0] <= 1` 表示未启用）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalDenoiseLutParams {
    /// `xyz = domain_min`，`w = (lut_size - 1) as f32`。
    pub domain_min: [f32; 4],
    /// `xyz = 1.0 / (domain_max - domain_min)`，`w = 0.0`。
    pub inv_domain_span: [f32; 4],
    /// `x = lut_size`（`0` 表示禁用），`yzw = 0`。
    pub lut_info: [u32; 4],
}

/// Metal 降噪输出目标：支持常规 `RGBA16Float`（供后续 3D LUT / 预览），
/// 以及零拷贝融合直出 `P010` / `NV12` 双平面编码纹理（可选同 Pass 融合 3D LUT）。
#[derive(Clone, Copy, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum MetalDenoiseOutput {
    /// 输出到 `RGBA16Float` 纹理。
    Rgba16Float(MetalObject),
    /// 融合直出半平面 `P010`（10-bit）或 `NV12`（8-bit）双平面纹理。
    Yuv420SemiPlanar {
        /// 亮度平面纹理（`R16Unorm` 或 `R8Unorm`，`width × height`）。
        luma: MetalObject,
        /// 色度平面纹理（`RG16Unorm` 或 `RG8Unorm`，`width/2 × height/2`）。
        chroma: MetalObject,
        /// 色彩矩阵、范围与量化打包参数（与 `p010_convert.metal` 逐位一致）。
        params: Bt709LimitedParameters,
        /// 可选同 Pass 融合 3D LUT（参数与常驻 `float4` 表 `MTLBuffer`）。
        lut: Option<(MetalDenoiseLutParams, MetalObject)>,
    },
}

/// 传给 [`MetalVideoDenoiser::process_light`] 的单帧超参数（与 `pano-camera-dji::LightFrameParams` 对应）。
#[derive(Clone, Copy, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct MetalLightDenoiseParams {
    /// 是否启用空域分支。
    pub snr_enable: bool,
    /// 是否启用时域分支。
    pub tnr_enable: bool,
    /// 粗尺度降采样倍率（`8`）。
    pub spe_scales: u32,
    /// 结构张量相对半分辨率降采样倍率（`2`）。
    pub spe_edge_ratio: u32,
    /// 边缘检测是否读取原始输入帧 `tsrc`。
    pub spe_use_tfilter: bool,
    /// 线性搜索半长。
    pub spe_search_length: i32,
    /// 绿通道 1x 融合 9 段 LUT。
    pub cof_base_lut: [f32; 9],
    /// 红蓝通道 1x 融合权重。
    pub cof_base_uv: f32,
    /// 绿通道边缘保护。
    pub edge_protection: f32,
    /// 红蓝通道边缘保护。
    pub edge_protection_uv: f32,
    /// 边缘阈值 9 段 LUT。
    pub edge_detect_thr_lut: [f32; 9],
    /// 边缘置信度衰减。
    pub edge_detect_cof: f32,
    /// 最小双边权重。
    pub mini_sim: f32,
    /// 主特征值阈值。
    pub sa_l1_min: f32,
    /// 次特征值阈值。
    pub sa_l2_min: f32,
    /// 特征值比值阈值。
    pub sa_l1divl2: f32,
    /// 双边 `p1`。
    pub p1: f32,
    /// 双边 `p2`。
    pub p2: f32,
    /// 色度双边倍率。
    pub weight_uv_ratio: f32,
    /// 初始运动掩码标量 `r0`。
    pub tpl_r0: f32,
    /// 光流降采样倍率（`8`）。
    pub align_ratio: u32,
    /// 运动检测降采样倍率（`4`）。
    pub md_ratio: u32,
    /// 运动检测邻域半径（`1`）。
    pub md_kernel: i32,
    /// 形态学开运算开关。
    pub morph_enable: bool,
    /// 时域 `q_y` 9 段 LUT。
    pub tpl_q_y: [f32; 9],
    /// 2D 融合最小权重 9 段 LUT。
    pub tpl_weight_2d_min: [f32; 9],
    /// 2D 融合最大权重 9 段 LUT。
    pub tpl_weight_2d_max: [f32; 9],
    /// 2D 色度最小倍率。
    pub tpl_weight_2d_min_uvratio: f32,
    /// 2D 色度最大倍率。
    pub tpl_weight_2d_max_uvratio: f32,
    /// 3D 融合最小权重 9 段 LUT。
    pub tpl_weight_3d_min: [f32; 9],
    /// 3D 融合最大权重 9 段 LUT。
    pub tpl_weight_3d_max: [f32; 9],
    /// 光流低亮度阈值。
    pub flow_adj_lowluma: f32,
    /// 光流高亮度阈值。
    pub flow_adj_highluma: f32,
    /// 光流梯度阈值。
    pub flow_adj_grad: f32,
    /// 光流低 `Cr` 阈值。
    pub flow_adj_lowu: f32,
    /// 光流高 `Cr` 阈值。
    pub flow_adj_highu: f32,
    /// 光流低 `Cb` 阈值。
    pub flow_adj_lowv: f32,
    /// 光流高 `Cb` 阈值。
    pub flow_adj_highv: f32,
    /// 光流最大幅值。
    pub flow_adj_maxdir: f32,
    /// 光流阻尼乘子。
    pub flow_adj_ratio: f32,
    /// 运动比值折线横坐标。
    pub tpl_ratiox: [f32; 4],
    /// 运动增益折线纵坐标。
    pub tpl_ratioy: [f32; 4],
}

/// 传给 [`MetalVideoDenoiser::process_basic`] 的单帧超参数（与 `pano-camera-dji::BasicFrameParams` 对应）。
#[derive(Clone, Copy, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct MetalBasicDenoiseParams {
    /// 是否启用空域分支。
    pub snr_enable: bool,
    /// 是否启用时域卡尔曼分支。
    pub tnr_enable: bool,
    /// 是否启用 `L0` NLM 预滤波。
    pub enable_pre_nlm: bool,
    /// NLM 搜索半宽。
    pub nlm_search_half: i32,
    /// NLM 块半宽。
    pub nlm_patch_half: i32,
    /// NLM 最小缩放。
    pub nlm_min_scale_value: f32,
    /// NLM 噪声标准差。
    pub nlm_sig_noise: f32,
    /// NLM `h` 9 段 LUT。
    pub nlm_sig_h: [f32; 9],
    /// NLM 局部 MAD 折线横坐标。
    pub nlm_std_lut: [f32; 4],
    /// NLM sigma 倍率折线纵坐标。
    pub nlm_sigma_lut: [f32; 4],
    /// 边缘检测是否读取原始输入帧 `tsrc`。
    pub spe_use_tfilter: bool,
    /// 线性搜索半长。
    pub spe_search_length: i32,
    /// 边缘阈值 9 段 LUT。
    pub edge_detect_thr_lut: [f32; 9],
    /// 边缘置信度衰减。
    pub edge_detect_cof: f32,
    /// 主特征值阈值。
    pub sa_l1_min: f32,
    /// 次特征值阈值。
    pub sa_l2_min: f32,
    /// 特征值比值阈值。
    pub sa_l1divl2: f32,
    /// `4x` 亮度融合 9 段 LUT。
    pub scale_weight_4x: [f32; 9],
    /// `4x` 色度融合权重。
    pub scale_weight_uv_4x: f32,
    /// 空域阶段 `1x` 亮度融合 9 段 LUT。
    pub scale_weight_1x: [f32; 9],
    /// 空域阶段 `1x` 色度融合权重。
    pub scale_weight_uv_1x: f32,
    /// 空域阶段亮度边缘保护。
    pub edge_protection: f32,
    /// 空域阶段色度边缘保护。
    pub edge_protection_uv: f32,
    /// 空域阶段最小双边权重。
    pub mini_sim: f32,
    /// 空域阶段 `p1`。
    pub p1: f32,
    /// 空域阶段 `p2`。
    pub p2: f32,
    /// 空域阶段色度双边倍率。
    pub weight_uv_ratio: f32,
    /// 时域阶段 `1x` 亮度融合 9 段 LUT。
    pub scale_weight_t: [f32; 9],
    /// 时域阶段 `1x` 色度融合权重。
    pub scale_weight_uv_t: f32,
    /// 时域阶段亮度边缘保护。
    pub edge_protection_t: f32,
    /// 时域阶段色度边缘保护。
    pub edge_protection_uv_t: f32,
    /// 时域阶段最小双边权重。
    pub mini_sim_t: f32,
    /// 时域阶段 `p1_t`。
    pub p1_t: f32,
    /// 时域阶段 `p2_t`。
    pub p2_t: f32,
    /// 时域阶段色度双边倍率。
    pub weight_uv_ratio_t: f32,
    /// 卡尔曼观测噪声 `r0`。
    pub tpl_r0: f32,
    /// 卡尔曼 `q_y` 9 段 LUT。
    pub tpl_q_y: [f32; 9],
    /// 卡尔曼 `q_uv` 9 段 LUT。
    pub tpl_q_uv: [f32; 9],
    /// 2D 混合最小权重 9 段 LUT。
    pub tpl_weight_2d_min: [f32; 9],
    /// 2D 混合最大权重 9 段 LUT。
    pub tpl_weight_2d_max: [f32; 9],
    /// 2D 色度最小倍率。
    pub tpl_weight_2d_min_uvratio: f32,
    /// 2D 色度最大倍率。
    pub tpl_weight_2d_max_uvratio: f32,
    /// 3D 更新最小权重 9 段 LUT。
    pub tpl_weight_3d_min: [f32; 9],
    /// 3D 更新最大权重 9 段 LUT。
    pub tpl_weight_3d_max: [f32; 9],
    /// 光流低亮度阈值。
    pub flow_adj_lowluma: f32,
    /// 光流高亮度阈值。
    pub flow_adj_highluma: f32,
    /// 光流梯度阈值。
    pub flow_adj_grad: f32,
    /// 光流低 `Cr` 阈值。
    pub flow_adj_lowu: f32,
    /// 光流高 `Cr` 阈值。
    pub flow_adj_highu: f32,
    /// 光流低 `Cb` 阈值。
    pub flow_adj_lowv: f32,
    /// 光流高 `Cb` 阈值。
    pub flow_adj_highv: f32,
    /// 光流最大幅值。
    pub flow_adj_maxdir: f32,
    /// 光流阻尼乘子。
    pub flow_adj_ratio: f32,
    /// 运动比值折线横坐标。
    pub tpl_ratiox: [f32; 4],
    /// 运动增益折线纵坐标。
    pub tpl_ratioy: [f32; 4],
}

/// 传给 [`MetalVideoDenoiser::run_ai_frame`] 的单帧 AI 神经网络降噪超参数。
#[derive(Clone, Copy, Debug)]
pub struct MetalAiDenoiseParams {
    /// 是否为 `Light`（轻度）AI 降噪档位（帧 `>= 1` 走 `model_a_light` `384×216` 分支）。
    pub is_light_mode: bool,
    /// 绿通道 9 段 `alpha1` 调制曲线。
    pub luma_weight: [f32; 9],
    /// 帧 `>= 1` 拉普拉斯高频增强系数。
    pub enhance_ratio: f32,
    /// 帧 `>= 1` `model_b` `alpha2` 输入标量。
    pub refine_ratio: f32,
    /// 首帧拉普拉斯高频增强系数。
    pub enhance_ff_ratio: f32,
    /// 首帧 `model_b` `alpha2` 输入标量。
    pub refine_ff_ratio: f32,
    /// 高频残差时域融合缩放系数。
    pub hf_ratio: f32,
    /// `gamma` 下界裁剪。
    pub clip0_ratio: f32,
    /// `gamma` 上界裁剪。
    pub clip1_ratio: f32,
    /// 小光流抑制下阈值 `A`。
    pub flow_sq_a: f32,
    /// 小光流抑制上阈值 `B`。
    pub flow_sq_b: f32,
    /// 是否启用光流门控与腐蚀比值收缩。
    pub flow_gate: bool,
    /// 低/高光流平方幅值统计阈值 `[th_low, th_high]`。
    pub flow_th: [f32; 2],
    /// 低/高光流像素占比门限 `[frac_low_thr, frac_high_thr]`。
    pub flow_frac_ratio: [f32; 2],
    /// 触发大运动边缘光流收缩的幅值门限。
    pub flow_shrink: f32,
    /// 光流降采样倍率（默认 `4`）。
    pub align_ratio: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnScaleParams {
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnSobelThrParams {
    grad_mul: f32,
    lut: [f32; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnLinearSearchParams {
    search_len: i32,
    grad_scale: f32,
    edge_detect_cof: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnCovEdgeParams {
    is_basic: i32,
    sa_l1_min: f32,
    sa_l2_min: f32,
    sa_l1divl2: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnLightFusionParams {
    p1: f32,
    p2: f32,
    mini_sim: f32,
    weight_uv_ratio: f32,
    edge_prot: f32,
    edge_prot_uv: f32,
    cof_base_uv: f32,
    cof_base_lut: [f32; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnFlowAdjustParams {
    align_ratio: u32,
    low_luma: f32,
    high_luma: f32,
    low_u: f32,
    high_u: f32,
    low_v: f32,
    high_v: f32,
    grad_thr: f32,
    max_dir: f32,
    adj_ratio: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnRemapParams {
    flow_scale_x: f32,
    flow_scale_y: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnLightMotionParams {
    md_kernel: i32,
    rx: [f32; 4],
    ry: [f32; 4],
    tpl_q_y: [f32; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnBasicNlmParams {
    search_half: i32,
    patch_half: i32,
    min_scale_value: f32,
    sig_noise: f32,
    mini_sim: f32,
    std_lut: [f32; 4],
    sigma_lut: [f32; 4],
    sig_h: [f32; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnBasicScaleFusionParams {
    passthrough: u32,
    p1: f32,
    p2: f32,
    mini_sim: f32,
    weight_uv_ratio: f32,
    edge_prot: f32,
    edge_prot_uv: f32,
    scale_weight_uv: f32,
    scale_weight_lut: [f32; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnBasicKalmanGainParams {
    r0: f32,
    rx: [f32; 4],
    ry: [f32; 4],
    q_y: [f32; 9],
    q_uv: [f32; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnBasicKalmanUpdateParams {
    w3d_min: [f32; 9],
    w3d_max: [f32; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnFlowLevelParams {
    has_init: u32,
    init_scale_x: f32,
    init_scale_y: f32,
    max_flow: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnFlowUpsampleParams {
    scale_x: f32,
    scale_y: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnLightFusedTemporalParams {
    flow_scale_x: f32,
    flow_scale_y: f32,
    snr_enable: u32,
    p1: f32,
    p2: f32,
    mini_sim: f32,
    weight_uv_ratio: f32,
    edge_prot: f32,
    edge_prot_uv: f32,
    cof_base_uv: f32,
    cof_base_lut: [f32; 9],
    w3d_min_lut: [f32; 9],
    w3d_max_lut: [f32; 9],
    uv_ratio_min: f32,
    uv_ratio_max: f32,
    w2d_min_lut: [f32; 9],
    w2d_max_lut: [f32; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnBasicSfusKblendParams {
    p1: f32,
    p2: f32,
    mini_sim: f32,
    weight_uv_ratio: f32,
    edge_prot: f32,
    edge_prot_uv: f32,
    scale_weight_uv: f32,
    scale_weight_lut: [f32; 9],
    uv_ratio_min: f32,
    uv_ratio_max: f32,
    w2d_min: [f32; 9],
    w2d_max: [f32; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnYuvOutParams {
    yuv: Bt709LimitedParameters,
    lut: MetalDenoiseLutParams,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnLightSpatialYuvParams {
    fus: DnLightFusionParams,
    snr_enable: u32,
    write_hist: u32,
    _pad0: u32,
    _pad1: u32,
    out: DnYuvOutParams,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DnLightTemporalYuvParams {
    tmp: DnLightFusedTemporalParams,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    out: DnYuvOutParams,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AiPackParams {
    ml_w: u32,
    ml_h: u32,
    is_portrait: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AiSigmaPackParams {
    ml_w: u32,
    ml_h: u32,
    is_portrait: u32,
    luma_weight: [f32; 9],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AiUnpackGammaParams {
    ml_w: u32,
    ml_h: u32,
    is_portrait: u32,
    clip0: f32,
    clip1: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AiFlowStatsParams {
    th_low: f32,
    th_high: f32,
    ds_w: u32,
    ds_h: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AiFlowStabParams {
    flow_gate: u32,
    ds_w: u32,
    ds_h: u32,
    frac_low_thr: f32,
    frac_high_thr: f32,
    flow_sq_a: f32,
    flow_sq_b: f32,
    flow_shrink: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AiCombineParams {
    enhance_ratio: f32,
    hf_ratio: f32,
    flow_scale_x: f32,
    flow_scale_y: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AiCombineYuvParams {
    comb: AiCombineParams,
    out: DnYuvOutParams,
}

const _: () = assert!(size_of::<MetalDenoiseLutParams>() == 48);
const _: () = assert!(size_of::<DnYuvOutParams>() == 208);
const _: () = assert!(size_of::<DnSobelThrParams>() == 40);
const _: () = assert!(size_of::<DnLightFusionParams>() == 64);
const _: () = assert!(size_of::<DnBasicNlmParams>() == 88);
const _: () = assert!(size_of::<DnBasicScaleFusionParams>() == 68);
const _: () = assert!(size_of::<DnBasicKalmanGainParams>() == 108);
const _: () = assert!(size_of::<DnFlowLevelParams>() == 16);
const _: () = assert!(size_of::<DnFlowUpsampleParams>() == 8);
const _: () = assert!(size_of::<DnLightFusedTemporalParams>() == 228);
const _: () = assert!(size_of::<DnBasicSfusKblendParams>() == 144);
const _: () = assert!(size_of::<DnLightSpatialYuvParams>() == 288);
const _: () = assert!(size_of::<DnLightTemporalYuvParams>() == 448);
const _: () = assert!(size_of::<AiPackParams>() == 16);
const _: () = assert!(size_of::<AiSigmaPackParams>() == 48);
const _: () = assert!(size_of::<AiUnpackGammaParams>() == 20);
const _: () = assert!(size_of::<AiFlowStatsParams>() == 16);
const _: () = assert!(size_of::<AiFlowStabParams>() == 32);
const _: () = assert!(size_of::<AiCombineParams>() == 16);
const _: () = assert!(size_of::<AiCombineYuvParams>() == 224);

/// 复用单个串行 `MTLComputeCommandEncoder` 连续编码多级降噪 dispatch，
/// 避免每级重复创建/结束 encoder 的 Obj-C 与驱动开销。
struct ComputeStream {
    encoder: MetalObject,
}

impl ComputeStream {
    fn new(cmd: MetalObject) -> Result<Self> {
        if cmd.is_null() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "ComputeStream 需要非空 commandBuffer",
            ));
        }
        // SAFETY: `cmd` 存活且未提交；`computeCommandEncoder` 返回 autoreleased encoder 或 nil。
        let encoder: MetalObject = unsafe { send(cmd, sel!("computeCommandEncoder"), ()) };
        if encoder.is_null() {
            return Err(platform_error(
                ErrorCode::IoError,
                "无法创建降噪 compute encoder",
            ));
        }
        Ok(Self { encoder })
    }

    fn dispatch<P>(
        &self,
        pipeline: MetalObject,
        textures: &[MetalObject],
        params: Option<&P>,
        width: usize,
        height: usize,
    ) -> Status {
        self.dispatch_with_buffers(pipeline, textures, &[], params, width, height)
    }

    fn dispatch_with_buffers<P>(
        &self,
        pipeline: MetalObject,
        textures: &[MetalObject],
        buffers: &[MetalObject],
        params: Option<&P>,
        width: usize,
        height: usize,
    ) -> Status {
        if pipeline.is_null() {
            return Err(platform_error(
                ErrorCode::InvalidArgument,
                "compute dispatch 需要非空 pipeline",
            ));
        }
        let w = width.max(1);
        let h = height.max(1);
        // SAFETY: `self.encoder` 与 `pipeline` 均存活。
        unsafe {
            send::<(), _>(self.encoder, sel!("setComputePipelineState:"), (pipeline,));
        }
        for (index, &texture) in textures.iter().enumerate() {
            // SAFETY: `self.encoder` 与 `texture` 均存活，下标为 NSUInteger。
            unsafe {
                send::<(), _>(self.encoder, sel!("setTexture:atIndex:"), (texture, index));
            }
        }
        if let Some(p) = params {
            let size = size_of::<P>();
            if size != 0 {
                // SAFETY: `p` 在调用期间有效，Metal 会复制常量字节。
                unsafe {
                    send::<(), _>(
                        self.encoder,
                        sel!("setBytes:length:atIndex:"),
                        (core::ptr::from_ref(p).cast::<c_void>(), size, 0_usize),
                    );
                }
            }
        }
        for (index, &buffer) in buffers.iter().enumerate() {
            // SAFETY: `self.encoder` 与 `buffer` 均存活，偏移与下标均为 NSUInteger。
            unsafe {
                send::<(), _>(
                    self.encoder,
                    sel!("setBuffer:offset:atIndex:"),
                    (buffer, 0_usize, index + 1),
                );
            }
        }
        // SAFETY: `pipeline` 存活，`maxTotalThreadsPerThreadgroup` 返回 NSUInteger。
        let maximum: usize = unsafe { send(pipeline, sel!("maxTotalThreadsPerThreadgroup"), ()) };
        // SAFETY: `pipeline` 存活，`threadExecutionWidth` 返回 NSUInteger。
        let execution_width: usize = unsafe { send(pipeline, sel!("threadExecutionWidth"), ()) };
        let group_width = execution_width.max(1);
        let group_height = (256_usize.min(maximum.max(1)) / group_width).max(1);
        let threads_per_group = MtlSize {
            width: group_width,
            height: group_height,
            depth: 1,
        };
        let grid = MtlSize {
            width: w,
            height: h,
            depth: 1,
        };
        // SAFETY: `self.encoder` 存活，两个参数均为按值传递的 MTLSize。
        unsafe {
            send::<(), _>(
                self.encoder,
                sel!("dispatchThreads:threadsPerThreadgroup:"),
                (grid, threads_per_group),
            );
        }
        Ok(())
    }
}

impl Drop for ComputeStream {
    fn drop(&mut self) {
        if !self.encoder.is_null() {
            // SAFETY: `self.encoder` 在 `ComputeStream::new` 中创建且尚未结束。
            unsafe { send::<(), _>(self.encoder, sel!("endEncoding"), ()) };
        }
    }
}

fn priv_tex(width: usize, height: usize, pixel_format: usize) -> TextureDescriptor {
    TextureDescriptor {
        width: width.max(1),
        height: height.max(1),
        pixel_format,
        usage: RW_USAGE,
        storage_mode: STORAGE_MODE_PRIVATE,
    }
}

fn shared_tex(width: usize, height: usize, pixel_format: usize) -> TextureDescriptor {
    TextureDescriptor {
        width: width.max(1),
        height: height.max(1),
        pixel_format,
        usage: RW_USAGE,
        storage_mode: STORAGE_MODE_SHARED,
    }
}

/// 持有跨帧时域历史纹理、卡尔曼状态与 GPU 光流金字塔缓存的 Metal 视频降噪器。
#[derive(Debug)]
pub struct MetalVideoDenoiser {
    context: MetalContext,
    cache: MetalResourceCache,
    guide_width: usize,
    guide_height: usize,
    seq_frame: u32,
    primed: bool,
    hist_toggle: bool,
    rmap_toggle: bool,
    last_width: usize,
    last_height: usize,
}

impl MetalVideoDenoiser {
    /// 在已就绪的 [`MetalContext`] 上编译注册 `pano.denoise` 库并构造降噪器。
    ///
    /// # Errors
    ///
    /// 上下文未就绪或着色器编译失败时返回错误。
    pub fn new(context: &MetalContext) -> Result<Self> {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        if context.state() != ContextState::Ready {
            return Err(platform_error(
                ErrorCode::NotReady,
                "Metal 上下文尚未就绪，无法初始化降噪器",
            ));
        }
        context.add_library_from_source(DENOISE_LIBRARY_NAME, denoise_shader_source(), true)?;
        Ok(Self {
            context: context.clone(),
            cache: MetalResourceCache::new(context),
            guide_width: 0,
            guide_height: 0,
            seq_frame: 0,
            primed: false,
            hist_toggle: false,
            rmap_toggle: false,
            last_width: 0,
            last_height: 0,
        })
    }

    /// 返回关联的 Metal 上下文（供异步 `MetalCommandBatch` 创建使用）。
    #[must_use]
    pub fn context(&self) -> &MetalContext {
        &self.context
    }

    /// 重置时域历史帧计数与卡尔曼状态。
    pub fn reset_temporal_state(&mut self) {
        self.seq_frame = 0;
        self.primed = false;
        self.hist_toggle = false;
        self.rmap_toggle = false;
    }

    fn pipe(&self, fn_name: &str) -> Result<MetalObject> {
        self.context
            .compute_pipeline_in_library(DENOISE_LIBRARY_NAME, fn_name)
    }

    fn new_cmd(&self) -> Result<MetalObject> {
        let queue = self.context.command_queue();
        // SAFETY: `queue` 是就绪上下文持有的 MTLCommandQueue；`commandBuffer` 返回 autoreleased 对象。
        let cmd: MetalObject = unsafe { send(queue, sel!("commandBuffer"), ()) };
        if cmd.is_null() {
            return Err(platform_error(
                ErrorCode::IoError,
                "无法创建降噪 commandBuffer",
            ));
        }
        Ok(cmd)
    }

    fn dispatch<P>(
        cmd: MetalObject,
        pipeline: MetalObject,
        textures: &[MetalObject],
        params: Option<&P>,
        width: usize,
        height: usize,
    ) -> Status {
        let (constants, constants_size) = match params {
            Some(p) => (core::ptr::from_ref(p).cast::<c_void>(), size_of::<P>()),
            None => (core::ptr::null(), 0),
        };
        let d = ComputeDispatch {
            pipeline,
            textures,
            constants,
            constants_size,
            width: width.max(1),
            height: height.max(1),
            buffers: &[],
        };
        // SAFETY: 调用方保证 `cmd`、`pipeline`、`textures` 均存活且 `params` 在调用期间有效。
        unsafe { encode_compute(cmd, &d) }
    }

    fn read_shared_r8(tex: MetalObject, width: usize, height: usize, dst: &mut Vec<u8>) {
        let len = width * height;
        dst.resize(len, 0);
        if len == 0 || tex.is_null() {
            return;
        }
        let region = region_2d(width, height);
        // SAFETY: `tex` 是 `STORAGE_MODE_SHARED` 的 `R8Unorm` 纹理，`dst` 具有 `width * height` 可写字节。
        unsafe {
            send::<(), _>(
                tex,
                sel!("getBytes:bytesPerRow:fromRegion:mipmapLevel:"),
                (dst.as_mut_ptr().cast::<c_void>(), width, region, 0_usize),
            );
        };
    }

    /// 提取四分之一分辨率绿通道 `[0..255]` 平面（供缺少元数据时的 `blind_noise_estimation` 使用）。
    ///
    /// # Errors
    ///
    /// Metal 执行失败时返回错误。
    ///
    /// # Safety
    ///
    /// `src_rgba16f` 必须是尺寸为 `width × height` 的存活 `RGBA16Float` `MTLTexture`。
    pub unsafe fn extract_quarter_luma_u8(
        &mut self,
        src_rgba16f: MetalObject,
        width: usize,
        height: usize,
    ) -> Result<(Vec<u8>, usize, usize)> {
        let _pool = AutoreleasePool::new();
        let qw = (width / 4).max(4);
        let qh = (height / 4).max(4);
        let guide = self
            .cache
            .texture("dn.blind_q4", &shared_tex(qw, qh, PIXEL_FORMAT_R8_UNORM))?;
        let p_extract = self.pipe("dn_extract_green_u8")?;
        let cmd = self.new_cmd()?;
        Self::dispatch::<u32>(cmd, p_extract, &[src_rgba16f, guide], None, qw, qh)?;
        // SAFETY: `cmd` 是未提交的存活命令缓冲。
        unsafe { commit_and_wait(cmd, "Metal denoise blind probe") }?;
        let mut out = Vec::new();
        Self::read_shared_r8(guide, qw, qh, &mut out);
        Ok((out, qw, qh))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gpu_optical_flow(
        &mut self,
        stream: &ComputeStream,
        prefix: &str,
        curr_guide: MetalObject,
        prev_guide: MetalObject,
        gw: usize,
        gh: usize,
        use_init: bool,
    ) -> Result<MetalObject> {
        let min_dim = gw.min(gh);
        let mut coarsest = 0usize;
        while (min_dim >> (coarsest + 1)) >= 16 && coarsest < 5 {
            coarsest += 1;
        }
        let finest = if min_dim >= 360 {
            1.min(coarsest)
        } else {
            0
        };

        let mut dims = [(0usize, 0usize); 6];
        dims[0] = (gw, gh);
        for s in 1..=coarsest {
            dims[s] = ((dims[s - 1].0 / 2).max(8), (dims[s - 1].1 / 2).max(8));
        }

        let p_pack = self.pipe("dn_flow_pack_pair")?;
        let p_down = self.pipe("dn_flow_pyr_down")?;
        let p_lk = self.pipe("dn_flow_lk_level")?;
        let p_smooth = self.pipe("dn_flow_smooth")?;
        let p_up = self.pipe("dn_flow_upsample")?;

        let mut pair_tex = [core::ptr::null_mut(); 6];
        let start_level = usize::from(finest >= 1);
        for s in start_level..=coarsest {
            let (lw, lh) = dims[s];
            let key = format!("{prefix}.fpair{s}");
            pair_tex[s] = self
                .cache
                .texture(&key, &priv_tex(lw, lh, PIXEL_FORMAT_RG16_FLOAT))?;
            if s == start_level {
                stream.dispatch::<u32>(p_pack, &[curr_guide, prev_guide, pair_tex[s]], None, lw, lh)?;
            } else {
                stream.dispatch::<u32>(p_down, &[pair_tex[s - 1], pair_tex[s]], None, lw, lh)?;
            }
        }

        let flow_hist = self
            .cache
            .texture(&format!("{prefix}.flow_hist"), &priv_tex(gw, gh, PIXEL_FORMAT_RG16_FLOAT))?;

        let mut flow_smooth = [core::ptr::null_mut(); 6];
        for s in (finest..=coarsest).rev() {
            let (lw, lh) = dims[s];
            let f_raw = self.cache.texture(
                &format!("{prefix}.fraw{s}"),
                &priv_tex(lw, lh, PIXEL_FORMAT_RG16_FLOAT),
            )?;
            let f_sm = self.cache.texture(
                &format!("{prefix}.fsm{s}"),
                &priv_tex(lw, lh, PIXEL_FORMAT_RG16_FLOAT),
            )?;
            flow_smooth[s] = f_sm;

            let (init_tex, has_init, sx, sy) = if s == coarsest {
                (
                    flow_hist,
                    u32::from(use_init),
                    (lw as f32) / (gw as f32),
                    (lh as f32) / (gh as f32),
                )
            } else {
                let (pw, ph) = dims[s + 1];
                (
                    flow_smooth[s + 1],
                    1u32,
                    (lw as f32) / (pw as f32),
                    (lh as f32) / (ph as f32),
                )
            };
            let lk_c = DnFlowLevelParams {
                has_init,
                init_scale_x: sx,
                init_scale_y: sy,
                max_flow: ((lw.max(lh) as f32) * 0.25).clamp(8.0, 64.0),
            };
            stream.dispatch(p_lk, &[pair_tex[s], init_tex, f_raw], Some(&lk_c), lw, lh)?;
            stream.dispatch::<u32>(p_smooth, &[f_raw, pair_tex[s], f_sm], None, lw, lh)?;
        }

        let (fw, fh) = dims[finest];
        let up_c = DnFlowUpsampleParams {
            scale_x: (gw as f32) / (fw as f32),
            scale_y: (gh as f32) / (fh as f32),
        };
        stream.dispatch(p_up, &[flow_smooth[finest], flow_hist], Some(&up_c), gw, gh)?;
        Ok(flow_hist)
    }

    /// 计算 Light 空域小图 `small_rgb` 与半分辨率边缘图 `edge_final`。
    #[allow(clippy::too_many_arguments)]
    fn encode_light_spatial_guides(
        &mut self,
        stream: &ComputeStream,
        src: MetalObject,
        tsrc: MetalObject,
        width: usize,
        height: usize,
        p: &MetalLightDenoiseParams,
    ) -> Result<(MetalObject, MetalObject)> {
        let sw = (width / (p.spe_scales.max(1) as usize)).max(1);
        let sh = (height / (p.spe_scales.max(1) as usize)).max(1);
        let w2 = (width / 2).max(1);
        let h2 = (height / 2).max(1);
        let cw = (w2 / (p.spe_edge_ratio.max(1) as usize)).max(1);
        let ch = (h2 / (p.spe_edge_ratio.max(1) as usize)).max(1);

        let small_rgb = self
            .cache
            .texture("lt.small_rgb", &priv_tex(sw, sh, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let half_g = self
            .cache
            .texture("lt.half_g", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
        let tmp_g = self
            .cache
            .texture("lt.tmp_g", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
        let blur_g = self
            .cache
            .texture("lt.blur_g", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
        let gx_tex = self
            .cache
            .texture("lt.gx", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let gy_tex = self
            .cache
            .texture("lt.gy", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let thr_tex = self
            .cache
            .texture("lt.thr", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let ls_edge = self
            .cache
            .texture("lt.ls_edge", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
        let cov_edge = self
            .cache
            .texture("lt.cov_edge", &priv_tex(cw, ch, PIXEL_FORMAT_R8_UNORM))?;
        let edge_final = self
            .cache
            .texture("lt.edge_final", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;

        let p_resize = self.pipe("dn_resize_rgba")?;
        let p_ext_g = self.pipe("dn_extract_green_u8")?;
        let p_box_h = self.pipe("dn_box5_h_r8")?;
        let p_box_v = self.pipe("dn_box5_v_r8")?;
        let p_sobel = self.pipe("dn_sobel_thr")?;
        let p_lsearch = self.pipe("dn_linear_search")?;
        let p_cov = self.pipe("dn_cov_edge")?;
        let p_emax = self.pipe("dn_edge_max")?;

        stream.dispatch::<u32>(p_resize, &[src, small_rgb], None, sw, sh)?;
        let edge_src = if p.spe_use_tfilter { tsrc } else { src };
        stream.dispatch::<u32>(p_ext_g, &[edge_src, half_g], None, w2, h2)?;
        stream.dispatch::<u32>(p_box_h, &[half_g, tmp_g], None, w2, h2)?;
        stream.dispatch::<u32>(p_box_v, &[tmp_g, blur_g], None, w2, h2)?;

        let sobel_c = DnSobelThrParams {
            grad_mul: 1.0,
            lut: p.edge_detect_thr_lut,
        };
        stream.dispatch(p_sobel, &[blur_g, gx_tex, gy_tex, thr_tex], Some(&sobel_c), w2, h2)?;

        let ls_c = DnLinearSearchParams {
            search_len: p.spe_search_length,
            grad_scale: 255.0,
            edge_detect_cof: p.edge_detect_cof,
        };
        stream.dispatch(
            p_lsearch,
            &[gx_tex, gy_tex, blur_g, thr_tex, ls_edge],
            Some(&ls_c),
            w2,
            h2,
        )?;

        let cov_c = DnCovEdgeParams {
            is_basic: 0,
            sa_l1_min: p.sa_l1_min,
            sa_l2_min: p.sa_l2_min,
            sa_l1divl2: p.sa_l1divl2,
        };
        stream.dispatch(p_cov, &[gx_tex, gy_tex, cov_edge], Some(&cov_c), cw, ch)?;
        stream.dispatch::<u32>(p_emax, &[ls_edge, cov_edge, edge_final], None, w2, h2)?;
        Ok((small_rgb, edge_final))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_light_spatial(
        &mut self,
        stream: &ComputeStream,
        src: MetalObject,
        tsrc: MetalObject,
        dst: MetalObject,
        width: usize,
        height: usize,
        p: &MetalLightDenoiseParams,
    ) -> Status {
        let (small_rgb, edge_final) =
            self.encode_light_spatial_guides(stream, src, tsrc, width, height, p)?;
        let p_fusion = self.pipe("dn_light_fusion_rgb")?;
        let fus_c = DnLightFusionParams {
            p1: p.p1,
            p2: p.p2,
            mini_sim: p.mini_sim,
            weight_uv_ratio: p.weight_uv_ratio,
            edge_prot: p.edge_protection,
            edge_prot_uv: p.edge_protection_uv,
            cof_base_uv: p.cof_base_uv,
            cof_base_lut: p.cof_base_lut,
        };
        stream.dispatch(
            p_fusion,
            &[small_rgb, src, edge_final, dst],
            Some(&fus_c),
            width,
            height,
        )
    }

    fn resolve_yuv_out(
        &mut self,
        params: Bt709LimitedParameters,
        lut: Option<(MetalDenoiseLutParams, MetalObject)>,
    ) -> Result<(DnYuvOutParams, MetalObject)> {
        match lut {
            Some((lut_p, buf)) if !buf.is_null() && lut_p.lut_info[0] > 1 => {
                Ok((DnYuvOutParams { yuv: params, lut: lut_p }, buf))
            }
            _ => {
                let dummy = self.cache.buffer("dn.dummy_lut", 16)?.buffer;
                Ok((
                    DnYuvOutParams {
                        yuv: params,
                        lut: MetalDenoiseLutParams::default(),
                    },
                    dummy,
                ))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_light_spatial_yuv(
        &mut self,
        stream: &ComputeStream,
        src: MetalObject,
        luma: MetalObject,
        chroma: MetalObject,
        hist_out: MetalObject,
        write_hist: bool,
        width: usize,
        height: usize,
        p: &MetalLightDenoiseParams,
        yuv: Bt709LimitedParameters,
        lut: Option<(MetalDenoiseLutParams, MetalObject)>,
    ) -> Status {
        let sw = (width / (p.spe_scales.max(1) as usize)).max(1);
        let sh = (height / (p.spe_scales.max(1) as usize)).max(1);
        let w2 = (width / 2).max(1);
        let h2 = (height / 2).max(1);
        let (small_rgb, edge_final) = if p.snr_enable {
            self.encode_light_spatial_guides(stream, src, src, width, height, p)?
        } else {
            let sr = self
                .cache
                .texture("lt.small_rgb", &priv_tex(sw, sh, PIXEL_FORMAT_RGBA16_FLOAT))?;
            let ef = self
                .cache
                .texture("lt.edge_final", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
            (sr, ef)
        };
        let p_yuv = self.pipe("dn_light_spatial_fused_yuv")?;
        let (out_params, lut_buf) = self.resolve_yuv_out(yuv, lut)?;
        let params = DnLightSpatialYuvParams {
            fus: DnLightFusionParams {
                p1: p.p1,
                p2: p.p2,
                mini_sim: p.mini_sim,
                weight_uv_ratio: p.weight_uv_ratio,
                edge_prot: p.edge_protection,
                edge_prot_uv: p.edge_protection_uv,
                cof_base_uv: p.cof_base_uv,
                cof_base_lut: p.cof_base_lut,
            },
            snr_enable: u32::from(p.snr_enable),
            write_hist: u32::from(write_hist),
            _pad0: 0,
            _pad1: 0,
            out: out_params,
        };
        stream.dispatch_with_buffers(
            p_yuv,
            &[small_rgb, src, edge_final, luma, chroma, hist_out],
            &[lut_buf],
            Some(&params),
            w2,
            h2,
        )
    }

    /// 把一帧 `Light`（轻度）空时域降噪异步编码进外部 `cmd`（全 GPU 光流 + 零 CPU 回读/等待）。
    ///
    /// # Errors
    ///
    /// Metal 纹理分配或管线编码失败时返回错误。
    ///
    /// # Safety
    ///
    /// `cmd` 必须是尚未提交的存活 `MTLCommandBuffer`；`src_rgba16f` 与 `dst` 纹理必须存活且尺寸匹配。
    pub unsafe fn encode_light_into_cmd(
        &mut self,
        cmd: MetalObject,
        src_rgba16f: MetalObject,
        dst: MetalDenoiseOutput,
        width: usize,
        height: usize,
        p: &MetalLightDenoiseParams,
    ) -> Status {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        if width != self.last_width || height != self.last_height {
            self.reset_temporal_state();
            self.last_width = width;
            self.last_height = height;
        }

        let align_r = (p.align_ratio.max(1) as usize).max(2);
        let gw = (width / align_r).max(8);
        let gh = (height / align_r).max(8);
        let md_r = (p.md_ratio.max(1) as usize).max(1);
        let mw = (width / md_r).max(2);
        let mh = (height / md_r).max(2);

        let f_idx = self.seq_frame;
        self.seq_frame = self.seq_frame.saturating_add(1);

        let stream = ComputeStream::new(cmd)?;

        if !p.tnr_enable || f_idx < SPATIAL_WARMUP_FRAMES || !self.primed {
            let prime_now = p.tnr_enable && f_idx + 1 >= SPATIAL_WARMUP_FRAMES;
            match dst {
                MetalDenoiseOutput::Rgba16Float(dst_rgba16f) => {
                    if p.snr_enable {
                        self.encode_light_spatial(
                            &stream,
                            src_rgba16f,
                            src_rgba16f,
                            dst_rgba16f,
                            width,
                            height,
                            p,
                        )?;
                    } else {
                        let p_copy = self.pipe("dn_copy_rgba")?;
                        stream.dispatch::<u32>(
                            p_copy,
                            &[src_rgba16f, dst_rgba16f],
                            None,
                            width,
                            height,
                        )?;
                    }
                    if prime_now {
                        let hist0 = self.cache.texture(
                            "lt.hist0",
                            &priv_tex(width, height, PIXEL_FORMAT_RGBA16_FLOAT),
                        )?;
                        let motion0 = self
                            .cache
                            .texture("lt.motion0", &priv_tex(mw, mh, PIXEL_FORMAT_R8_UNORM))?;
                        let guide_prev = self
                            .cache
                            .texture("lt.guide_prev", &priv_tex(gw, gh, PIXEL_FORMAT_R8_UNORM))?;
                        let p_copy = self.pipe("dn_copy_rgba")?;
                        let p_fill = self.pipe("dn_fill_r8")?;
                        let p_ext = self.pipe("dn_extract_green_u8")?;
                        stream.dispatch::<u32>(p_copy, &[dst_rgba16f, hist0], None, width, height)?;
                        stream.dispatch(
                            p_fill,
                            &[motion0],
                            Some(&DnScaleParams { scale: p.tpl_r0 }),
                            mw,
                            mh,
                        )?;
                        stream.dispatch::<u32>(p_ext, &[dst_rgba16f, guide_prev], None, gw, gh)?;
                        self.guide_width = gw;
                        self.guide_height = gh;
                        self.hist_toggle = false;
                        self.primed = true;
                    }
                }
                MetalDenoiseOutput::Yuv420SemiPlanar {
                    luma,
                    chroma,
                    params,
                    lut,
                } => {
                    let hist0 = self.cache.texture(
                        "lt.hist0",
                        &priv_tex(width, height, PIXEL_FORMAT_RGBA16_FLOAT),
                    )?;
                    self.encode_light_spatial_yuv(
                        &stream,
                        src_rgba16f,
                        luma,
                        chroma,
                        hist0,
                        prime_now,
                        width,
                        height,
                        p,
                        params,
                        lut,
                    )?;
                    if prime_now {
                        let motion0 = self
                            .cache
                            .texture("lt.motion0", &priv_tex(mw, mh, PIXEL_FORMAT_R8_UNORM))?;
                        let guide_prev = self
                            .cache
                            .texture("lt.guide_prev", &priv_tex(gw, gh, PIXEL_FORMAT_R8_UNORM))?;
                        let p_fill = self.pipe("dn_fill_r8")?;
                        let p_ext = self.pipe("dn_extract_green_u8")?;
                        stream.dispatch(
                            p_fill,
                            &[motion0],
                            Some(&DnScaleParams { scale: p.tpl_r0 }),
                            mw,
                            mh,
                        )?;
                        stream.dispatch::<u32>(p_ext, &[hist0, guide_prev], None, gw, gh)?;
                        self.guide_width = gw;
                        self.guide_height = gh;
                        self.hist_toggle = false;
                        self.primed = true;
                    }
                }
            }
            return Ok(());
        }

        // Temporal mode (f_idx >= 20)
        if gw != self.guide_width || gh != self.guide_height {
            self.primed = false;
            match dst {
                MetalDenoiseOutput::Rgba16Float(dst_rgba16f) => {
                    if p.snr_enable {
                        self.encode_light_spatial(
                            &stream,
                            src_rgba16f,
                            src_rgba16f,
                            dst_rgba16f,
                            width,
                            height,
                            p,
                        )?;
                    } else {
                        let p_copy = self.pipe("dn_copy_rgba")?;
                        stream.dispatch::<u32>(
                            p_copy,
                            &[src_rgba16f, dst_rgba16f],
                            None,
                            width,
                            height,
                        )?;
                    }
                }
                MetalDenoiseOutput::Yuv420SemiPlanar {
                    luma,
                    chroma,
                    params,
                    lut,
                } => {
                    let hist0 = self.cache.texture(
                        "lt.hist0",
                        &priv_tex(width, height, PIXEL_FORMAT_RGBA16_FLOAT),
                    )?;
                    self.encode_light_spatial_yuv(
                        &stream,
                        src_rgba16f,
                        luma,
                        chroma,
                        hist0,
                        false,
                        width,
                        height,
                        p,
                        params,
                        lut,
                    )?;
                }
            }
            return Ok(());
        }

        let guide_curr = self
            .cache
            .texture("lt.guide_curr", &priv_tex(gw, gh, PIXEL_FORMAT_R8_UNORM))?;
        let guide_prev = self
            .cache
            .texture("lt.guide_prev", &priv_tex(gw, gh, PIXEL_FORMAT_R8_UNORM))?;
        let src_small = self
            .cache
            .texture("lt.src_small", &priv_tex(mw, mh, PIXEL_FORMAT_RGBA16_FLOAT))?;

        let p_ext = self.pipe("dn_extract_green_u8")?;
        let p_res = self.pipe("dn_resize_rgba")?;
        stream.dispatch::<u32>(p_ext, &[src_rgba16f, guide_curr], None, gw, gh)?;
        stream.dispatch::<u32>(p_res, &[src_rgba16f, src_small], None, mw, mh)?;

        let use_init = f_idx >= SPATIAL_WARMUP_FRAMES + 2;
        let flow_in =
            self.encode_gpu_optical_flow(&stream, "lt", guide_curr, guide_prev, gw, gh, use_init)?;

        let hist0 = self
            .cache
            .texture("lt.hist0", &priv_tex(width, height, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let hist1 = self
            .cache
            .texture("lt.hist1", &priv_tex(width, height, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let (hist_prev, hist_next) = if self.hist_toggle {
            (hist1, hist0)
        } else {
            (hist0, hist1)
        };
        self.hist_toggle = !self.hist_toggle;

        let flow_adj = self
            .cache
            .texture("lt.flow_adj", &priv_tex(gw, gh, PIXEL_FORMAT_RG16_FLOAT))?;
        let remap_small = self
            .cache
            .texture("lt.remap_small", &priv_tex(mw, mh, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let motion0 = self
            .cache
            .texture("lt.motion0", &priv_tex(mw, mh, PIXEL_FORMAT_R8_UNORM))?;
        let motion1 = self
            .cache
            .texture("lt.motion1", &priv_tex(mw, mh, PIXEL_FORMAT_R8_UNORM))?;

        let p_pflow = self.pipe("dn_light_post_flow")?;
        let p_remap = self.pipe("dn_light_remap_rgba")?;
        let p_md = self.pipe("dn_light_motion_detect")?;
        let p_erode = self.pipe("dn_morph_erode_3x3")?;
        let p_dilate = self.pipe("dn_morph_dilate_3x3")?;
        let p_t3d_sm = self.pipe("dn_light_t3d_small")?;
        let p_t3d_hg = self.pipe("dn_light_t3d_half_g")?;

        let fa_c = DnFlowAdjustParams {
            align_ratio: align_r as u32,
            low_luma: p.flow_adj_lowluma,
            high_luma: p.flow_adj_highluma,
            low_u: p.flow_adj_lowu,
            high_u: p.flow_adj_highu,
            low_v: p.flow_adj_lowv,
            high_v: p.flow_adj_highv,
            grad_thr: p.flow_adj_grad,
            max_dir: p.flow_adj_maxdir,
            adj_ratio: p.flow_adj_ratio,
        };
        stream.dispatch(
            p_pflow,
            &[flow_in, guide_curr, src_rgba16f, flow_adj],
            Some(&fa_c),
            gw,
            gh,
        )?;

        let rem_c = DnRemapParams {
            flow_scale_x: (align_r as f32) / (width as f32),
            flow_scale_y: (align_r as f32) / (height as f32),
        };
        stream.dispatch(p_remap, &[hist_prev, flow_adj, remap_small], Some(&rem_c), mw, mh)?;

        let md_c = DnLightMotionParams {
            md_kernel: p.md_kernel,
            rx: p.tpl_ratiox,
            ry: p.tpl_ratioy,
            tpl_q_y: p.tpl_q_y,
        };
        stream.dispatch(p_md, &[src_small, remap_small, motion0], Some(&md_c), mw, mh)?;

        if p.morph_enable {
            stream.dispatch::<u32>(p_erode, &[motion0, motion1], None, mw, mh)?;
            stream.dispatch::<u32>(p_dilate, &[motion1, motion0], None, mw, mh)?;
        }

        let fused_c = DnLightFusedTemporalParams {
            flow_scale_x: rem_c.flow_scale_x,
            flow_scale_y: rem_c.flow_scale_y,
            snr_enable: u32::from(p.snr_enable),
            p1: p.p1,
            p2: p.p2,
            mini_sim: p.mini_sim,
            weight_uv_ratio: p.weight_uv_ratio,
            edge_prot: p.edge_protection,
            edge_prot_uv: p.edge_protection_uv,
            cof_base_uv: p.cof_base_uv,
            cof_base_lut: p.cof_base_lut,
            w3d_min_lut: p.tpl_weight_3d_min,
            w3d_max_lut: p.tpl_weight_3d_max,
            uv_ratio_min: p.tpl_weight_2d_min_uvratio,
            uv_ratio_max: p.tpl_weight_2d_max_uvratio,
            w2d_min_lut: p.tpl_weight_2d_min,
            w2d_max_lut: p.tpl_weight_2d_max,
        };

        let sw = (width / (p.spe_scales.max(1) as usize)).max(1);
        let sh = (height / (p.spe_scales.max(1) as usize)).max(1);
        let w2 = (width / 2).max(1);
        let h2 = (height / 2).max(1);
        let cw = (w2 / (p.spe_edge_ratio.max(1) as usize)).max(1);
        let ch = (h2 / (p.spe_edge_ratio.max(1) as usize)).max(1);

        let small_rgb = self
            .cache
            .texture("lt.small_rgb", &priv_tex(sw, sh, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let edge_final = self
            .cache
            .texture("lt.edge_final", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;

        if p.snr_enable {
            let half_g = self
                .cache
                .texture("lt.half_g", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
            let tmp_g = self
                .cache
                .texture("lt.tmp_g", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
            let blur_g = self
                .cache
                .texture("lt.blur_g", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
            let gx_tex = self
                .cache
                .texture("lt.gx", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
            let gy_tex = self
                .cache
                .texture("lt.gy", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
            let thr_tex = self
                .cache
                .texture("lt.thr", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
            let ls_edge = self
                .cache
                .texture("lt.ls_edge", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
            let cov_edge = self
                .cache
                .texture("lt.cov_edge", &priv_tex(cw, ch, PIXEL_FORMAT_R8_UNORM))?;

            let p_box_h = self.pipe("dn_box5_h_r8")?;
            let p_box_v = self.pipe("dn_box5_v_r8")?;
            let p_sobel = self.pipe("dn_sobel_thr")?;
            let p_lsearch = self.pipe("dn_linear_search")?;
            let p_cov = self.pipe("dn_cov_edge")?;
            let p_emax = self.pipe("dn_edge_max")?;

            stream.dispatch(
                p_t3d_sm,
                &[src_rgba16f, hist_prev, flow_adj, motion0, small_rgb],
                Some(&fused_c),
                sw,
                sh,
            )?;
            if p.spe_use_tfilter {
                stream.dispatch::<u32>(p_ext, &[src_rgba16f, half_g], None, w2, h2)?;
            } else {
                stream.dispatch(
                    p_t3d_hg,
                    &[src_rgba16f, hist_prev, flow_adj, motion0, half_g],
                    Some(&fused_c),
                    w2,
                    h2,
                )?;
            }
            stream.dispatch::<u32>(p_box_h, &[half_g, tmp_g], None, w2, h2)?;
            stream.dispatch::<u32>(p_box_v, &[tmp_g, blur_g], None, w2, h2)?;

            let sobel_c = DnSobelThrParams {
                grad_mul: 1.0,
                lut: p.edge_detect_thr_lut,
            };
            stream.dispatch(p_sobel, &[blur_g, gx_tex, gy_tex, thr_tex], Some(&sobel_c), w2, h2)?;
            let ls_c = DnLinearSearchParams {
                search_len: p.spe_search_length,
                grad_scale: 255.0,
                edge_detect_cof: p.edge_detect_cof,
            };
            stream.dispatch(
                p_lsearch,
                &[gx_tex, gy_tex, blur_g, thr_tex, ls_edge],
                Some(&ls_c),
                w2,
                h2,
            )?;
            let cov_c = DnCovEdgeParams {
                is_basic: 0,
                sa_l1_min: p.sa_l1_min,
                sa_l2_min: p.sa_l2_min,
                sa_l1divl2: p.sa_l1divl2,
            };
            stream.dispatch(p_cov, &[gx_tex, gy_tex, cov_edge], Some(&cov_c), cw, ch)?;
            stream.dispatch::<u32>(p_emax, &[ls_edge, cov_edge, edge_final], None, w2, h2)?;
        }

        match dst {
            MetalDenoiseOutput::Rgba16Float(dst_rgba16f) => {
                let p_fused = self.pipe("dn_light_temporal_fused")?;
                stream.dispatch(
                    p_fused,
                    &[
                        src_rgba16f,
                        hist_prev,
                        flow_adj,
                        motion0,
                        small_rgb,
                        edge_final,
                        dst_rgba16f,
                        hist_next,
                    ],
                    Some(&fused_c),
                    width,
                    height,
                )?;
            }
            MetalDenoiseOutput::Yuv420SemiPlanar {
                luma,
                chroma,
                params,
                lut,
            } => {
                let p_fused_yuv = self.pipe("dn_light_temporal_fused_yuv")?;
                let (out_params, lut_buf) = self.resolve_yuv_out(params, lut)?;
                let yuv_c = DnLightTemporalYuvParams {
                    tmp: fused_c,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                    out: out_params,
                };
                stream.dispatch_with_buffers(
                    p_fused_yuv,
                    &[
                        src_rgba16f,
                        hist_prev,
                        flow_adj,
                        motion0,
                        small_rgb,
                        edge_final,
                        luma,
                        chroma,
                        hist_next,
                    ],
                    &[lut_buf],
                    Some(&yuv_c),
                    w2,
                    h2,
                )?;
            }
        }

        stream.dispatch::<u32>(p_ext, &[hist_next, guide_prev], None, gw, gh)?;
        Ok(())
    }

    /// 执行一帧 `Light`（轻度）空时域降噪，写入 `dst_rgba16f`（同步等待完成）。
    ///
    /// # Errors
    ///
    /// Metal 分配或执行失败时返回错误。
    ///
    /// # Safety
    ///
    /// `src_rgba16f` 与 `dst_rgba16f` 必须是尺寸为 `width × height` 且互不相同的存活 `RGBA16Float` `MTLTexture`。
    pub unsafe fn process_light<F>(
        &mut self,
        src_rgba16f: MetalObject,
        dst_rgba16f: MetalObject,
        width: usize,
        height: usize,
        p: &MetalLightDenoiseParams,
        _calc_flow: F,
    ) -> Status
    where
        F: FnMut(&[u8], &[u8], usize, usize, bool) -> Vec<f32>,
    {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let _pool = AutoreleasePool::new();
        let cmd = self.new_cmd()?;
        // SAFETY: `cmd`、`src_rgba16f`、`dst_rgba16f` 均满足契约。
        unsafe {
            self.encode_light_into_cmd(
                cmd,
                src_rgba16f,
                MetalDenoiseOutput::Rgba16Float(dst_rgba16f),
                width,
                height,
                p,
            )?;
        }
        // SAFETY: `cmd` 存活且未提交。
        unsafe { commit_and_wait(cmd, "Metal light denoise") }
    }

    /// 计算 Basic 多尺度金字塔 L0..L2 与边缘图，返回 `(pyr_out_y2, pyr_out_uv2, final_edge)`。
    #[allow(clippy::too_many_arguments)]
    fn encode_basic_pyramid_and_edge(
        &mut self,
        stream: &ComputeStream,
        src_y: MetalObject,
        src_uv: MetalObject,
        tsrc_y: MetalObject,
        width: usize,
        height: usize,
        is_temporal_step: bool,
        p: &MetalBasicDenoiseParams,
    ) -> Result<(MetalObject, MetalObject, MetalObject)> {
        let w2 = (width / 2).max(1);
        let h2 = (height / 2).max(1);
        let w4 = (width / 4).max(1);
        let h4 = (height / 4).max(1);
        let w8 = (width / 8).max(1);
        let h8 = (height / 8).max(1);
        let w16 = (width / 16).max(1);
        let h16 = (height / 16).max(1);

        let uv_w8 = (w8 / 2).max(1);
        let uv_h8 = (h8 / 2).max(1);
        let uv_w16 = (w16 / 2).max(1);
        let uv_h16 = (h16 / 2).max(1);

        let pyr_src_y2 = self
            .cache
            .texture("bs.pyr_sy2", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let pyr_src_uv2 = self
            .cache
            .texture("bs.pyr_suv2", &priv_tex(w4, h4, PIXEL_FORMAT_RG16_FLOAT))?;
        let pyr_src_y1 = self
            .cache
            .texture("bs.pyr_sy1", &priv_tex(w8, h8, PIXEL_FORMAT_R16_FLOAT))?;
        let pyr_src_uv1 = self
            .cache
            .texture("bs.pyr_suv1", &priv_tex(uv_w8, uv_h8, PIXEL_FORMAT_RG16_FLOAT))?;
        let pyr_src_y0 = self
            .cache
            .texture("bs.pyr_sy0", &priv_tex(w16, h16, PIXEL_FORMAT_R16_FLOAT))?;
        let pyr_src_uv0 = self
            .cache
            .texture("bs.pyr_suv0", &priv_tex(uv_w16, uv_h16, PIXEL_FORMAT_RG16_FLOAT))?;

        let pyr_out_y0 = self
            .cache
            .texture("bs.pyr_oy0", &priv_tex(w16, h16, PIXEL_FORMAT_R16_FLOAT))?;
        let pyr_out_uv0 = self
            .cache
            .texture("bs.pyr_ouv0", &priv_tex(uv_w16, uv_h16, PIXEL_FORMAT_RG16_FLOAT))?;
        let pyr_out_y1 = self
            .cache
            .texture("bs.pyr_oy1", &priv_tex(w8, h8, PIXEL_FORMAT_R16_FLOAT))?;
        let pyr_out_uv1 = self
            .cache
            .texture("bs.pyr_ouv1", &priv_tex(uv_w8, uv_h8, PIXEL_FORMAT_RG16_FLOAT))?;
        let pyr_out_y2 = self
            .cache
            .texture("bs.pyr_oy2", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let pyr_out_uv2 = self
            .cache
            .texture("bs.pyr_ouv2", &priv_tex(w4, h4, PIXEL_FORMAT_RG16_FLOAT))?;

        let edge_src_half = self
            .cache
            .texture("bs.edge_in_h", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let blur_tmp = self
            .cache
            .texture("bs.blur_tmp", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let blur_y = self
            .cache
            .texture("bs.blur_y", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let gx_tex = self
            .cache
            .texture("bs.gx", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let gy_tex = self
            .cache
            .texture("bs.gy", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let thr_tex = self
            .cache
            .texture("bs.thr", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let ls_edge = self
            .cache
            .texture("bs.ls_edge", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
        let cov_edge = self
            .cache
            .texture("bs.cov_edge", &priv_tex(w4, h4, PIXEL_FORMAT_R8_UNORM))?;
        let edge_half = self
            .cache
            .texture("bs.edge_half", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
        let edge_t = self
            .cache
            .texture("bs.edge_t", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
        let box0 = self
            .cache
            .texture("bs.box0", &priv_tex(w16, h16, PIXEL_FORMAT_R32_FLOAT))?;
        let std0 = self
            .cache
            .texture("bs.std0", &priv_tex(w16, h16, PIXEL_FORMAT_R32_FLOAT))?;

        let p_res_y = self.pipe("dn_resize_r16f")?;
        let p_res_uv = self.pipe("dn_resize_rg16f")?;
        let p_box_h = self.pipe("dn_box5_h_r8")?;
        let p_box_v = self.pipe("dn_box5_v_r8")?;
        let p_sobel = self.pipe("dn_sobel_thr")?;
        let p_lsearch = self.pipe("dn_linear_search")?;
        let p_cov = self.pipe("dn_cov_edge")?;
        let p_emax = self.pipe("dn_edge_max")?;
        let p_box3 = self.pipe("dn_box3_255_r16f")?;
        let p_mad3 = self.pipe("dn_calc_mad3_r32f")?;
        let p_nlm = self.pipe("dn_basic_nlm_y")?;
        let p_cblur = self.pipe("dn_chroma_blur5_rg16f")?;
        let p_sfus = self.pipe("dn_basic_scale_fusion")?;
        let p_edget = self.pipe("dn_basic_calc_edge_t")?;

        let unit_s = DnScaleParams { scale: 1.0 };
        stream.dispatch(p_res_y, &[src_y, pyr_src_y2], Some(&unit_s), w2, h2)?;
        stream.dispatch(p_res_uv, &[src_uv, pyr_src_uv2], Some(&unit_s), w4, h4)?;
        stream.dispatch(p_res_y, &[pyr_src_y2, pyr_src_y1], Some(&unit_s), w8, h8)?;
        stream.dispatch(p_res_uv, &[pyr_src_uv2, pyr_src_uv1], Some(&unit_s), uv_w8, uv_h8)?;
        stream.dispatch(p_res_y, &[pyr_src_y1, pyr_src_y0], Some(&unit_s), w16, h16)?;
        stream.dispatch(p_res_uv, &[pyr_src_uv1, pyr_src_uv0], Some(&unit_s), uv_w16, uv_h16)?;

        let edge_in_y = if p.spe_use_tfilter {
            stream.dispatch(p_res_y, &[tsrc_y, edge_src_half], Some(&unit_s), w2, h2)?;
            edge_src_half
        } else {
            pyr_src_y2
        };
        stream.dispatch::<u32>(p_box_h, &[edge_in_y, blur_tmp], None, w2, h2)?;
        stream.dispatch::<u32>(p_box_v, &[blur_tmp, blur_y], None, w2, h2)?;
        let sobel_c = DnSobelThrParams {
            grad_mul: 255.0,
            lut: p.edge_detect_thr_lut,
        };
        stream.dispatch(p_sobel, &[blur_y, gx_tex, gy_tex, thr_tex], Some(&sobel_c), w2, h2)?;
        let ls_c = DnLinearSearchParams {
            search_len: p.spe_search_length,
            grad_scale: 1.0,
            edge_detect_cof: p.edge_detect_cof,
        };
        stream.dispatch(
            p_lsearch,
            &[gx_tex, gy_tex, blur_y, thr_tex, ls_edge],
            Some(&ls_c),
            w2,
            h2,
        )?;
        let cov_c = DnCovEdgeParams {
            is_basic: 1,
            sa_l1_min: p.sa_l1_min,
            sa_l2_min: p.sa_l2_min,
            sa_l1divl2: p.sa_l1divl2,
        };
        stream.dispatch(p_cov, &[gx_tex, gy_tex, cov_edge], Some(&cov_c), w4, h4)?;
        stream.dispatch::<u32>(p_emax, &[ls_edge, cov_edge, edge_half], None, w2, h2)?;

        // L0: NLM + 5x5 chroma blur
        if p.enable_pre_nlm {
            stream.dispatch::<u32>(p_box3, &[pyr_src_y0, box0], None, w16, h16)?;
            stream.dispatch::<u32>(p_mad3, &[box0, std0], None, w16, h16)?;
            let nlm_c = DnBasicNlmParams {
                search_half: p.nlm_search_half,
                patch_half: p.nlm_patch_half,
                min_scale_value: p.nlm_min_scale_value,
                sig_noise: p.nlm_sig_noise,
                mini_sim: if is_temporal_step {
                    p.mini_sim_t
                } else {
                    p.mini_sim
                },
                std_lut: p.nlm_std_lut,
                sigma_lut: p.nlm_sigma_lut,
                sig_h: p.nlm_sig_h,
            };
            stream.dispatch(
                p_nlm,
                &[pyr_src_y0, box0, std0, edge_half, pyr_out_y0],
                Some(&nlm_c),
                w16,
                h16,
            )?;
        } else {
            stream.dispatch(p_res_y, &[pyr_src_y0, pyr_out_y0], Some(&unit_s), w16, h16)?;
        }
        stream.dispatch::<u32>(p_cblur, &[pyr_src_uv0, pyr_out_uv0], None, uv_w16, uv_h16)?;

        // L0 -> L1 (passthrough copy in DJI Studio, cof_base_lut[0] == 0)
        let sf01 = DnBasicScaleFusionParams {
            passthrough: 1,
            p1: p.p1,
            p2: p.p2,
            mini_sim: p.mini_sim,
            weight_uv_ratio: p.weight_uv_ratio,
            edge_prot: p.edge_protection,
            edge_prot_uv: p.edge_protection_uv,
            scale_weight_uv: 0.0,
            scale_weight_lut: [0.0; 9],
        };
        stream.dispatch(
            p_sfus,
            &[
                pyr_out_y0,
                pyr_out_uv0,
                pyr_src_y1,
                pyr_src_uv1,
                edge_half,
                pyr_out_y1,
                pyr_out_uv1,
            ],
            Some(&sf01),
            w8,
            h8,
        )?;

        // L1 -> L2 (4x)
        let sf12 = DnBasicScaleFusionParams {
            passthrough: 0,
            p1: p.p1,
            p2: p.p2,
            mini_sim: p.mini_sim,
            weight_uv_ratio: p.weight_uv_ratio,
            edge_prot: p.edge_protection,
            edge_prot_uv: p.edge_protection_uv,
            scale_weight_uv: p.scale_weight_uv_4x,
            scale_weight_lut: p.scale_weight_4x,
        };
        stream.dispatch(
            p_sfus,
            &[
                pyr_out_y1,
                pyr_out_uv1,
                pyr_src_y2,
                pyr_src_uv2,
                edge_half,
                pyr_out_y2,
                pyr_out_uv2,
            ],
            Some(&sf12),
            w2,
            h2,
        )?;

        let final_edge = if is_temporal_step {
            stream.dispatch::<u32>(p_edget, &[tsrc_y, pyr_out_y2, edge_half, edge_t], None, w2, h2)?;
            edge_t
        } else {
            edge_half
        };
        Ok((pyr_out_y2, pyr_out_uv2, final_edge))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_basic_spatial(
        &mut self,
        stream: &ComputeStream,
        src_y: MetalObject,
        src_uv: MetalObject,
        tsrc_y: MetalObject,
        dst_y: MetalObject,
        dst_uv: MetalObject,
        width: usize,
        height: usize,
        p: &MetalBasicDenoiseParams,
    ) -> Status {
        let (pyr_out_y2, pyr_out_uv2, final_edge) = self.encode_basic_pyramid_and_edge(
            stream, src_y, src_uv, tsrc_y, width, height, false, p,
        )?;
        let p_sfus = self.pipe("dn_basic_scale_fusion")?;
        let sf23 = DnBasicScaleFusionParams {
            passthrough: 0,
            p1: p.p1,
            p2: p.p2,
            mini_sim: p.mini_sim,
            weight_uv_ratio: p.weight_uv_ratio,
            edge_prot: p.edge_protection,
            edge_prot_uv: p.edge_protection_uv,
            scale_weight_uv: p.scale_weight_uv_1x,
            scale_weight_lut: p.scale_weight_1x,
        };
        stream.dispatch(
            p_sfus,
            &[
                pyr_out_y2,
                pyr_out_uv2,
                src_y,
                src_uv,
                final_edge,
                dst_y,
                dst_uv,
            ],
            Some(&sf23),
            width,
            height,
        )
    }

    /// 把一帧 `Basic`（标准）空时域降噪异步编码进外部 `cmd`（全 GPU 光流 + 零 CPU 回读/等待）。
    ///
    /// # Errors
    ///
    /// Metal 纹理分配或管线编码失败时返回错误。
    ///
    /// # Safety
    ///
    /// `cmd` 必须是尚未提交的存活 `MTLCommandBuffer`；`src_rgba16f` 与 `dst` 纹理必须存活且尺寸匹配。
    pub unsafe fn encode_basic_into_cmd(
        &mut self,
        cmd: MetalObject,
        src_rgba16f: MetalObject,
        dst: MetalDenoiseOutput,
        width: usize,
        height: usize,
        p: &MetalBasicDenoiseParams,
    ) -> Status {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        if width != self.last_width || height != self.last_height {
            self.reset_temporal_state();
            self.last_width = width;
            self.last_height = height;
        }

        let w2 = (width / 2).max(1);
        let h2 = (height / 2).max(1);
        let gw = (width / 4).max(8);
        let gh = (height / 4).max(8);

        let f_idx = self.seq_frame;
        self.seq_frame = self.seq_frame.saturating_add(1);

        let src_y = self
            .cache
            .texture("bs.src_y", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
        let src_uv = self
            .cache
            .texture("bs.src_uv", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let out_y = self
            .cache
            .texture("bs.out_y", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
        let out_uv = self
            .cache
            .texture("bs.out_uv", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;

        let stream = ComputeStream::new(cmd)?;

        if !p.tnr_enable || f_idx < SPATIAL_WARMUP_FRAMES || !self.primed {
            let p_to_nv12 = self.pipe("dn_rgb_to_nv12f")?;
            let p_to_rgb = self.pipe("dn_nv12f_to_rgb")?;
            let p_to_yuv = self.pipe("dn_basic_nv12f_to_yuv")?;
            let p_copy = self.pipe("dn_copy_rgba")?;

            stream.dispatch::<u32>(p_to_nv12, &[src_rgba16f, src_y, src_uv], None, width, height)?;
            let (fin_y, fin_uv) = if p.snr_enable {
                self.encode_basic_spatial(
                    &stream, src_y, src_uv, src_y, out_y, out_uv, width, height, p,
                )?;
                match dst {
                    MetalDenoiseOutput::Rgba16Float(dst_rgba16f) => {
                        stream.dispatch::<u32>(
                            p_to_rgb,
                            &[out_y, out_uv, dst_rgba16f],
                            None,
                            width,
                            height,
                        )?;
                    }
                    MetalDenoiseOutput::Yuv420SemiPlanar {
                        luma,
                        chroma,
                        params,
                        lut,
                    } => {
                        let (out_params, lut_buf) = self.resolve_yuv_out(params, lut)?;
                        stream.dispatch_with_buffers(
                            p_to_yuv,
                            &[out_y, out_uv, luma, chroma],
                            &[lut_buf],
                            Some(&out_params),
                            w2,
                            h2,
                        )?;
                    }
                }
                (out_y, out_uv)
            } else {
                match dst {
                    MetalDenoiseOutput::Rgba16Float(dst_rgba16f) => {
                        stream.dispatch::<u32>(
                            p_copy,
                            &[src_rgba16f, dst_rgba16f],
                            None,
                            width,
                            height,
                        )?;
                    }
                    MetalDenoiseOutput::Yuv420SemiPlanar {
                        luma,
                        chroma,
                        params,
                        lut,
                    } => {
                        let (out_params, lut_buf) = self.resolve_yuv_out(params, lut)?;
                        stream.dispatch_with_buffers(
                            p_to_yuv,
                            &[src_y, src_uv, luma, chroma],
                            &[lut_buf],
                            Some(&out_params),
                            w2,
                            h2,
                        )?;
                    }
                }
                (src_y, src_uv)
            };

            if p.tnr_enable && f_idx + 1 >= SPATIAL_WARMUP_FRAMES {
                let xhat_y = self
                    .cache
                    .texture("bs.xhat_y0", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
                let xhat_uv = self
                    .cache
                    .texture("bs.xhat_uv0", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
                let cov_y = self
                    .cache
                    .texture("bs.cov_y", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
                let cov_uv = self
                    .cache
                    .texture("bs.cov_uv", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
                let rmap_y = self
                    .cache
                    .texture("bs.rmap_y0", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
                let rmap_uv = self
                    .cache
                    .texture("bs.rmap_uv0", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
                let kgain_y = self
                    .cache
                    .texture("bs.kgain_y", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
                let kgain_uv = self
                    .cache
                    .texture("bs.kgain_uv", &priv_tex(w2, h2, PIXEL_FORMAT_RGBA16_FLOAT))?;
                let guide_prev = self
                    .cache
                    .texture("bs.guide_prev", &priv_tex(gw, gh, PIXEL_FORMAT_R8_UNORM))?;

                let p_res_y = self.pipe("dn_resize_r16f")?;
                let p_res_uv = self.pipe("dn_resize_rg16f")?;
                let p_fcov = self.pipe("dn_fill_kalman_cov")?;
                let p_ext_y = self.pipe("dn_extract_y_u8")?;
                let s255 = DnScaleParams { scale: 255.0 };
                let s1 = DnScaleParams { scale: 1.0 };
                let sr0 = DnScaleParams {
                    scale: p.tpl_r0.max(1.0e-4),
                };
                stream.dispatch(p_res_y, &[fin_y, xhat_y], Some(&s255), width, height)?;
                stream.dispatch(p_res_uv, &[fin_uv, xhat_uv], Some(&s255), w2, h2)?;
                stream.dispatch(p_fcov, &[cov_y, cov_uv], Some(&s1), width, height)?;
                stream.dispatch(p_fcov, &[rmap_y, rmap_uv], Some(&sr0), width, height)?;
                stream.dispatch(p_fcov, &[kgain_y, kgain_uv], Some(&s1), w2, h2)?;
                stream.dispatch(p_ext_y, &[fin_y, guide_prev], Some(&s1), gw, gh)?;
                self.guide_width = gw;
                self.guide_height = gh;
                self.rmap_toggle = false;
                self.primed = true;
            }
            return Ok(());
        }

        // Temporal Kalman mode (f_idx >= 20)
        let guide_curr = self
            .cache
            .texture("bs.guide_curr", &priv_tex(gw, gh, PIXEL_FORMAT_R8_UNORM))?;
        let guide_prev = self
            .cache
            .texture("bs.guide_prev", &priv_tex(gw, gh, PIXEL_FORMAT_R8_UNORM))?;
        let p_to_nv12 = self.pipe("dn_rgb_to_nv12f")?;
        let p_ext_y = self.pipe("dn_extract_y_u8")?;
        let s1 = DnScaleParams { scale: 1.0 };
        stream.dispatch::<u32>(p_to_nv12, &[src_rgba16f, src_y, src_uv], None, width, height)?;
        stream.dispatch(p_ext_y, &[src_y, guide_curr], Some(&s1), gw, gh)?;

        let use_init = f_idx >= SPATIAL_WARMUP_FRAMES + 2;
        let flow_in =
            self.encode_gpu_optical_flow(&stream, "bs", guide_curr, guide_prev, gw, gh, use_init)?;

        let xhat_y0 = self
            .cache
            .texture("bs.xhat_y0", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
        let xhat_uv0 = self
            .cache
            .texture("bs.xhat_uv0", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let xhat_y1 = self
            .cache
            .texture("bs.xhat_y1", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
        let xhat_uv1 = self
            .cache
            .texture("bs.xhat_uv1", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let cov_y = self
            .cache
            .texture("bs.cov_y", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
        let cov_uv = self
            .cache
            .texture("bs.cov_uv", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let xpred_y = self
            .cache
            .texture("bs.xpred_y", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
        let xpred_uv = self
            .cache
            .texture("bs.xpred_uv", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let covw_y = self
            .cache
            .texture("bs.covw_y", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
        let covw_uv = self
            .cache
            .texture("bs.covw_uv", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let rmap_y0 = self
            .cache
            .texture("bs.rmap_y0", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
        let rmap_uv0 = self
            .cache
            .texture("bs.rmap_uv0", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let rmap_y1 = self
            .cache
            .texture("bs.rmap_y1", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
        let rmap_uv1 = self
            .cache
            .texture("bs.rmap_uv1", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let (rmap_prev_y, rmap_prev_uv, rmap_next_y, rmap_next_uv) = if self.rmap_toggle {
            (rmap_y1, rmap_uv1, rmap_y0, rmap_uv0)
        } else {
            (rmap_y0, rmap_uv0, rmap_y1, rmap_uv1)
        };
        self.rmap_toggle = !self.rmap_toggle;

        let motion_y = self
            .cache
            .texture("bs.motion_y", &priv_tex(w2, h2, PIXEL_FORMAT_R8_UNORM))?;
        let kraw_y = self
            .cache
            .texture("bs.kraw_y", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let kraw_uv = self
            .cache
            .texture("bs.kraw_uv", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let kerode = self
            .cache
            .texture("bs.kerode", &priv_tex(w2, h2, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let kgain_y = self
            .cache
            .texture("bs.kgain_y", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let ppred_y = self
            .cache
            .texture("bs.ppred_y", &priv_tex(w2, h2, PIXEL_FORMAT_R16_FLOAT))?;
        let kgain_uv = self
            .cache
            .texture("bs.kgain_uv", &priv_tex(w2, h2, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let ppred_uv = self
            .cache
            .texture("bs.ppred_uv", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let tfilt_y = self
            .cache
            .texture("bs.tfilt_y", &priv_tex(width, height, PIXEL_FORMAT_R16_FLOAT))?;
        let tfilt_uv = self
            .cache
            .texture("bs.tfilt_uv", &priv_tex(w2, h2, PIXEL_FORMAT_RG16_FLOAT))?;
        let flow_adj = self
            .cache
            .texture("bs.flow_adj", &priv_tex(gw, gh, PIXEL_FORMAT_RG16_FLOAT))?;

        let p_pflow = self.pipe("dn_basic_process_flow")?;
        let p_warp_kr = self.pipe("dn_basic_warp_kalman_kr")?;
        let p_kgain = self.pipe("dn_basic_motion_kalman_gain")?;
        let p_merode = self.pipe("dn_basic_morph_erode_3x3")?;
        let p_mdil = self.pipe("dn_basic_morph_dilate_blend")?;
        let p_kupd = self.pipe("dn_basic_kalman_update")?;
        let p_sfus_kb = self.pipe("dn_basic_sfus_kblend")?;
        let p_res_y = self.pipe("dn_resize_r16f")?;
        let p_res_uv = self.pipe("dn_resize_rg16f")?;
        let p_to_rgb = self.pipe("dn_nv12f_to_rgb")?;

        let fa_c = DnFlowAdjustParams {
            align_ratio: 4,
            low_luma: p.flow_adj_lowluma,
            high_luma: p.flow_adj_highluma,
            low_u: p.flow_adj_lowu,
            high_u: p.flow_adj_highu,
            low_v: p.flow_adj_lowv,
            high_v: p.flow_adj_highv,
            grad_thr: p.flow_adj_grad,
            max_dir: p.flow_adj_maxdir,
            adj_ratio: p.flow_adj_ratio,
        };
        stream.dispatch(p_pflow, &[flow_in, guide_curr, src_uv, flow_adj], Some(&fa_c), gw, gh)?;

        let rem_c = DnRemapParams {
            flow_scale_x: 4.0 / (width as f32),
            flow_scale_y: 4.0 / (height as f32),
        };
        stream.dispatch(
            p_warp_kr,
            &[
                xhat_y0,
                xhat_uv0,
                cov_y,
                cov_uv,
                rmap_prev_y,
                rmap_prev_uv,
                kgain_y,
                kgain_uv,
                flow_adj,
                xpred_y,
                xpred_uv,
                covw_y,
                covw_uv,
                rmap_next_y,
                rmap_next_uv,
            ],
            Some(&rem_c),
            width,
            height,
        )?;

        let kg_c = DnBasicKalmanGainParams {
            r0: p.tpl_r0,
            rx: p.tpl_ratiox,
            ry: p.tpl_ratioy,
            q_y: p.tpl_q_y,
            q_uv: p.tpl_q_uv,
        };
        stream.dispatch(
            p_kgain,
            &[
                src_y,
                src_uv,
                xpred_y,
                xpred_uv,
                covw_y,
                covw_uv,
                rmap_next_y,
                rmap_next_uv,
                motion_y,
                kraw_y,
                ppred_y,
                kraw_uv,
                ppred_uv,
            ],
            Some(&kg_c),
            w2,
            h2,
        )?;

        stream.dispatch::<u32>(p_merode, &[kraw_y, kraw_uv, kerode], None, w2, h2)?;
        stream.dispatch::<u32>(
            p_mdil,
            &[kerode, kraw_y, kraw_uv, motion_y, kgain_y, kgain_uv],
            None,
            w2,
            h2,
        )?;

        let ku_c = DnBasicKalmanUpdateParams {
            w3d_min: p.tpl_weight_3d_min,
            w3d_max: p.tpl_weight_3d_max,
        };
        stream.dispatch(
            p_kupd,
            &[
                src_y, src_uv, xpred_y, xpred_uv, kgain_y, ppred_y, kgain_uv, ppred_uv, xhat_y1,
                xhat_uv1, tfilt_y, tfilt_uv, cov_y, cov_uv,
            ],
            Some(&ku_c),
            width,
            height,
        )?;

        let (final_y, final_uv) = if p.snr_enable {
            let (pyr_out_y2, pyr_out_uv2, final_edge) = self.encode_basic_pyramid_and_edge(
                &stream, tfilt_y, tfilt_uv, src_y, width, height, true, p,
            )?;
            let sk_c = DnBasicSfusKblendParams {
                p1: p.p1_t,
                p2: p.p2_t,
                mini_sim: p.mini_sim_t,
                weight_uv_ratio: p.weight_uv_ratio_t,
                edge_prot: p.edge_protection_t,
                edge_prot_uv: p.edge_protection_uv_t,
                scale_weight_uv: p.scale_weight_uv_t,
                scale_weight_lut: p.scale_weight_t,
                uv_ratio_min: p.tpl_weight_2d_min_uvratio,
                uv_ratio_max: p.tpl_weight_2d_max_uvratio,
                w2d_min: p.tpl_weight_2d_min,
                w2d_max: p.tpl_weight_2d_max,
            };
            stream.dispatch(
                p_sfus_kb,
                &[
                    pyr_out_y2,
                    pyr_out_uv2,
                    xhat_y1,
                    xhat_uv1,
                    final_edge,
                    kgain_y,
                    kgain_uv,
                    out_y,
                    out_uv,
                    xhat_y0,
                    xhat_uv0,
                ],
                Some(&sk_c),
                width,
                height,
            )?;
            (out_y, out_uv)
        } else {
            stream.dispatch(p_res_y, &[xhat_y1, xhat_y0], Some(&s1), width, height)?;
            stream.dispatch(p_res_uv, &[xhat_uv1, xhat_uv0], Some(&s1), w2, h2)?;
            (tfilt_y, tfilt_uv)
        };

        match dst {
            MetalDenoiseOutput::Rgba16Float(dst_rgba16f) => {
                stream.dispatch::<u32>(p_to_rgb, &[final_y, final_uv, dst_rgba16f], None, width, height)?;
            }
            MetalDenoiseOutput::Yuv420SemiPlanar {
                luma,
                chroma,
                params,
                lut,
            } => {
                let p_to_yuv = self.pipe("dn_basic_nv12f_to_yuv")?;
                let (out_params, lut_buf) = self.resolve_yuv_out(params, lut)?;
                stream.dispatch_with_buffers(
                    p_to_yuv,
                    &[final_y, final_uv, luma, chroma],
                    &[lut_buf],
                    Some(&out_params),
                    w2,
                    h2,
                )?;
            }
        }
        stream.dispatch(p_ext_y, &[final_y, guide_prev], Some(&s1), gw, gh)?;
        Ok(())
    }

    /// 执行一帧 `Basic`（标准）空时域多尺度 NLM + 卡尔曼降噪，写入 `dst_rgba16f`（同步等待完成）。
    ///
    /// # Errors
    ///
    /// Metal 分配或执行失败时返回错误。
    ///
    /// # Safety
    ///
    /// `src_rgba16f` 与 `dst_rgba16f` 必须是尺寸为 `width × height` 且互不相同的存活 `RGBA16Float` `MTLTexture`。
    pub unsafe fn process_basic<F>(
        &mut self,
        src_rgba16f: MetalObject,
        dst_rgba16f: MetalObject,
        width: usize,
        height: usize,
        p: &MetalBasicDenoiseParams,
        _calc_flow: F,
    ) -> Status
    where
        F: FnMut(&[u8], &[u8], usize, usize, bool) -> Vec<f32>,
    {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let _pool = AutoreleasePool::new();
        let cmd = self.new_cmd()?;
        // SAFETY: `cmd`、`src_rgba16f`、`dst_rgba16f` 均满足契约。
        unsafe {
            self.encode_basic_into_cmd(
                cmd,
                src_rgba16f,
                MetalDenoiseOutput::Rgba16Float(dst_rgba16f),
                width,
                height,
                p,
            )?;
        }
        // SAFETY: `cmd` 存活且未提交。
        unsafe { commit_and_wait(cmd, "Metal basic denoise") }
    }

    fn encode_passthrough_output(
        &mut self,
        stream: &ComputeStream,
        src_rgba16f: MetalObject,
        dst: MetalDenoiseOutput,
        width: usize,
        height: usize,
    ) -> Status {
        match dst {
            MetalDenoiseOutput::Rgba16Float(dst_rgba16f) => {
                let p_copy = self.pipe("dn_copy_rgba")?;
                stream.dispatch::<u32>(p_copy, &[src_rgba16f, dst_rgba16f], None, width, height)
            }
            MetalDenoiseOutput::Yuv420SemiPlanar {
                luma,
                chroma,
                params,
                lut,
            } => {
                let p_yuv = self.pipe("dn_rgba_to_yuv_quad")?;
                let (out_params, lut_buf) = self.resolve_yuv_out(params, lut)?;
                stream.dispatch_with_buffers(
                    p_yuv,
                    &[src_rgba16f, luma, chroma],
                    &[lut_buf],
                    Some(&out_params),
                    (width / 2).max(1),
                    (height / 2).max(1),
                )
            }
        }
    }

    /// 执行一帧 AI 神经网络降噪（对齐 DJI Studio `AINNDenoiserApple` + `AIPostProcessMetal`）：
    /// 1. 在内部预热命令缓冲上完成下采样、光流门控稳定、拉普拉斯金字塔与零拷贝 `Float16` 张量打包；
    /// 2. 通过回调调用 `CoreML` `model_a` / `model_a_light` 与 `model_b`（ANE/GPU FP16 推理）；
    /// 3. 将后处理解包、高频残差融合及可选 `P010`/`NV12` 双平面直出**异步**编码进外部 `post_cmd`。
    ///
    /// # Errors
    ///
    /// Metal 资源分配、命令缓冲执行或 `CoreML` 推理失败时返回错误。
    ///
    /// # Safety
    ///
    /// `post_cmd` 必须是尚未提交的存活 `MTLCommandBuffer`；`src_rgba16f` 在调用前必须已由上游命令缓冲产出或提交到同一队列，
    /// 且 `src_rgba16f` 与 `dst` 纹理在 `post_cmd` 完成前保持存活。
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub unsafe fn run_ai_frame<FA, FB>(
        &mut self,
        post_cmd: MetalObject,
        src_rgba16f: MetalObject,
        dst: MetalDenoiseOutput,
        width: usize,
        height: usize,
        p: &MetalAiDenoiseParams,
        predict_a: FA,
        predict_b: FB,
    ) -> Status
    where
        FA: FnOnce(&[u16], &[u16], &[u16], &mut [u16], &mut [u16]) -> Result<()>,
        FB: FnOnce(&[u16], &[u16], &mut [u16]) -> Result<()>,
    {
        if cfg!(not(target_vendor = "apple")) {
            return Err(unavailable());
        }
        let _pool = AutoreleasePool::new();

        // 对齐 DJI Studio `< 720p` 旁路策略：短边小于 720 时原样直通且不污染跨帧时域状态。
        if width.min(height) < 720 {
            let post_stream = ComputeStream::new(post_cmd)?;
            return self.encode_passthrough_output(&post_stream, src_rgba16f, dst, width, height);
        }

        if width != self.last_width || height != self.last_height {
            self.reset_temporal_state();
            self.last_width = width;
            self.last_height = height;
        }

        let is_portrait = height > width;
        let is_portrait_u32 = u32::from(is_portrait);
        let f_idx = self.seq_frame;
        self.seq_frame = self.seq_frame.saturating_add(1);

        let (gw, gh) = if width.max(height) >= 1080 {
            let ar = (p.align_ratio.max(1) as usize).max(2);
            ((width / ar).max(16), (height / ar).max(16))
        } else if is_portrait {
            (270usize, 480usize)
        } else {
            (480usize, 270usize)
        };

        let basic_low_dims = if is_portrait {
            (656usize, 1152usize)
        } else {
            (1152usize, 656usize)
        };
        let light_low_dims = if is_portrait {
            (432usize, 768usize)
        } else {
            (768usize, 432usize)
        };

        let p_resize = self.pipe("dn_resize_rgba")?;
        let p_copy = self.pipe("dn_copy_rgba")?;
        let p_ext_y = self.pipe("ai_extract_bt601_u8")?;
        let p_pack_s2d = self.pipe("ai_pack_rgb_s2d_fp16")?;
        let p_sigma_pack = self.pipe("ai_sigma_map_pack_fp16")?;
        let p_unpack_d2s = self.pipe("ai_unpack_rgb12_d2s_fp16")?;
        let p_unpack_gamma = self.pipe("ai_unpack_gamma_fp16")?;

        // ---- 帧 0：首帧单帧空间精修（Basic 与 Light 均走 576x328 model_b + 首帧寄存器拉普拉斯增强）----
        if f_idx == 0 || !self.primed || gw != self.guide_width || gh != self.guide_height {
            let (low_w, low_h) = basic_low_dims;
            let ml_w = 576usize;
            let ml_h = 328usize;
            let plane_u16 = ml_w * ml_h;
            let rgb12_u16 = 12 * plane_u16;

            let curr_low = self
                .cache
                .texture("ai.curr_low_b", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
            let result_low = self
                .cache
                .texture("ai.res_low_b", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
            let prev_low_b = self
                .cache
                .texture("ai.prev_low_b", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
            let prev_full0 = self
                .cache
                .texture("ai.prev_full0", &priv_tex(width, height, PIXEL_FORMAT_RGBA16_FLOAT))?;
            let guide_prev = self
                .cache
                .texture("ai.guide_prev", &priv_tex(gw, gh, PIXEL_FORMAT_R8_UNORM))?;

            let buf_curr = self.cache.buffer("ai.buf_curr_b", rgb12_u16 * 2)?;
            let buf_den = self.cache.buffer("ai.buf_den_b", rgb12_u16 * 2)?;

            {
                let pre_cmd = self.new_cmd()?;
                {
                    let pre = ComputeStream::new(pre_cmd)?;
                    pre.dispatch::<u32>(p_resize, &[src_rgba16f, curr_low], None, low_w, low_h)?;
                    pre.dispatch::<u32>(p_ext_y, &[src_rgba16f, guide_prev], None, gw, gh)?;
                    let pack_c = AiPackParams {
                        ml_w: ml_w as u32,
                        ml_h: ml_h as u32,
                        is_portrait: is_portrait_u32,
                        _pad: 0,
                    };
                    pre.dispatch_with_buffers(
                        p_pack_s2d,
                        &[curr_low],
                        &[buf_curr.buffer],
                        Some(&pack_c),
                        ml_w,
                        ml_h,
                    )?;
                }
                // SAFETY: `pre_cmd` 是刚编码完成的未提交命令缓冲。
                unsafe { commit_and_wait(pre_cmd, "Metal AI denoise frame0 pre") }?;
            }

            let alpha2 = [f32_to_f16_bits(p.refine_ff_ratio)];
            // SAFETY: `pre_cmd` 已完成，`buf_curr` 持有 `rgb12_u16` 个可读 `u16`。
            let curr_slice =
                unsafe { core::slice::from_raw_parts(buf_curr.contents.cast::<u16>(), rgb12_u16) };
            // SAFETY: `pre_cmd` 已完成，`buf_den` 持有 `rgb12_u16` 个独占可写 `u16`。
            let den_slice = unsafe {
                core::slice::from_raw_parts_mut(buf_den.contents.cast::<u16>(), rgb12_u16)
            };
            predict_b(curr_slice, &alpha2, den_slice)?;

            let post = ComputeStream::new(post_cmd)?;
            let pack_c = AiPackParams {
                ml_w: ml_w as u32,
                ml_h: ml_h as u32,
                is_portrait: is_portrait_u32,
                _pad: 0,
            };
            post.dispatch_with_buffers(
                p_unpack_d2s,
                &[result_low, prev_low_b],
                &[buf_den.buffer],
                Some(&pack_c),
                low_w,
                low_h,
            )?;
            if p.is_light_mode {
                let (ll_w, ll_h) = light_low_dims;
                let prev_low_l = self
                    .cache
                    .texture("ai.prev_low_l", &priv_tex(ll_w, ll_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
                post.dispatch::<u32>(p_resize, &[result_low, prev_low_l], None, ll_w, ll_h)?;
            }
            let comb_c = AiCombineParams {
                enhance_ratio: p.enhance_ff_ratio,
                hf_ratio: p.hf_ratio,
                flow_scale_x: 0.0,
                flow_scale_y: 0.0,
            };
            match dst {
                MetalDenoiseOutput::Rgba16Float(dst_rgba16f) => {
                    let p_fc = self.pipe("ai_final_combine")?;
                    post.dispatch(
                        p_fc,
                        &[curr_low, result_low, src_rgba16f, dst_rgba16f, prev_full0],
                        Some(&comb_c),
                        width,
                        height,
                    )?;
                }
                MetalDenoiseOutput::Yuv420SemiPlanar {
                    luma,
                    chroma,
                    params,
                    lut,
                } => {
                    let p_fcy = self.pipe("ai_final_combine_yuv")?;
                    let (out_params, lut_buf) = self.resolve_yuv_out(params, lut)?;
                    let yuv_c = AiCombineYuvParams {
                        comb: comb_c,
                        out: out_params,
                    };
                    post.dispatch_with_buffers(
                        p_fcy,
                        &[src_rgba16f, curr_low, result_low, luma, chroma, prev_full0],
                        &[lut_buf],
                        Some(&yuv_c),
                        (width / 2).max(1),
                        (height / 2).max(1),
                    )?;
                }
            }

            self.guide_width = gw;
            self.guide_height = gh;
            self.hist_toggle = false;
            self.primed = true;
            return Ok(());
        }

        // ---- 帧 >= 1：公共历史纹理与光流门控稳定准备 ----
        let prev_full0 = self
            .cache
            .texture("ai.prev_full0", &priv_tex(width, height, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let prev_full1 = self
            .cache
            .texture("ai.prev_full1", &priv_tex(width, height, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let (prev_full_in, prev_full_out) = if self.hist_toggle {
            (prev_full1, prev_full0)
        } else {
            (prev_full0, prev_full1)
        };
        self.hist_toggle = !self.hist_toggle;

        let guide_curr = self
            .cache
            .texture("ai.guide_curr", &priv_tex(gw, gh, PIXEL_FORMAT_R8_UNORM))?;
        let guide_prev = self
            .cache
            .texture("ai.guide_prev", &priv_tex(gw, gh, PIXEL_FORMAT_R8_UNORM))?;
        let flow_stab = self
            .cache
            .texture("ai.flow_stab", &priv_tex(gw, gh, PIXEL_FORMAT_RG16_FLOAT))?;
        let ds_w = gw.div_ceil(4).max(1);
        let ds_h = gh.div_ceil(4).max(1);
        let mag_erode = self
            .cache
            .texture("ai.mag_erode", &priv_tex(ds_w, ds_h, PIXEL_FORMAT_RG16_FLOAT))?;
        let counts_buf = self.cache.buffer("ai.flow_counts", 8)?;

        let p_fclear = self.pipe("ai_flow_clear_counts")?;
        let p_fstats = self.pipe("ai_flow_count_stats")?;
        let p_fratio = self.pipe("ai_flow_ratio_prepare_tex")?;
        let p_fstab = self.pipe("ai_flow_stabilize_tex")?;
        let p_remap = self.pipe("dn_light_remap_rgba")?;

        let flow_scale_x = 1.0 / (gw as f32);
        let flow_scale_y = 1.0 / (gh as f32);

        // ---- 帧 >= 1 Light 分支（384x216 model_a_light + 奇数帧光流复用 + 直接历史融合）----
        if p.is_light_mode {
            let (low_w, low_h) = light_low_dims;
            let ml_w = 384usize;
            let ml_h = 216usize;
            let (w_w, w_h) = if is_portrait {
                (ml_h, ml_w)
            } else {
                (ml_w, ml_h)
            };
            let plane_u16 = ml_w * ml_h;
            let rgb12_u16 = 12 * plane_u16;

            let curr_low = self
                .cache
                .texture("ai.curr_low_l", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
            let prev_low = self
                .cache
                .texture("ai.prev_low_l", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
            let aligned_prev_low = self
                .cache
                .texture("ai.aln_low_l", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
            let dummy_low = self
                .cache
                .texture("ai.dummy_low_l", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
            let weight_low = self
                .cache
                .texture("ai.weight_l", &priv_tex(w_w, w_h, PIXEL_FORMAT_R16_FLOAT))?;

            let buf_curr = self.cache.buffer("ai.buf_curr_l", rgb12_u16 * 2)?;
            let buf_prev = self.cache.buffer("ai.buf_prev_l", rgb12_u16 * 2)?;
            let buf_a1 = self.cache.buffer("ai.buf_a1_l", plane_u16 * 2)?;
            let buf_fus = self.cache.buffer("ai.buf_fus_l", rgb12_u16 * 2)?;
            let buf_gam = self.cache.buffer("ai.buf_gam_l", plane_u16 * 2)?;

            {
                let pre_cmd = self.new_cmd()?;
                {
                    let pre = ComputeStream::new(pre_cmd)?;
                    pre.dispatch::<u32>(p_ext_y, &[src_rgba16f, guide_curr], None, gw, gh)?;
                    // 对齐 DJI Studio Light 模式：奇数帧更新光流，偶数帧复用上一奇数帧光流。
                    if f_idx % 2 == 1 {
                        let use_init = f_idx >= 3;
                        let flow_raw = self.encode_gpu_optical_flow(
                            &pre, "ai", guide_curr, guide_prev, gw, gh, use_init,
                        )?;
                        let st_c = AiFlowStatsParams {
                            th_low: p.flow_th[0],
                            th_high: p.flow_th[1],
                            ds_w: ds_w as u32,
                            ds_h: ds_h as u32,
                        };
                        pre.dispatch_with_buffers::<u32>(
                            p_fclear,
                            &[],
                            &[counts_buf.buffer],
                            None,
                            1,
                            1,
                        )?;
                        pre.dispatch_with_buffers(
                            p_fstats,
                            &[flow_raw],
                            &[counts_buf.buffer],
                            Some(&st_c),
                            gw,
                            gh,
                        )?;
                        pre.dispatch(p_fratio, &[flow_raw, mag_erode], Some(&st_c), ds_w, ds_h)?;
                        let sb_c = AiFlowStabParams {
                            flow_gate: u32::from(p.flow_gate),
                            ds_w: ds_w as u32,
                            ds_h: ds_h as u32,
                            frac_low_thr: p.flow_frac_ratio[0],
                            frac_high_thr: p.flow_frac_ratio[1],
                            flow_sq_a: p.flow_sq_a,
                            flow_sq_b: p.flow_sq_b,
                            flow_shrink: p.flow_shrink,
                        };
                        pre.dispatch_with_buffers(
                            p_fstab,
                            &[flow_raw, mag_erode, flow_stab],
                            &[counts_buf.buffer],
                            Some(&sb_c),
                            gw,
                            gh,
                        )?;
                    }
                    let p_copy_r8 = self.pipe("dn_resize_r16f")?;
                    pre.dispatch(
                        p_copy_r8,
                        &[guide_curr, guide_prev],
                        Some(&DnScaleParams { scale: 1.0 }),
                        gw,
                        gh,
                    )?;

                    pre.dispatch::<u32>(p_resize, &[src_rgba16f, curr_low], None, low_w, low_h)?;
                    let rem_c = DnRemapParams {
                        flow_scale_x,
                        flow_scale_y,
                    };
                    pre.dispatch(
                        p_remap,
                        &[prev_low, flow_stab, aligned_prev_low],
                        Some(&rem_c),
                        low_w,
                        low_h,
                    )?;

                    let pack_c = AiPackParams {
                        ml_w: ml_w as u32,
                        ml_h: ml_h as u32,
                        is_portrait: is_portrait_u32,
                        _pad: 0,
                    };
                    pre.dispatch_with_buffers(
                        p_pack_s2d,
                        &[curr_low],
                        &[buf_curr.buffer],
                        Some(&pack_c),
                        ml_w,
                        ml_h,
                    )?;
                    pre.dispatch_with_buffers(
                        p_pack_s2d,
                        &[aligned_prev_low],
                        &[buf_prev.buffer],
                        Some(&pack_c),
                        ml_w,
                        ml_h,
                    )?;
                    let sig_c = AiSigmaPackParams {
                        ml_w: ml_w as u32,
                        ml_h: ml_h as u32,
                        is_portrait: is_portrait_u32,
                        luma_weight: p.luma_weight,
                    };
                    pre.dispatch_with_buffers(
                        p_sigma_pack,
                        &[curr_low],
                        &[buf_a1.buffer],
                        Some(&sig_c),
                        ml_w,
                        ml_h,
                    )?;
                }
                // SAFETY: `pre_cmd` 未提交且存活。
                unsafe { commit_and_wait(pre_cmd, "Metal AI denoise light pre") }?;
            }

            // SAFETY: `pre_cmd` 已完成，`buf_curr` 持有 `rgb12_u16` 个可读 `u16`。
            let curr_s =
                unsafe { core::slice::from_raw_parts(buf_curr.contents.cast::<u16>(), rgb12_u16) };
            // SAFETY: `pre_cmd` 已完成，`buf_prev` 持有 `rgb12_u16` 个可读 `u16`。
            let prev_s =
                unsafe { core::slice::from_raw_parts(buf_prev.contents.cast::<u16>(), rgb12_u16) };
            // SAFETY: `pre_cmd` 已完成，`buf_a1` 持有 `plane_u16` 个可读 `u16`。
            let a1_s =
                unsafe { core::slice::from_raw_parts(buf_a1.contents.cast::<u16>(), plane_u16) };
            // SAFETY: `pre_cmd` 已完成，`buf_fus` 持有 `rgb12_u16` 个独占可写 `u16`。
            let fus_s = unsafe {
                core::slice::from_raw_parts_mut(buf_fus.contents.cast::<u16>(), rgb12_u16)
            };
            // SAFETY: `pre_cmd` 已完成，`buf_gam` 持有 `plane_u16` 个独占可写 `u16`。
            let gam_s = unsafe {
                core::slice::from_raw_parts_mut(buf_gam.contents.cast::<u16>(), plane_u16)
            };
            predict_a(curr_s, prev_s, a1_s, fus_s, gam_s)?;

            let post = ComputeStream::new(post_cmd)?;
            let pack_c = AiPackParams {
                ml_w: ml_w as u32,
                ml_h: ml_h as u32,
                is_portrait: is_portrait_u32,
                _pad: 0,
            };
            post.dispatch_with_buffers(
                p_unpack_d2s,
                &[prev_low, dummy_low],
                &[buf_fus.buffer],
                Some(&pack_c),
                low_w,
                low_h,
            )?;
            let gam_c = AiUnpackGammaParams {
                ml_w: ml_w as u32,
                ml_h: ml_h as u32,
                is_portrait: is_portrait_u32,
                clip0: p.clip0_ratio,
                clip1: p.clip1_ratio,
            };
            post.dispatch_with_buffers(
                p_unpack_gamma,
                &[weight_low],
                &[buf_gam.buffer],
                Some(&gam_c),
                w_w,
                w_h,
            )?;

            let comb_c = AiCombineParams {
                enhance_ratio: p.enhance_ratio,
                hf_ratio: p.hf_ratio,
                flow_scale_x,
                flow_scale_y,
            };
            match dst {
                MetalDenoiseOutput::Rgba16Float(dst_rgba16f) => {
                    let p_lb = self.pipe("ai_light_blend")?;
                    post.dispatch(
                        p_lb,
                        &[
                            prev_full_in,
                            flow_stab,
                            src_rgba16f,
                            weight_low,
                            dst_rgba16f,
                            prev_full_out,
                        ],
                        Some(&comb_c),
                        width,
                        height,
                    )?;
                }
                MetalDenoiseOutput::Yuv420SemiPlanar {
                    luma,
                    chroma,
                    params,
                    lut,
                } => {
                    let p_lby = self.pipe("ai_light_blend_yuv")?;
                    let (out_params, lut_buf) = self.resolve_yuv_out(params, lut)?;
                    let yuv_c = AiCombineYuvParams {
                        comb: comb_c,
                        out: out_params,
                    };
                    post.dispatch_with_buffers(
                        p_lby,
                        &[
                            prev_full_in,
                            flow_stab,
                            src_rgba16f,
                            weight_low,
                            luma,
                            chroma,
                            prev_full_out,
                        ],
                        &[lut_buf],
                        Some(&yuv_c),
                        (width / 2).max(1),
                        (height / 2).max(1),
                    )?;
                }
            }
            let _ = p_copy;
            return Ok(());
        }

        // ---- 帧 >= 1 Basic 分支（576x328 model_a + model_b + 零全幅中间纹理融合）----
        let (low_w, low_h) = basic_low_dims;
        let ml_w = 576usize;
        let ml_h = 328usize;
        let (w_w, w_h) = if is_portrait {
            (ml_h, ml_w)
        } else {
            (ml_w, ml_h)
        };
        let plane_u16 = ml_w * ml_h;
        let rgb12_u16 = 12 * plane_u16;

        let curr_low = self
            .cache
            .texture("ai.curr_low_b", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let prev_low = self
            .cache
            .texture("ai.prev_low_b", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let aligned_prev_low = self
            .cache
            .texture("ai.aln_low_b", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let result_low = self
            .cache
            .texture("ai.res_low_b", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let low_of_aligned = self
            .cache
            .texture("ai.low_aln_b", &priv_tex(low_w, low_h, PIXEL_FORMAT_RGBA16_FLOAT))?;
        let weight_low = self
            .cache
            .texture("ai.weight_b", &priv_tex(w_w, w_h, PIXEL_FORMAT_R16_FLOAT))?;

        let buf_curr = self.cache.buffer("ai.buf_curr_b", rgb12_u16 * 2)?;
        let buf_prev = self.cache.buffer("ai.buf_prev_b", rgb12_u16 * 2)?;
        let buf_a1 = self.cache.buffer("ai.buf_a1_b", plane_u16 * 2)?;
        let buf_fus = self.cache.buffer("ai.buf_fus_b", rgb12_u16 * 2)?;
        let buf_gam = self.cache.buffer("ai.buf_gam_b", plane_u16 * 2)?;
        let buf_den = self.cache.buffer("ai.buf_den_b", rgb12_u16 * 2)?;

        let rem_c = DnRemapParams {
            flow_scale_x,
            flow_scale_y,
        };

        {
            let pre_cmd = self.new_cmd()?;
            {
                let pre = ComputeStream::new(pre_cmd)?;
                pre.dispatch::<u32>(p_ext_y, &[src_rgba16f, guide_curr], None, gw, gh)?;
                let use_init = f_idx >= 2;
                let flow_raw = self.encode_gpu_optical_flow(
                    &pre, "ai", guide_curr, guide_prev, gw, gh, use_init,
                )?;
                let st_c = AiFlowStatsParams {
                    th_low: p.flow_th[0],
                    th_high: p.flow_th[1],
                    ds_w: ds_w as u32,
                    ds_h: ds_h as u32,
                };
                pre.dispatch_with_buffers::<u32>(
                    p_fclear,
                    &[],
                    &[counts_buf.buffer],
                    None,
                    1,
                    1,
                )?;
                pre.dispatch_with_buffers(
                    p_fstats,
                    &[flow_raw],
                    &[counts_buf.buffer],
                    Some(&st_c),
                    gw,
                    gh,
                )?;
                pre.dispatch(p_fratio, &[flow_raw, mag_erode], Some(&st_c), ds_w, ds_h)?;
                let sb_c = AiFlowStabParams {
                    flow_gate: u32::from(p.flow_gate),
                    ds_w: ds_w as u32,
                    ds_h: ds_h as u32,
                    frac_low_thr: p.flow_frac_ratio[0],
                    frac_high_thr: p.flow_frac_ratio[1],
                    flow_sq_a: p.flow_sq_a,
                    flow_sq_b: p.flow_sq_b,
                    flow_shrink: p.flow_shrink,
                };
                pre.dispatch_with_buffers(
                    p_fstab,
                    &[flow_raw, mag_erode, flow_stab],
                    &[counts_buf.buffer],
                    Some(&sb_c),
                    gw,
                    gh,
                )?;
                let p_copy_r8 = self.pipe("dn_resize_r16f")?;
                pre.dispatch(
                    p_copy_r8,
                    &[guide_curr, guide_prev],
                    Some(&DnScaleParams { scale: 1.0 }),
                    gw,
                    gh,
                )?;

                pre.dispatch::<u32>(p_resize, &[src_rgba16f, curr_low], None, low_w, low_h)?;
                pre.dispatch(
                    p_remap,
                    &[prev_low, flow_stab, aligned_prev_low],
                    Some(&rem_c),
                    low_w,
                    low_h,
                )?;

                let pack_c = AiPackParams {
                    ml_w: ml_w as u32,
                    ml_h: ml_h as u32,
                    is_portrait: is_portrait_u32,
                    _pad: 0,
                };
                pre.dispatch_with_buffers(
                    p_pack_s2d,
                    &[curr_low],
                    &[buf_curr.buffer],
                    Some(&pack_c),
                    ml_w,
                    ml_h,
                )?;
                pre.dispatch_with_buffers(
                    p_pack_s2d,
                    &[aligned_prev_low],
                    &[buf_prev.buffer],
                    Some(&pack_c),
                    ml_w,
                    ml_h,
                )?;
                let sig_c = AiSigmaPackParams {
                    ml_w: ml_w as u32,
                    ml_h: ml_h as u32,
                    is_portrait: is_portrait_u32,
                    luma_weight: p.luma_weight,
                };
                pre.dispatch_with_buffers(
                    p_sigma_pack,
                    &[curr_low],
                    &[buf_a1.buffer],
                    Some(&sig_c),
                    ml_w,
                    ml_h,
                )?;
            }
            // SAFETY: `pre_cmd` 未提交且存活。
            unsafe { commit_and_wait(pre_cmd, "Metal AI denoise basic pre") }?;
        }

        let alpha2 = [f32_to_f16_bits(p.refine_ratio)];
        // SAFETY: `pre_cmd` 已完成，`buf_curr` 持有 `rgb12_u16` 个可读 `u16`。
        let curr_s =
            unsafe { core::slice::from_raw_parts(buf_curr.contents.cast::<u16>(), rgb12_u16) };
        // SAFETY: `pre_cmd` 已完成，`buf_prev` 持有 `rgb12_u16` 个可读 `u16`。
        let prev_s =
            unsafe { core::slice::from_raw_parts(buf_prev.contents.cast::<u16>(), rgb12_u16) };
        // SAFETY: `pre_cmd` 已完成，`buf_a1` 持有 `plane_u16` 个可读 `u16`。
        let a1_s =
            unsafe { core::slice::from_raw_parts(buf_a1.contents.cast::<u16>(), plane_u16) };
        // SAFETY: `pre_cmd` 已完成，`buf_fus` 持有 `rgb12_u16` 个独占可写 `u16`。
        let fus_s =
            unsafe { core::slice::from_raw_parts_mut(buf_fus.contents.cast::<u16>(), rgb12_u16) };
        // SAFETY: `pre_cmd` 已完成，`buf_gam` 持有 `plane_u16` 个独占可写 `u16`。
        let gam_s =
            unsafe { core::slice::from_raw_parts_mut(buf_gam.contents.cast::<u16>(), plane_u16) };
        predict_a(curr_s, prev_s, a1_s, fus_s, gam_s)?;
        // SAFETY: `buf_den` 持有 `rgb12_u16` 个独占可写 `u16`，与 `buf_fus` 不重叠。
        let den_s =
            unsafe { core::slice::from_raw_parts_mut(buf_den.contents.cast::<u16>(), rgb12_u16) };
        predict_b(fus_s, &alpha2, den_s)?;

        let post = ComputeStream::new(post_cmd)?;
        post.dispatch(
            p_remap,
            &[prev_full_in, flow_stab, low_of_aligned],
            Some(&rem_c),
            low_w,
            low_h,
        )?;
        let pack_c = AiPackParams {
            ml_w: ml_w as u32,
            ml_h: ml_h as u32,
            is_portrait: is_portrait_u32,
            _pad: 0,
        };
        post.dispatch_with_buffers(
            p_unpack_d2s,
            &[result_low, prev_low],
            &[buf_den.buffer],
            Some(&pack_c),
            low_w,
            low_h,
        )?;
        let gam_c = AiUnpackGammaParams {
            ml_w: ml_w as u32,
            ml_h: ml_h as u32,
            is_portrait: is_portrait_u32,
            clip0: p.clip0_ratio,
            clip1: p.clip1_ratio,
        };
        post.dispatch_with_buffers(
            p_unpack_gamma,
            &[weight_low],
            &[buf_gam.buffer],
            Some(&gam_c),
            w_w,
            w_h,
        )?;

        let comb_c = AiCombineParams {
            enhance_ratio: p.enhance_ratio,
            hf_ratio: p.hf_ratio,
            flow_scale_x,
            flow_scale_y,
        };
        match dst {
            MetalDenoiseOutput::Rgba16Float(dst_rgba16f) => {
                let p_lbc = self.pipe("ai_lap_blend_combine")?;
                post.dispatch(
                    p_lbc,
                    &[
                        prev_full_in,
                        flow_stab,
                        low_of_aligned,
                        curr_low,
                        weight_low,
                        result_low,
                        src_rgba16f,
                        dst_rgba16f,
                        prev_full_out,
                    ],
                    Some(&comb_c),
                    width,
                    height,
                )?;
            }
            MetalDenoiseOutput::Yuv420SemiPlanar {
                luma,
                chroma,
                params,
                lut,
            } => {
                let p_lbcy = self.pipe("ai_lap_blend_combine_yuv")?;
                let (out_params, lut_buf) = self.resolve_yuv_out(params, lut)?;
                let yuv_c = AiCombineYuvParams {
                    comb: comb_c,
                    out: out_params,
                };
                post.dispatch_with_buffers(
                    p_lbcy,
                    &[
                        prev_full_in,
                        flow_stab,
                        low_of_aligned,
                        curr_low,
                        weight_low,
                        result_low,
                        src_rgba16f,
                        luma,
                        chroma,
                        prev_full_out,
                    ],
                    &[lut_buf],
                    Some(&yuv_c),
                    (width / 2).max(1),
                    (height / 2).max(1),
                )?;
            }
        }
        Ok(())
    }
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
