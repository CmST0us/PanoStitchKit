// SPDX-License-Identifier: LicenseRef-Proprietary

//! OQ101 Main10 一条链的**几何解析**：把调用方给的选项与素材事实解成一组固定尺寸，
//! 或者给出拒绝的理由。
//!
//! 它不碰像素、不碰设备、不解析容器。元数据由调用方先取出来（见
//! [`Oq101MetadataFacts`]）——配方不认识 MP4，这条在 `ViewHold` 的构造里已经立过。
//!
//! ## 这一层的全部价值是**拒绝**
//!
//! 解析出来的尺寸互相咬合：seam 几何要能整除出 AI 光流的宽度、seam 高度不能超过半幅、
//! 高精度只支持三种全景宽度。任何一条不成立时必须当场失败，而不是解出一组"看起来合理"
//! 的尺寸——那些尺寸会一路传到 GPU 的 dispatch 参数里，在那儿表现为画面错位而不是
//! 错误码。
//!
//! ## 几组尺寸彼此独立，不要互相推导
//!
//! - **中间圆柱固定 3840×2160**，与最终全景尺寸无关；
//! - **seam 的投影宽度跟着单眼输入宽**，不跟着输出视口——8K 的眼可以出 4K 全景；
//! - **AI 光流高度固定 48**，宽度由 seam 几何整除得到。
//!
//! 把其中任意一组按另一组缩放，都会在某些分辨率上恰好对得上、在另一些上错位。
//!
//! C++ 中对三个枚举做的"取值是否已知"检查在 Rust 里由类型系统保证，不再单独写出。

use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::pano_rect::{
    STUDIO_101_PANO_RECT_GRID_HEIGHT, STUDIO_101_PANO_RECT_GRID_WIDTH,
};
use crate::studio_dispatch::{SeamGeometryOptions, calculate_seam_geometry};

// AI 光流的高度是固定的 48 行；宽度由 seam 几何整除得到，不是按比例缩的。
const AI_FLOW_HEIGHT: usize = 48;
// 高精度那条链的光流几何是另一组固定值，与上面无关。
const HIGH_PRECISION_FLOW_WIDTH: usize = 768;
const HIGH_PRECISION_FLOW_HEIGHT: usize = 96;

// **这两张表是唯一的来源。** `oq101_limits()` 把它们交出去，下面的校验也读它们——字面量
// 各写一遍的话，声明与行为会在某次改动里分叉，而那时两边都"看起来对"。
const SEAM_WIDTHS: [usize; 4] = [960, 1920, 3840, 7680];
const HIGH_PRECISION_OUTPUT_WIDTHS: [usize; 3] = [3840, 6000, 7680];

/// 智能增强在接缝两侧各延伸的校色行数。与原版构建 34717 的几何舍入一致。
#[must_use]
pub fn phase3_transition_rows(seam_height: usize) -> usize {
    (seam_height as f64 * 0.83073).round_ties_even() as usize
}

/// 计算后端。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Oq101ComputeBackend {
    /// Metal。
    #[default]
    Metal,
    /// CPU。
    Cpu,
    /// OpenGL ES。
    OpenglEs,
}

/// 推理后端。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Oq101InferenceBackend {
    /// 平台默认。
    #[default]
    PlatformDefault,
    /// OpenGL ES。
    OpenglEs,
    /// OpenGL ES 原生 float。
    OpenglEsNativeFloat,
    /// MNN CPU。
    MnnCpu,
    /// MNN Vulkan。
    MnnVulkan,
    /// RKNN fp16。
    RknnFp16,
    /// RKNN int8。
    RknnInt8,
}

/// 拼接模式。
///
/// 与 DJI Studio 的产品语义对齐。AI flow 是内部算法分支，不是 UI 的"普通"同义词，因此
/// 必须显式选它。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Oq101StitchMode {
    /// 传统光流（DJI Studio UI 的"普通/光流拼接"）。
    #[default]
    TraditionalFlow,
    /// 内部 AI 光流。
    AiFlow,
    /// 高精度。
    HighPrecision,
    /// Studio 1.2.41 双层光流。
    SmartStitch,
}

/// 调用方的选项。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Oq101Requirements {
    /// 单颗鱼眼的宽。输出宽高同时为 0 时解析成 `2*input_width × input_height`；**只给其中
    /// 一项会被拒绝**——那多半是调用方漏填，而不是想要某种默认。
    pub input_width: usize,
    /// 单颗鱼眼的高。
    pub input_height: usize,
    /// 全景输出宽；0 表示默认。
    pub output_width: usize,
    /// 全景输出高；0 表示默认。
    pub output_height: usize,
    /// 拼接模式。默认就是 DJI Studio UI 的"普通/光流拼接"。
    pub stitch_mode: Oq101StitchMode,
    /// 对刚性机位额外估计振动造成的重力漂移。Studio 导出默认使用相机姿态。
    pub vibration_compensation: bool,
    /// 计算后端。
    pub compute_backend: Oq101ComputeBackend,
    /// 推理后端。
    pub inference_backend: Oq101InferenceBackend,
    /// 算法资源根必须显式给出：没有默认搜索路径。
    pub resource_root: String,
    /// MNN 模型路径；只有 MNN 推理后端才需要。
    pub mnn_model: String,
    /// RKNN 模型路径；只有 RKNN 推理后端才需要。
    pub rknn_model: String,
    /// 可选的性能取舍：只降低 AI 重叠区的分辨率，全景与视频帧不受影响。0 表示沿用源
    /// 几何；其余取值只接受 960 / 1920 / 3840 / 7680。
    pub seam_width: usize,
    /// 解码后可选的方形处理栅格。源尺寸与归一化标定 UV 不变；调用方必须同时缩放两只眼。
    /// 目前只有普通 GLES 管线支持。
    pub fisheye_size: usize,
}

/// 调用方从元数据里取出来的事实。配方只看这些，不看容器。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "每个字段对应一项独立的元数据可用性事实或回退许可"
)]
pub struct Oq101MetadataFacts {
    /// 产品 schema。与名字必须兼容，见 [`validate_oq101_facts`]。
    pub product_schema: String,
    /// 产品名（允许为空以兼容早期固件或简化封装）。
    pub product_name: String,
    /// 传感器宽（像素；0 表示元数据未写入传感器尺寸，允许缩放/binning 模式与视频分辨率不同）。
    pub sensor_width: usize,
    /// 传感器高（像素）。
    pub sensor_height: usize,
    /// EIS 需要的标定是否齐备。缺一不可，所以合成一个布尔即可；具体缺哪一个由取
    /// 元数据的那一层报告。
    pub has_calibration: bool,
    /// IMU 帧是否齐备。
    pub has_imu_frames: bool,
    /// EIS 时序字段是否齐备。
    pub has_eis_timing: bool,
    /// 是否允许在缺少 IMU / EIS 时序（如延时摄影或裁剪素材）时回退到静态出厂标定几何。
    pub allow_static_fallback: bool,
}

/// 解析出的几何。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Oq101Configuration {
    /// 中间圆柱宽；与最终全景尺寸无关的固定值。
    pub cylinder_width: usize,
    /// 中间圆柱高。
    pub cylinder_height: usize,
    /// 单眼输入宽。
    pub input_width: usize,
    /// 单眼输入高。
    pub input_height: usize,
    /// 全景输出宽。
    pub output_width: usize,
    /// 全景输出高。
    pub output_height: usize,
    /// `PanoRect` 网格宽。
    pub mesh_width: usize,
    /// `PanoRect` 网格高。
    pub mesh_height: usize,
    /// seam 宽；跟着单眼输入宽，不跟着输出视口。
    pub seam_width: usize,
    /// seam 高。
    pub seam_height: usize,
    /// seam 在半幅中的起始行。
    pub seam_first_row: usize,
    /// 光流宽。
    pub flow_width: usize,
    /// 光流高。
    pub flow_height: usize,
    /// 是否高精度链。
    pub high_precision: bool,
    /// 是否传统光流链。
    pub traditional_flow: bool,
    /// 对相机姿态应用额外的振动漂移校正。
    pub vibration_compensation: bool,
    /// 计算后端。
    pub compute_backend: Oq101ComputeBackend,
    /// 推理后端。
    pub inference_backend: Oq101InferenceBackend,
}

impl Oq101Configuration {
    /// 柱面与中央带投影使用的归一化高度。普通光流的纹理行数经过偶数舍入。
    #[must_use]
    pub fn stitch_width_ratio(&self) -> f32 {
        if self.traditional_flow {
            2.0 * SeamGeometryOptions::default().seam_overlap_ratio
        } else {
            self.seam_height as f32 / (self.seam_width / 2) as f32
        }
    }
}

/// 这条配方**声明出来**的几何限制。
///
/// 这两张表原先只以字面量的形式活在解析函数里。区别不是整洁：调用方需要在挑尺寸之前
/// 就知道有哪些合法值，只在解析里拒绝的话它只能靠试，而"试出来的"与"契约允许的"是
/// 两回事——后者才是可以写进接口文档、可以被上层用来生成选项的东西。解析用的就是这
/// 两张表，所以两者不会分叉。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Oq101Limits {
    /// 显式重叠宽度的合法取值。0 永远合法，表示"沿用源几何"。
    pub seam_widths: &'static [usize],
    /// 高精度链的全景宽度。普通链不受这张表约束。
    pub high_precision_output_widths: &'static [usize],
    /// 显式重叠宽度**只在这个后端上开放**。它是这条限制的一部分：一个合法的宽度配上
    /// 别的后端仍然会被拒绝，而调用方看不到这一条就会以为是宽度不对。
    pub seam_width_backend: Oq101ComputeBackend,
    /// 高精度链**不接受**显式重叠宽度。同理：不写出来的话那次拒绝看起来像宽度不在
    /// 表里。
    pub seam_width_allowed_with_high_precision: bool,
    /// 这条链允许的**设备内存预算上限**（字节）。
    ///
    /// 它是量出来的，不是拍的：计划自己会算 `reserved_bytes()`（各 stage 的输出面字节
    /// 加在途传输），而这条链在产品几何上的最坏情况是可以直接量的：8K 全景
    /// （7680×3840）加 3840² 的眼，一共 293.7 MiB——其中 225.0 MiB 是最后那张 `RGBA16Float`
    /// 全景，45.0 MiB 是 `PanoRect` 的两张 MRT，22.5 MiB 是拼好的 seam，AI 那三步合起来
    /// 1.3 MiB。6000 宽是 206.1 MiB，4K 是 125.0 MiB。`colorAdjust` 不改变这个数（七张
    /// 补偿表是输入，不是输出面）。
    ///
    /// 上限取 **1 GiB**：约为最坏情况的 3.4 倍，留给两眼的输入面（P010 那条路每眼
    /// 42 MiB，零拷贝那条路更小）、会话攥着的那一帧待编码结果，以及编码器自己的缓冲。
    /// 在 16 GiB 的 RK3588 上这是 6%——足够宽松，又能拦住失控的计划（比如有人声明
    /// 16K：那会超过它）。
    pub device_memory_budget_bytes: u64,
}

impl Default for Oq101Limits {
    fn default() -> Self {
        Self {
            seam_widths: &[],
            high_precision_output_widths: &[],
            seam_width_backend: Oq101ComputeBackend::OpenglEs,
            seam_width_allowed_with_high_precision: false,
            device_memory_budget_bytes: 1024 * 1024 * 1024,
        }
    }
}

/// 这条配方的几何限制。
#[must_use]
pub fn oq101_limits() -> Oq101Limits {
    Oq101Limits {
        seam_widths: &SEAM_WIDTHS,
        high_precision_output_widths: &HIGH_PRECISION_OUTPUT_WIDTHS,
        seam_width_backend: Oq101ComputeBackend::OpenglEs,
        seam_width_allowed_with_high_precision: false,
        ..Oq101Limits::default()
    }
}

/// 按目标输出全景尺寸返回自适应设备内存预算的几何限制（支持 `15360×7680` 16K 全景延时摄影）。
#[must_use]
pub fn oq101_limits_for_output(output_width: usize, output_height: usize) -> Oq101Limits {
    let mut limits = oq101_limits();
    if output_width > 7680 || output_height > 3840 {
        limits.device_memory_budget_bytes = 3 * 1024 * 1024 * 1024;
    }
    limits
}

fn error(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

fn nearest_high_precision_width(target: usize) -> usize {
    let mut best = HIGH_PRECISION_OUTPUT_WIDTHS[0];
    let mut best_dist = target.abs_diff(best);
    for &candidate in &HIGH_PRECISION_OUTPUT_WIDTHS[1..] {
        let dist = target.abs_diff(candidate);
        // 距离相等时倾向保留更高分辨率，避免无谓降采样。
        if dist < best_dist || (dist == best_dist && candidate > best) {
            best = candidate;
            best_dist = dist;
        }
    }
    best
}

fn normalize_product_name(name: &str) -> String {
    let mut normalized = String::with_capacity(name.len());
    for ch in name.chars() {
        if !ch.is_ascii_whitespace() && ch != '-' && ch != '_' {
            normalized.push(ch.to_ascii_lowercase());
        }
    }
    normalized
}

/// 素材事实是否满足这条链的前置条件。
///
/// # Errors
///
/// 产品 schema 与名字不兼容返回 [`ErrorCode::Unsupported`]；缺少标定或（非静态回退下）
/// 缺少 EIS 字段返回 [`ErrorCode::InvalidFormat`]；传感器尺寸畸形返回
/// [`ErrorCode::InvalidArgument`]。
pub fn validate_oq101_facts(
    facts: &Oq101MetadataFacts,
    input_width: usize,
    input_height: usize,
) -> Status {
    // 兼容 oq101 / oqb101 / assemble（Osmo 360）、oq102（Osmo 360 II）与 wab530（DJI Avata 360），
    // 同时兼容早期/预发布固件无空格命名（如 "DJI Osmo360"、"Osmo360"）与空产品名，
    // 并继续拦截跨机型混配（例如 oq101 + "Osmo 360 II" / "DJI Osmo360 II"）。
    let normalized_name = normalize_product_name(&facts.product_name);
    let oq101 = matches!(facts.product_schema.as_str(), "oq101" | "oqb101" | "assemble")
        && matches!(
            normalized_name.as_str(),
            "" | "osmo360" | "djiosmo360" | "oq101" | "oqb101" | "assemble"
        );
    let oq102 = facts.product_schema == "oq102"
        && matches!(
            normalized_name.as_str(),
            "" | "osmo360ii" | "djiosmo360ii" | "oq102"
        );
    let wab530 = facts.product_schema == "wab530"
        && matches!(
            normalized_name.as_str(),
            "" | "djiavata360" | "avata360" | "wab530"
        );
    if !oq101 && !oq102 && !wab530 {
        return Err(error(
            ErrorCode::Unsupported,
            "这条链只接受 oq101/oqb101/assemble (Osmo 360)、oq102 (Osmo 360 II) 或 wab530 (DJI Avata 360)",
        ));
    }
    if !facts.has_calibration {
        return Err(error(
            ErrorCode::InvalidFormat,
            "元数据缺少出厂标定字段",
        ));
    }
    if !facts.allow_static_fallback && (!facts.has_imu_frames || !facts.has_eis_timing) {
        return Err(error(
            ErrorCode::InvalidFormat,
            "元数据缺少 EIS 需要的标定、IMU 或时序字段",
        ));
    }
    // 兼容传感器尺寸与编码分辨率不同的缩放/binning 模式（例如 3840 传感器录制 6K 3000×3000
    // 或 4K 1920×1920）；两者同时为 0 表示元数据未写入，只给其一则视为畸形。
    if (facts.sensor_width == 0) != (facts.sensor_height == 0) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "元数据记录的传感器宽高不能仅有一项为零",
        ));
    }
    if input_width == 0 || input_height == 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "单颗鱼眼的输入宽高必须非零",
        ));
    }
    Ok(())
}

/// 几何解析的结果。
///
/// 返回的 requirements 是补全过的那一份（输出尺寸可能从 0 补成默认值），调用方应当以
/// 它为准，而不是自己再算一遍。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Oq101Resolution {
    /// 补全后的选项。
    pub requirements: Oq101Requirements,
    /// 解析出的几何。
    pub configuration: Oq101Configuration,
}

/// 解析几何。输入不自洽时失败，**不给近似值**。
///
/// # Errors
///
/// 选项不自洽、素材事实不满足前置条件或解出的 seam 几何与目标不咬合时失败；错误码
/// 与消息逐条跟随 C++。
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "seam 半宽按 C++ 的 double 换算，再以 static_cast<size_t> 截断比较"
)]
#[expect(
    clippy::too_many_lines,
    reason = "逐条拒绝的顺序就是契约，拆开会打乱错误优先级"
)]
pub fn resolve_oq101_configuration(
    requested: &Oq101Requirements,
    facts: &Oq101MetadataFacts,
) -> Result<Oq101Resolution> {
    // 显式选推理后端只对内部 AI-flow 有意义；传统链没有模型，高精度则由自己的配方选
    // 三个模型。
    if requested.inference_backend != Oq101InferenceBackend::PlatformDefault
        && requested.stitch_mode != Oq101StitchMode::AiFlow
    {
        return Err(error(
            ErrorCode::Unsupported,
            "显式推理后端只能用在普通 AI 链上",
        ));
    }
    if matches!(
        requested.inference_backend,
        Oq101InferenceBackend::MnnCpu | Oq101InferenceBackend::MnnVulkan
    ) && requested.mnn_model.is_empty()
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "MNN 推理需要显式给出模型路径",
        ));
    }
    if matches!(
        requested.inference_backend,
        Oq101InferenceBackend::RknnFp16 | Oq101InferenceBackend::RknnInt8
    ) && requested.rknn_model.is_empty()
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "RKNN 推理需要显式给出模型路径",
        ));
    }
    if requested.input_width == 0 || requested.input_height == 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "单颗鱼眼的输入宽高必须非零",
        ));
    }
    // 只给一项输出尺寸多半是漏填，不是想要某种默认。
    if (requested.output_width == 0) != (requested.output_height == 0) {
        return Err(error(
            ErrorCode::InvalidArgument,
            "输出宽高必须同时省略或同时给出",
        ));
    }
    if requested.resource_root.is_empty() {
        return Err(error(
            ErrorCode::InvalidArgument,
            "拼接需要显式给出算法资源根",
        ));
    }

    let mut resolved = Oq101Resolution {
        requirements: requested.clone(),
        configuration: Oq101Configuration::default(),
    };
    let high_precision = resolved.requirements.stitch_mode == Oq101StitchMode::HighPrecision;
    let traditional_flow = resolved.requirements.stitch_mode == Oq101StitchMode::TraditionalFlow;
    if resolved.requirements.output_width == 0 {
        let Some(default_width) = resolved.requirements.input_width.checked_mul(2) else {
            return Err(error(ErrorCode::OutOfBounds, "默认输出宽度计算溢出"));
        };
        if high_precision && !HIGH_PRECISION_OUTPUT_WIDTHS.contains(&default_width) {
            let snapped = nearest_high_precision_width(default_width);
            resolved.requirements.output_width = snapped;
            resolved.requirements.output_height = snapped / 2;
        } else {
            resolved.requirements.output_width = default_width;
            resolved.requirements.output_height = resolved.requirements.input_height;
        }
    }
    if resolved.requirements.output_height.checked_mul(2)
        != Some(resolved.requirements.output_width)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "正式全景输出必须严格是 2:1",
        ));
    }
    if requested.fisheye_size != 0
        && (!traditional_flow
            || requested.compute_backend != Oq101ComputeBackend::OpenglEs
            || requested.input_width != requested.input_height
            || requested.fisheye_size < 256
            || requested.fisheye_size > requested.input_width
            || requested.fisheye_size > 8192
            || requested.seam_width != 0)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "Fish-eye resizing requires ordinary GLES, square source, size 256..min(source,8192), and no seam-width override",
        ));
    }
    if i32::try_from(resolved.requirements.input_height).is_err() {
        return Err(error(
            ErrorCode::OutOfBounds,
            "输入高度超出 Cylinder EffectControl 的表示范围",
        ));
    }

    validate_oq101_facts(
        facts,
        resolved.requirements.input_width,
        resolved.requirements.input_height,
    )?;

    // 降低重叠区分辨率只在 GLES 的普通链上开放，且只接受四个取值。
    let limits = oq101_limits();
    if requested.seam_width != 0
        && (requested.compute_backend != limits.seam_width_backend
            || (requested.stitch_mode == Oq101StitchMode::HighPrecision
                && !limits.seam_width_allowed_with_high_precision)
            || !limits.seam_widths.contains(&requested.seam_width))
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "显式重叠宽度只支持普通 GLES 链的 960/1920/3840/7680",
        ));
    }
    // seam 的投影宽度跟着**单眼输入宽**，不跟着输出视口；HighPrecision 仅随附
    // 3840/6000/7680 三套 PostProcesser 模型包，非标准单眼宽度（如 5.7K 2880）自动对齐到
    // 最近的合法模型包宽度。
    let seam_half_size = if requested.seam_width != 0 {
        requested.seam_width as f64 / 2.0
    } else if requested.fisheye_size != 0 {
        requested.fisheye_size as f64
    } else if high_precision {
        let natural_seam_width = resolved
            .requirements
            .input_width
            .saturating_mul(2);
        if limits
            .high_precision_output_widths
            .contains(&natural_seam_width)
        {
            resolved.requirements.input_width as f64
        } else {
            (nearest_high_precision_width(natural_seam_width) / 2) as f64
        }
    } else {
        resolved.requirements.input_width as f64
    };

    if high_precision
        && !limits
            .high_precision_output_widths
            .contains(&resolved.requirements.output_width)
    {
        return Err(error(
            ErrorCode::Unsupported,
            "高精度只支持 3840 / 6000 / 7680 三种全景宽度",
        ));
    }

    let geometry_options = SeamGeometryOptions {
        half_size: seam_half_size,
        stitch_type: if traditional_flow { 0 } else { 3 },
        high_precision,
        ai_crop_ratio_top: 1.0,
        ai_crop_ratio_bottom: 1.0,
        ..SeamGeometryOptions::default()
    };
    // 解出来的几何必须与目标咬合：宽度对得上、高度非零、不超过半幅。AI wide seam 另外
    // 要求 core 与 extracted 相同（当前是对称裁切）。
    let geometry = calculate_seam_geometry(&geometry_options)?;
    if geometry.width != (seam_half_size * 2.0) as usize
        || geometry.extracted_height == 0
        || geometry.extracted_height > geometry.width / 2
        || (!traditional_flow && geometry.core_height != geometry.extracted_height)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "解出的 seam 几何与目标全景不咬合",
        ));
    }
    let smart = requested.stitch_mode == Oq101StitchMode::SmartStitch;
    if !high_precision
        && !smart
        && !traditional_flow
        && geometry
            .width
            .checked_mul(AI_FLOW_HEIGHT)
            .is_none_or(|product| product % geometry.core_height != 0)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "AI 光流宽度不能由 seam 几何整除得到",
        ));
    }

    let configuration = &mut resolved.configuration;
    configuration.input_width = resolved.requirements.input_width;
    configuration.input_height = resolved.requirements.input_height;
    configuration.output_width = resolved.requirements.output_width;
    configuration.output_height = resolved.requirements.output_height;
    // 固定值，与最终全景尺寸无关。
    configuration.cylinder_width = 3840;
    configuration.cylinder_height = 2160;
    configuration.mesh_width = STUDIO_101_PANO_RECT_GRID_WIDTH;
    configuration.mesh_height = STUDIO_101_PANO_RECT_GRID_HEIGHT;
    configuration.seam_width = geometry.width;
    configuration.seam_height = geometry.extracted_height;
    configuration.seam_first_row = (configuration.seam_width / 2 - configuration.seam_height) / 2;
    configuration.high_precision = high_precision;
    configuration.traditional_flow = traditional_flow;
    configuration.vibration_compensation = requested.vibration_compensation;
    if smart {
        configuration.flow_width = 960;
        configuration.flow_height = 96;
    } else if configuration.high_precision {
        // 高精度那条链的光流几何是另一组固定值，不由 seam 推导。
        configuration.flow_width = HIGH_PRECISION_FLOW_WIDTH;
        configuration.flow_height = HIGH_PRECISION_FLOW_HEIGHT;
    } else {
        // AI 链：上面已核对 seam_width*48 不溢出且能被 core 高度整除。传统链：PISFlowAB
        // 的最细网格高度是 30（DEVICE_TYPE 2 / OQ101）。产品 kernel 自己会重建金字塔，
        // 这里只保留可诊断的几何事实。
        let flow_height = if traditional_flow { 30 } else { AI_FLOW_HEIGHT };
        let Some(product) = configuration.seam_width.checked_mul(flow_height) else {
            return Err(error(ErrorCode::OutOfBounds, "光流宽度计算溢出"));
        };
        configuration.flow_height = flow_height;
        configuration.flow_width = product / configuration.seam_height;
    }
    configuration.compute_backend = resolved.requirements.compute_backend;
    configuration.inference_backend = resolved.requirements.inference_backend;
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_facts() -> Oq101MetadataFacts {
        Oq101MetadataFacts {
            product_schema: "oq101".to_owned(),
            product_name: "Osmo 360".to_owned(),
            sensor_width: 3840,
            sensor_height: 3840,
            has_calibration: true,
            has_imu_frames: true,
            has_eis_timing: true,
            allow_static_fallback: false,
        }
    }

    #[test]
    fn accepts_oqb101_and_binned_resolutions_and_rejects_cross_model_mismatch() {
        let mut oqb = base_facts();
        oqb.product_schema = "oqb101".to_owned();
        oqb.product_name.clear();
        assert!(validate_oq101_facts(&oqb, 1920, 1920).is_ok());
        assert!(validate_oq101_facts(&oqb, 3000, 3000).is_ok());

        for early_name in ["DJI Osmo360", "Osmo360", "DJI_Osmo_360", "DJI-Osmo360"] {
            let mut early = base_facts();
            early.product_name = early_name.to_owned();
            assert!(
                validate_oq101_facts(&early, 3000, 3000).is_ok(),
                "expected {early_name} to be accepted for oq101"
            );
        }

        let mut mismatch = base_facts();
        mismatch.product_schema = "oq101".to_owned();
        mismatch.product_name = "Osmo 360 II".to_owned();
        assert!(validate_oq101_facts(&mismatch, 3840, 3840).is_err());
        mismatch.product_name = "DJI Osmo360 II".to_owned();
        assert!(validate_oq101_facts(&mismatch, 3840, 3840).is_err());

        let mut timelapse = base_facts();
        timelapse.has_imu_frames = false;
        timelapse.has_eis_timing = false;
        assert!(validate_oq101_facts(&timelapse, 3840, 3840).is_err());
        timelapse.allow_static_fallback = true;
        assert!(validate_oq101_facts(&timelapse, 3840, 3840).is_ok());
    }

    #[test]
    fn high_precision_resolves_4k_6k_8k_and_snaps_5_7k_to_nearest_band() -> Result<()> {
        let facts = base_facts();
        for (eye, expected_out, expected_seam) in [
            (1920_usize, 3840_usize, 3840_usize),
            (3000, 6000, 6000),
            (3840, 7680, 7680),
            (2880, 6000, 6000),
        ] {
            let req = Oq101Requirements {
                input_width: eye,
                input_height: eye,
                stitch_mode: Oq101StitchMode::HighPrecision,
                resource_root: "/tmp".to_owned(),
                ..Oq101Requirements::default()
            };
            let res = resolve_oq101_configuration(&req, &facts)?;
            assert_eq!(res.configuration.output_width, expected_out);
            assert_eq!(res.configuration.seam_width, expected_seam);
        }
        Ok(())
    }

    #[test]
    fn accepts_wab530_and_16k_timelapse_geometry() -> Result<()> {
        let mut wab = base_facts();
        wab.product_schema = "wab530".to_owned();
        wab.product_name = "DJI Avata 360".to_owned();
        assert!(validate_oq101_facts(&wab, 3840, 3840).is_ok());

        let mut tl16k = base_facts();
        tl16k.has_imu_frames = false;
        tl16k.has_eis_timing = false;
        tl16k.allow_static_fallback = true;
        let req = Oq101Requirements {
            input_width: 7680,
            input_height: 7680,
            stitch_mode: Oq101StitchMode::TraditionalFlow,
            resource_root: "/tmp".to_owned(),
            ..Oq101Requirements::default()
        };
        let res = resolve_oq101_configuration(&req, &tl16k)?;
        assert_eq!(res.configuration.output_width, 15360);
        assert_eq!(res.configuration.output_height, 7680);
        assert_eq!(res.configuration.seam_width, 15360);
        let lim = oq101_limits_for_output(
            res.configuration.output_width,
            res.configuration.output_height,
        );
        assert!(lim.device_memory_budget_bytes >= 3 * 1024 * 1024 * 1024);
        Ok(())
    }
}
