// SPDX-License-Identifier: LicenseRef-Proprietary

//! 产品配置的解析：拼接类型、设备类型、并行开关，以及 seam 的几何尺寸。
//!
//! 这里全是**确定性的配置数学**，没有像素。之所以要逐位对照，是因为 seam 几何的每一步
//! 舍入方式都不一样——最近偶数、远离零、向下取整轮流出现，而且中间量在 float 与 double
//! 之间来回切。换成任何一种"统一的、更干净的"写法，尺寸就会在某些比例上差一两个像素，
//! 而那不报错：拼出来的图只是高了两行。
//!
//! ## fallback 的方向取决于调用路径
//!
//! 同步两 seam 的 selector 对未知值（含直接传入 5）退到 `Simple`；正式整图渲染对未知
//! 值退到 `DynamicFlow`，而 5 在那条路上是独立的四 seam raw ABI。**这两个默认分支不能
//! 合并**——合并等于替产品选了一条它不会走的路。

use pano_core::{Error, ErrorCode, Result, domain};

/// 拼接类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum StudioStitchType {
    /// 动态光流。
    DynamicFlow = 0,
    /// 简单拼接。
    Simple = 1,
    /// 等权融合。
    EqualWeights = 2,
    /// AI 光流。
    AiFlow = 3,
    /// 带遮罩的等权融合。
    EqualWeightsWithMask = 4,
    /// 正式整图应用会为 type 5 初始化四 seam 的 RawStitcher；同步两 seam 的 selector
    /// 若被直接传入 5，则按它的 default 分支走 `Simple`。
    Raw = 5,
}

/// 设备类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum StudioDeviceType {
    /// `DEVICE_TYPE` 2。
    Type2 = 2,
    /// `DEVICE_TYPE` 3。
    Type3 = 3,
    /// `DEVICE_TYPE` 4。
    Type4 = 4,
}

/// 同步两 seam selector 的映射。未知值（含 5）→ `Simple`。
#[must_use]
pub const fn resolve_stitch_type(stitch_type: i32) -> StudioStitchType {
    match stitch_type {
        0 => StudioStitchType::DynamicFlow,
        2 => StudioStitchType::EqualWeights,
        3 => StudioStitchType::AiFlow,
        4 => StudioStitchType::EqualWeightsWithMask,
        // 1 与 5 都落到这里：同步两 seam 的 selector 不认识 raw。
        _ => StudioStitchType::Simple,
    }
}

/// 正式整图渲染的映射。它认得 5，未知值 → `DynamicFlow`。
#[must_use]
pub const fn resolve_whole_image_stitch_type(stitch_type: i32) -> StudioStitchType {
    match stitch_type {
        1 => StudioStitchType::Simple,
        2 => StudioStitchType::EqualWeights,
        3 => StudioStitchType::AiFlow,
        4 => StudioStitchType::EqualWeightsWithMask,
        5 => StudioStitchType::Raw,
        _ => StudioStitchType::DynamicFlow,
    }
}

/// 产品版本字符串 → 设备类型。这个值与应用层的 stitchType **无关**：
/// `stitchType == 3` 并不意味着 `DEVICE_TYPE` 3。
#[must_use]
pub fn resolve_device_type(product_version: &str) -> StudioDeviceType {
    match product_version {
        "10.2.0" => StudioDeviceType::Type4,
        "53.0.0" => StudioDeviceType::Type3,
        // 00.1.0、10.1.0 与所有未知字符串都落到构造器的默认 DEVICE_TYPE 2。
        _ => StudioDeviceType::Type2,
    }
}

/// 并行拼接是否生效。高精度通路一律关闭；产品版本白名单之外一律关闭；剩下只有
/// `DynamicFlow` 与 `AiFlow` 两种类型分别看掩码的第 0、1 位。
#[must_use]
pub fn is_parallel_stitching_enabled(
    stitch_type: i32,
    product_version: &str,
    high_precision: bool,
    enable_parallel_stitching: bool,
    parallel_stitching_mask: u8,
) -> bool {
    if !enable_parallel_stitching || high_precision {
        return false;
    }
    let product_allowed = matches!(product_version, "10.1.0" | "10.2.0" | "00.1.0");
    if !product_allowed {
        return false;
    }
    match stitch_type {
        0 => (parallel_stitching_mask & 0x01) != 0,
        3 => (parallel_stitching_mask & 0x02) != 0,
        _ => false,
    }
}

/// seam 几何的输入。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeamGeometryOptions {
    /// 对应产品 `PanoContext` 里的半幅尺寸，保留 double。输出宽是 trunc(2*S)。
    pub half_size: f64,
    /// 应用层的拼接类型。
    pub stitch_type: i32,
    /// 高精度通路。
    pub high_precision: bool,
    /// 普通 seam 的重叠比例。
    pub seam_overlap_ratio: f32,
    /// 高精度 seam 的比例。
    pub high_precision_ratio: f32,
    /// AI 路径的上裁切比例。
    pub ai_crop_ratio_top: f32,
    /// AI 路径的下裁切比例。
    pub ai_crop_ratio_bottom: f32,
    /// AI 路径的 inner 比例。
    pub ai_inner_ratio: f32,
}

impl Default for SeamGeometryOptions {
    fn default() -> Self {
        Self {
            half_size: 0.0,
            stitch_type: 0,
            high_precision: false,
            seam_overlap_ratio: 0.038,
            high_precision_ratio: 0.2,
            ai_crop_ratio_top: 1.0,
            ai_crop_ratio_bottom: 1.0,
            ai_inner_ratio: 0.1,
        }
    }
}

/// seam 几何的结果。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeamGeometry {
    /// 宽。
    pub width: usize,
    /// `PanoRect` 输出的 H；AI 路径上这是 Hwide。
    pub extracted_height: usize,
    /// AI 路径可再往里裁出的 H；其余路径与 `extracted_height` 相同。
    pub core_height: usize,
    /// 是否走 AI 的 Hwide。
    pub uses_ai_wide_height: bool,
}

fn error(code: ErrorCode, message: &str) -> Error {
    Error::new(domain::CONTRACTS, code, message)
}

const INT32_MAX: f64 = i32::MAX as f64;

/// 产品 helper 的指令顺序是：乘 0.5、frinta、结果自加、截断。因此它是"最近偶数尺寸，
/// 半偶数点**远离零**"，不是 ties-to-even。写成 `2 * lround(v / 2)` 会在半偶数点上差 2。
fn nearest_even(value: f32) -> Result<i32> {
    if !value.is_finite() || value < 0.0 {
        return Err(error(
            ErrorCode::OutOfBounds,
            "seam 最近偶数舍入的输入超出 32 位范围",
        ));
    }
    let half = value * 0.5;
    let rounded = half.round();
    let doubled = rounded + rounded;
    if !doubled.is_finite() || f64::from(doubled) > INT32_MAX {
        return Err(error(
            ErrorCode::OutOfBounds,
            "seam 最近偶数舍入的结果超出 32 位范围",
        ));
    }
    Ok(doubled as i32)
}

fn away_from_zero_f32(value: f32) -> Result<i32> {
    if !value.is_finite() || value < 0.0 {
        return Err(error(
            ErrorCode::OutOfBounds,
            "seam 远离零舍入的输入超出 32 位范围",
        ));
    }
    let rounded = value.round();
    if f64::from(rounded) > INT32_MAX {
        return Err(error(
            ErrorCode::OutOfBounds,
            "seam 远离零舍入的结果超出 32 位范围",
        ));
    }
    Ok(rounded as i32)
}

/// AI 的 inner 尺寸留在 double 上算——它是这条链上唯一一处不先收窄到 float 的。改成
/// float 会在扫描里的某些比例上解出不同的尺寸（迁移对照的变异实测确认），至于具体在
/// 哪些比例上分叉没有测，所以这里不写死条件。
fn away_from_zero_f64(value: f64) -> Result<i32> {
    if !value.is_finite() || value < 0.0 {
        return Err(error(
            ErrorCode::OutOfBounds,
            "seam 双精度舍入的输入超出 32 位范围",
        ));
    }
    let rounded = value.round();
    if rounded > INT32_MAX {
        return Err(error(
            ErrorCode::OutOfBounds,
            "seam 双精度舍入的结果超出 32 位范围",
        ));
    }
    Ok(rounded as i32)
}

fn floor_to_int(value: f32) -> Result<i32> {
    if !value.is_finite() || value < 0.0 {
        return Err(error(
            ErrorCode::OutOfBounds,
            "seam 向下舍入的输入超出 32 位范围",
        ));
    }
    let floored = value.floor();
    if f64::from(floored) > INT32_MAX {
        return Err(error(
            ErrorCode::OutOfBounds,
            "seam 向下舍入的结果超出 32 位范围",
        ));
    }
    Ok(floored as i32)
}

fn positive_ratio(value: f32) -> bool {
    value.is_finite() && value > 0.0
}

fn positive_size(value: i32, message: &str) -> Result<usize> {
    if value <= 0 {
        return Err(error(ErrorCode::InvalidArgument, message));
    }
    Ok(value as usize)
}

/// 计算 seam 的几何尺寸。
///
/// 三条互斥的路径：高精度、普通、AI（stitchType 3 或 5）。每条路径的舍入方式都不同，
/// **逐字保留**：
///
/// * 高精度与普通：`nearest_even` —— 乘 0.5、round、自加、截断。注意它是"最近偶数
///   尺寸，半偶数点远离零"，**不是** ties-to-even。
/// * AI 的 inner：double 的远离零舍入；Hwide 的中间量：float 向下取整；最终 Hwide 又
///   回到 `nearest_even`。
/// * AI 的内部 H：float 远离零舍入，再在裁切比例不对称时清掉最低位。
///
/// 比例不是"参数"：改一个会让提取出的 seam 与下游的 remap 表对不上。
///
/// # Errors
///
/// 半幅尺寸或比例不是正的有限值、某一步舍入后为零、截断后的 top/bottom 非法返回
/// [`ErrorCode::InvalidArgument`]；尺寸超出 32 位范围返回 [`ErrorCode::OutOfBounds`]。
pub fn calculate_seam_geometry(options: &SeamGeometryOptions) -> Result<SeamGeometry> {
    if !options.half_size.is_finite()
        || options.half_size <= 0.0
        || !positive_ratio(options.seam_overlap_ratio)
        || !positive_ratio(options.high_precision_ratio)
        || !positive_ratio(options.ai_crop_ratio_top)
        || !positive_ratio(options.ai_crop_ratio_bottom)
        || !positive_ratio(options.ai_inner_ratio)
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "seam 几何要求正的有限半幅尺寸与比例",
        ));
    }
    let width_value = (options.half_size * 2.0).trunc();
    if width_value < 1.0 || width_value > INT32_MAX {
        return Err(error(
            ErrorCode::OutOfBounds,
            "seam 宽度超出产品的 32 位尺寸范围",
        ));
    }

    let mut geometry = SeamGeometry {
        width: width_value as usize,
        ..SeamGeometry::default()
    };

    if options.high_precision {
        let height_value = (options.half_size * f64::from(options.high_precision_ratio)) as f32;
        let height = positive_size(nearest_even(height_value)?, "高精度 seam 高度舍入后为零")?;
        geometry.extracted_height = height;
        geometry.core_height = height;
        return Ok(geometry);
    }

    if options.stitch_type != 3 && options.stitch_type != 5 {
        let doubled_ratio = options.seam_overlap_ratio * 2.0;
        let height_value = (options.half_size * f64::from(doubled_ratio)) as f32;
        let height = positive_size(nearest_even(height_value)?, "普通 seam 高度舍入后为零")?;
        geometry.extracted_height = height;
        geometry.core_height = height;
        return Ok(geometry);
    }

    geometry.uses_ai_wide_height = true;
    let inner = away_from_zero_f64(options.half_size * f64::from(options.ai_inner_ratio))?;
    if inner <= 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "AI seam 的 inner 尺寸舍入后为零",
        ));
    }
    let crop_sum = options.ai_crop_ratio_top + options.ai_crop_ratio_bottom;
    let wide_intermediate = floor_to_int(crop_sum * inner as f32)?;
    if wide_intermediate <= 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "AI seam 的 Hwide 中间尺寸舍入后为零",
        ));
    }
    // 先除回比例再乘回去——这一趟看着是恒等，其实**不是**：中间量收窄到 float，于是
    // 最终的 nearest_even 输入与直接用 wide_intermediate 不同。
    let wide_ratio = (f64::from(wide_intermediate) / options.half_size) as f32;
    let wide_value = (options.half_size * f64::from(wide_ratio)) as f32;
    let wide = nearest_even(wide_value)?;
    if wide <= 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "AI seam 的 Hwide 最终舍入后为零",
        ));
    }
    geometry.extracted_height = wide as usize;

    let top_truncated = f64::from(options.ai_crop_ratio_top).trunc();
    let bottom_truncated = f64::from(options.ai_crop_ratio_bottom).trunc();
    if top_truncated < 1.0
        || bottom_truncated < 1.0
        || top_truncated > INT32_MAX
        || bottom_truncated > INT32_MAX
    {
        return Err(error(
            ErrorCode::InvalidArgument,
            "AI seam 截断后的 top/bottom 必须是正的 32 位整数",
        ));
    }
    let top = top_truncated as i32;
    let bottom = bottom_truncated as i32;
    let Some(crop_total) = top.checked_add(bottom) else {
        return Err(error(
            ErrorCode::OutOfBounds,
            "AI seam 截断后的 top/bottom 之和超出 32 位范围",
        ));
    };
    let factor = 2.0 * top.min(bottom) as f32 / crop_total as f32;
    let core = away_from_zero_f32(wide as f32 * factor)?;
    if core <= 0 {
        return Err(error(
            ErrorCode::InvalidArgument,
            "AI seam 的内部 H 舍入后为零",
        ));
    }
    let mut core_height = core;
    // 裁切比例不对称时才强制偶数。对称时（factor == 1）**不清最低位**——清了会让常见的
    // 1:1 配置比产品少一行。
    if (factor - 1.0).abs() > 1.0e-6 {
        core_height &= !1;
    }
    geometry.core_height = positive_size(core_height, "AI seam 强制偶数后的内部 H 为零")?;
    Ok(geometry)
}
