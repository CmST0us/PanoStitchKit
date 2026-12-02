// SPDX-License-Identifier: LicenseRef-Proprietary

//! 多频段与线性融合，以及 NN 颜色增益的数据类型。
//!
//! 融合决定两路在重叠区怎么合成一路：多频段按频率分层混合，线性融合按位置直接插值。
//! 哪一种由配方选，不由画面内容自适应——自适应会让相邻帧用不同的融合方式，接缝随之
//! 跳变。
//!
//! 权重构造在 [`crate::multiband_weights`]，那部分先迁的；这里是融合本体与 NN 颜色增益
//! 的类型。融合算法本体在 [`crate::multiband_internal`]，它直接处理内部的
//! [`View`](crate::optical_flow_image::View) / [`Image`](crate::optical_flow_image::Image)
//! 表示；本模块的公开入口只在边界上与 provider 的 [`ImageSpan`] / [`ImageBuffer`] 转换一次。
//!
//! 本单元没有关闭浮点收缩，允许最低有效位级别的差异。
//!
//! DJI Studio `multibandBlendOptShader` 系列输出逐像素权重。`image_l` 是上方/slave warp
//! 视图，`image_r` 是下方/master 视图。

use pano_core::{Error, ErrorCode, Status, domain};
use pano_provider_host::{ImageBuffer, ImageSpan};

use crate::multiband_internal::{
    blend_multi_band_low_high_from_views, blend_multi_band_with_gain_from_views,
    blend_novel_linear_with_gain_from_views, blend_seam_linear_with_gain_from_views,
    to_image_buffer, to_view,
};

/// 字面值来自 `FlowBlender` 的 `MPSImageConvolution` 构造器。这里刻意不从 sigma 重新生成：
/// Studio 保存的是已舍入十进制系数，其和为 0.9999949988，并非 1。
#[rustfmt::skip]
pub const DJI_GAUSSIAN_5X5: [f32; 25] = [
    0.002_969, 0.013_306, 0.021_938, 0.013_306, 0.002_969,
    0.013_306, 0.059_634, 0.098_320, 0.059_634, 0.013_306,
    0.021_938, 0.098_320, 0.162_103, 0.098_320, 0.021_938,
    0.013_306, 0.059_634, 0.098_320, 0.059_634, 0.013_306,
    0.002_969, 0.013_306, 0.021_938, 0.013_306, 0.002_969,
];

/// `FlowBlender::MultiBandBlendLowHighFrequOpt` 使用的精确非 seam 权重构造的选项。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiBandOptions {
    /// 产品宿主对两条已恢复的低/高频路径都写入整数常量 2。为 shader oracle 和兼容调用方
    /// 保留可配置性。
    pub band_step: i32,
    /// 为空选择 multibandBlendOptShader；每列提供一个全景行时选择
    /// multibandBlendOptSeamShader。
    pub seam_y: Vec<i32>,
}

impl Default for MultiBandOptions {
    fn default() -> Self {
        Self {
            band_step: 2,
            seam_y: Vec::new(),
        }
    }
}

/// multibandBlendGainOptShader 使用的浮点增益堆叠 texture。
///
/// 数值采用 Metal shader 的归一化 0..1 颜色域，但校正图夹取前增益乘数可大于 1。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GainTexture {
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
    /// 行优先的 RGBA 像素，长度为 `width * height`。
    pub pixels: Vec<[f32; 4]>,
}

impl GainTexture {
    /// 校验尺寸、像素数与数值有限性。
    ///
    /// # Errors
    ///
    /// 尺寸与像素数不符或含非有限值时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        if self.width == 0
            || self.height == 0
            || self.width > usize::MAX / self.height
            || self.pixels.len() != self.width * self.height
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "gain texture dimensions and pixel count differ",
            ));
        }
        if self.pixels.iter().flatten().any(|value| !value.is_finite()) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "gain texture contains a non-finite value",
            ));
        }
        Ok(())
    }
}

/// 从 AIR 元数据恢复的精确 28 字节 `DiffuseGainParams` 布局。
///
/// top/bottom 是学习型 seam 条带以外的扩散宽度；`combined_height` 是完整输出坐标域，
/// 刻意不依赖二者之和。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiffuseGainParams {
    /// 学习型 seam 条带的高度。
    pub seam_height: i32,
    /// 上方扩散行数。
    pub top_rows: i32,
    /// 下方扩散行数。
    pub bottom_rows: i32,
    /// 完整输出坐标域的高度。
    pub combined_height: i32,
    /// 扩散末端的比例。
    pub fraction_at_end: f32,
    /// 色度扩散相对亮度扩散的比例。
    pub chroma_ratio: f32,
    /// 增益模式；2 表示乘法图加加法图。
    pub gain_mode: i32,
}

impl Default for DiffuseGainParams {
    fn default() -> Self {
        Self {
            seam_height: 0,
            top_rows: 0,
            bottom_rows: 0,
            combined_height: 0,
            fraction_at_end: 0.0,
            chroma_ratio: 1.0,
            gain_mode: 0,
        }
    }
}

/// 上下两路的增益堆叠。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MultiBandGainMaps {
    /// 上方增益。
    pub upper: GainTexture,
    /// 下方增益。
    pub lower: GainTexture,
    /// 上方加法图；仅在 `gain_mode == 2` 时读取。此模式下 Studio 把 upper/lower 当作
    /// 乘法图，把这两张当作加法图。
    pub upper_add: GainTexture,
    /// 下方加法图；仅在 `gain_mode == 2` 时读取。
    pub lower_add: GainTexture,
}

/// Studio 嵌入 `nn_color` 模型的原始输出。
///
/// 模型接收两张固定训练形状 768×29 的归一化 RGB seam 条带，内部做水平环形 padding，并为
/// 每张视图输出 192×29 残差条带。RGB 是 tanh 后的 [-1,1]，alpha 置 1。调用方自行复现
/// `NNColorSeamProcessor` 周边裁剪/缩放和增益堆叠时可使用该底层入口。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NnColorModelOutput {
    /// 上方残差条带。
    pub upper_residual: GainTexture,
    /// 下方残差条带。
    pub lower_residual: GainTexture,
}

/// 从 `NNColorSeamProcessorInitConfig` 读取并与嵌入模型张量核对的输入宽度。
pub const DJI_NN_COLOR_INPUT_WIDTH: usize = 768;
/// 模型输入高度。
pub const DJI_NN_COLOR_INPUT_HEIGHT: usize = 29;
/// 模型输出宽度。
pub const DJI_NN_COLOR_OUTPUT_WIDTH: usize = 192;
/// 模型输出高度。
pub const DJI_NN_COLOR_OUTPUT_HEIGHT: usize = 29;

/// Stitcher 方法 4 确定颜色补偿条带尺寸用的精确 binary32 字面值（位模式 0x3ec2aaab，
/// 即 `0x1.855556p-2`）。
///
/// 随后截断并清除最低位。73/192 表示目标比例，但边界尺寸的整数结果由该 float 字面值
/// 决定，因此这里保留原值。
pub const DJI_NN_COLOR_COMPENSATION_HEIGHT_RATIO: f32 = f32::from_bits(0x3ec2_aaab);

/// NN 颜色补偿所走的融合路径。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NnColorBlendPath {
    /// `NNColorSeamProcessor::runAndBlend`：中心裁剪补偿条带。
    #[default]
    SeamLinear,
    /// `FlowBlender` 线性融合路径，预处理完整 warp 帧。
    NovelLinear,
    /// `FlowBlender` 多频段融合路径，预处理完整 warp 帧。
    Multiband,
}

/// Studio 把 Metal texture 转为 CHW float 前使用的宿主裁剪。
///
/// `crop_height == 0` 选择完整源图。默认值描述 `NNColorSeamProcessor` 全帧设置；Studio
/// 方法 4 AI 路径另有专门的构造。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NnColorOptions {
    /// 裁剪起始行。
    pub crop_y: i32,
    /// 裁剪高度；0 表示完整源图。
    pub crop_height: i32,
    /// 扩散布局。
    pub diffuse: DiffuseGainParams,
}

impl Default for NnColorOptions {
    fn default() -> Self {
        Self {
            crop_y: 0,
            crop_height: 0,
            diffuse: DiffuseGainParams {
                seam_height: 29,
                top_rows: 0,
                bottom_rows: 0,
                combined_height: 29,
                fraction_at_end: 1.0,
                chroma_ratio: 0.5,
                gain_mode: 0,
            },
        }
    }
}

/// `NNColorSeamProcessor` 返回的完整学习图和两张 192×1 边缘堆叠。
///
/// Studio 把上方结果第 0 行和下方结果第 28 行复制到持久堆叠。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NnColorProcessorOutput {
    /// 学习得到的增益图。
    pub gain_maps: MultiBandGainMaps,
    /// 上方边缘堆叠。
    pub upper_edge: GainTexture,
    /// 下方边缘堆叠。
    pub lower_edge: GainTexture,
    /// 扩散布局。
    pub diffuse: DiffuseGainParams,
}

/// NN 颜色融合的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NnColorBlendResult {
    /// 融合后的图像。
    pub image: ImageBuffer,
    /// 颜色增益处理的中间结果。
    pub color: NnColorProcessorOutput,
}

/// gain AIR 中 `apply_diffuse_for_mul_tex` 的精确辅助实现。
///
/// `gain_mode == 2` 把乘数向 1 扩散，其他模式把加法值向 0 扩散。
#[must_use]
#[expect(
    clippy::manual_midpoint,
    reason = "逐字保留 AIR 的 (cos + 1) * 0.5 求值顺序"
)]
pub fn apply_diffuse_gain(
    gain: &[f32; 4],
    amount: f32,
    chroma_ratio: f32,
    gain_mode: i32,
) -> [f32; 4] {
    // C++ 字面值 3.1415927410125732F 恰好是 binary32 的 π（位模式 0x40490fdb）。
    const PI: f32 = core::f32::consts::PI;
    const EPSILON: f32 = 1.0e-6;
    let luma_cosine = (PI * amount).cos() + 1.0;
    let ratio = (amount / chroma_ratio.max(EPSILON)).min(1.0);
    let chroma_cosine = ((PI * ratio).cos() + 1.0) * 0.5;
    if gain_mode == 2 {
        let red = gain[0].max(EPSILON);
        let green = gain[1].max(EPSILON);
        let blue = gain[2].max(EPSILON);
        let luma = 1.0 + luma_cosine * 0.5 * (green - 1.0);
        let red_ratio = 1.0 + chroma_cosine * (red / green - 1.0);
        let blue_ratio = 1.0 + chroma_cosine * (blue / green - 1.0);
        [red_ratio * luma, luma, blue_ratio * luma, 1.0]
    } else {
        let luma = gain[1] * 0.5 * luma_cosine;
        [
            luma + chroma_cosine * (gain[0] - gain[1]),
            luma,
            luma + chroma_cosine * (gain[2] - gain[1]),
            1.0,
        ]
    }
}

/// 使用 Studio 固定 5×5 高斯低通和已恢复的双带 fragment shader 融合两张已 warp 的全景
/// 尺寸图。
///
/// warp 输入的无效区域必须像 Studio Metal texture 一样填零。
///
/// # Errors
///
/// 输入视图非法、不是 8 bit、两路尺寸或格式不同、边界数组长度不等于宽度、`band_step`
/// 非正或尺寸溢出时返回错误。
pub fn blend_multi_band_low_high(
    image_l: &ImageSpan<'_>,
    image_r: &ImageSpan<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    options: &MultiBandOptions,
) -> pano_core::Result<ImageBuffer> {
    let a = to_view(image_l)?;
    let b = to_view(image_r)?;
    let blended = blend_multi_band_low_high_from_views(
        &a,
        &b,
        image_l_last_valid_row,
        image_r_first_valid_row,
        options,
    )?;
    Ok(to_image_buffer(blended))
}

/// `NNColorSeamProcessor` 使用的 AI 颜色 seam 变体。
///
/// 它采样环绕的上下增益堆叠，应用 DJI 余弦亮度/色度扩散，校正源和高斯 texture，再执行
/// 相同双带融合。
///
/// # Errors
///
/// 输入视图非法、不是带 alpha 的 8 bit 四通道、边界或增益图与扩散参数不自洽时返回错误。
pub fn blend_multi_band_with_gain(
    image_l: &ImageSpan<'_>,
    image_r: &ImageSpan<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    gain_maps: &MultiBandGainMaps,
    diffuse: &DiffuseGainParams,
    band_step: i32,
) -> pano_core::Result<ImageBuffer> {
    let a = to_view(image_l)?;
    let b = to_view(image_r)?;
    let blended = blend_multi_band_with_gain_from_views(
        &a,
        &b,
        image_l_last_valid_row,
        image_r_first_valid_row,
        gain_maps,
        diffuse,
        band_step,
    )?;
    Ok(to_image_buffer(blended))
}

/// 从 `NovelLinearBlendWithGainShader` 和 `apply_gain_and_blend` 恢复的增益感知线性变体。
///
/// 校正和融合保持 float，直到最终一次 RGBA8 写入，与融合式 Metal 内核一致。
///
/// # Errors
///
/// 与 [`blend_multi_band_with_gain`] 相同。
pub fn blend_novel_linear_with_gain(
    image_l: &ImageSpan<'_>,
    image_r: &ImageSpan<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    gain_maps: &MultiBandGainMaps,
    diffuse: &DiffuseGainParams,
) -> pano_core::Result<ImageBuffer> {
    let a = to_view(image_l)?;
    let b = to_view(image_r)?;
    let blended = blend_novel_linear_with_gain_from_views(
        &a,
        &b,
        image_l_last_valid_row,
        image_r_first_valid_row,
        gain_maps,
        diffuse,
    )?;
    Ok(to_image_buffer(blended))
}

/// seam 居中的增益感知线性变体。
///
/// # Errors
///
/// 与 [`blend_multi_band_with_gain`] 相同；另外 `seam_y` 长度必须等于宽度。
pub fn blend_seam_linear_with_gain(
    image_l: &ImageSpan<'_>,
    image_r: &ImageSpan<'_>,
    image_l_last_valid_row: &[i32],
    image_r_first_valid_row: &[i32],
    seam_y: &[i32],
    gain_maps: &MultiBandGainMaps,
    diffuse: &DiffuseGainParams,
) -> pano_core::Result<ImageBuffer> {
    let a = to_view(image_l)?;
    let b = to_view(image_r)?;
    let blended = blend_seam_linear_with_gain_from_views(
        &a,
        &b,
        image_l_last_valid_row,
        image_r_first_valid_row,
        seam_y,
        gain_maps,
        diffuse,
    )?;
    Ok(to_image_buffer(blended))
}
