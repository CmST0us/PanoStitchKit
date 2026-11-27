// SPDX-License-Identifier: LicenseRef-Proprietary

//! 曝光补偿的块级增益场。
//!
//! 这条链把两路的曝光差异解成一张逐块增益场：直方图前置 → 块分析 → 初始增益 →
//! 无效块插值 → 离群剔除 → 时域平滑 → 空间平滑 → 展开到列 → 列平滑。每一步的输入都是
//! 上一步的不可变输出。
//!
//! 与 `compensation_*` 那条链**不是**同一条：那条是 AI 路径的光度补偿，这条是传统曝光
//! 路径。两者的块划分、平滑核与阈值都不同，名字相近但不能互相替换。
//!
//! 颜色转换、求解权重、通道增益与亮度边界在 [`crate::exposure`]，这里不重复。实现按机械
//! 变换搬运：数值顺序与 half 累加位置是契约，逐行重打只会引入转写错误。
//!
//! ## 浮点收缩
//!
//! C++ 的 `exposure_field.cpp` 没有关闭浮点收缩，参考结果依赖 clang 默认的
//! `-ffp-contract=on`。Rust 从不做隐式收缩，按仓库约定也不去模拟：C++ 显式的
//! `std::fma` 写成 `mul_add`，其余照写普通算术。因此本单元与 C++ 允许最低有效位级别的
//! 差异，由成片对比判定。half 舍入（Metal 的 binary16 中间量）则逐位复刻。
//!
//! ## half 转换
//!
//! binary16 编解码复用 `pano_core::half`。它与 C++ 私有实现的唯一区别是 NaN 的 payload
//! （这里统一为安静 NaN）；本单元的 half 值只来自 `UNorm8` 表、比较或最终字节量化，
//! NaN payload 不可观测。

mod analysis;
mod common;
mod pixels;
mod postprocess;
mod solve;

pub use analysis::{
    analyze_exposure_histograms, compute_exposure_block_analysis, exposure_curve_filter_alpha,
};
pub use pixels::{
    apply_exposure_compensation, compute_exposure_column_statistics,
    compute_exposure_histogram_prepass,
};
pub use postprocess::{
    delete_exposure_gain_outliers, extend_exposure_block_gains, interpolate_invalid_exposure_gains,
    post_process_exposure_gains, refresh_exposure_temporal_state, smooth_exposure_block_y_channel,
    smooth_exposure_extended_gains, smooth_exposure_temporal_gains,
};
pub use solve::{
    aggregate_exposure_block_statistics, solve_exposure_block_gains,
    solve_initial_exposure_block_gains,
};

use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::{ImageBuffer, ImageSpan};

use crate::exposure::{SceneMetrics, adjust_solve_weights};

/// 单通道有效性掩码。
///
/// 它不是图像：只有一个字节的有效/无效标记，没有像素格式与颜色学，因此用不上
/// `ImageSpan`。
#[derive(Clone, Copy, Debug, Default)]
pub struct MaskView<'a> {
    /// 掩码字节。
    pub data: &'a [u8],
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
    /// 相邻行首的字节间距。
    pub row_stride: usize,
}

impl MaskView<'_> {
    /// 校验布局。除 C++ 版本的检查外还确认切片足以容纳全部行。
    ///
    /// # Errors
    ///
    /// 掩码为空或布局不自洽返回 [`ErrorCode::InvalidArgument`]；数据长度不足返回
    /// [`ErrorCode::OutOfBounds`]。
    pub fn validate(&self) -> Status {
        if self.data.is_empty()
            || self.width == 0
            || self.height == 0
            || self.row_stride < self.width
        {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "有效性掩码为空或布局不自洽",
            ));
        }
        let required = self
            .row_stride
            .checked_mul(self.height - 1)
            .and_then(|value| value.checked_add(self.width));
        match required {
            Some(required) if self.data.len() >= required => Ok(()),
            _ => Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::OutOfBounds,
                "有效性掩码的数据长度不足以容纳全部行",
            )),
        }
    }
}

/// 一条水平因子记录（Studio `HOR_FACTORS` 的一个元素）。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExposureGain {
    /// Y 增益。
    pub y_gain: f32,
    /// Cr 增益。
    pub cr_gain: f32,
    /// Cb 增益。
    pub cb_gain: f32,
    /// 存在于 Studio `HOR_FACTORS` ABI 中。已恢复的补偿内核不读取它，但保留该字段可使
    /// 独立表示与观察到的缓冲区布局兼容。
    pub mean_gray: f32,
}

impl Default for ExposureGain {
    fn default() -> Self {
        Self {
            y_gain: 1.0,
            cr_gain: 1.0,
            cb_gain: 1.0,
            mean_gray: 0.0,
        }
    }
}

/// `StatisticsYCrCbInfoShader` 输出的四条统计 lane：
///
/// - 0：全部有效的 upper/imageL 像素
/// - 1：内部重叠区的 upper/imageL 像素
/// - 2：内部重叠区的 lower/imageR 像素
/// - 3：全部有效的 lower/imageR 像素
///
/// 布局与 Metal `ColorStatistics`（`int4 count; float4 y, cr, cb;`）逐字节对齐。
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExposureColumnStatistics {
    /// 每条 lane 的样本数。
    pub sample_count: [i32; 4],
    /// 每条 lane 的 Y 累加（binary16 累加）。
    pub sum_y: [f32; 4],
    /// 每条 lane 的 Cr 累加。
    pub sum_cr: [f32; 4],
    /// 每条 lane 的 Cb 累加。
    pub sum_cb: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<ExposureColumnStatistics>() == 64);

/// 统计 shader 读取的逐块直方图记录。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExposureHistogramBlockInfo {
    /// 余弦相似度。
    pub cosine_similarity: f32,
    /// 峰值质量。
    pub peak: f32,
    /// 上路块均值。
    pub mean_upper: f32,
    /// 下路块均值。
    pub mean_lower: f32,
    /// 块状态。
    pub valid: i32,
}

/// 两张归一化 24-bin 直方图的比较结果。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExposureHistogramAnalysis {
    /// 余弦相似度（可能被峰值对齐分数提高）。
    pub cosine_similarity: f32,
    /// 两路较小的三 bin 峰值质量。
    pub peak_mass: f32,
    /// 两路较大的峰距加权质量。
    pub spread_mass: f32,
    /// 上路峰值中心 bin。
    pub upper_peak_bin: i32,
    /// 下路峰值中心 bin。
    pub lower_peak_bin: i32,
}

/// 直方图前置的逐列统计。
///
/// 布局与 Metal `pisHistogram` 的 55-uint 紧凑标量布局逐字段一致。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExposureHistogramColumnStatistics {
    /// 上路 alpha 有效行数。
    pub upper_valid_height: i32,
    /// 下路 alpha 有效行数。
    pub lower_valid_height: i32,
    /// 通过比较的像素对数。
    pub valid_pair_count: i32,
    /// 依次为 `sum_upper_luma`、`upper_sample_count`、`sum_lower_luma`、
    /// `lower_sample_count`，与 `StatisticsHistPreShader` 的 float 缓冲区一致。
    pub gray_info: [f32; 4],
    /// 上路 24-bin 亮度直方图。
    pub upper_histogram: [i32; 24],
    /// 下路 24-bin 亮度直方图。
    pub lower_histogram: [i32; 24],
}

const _: () = assert!(core::mem::size_of::<ExposureHistogramColumnStatistics>() == 55 * 4);

/// 直方图前置的比较阈值。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExposureHistogramPrepassOptions {
    /// 完全重叠时的差异阈值。
    pub valid_difference_threshold: f32,
    /// 缺口区的差异阈值。
    pub masked_difference_threshold: f32,
}

impl Default for ExposureHistogramPrepassOptions {
    fn default() -> Self {
        Self {
            valid_difference_threshold: 0.22,
            masked_difference_threshold: 0.18,
        }
    }
}

/// 直方图前置的输出。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExposureHistogramPrepass {
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
    /// 比较掩码的行跨度。
    pub mask_row_stride: usize,
    /// 成对比较掩码：255 表示该像素对通过比较。
    pub comparison_mask: Vec<u8>,
    /// 逐列统计。
    pub columns: Vec<ExposureHistogramColumnStatistics>,
}

impl ExposureHistogramPrepass {
    /// 比较掩码的视图。
    #[must_use]
    pub fn mask_view(&self) -> MaskView<'_> {
        MaskView {
            data: &self.comparison_mask,
            width: self.width,
            height: self.height,
            row_stride: self.mask_row_stride,
        }
    }
}

/// 一个块的四条 lane 聚合统计。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExposureBlockStatistics {
    /// 样本数。
    pub sample_count: [f32; 4],
    /// Y 均值（0..100）。
    pub mean_y: [f32; 4],
    /// Cr 均值（0..100）。
    pub mean_cr: [f32; 4],
    /// Cb 均值（0..100）。
    pub mean_cb: [f32; 4],
}

/// 一个块上下两路的增益。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExposureBlockGains {
    /// 上路。
    pub upper: ExposureGain,
    /// 下路。
    pub lower: ExposureGain,
}

/// 单块求解结果。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExposureSolvedBlock {
    /// 增益。
    pub gains: ExposureBlockGains,
    /// `calcGains` 可把块提升到状态 3/4，或拒绝并退回状态 0。
    pub state: i32,
}

/// `Compensator::updateIdxEndBuf` 产生的块拓扑。
///
/// Studio 把 1920 列分析图分成 64 个标称块；CPU 翻译已参数化，可在其他分辨率复用。
/// `block_end_columns` 是累积且不含末端的索引。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExposureBlockLayout {
    /// 标称块宽。
    pub nominal_block_width: i32,
    /// 每块的结束列（不含）。
    pub block_end_columns: Vec<i32>,
    /// 每块的中心列。
    pub block_center_columns: Vec<i32>,
    /// 每块所属的边界分段。
    pub boundary_segment: Vec<i32>,
    /// 每列所属的块。
    pub column_to_block: Vec<i32>,
}

/// 块分析结果中的一个块。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExposureAnalyzedBlock {
    /// 上路 24-bin 直方图。
    pub upper_histogram: [i32; 24],
    /// 下路 24-bin 直方图。
    pub lower_histogram: [i32; 24],
    /// 直方图比较结果。
    pub histogram: ExposureHistogramAnalysis,
    /// 上路归一化均值。
    pub mean_upper: f32,
    /// 下路归一化均值。
    pub mean_lower: f32,
    /// 未通过比较的像素对比例。
    pub invalid_pair_fraction: f32,
    /// 平均垂直重叠比例。
    pub mean_overlap_ratio: f32,
    /// Studio `+0x3B8` 处的向量。1 表示本块超过 45% 的列至少有 70% 垂直重叠。
    pub strong_overlap: i32,
    /// `statGrayInfo` 已观察到的状态：0/1 是基础无效/有效状态；2、3、4 是后续增益求解器
    /// 和统计 shader 使用的直方图/重叠覆盖状态。
    pub state: i32,
}

/// 块分析选项。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExposureBlockAnalysisOptions {
    /// 块数。
    pub block_count: usize,
    /// 负值选择 Studio 随分辨率变化的系数：`exp(log(0.05) / max(width * 50 / 7680, 5))`。
    pub curve_filter_alpha: f32,
    /// 边界检测的曲线差阈值。
    pub boundary_difference_threshold: f32,
    /// 0 选择标称块宽度，与 Studio 一致。
    pub boundary_suppression_radius: i32,
}

impl Default for ExposureBlockAnalysisOptions {
    fn default() -> Self {
        Self {
            block_count: 64,
            curve_filter_alpha: -1.0,
            boundary_difference_threshold: 0.7,
            boundary_suppression_radius: 0,
        }
    }
}

/// 块分析结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExposureBlockAnalysis {
    /// 上路过滤后的 0..255 曲线。
    pub filtered_upper_curve: Vec<f32>,
    /// 下路过滤后的 0..255 曲线。
    pub filtered_lower_curve: Vec<f32>,
    /// 检测到的边界列。
    pub boundary_columns: Vec<i32>,
    /// 块拓扑。
    pub layout: ExposureBlockLayout,
    /// 无效块修复的 anchor 门控。
    pub secondary_valid: Vec<i32>,
    /// 逐块分析。
    pub blocks: Vec<ExposureAnalyzedBlock>,
}

/// Studio `Compensator` 持有的跨帧缓冲区。
///
/// 直方图记录是归一化 24-bin 块；每帧完成后以 Studio 的 0.75 历史系数刷新。开始新视频流
/// 时重置为默认值。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExposureTemporalState {
    /// 是否已有历史。
    pub initialized: bool,
    /// 上一帧的块增益。
    pub previous_gains: Vec<ExposureBlockGains>,
    /// 过滤后的上路直方图。
    pub filtered_upper_histograms: Vec<[f32; 24]>,
    /// 过滤后的下路直方图。
    pub filtered_lower_histograms: Vec<[f32; 24]>,
    /// 上一帧的块状态。
    pub previous_block_states: Vec<i32>,
}

/// 逐列统计的选项。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExposureStatisticsOptions {
    /// 每列上图 alpha 有效行数。Studio 统计 shader 把上图解释为 `[0, upper_valid_height)`。
    pub upper_valid_height: Vec<i32>,
    /// 每列下图 alpha 有效行数，解释为 `[height - lower_valid_height, height)`。
    pub lower_valid_height: Vec<i32>,
    /// 每列一个块索引。与 `histogram_blocks` 都为空时禁用直方图覆盖门控。
    pub column_to_block: Vec<i32>,
    /// 最多 64 条直方图记录。
    pub histogram_blocks: Vec<ExposureHistogramBlockInfo>,
}

/// 补偿内核使用的逐列增益场。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExposureGainField {
    /// 每个图像列一条上路水平因子记录。
    pub upper: Vec<ExposureGain>,
    /// 每个图像列一条下路水平因子记录。
    pub lower: Vec<ExposureGain>,
    /// 每个图像行一个上路混合量；为空表示恒定为 1。
    pub upper_vertical_alpha: Vec<f32>,
    /// 每个图像行一个下路混合量；为空表示恒定为 1。
    pub lower_vertical_alpha: Vec<f32>,
    /// 仅该值为 1 时，`CompensateSeamsShader` 才清除 alpha 约小于 0.9 的像素；其他值保留
    /// Studio 普通分支。
    pub device_type: i32,
}

/// 补偿后的两张图。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompensatedPair {
    /// 上路。
    pub upper: ImageBuffer,
    /// 下路。
    pub lower: ImageBuffer,
}

/// 可选的图像统计加速器。
///
/// 结果是拥有所有权的 host 缓冲，因此既有的块分析与时域增益求解保持不变。
pub trait ExposureStatisticsComputing {
    /// 直方图前置，语义同 [`compute_exposure_histogram_prepass`]。
    ///
    /// # Errors
    ///
    /// 输入非法或加速器失败时返回错误。
    fn histogram(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        options: &ExposureHistogramPrepassOptions,
    ) -> Result<ExposureHistogramPrepass>;

    /// 逐列统计，语义同 [`compute_exposure_column_statistics`]。
    ///
    /// # Errors
    ///
    /// 输入非法或加速器失败时返回错误。
    fn columns(
        &mut self,
        upper: ImageSpan<'_>,
        lower: ImageSpan<'_>,
        mask: &MaskView<'_>,
        options: &ExposureStatisticsOptions,
    ) -> Result<Vec<ExposureColumnStatistics>>;
}

/// 整条增益场链的编排选项。
#[derive(Default)]
pub struct ExposurePipelineOptions<'a> {
    /// 直方图前置选项。
    pub histogram_prepass: ExposureHistogramPrepassOptions,
    /// 块分析选项。
    pub block_analysis: ExposureBlockAnalysisOptions,
    /// 视频跨帧复用；静态图保持为空即使用单位增益首帧状态。
    pub temporal_state: Option<&'a mut ExposureTemporalState>,
    /// 原样写入最终增益场，供补偿内核的设备专属 alpha 分支使用。
    pub device_type: i32,
    /// 只在 [`compute_exposure_gain_field`] 期间借用；为空走 CPU 路径。
    pub statistics_computer: Option<&'a mut dyn ExposureStatisticsComputing>,
}

/// 把各步骤按 `Compensator::calc` 的顺序串起来：直方图前置 → 块分析 → 逐列统计 →
/// 块聚合 → 逐块求解 → postProcess。
///
/// 这里**只有编排，没有算法**。每一步的算法都在各自的入口里；把它们缝进一个函数只是为了
/// 让调用方不必重抄这段顺序——而顺序本身是契约：时域平滑必须在块平滑之前、刷新历史必须
/// 在最后，换一个次序不会报错，只会让跨帧增益慢慢漂移。
///
/// `block_analysis.block_count` 会被夹到图像宽度：块数多于列数时块划分退化，而那在窄图上
/// （缩略图）会真的发生。
///
/// # Errors
///
/// 透传各步骤的错误；统计块数与分析块数不一致返回 [`ErrorCode::InvalidFormat`]；时域历史
/// 块数不一致返回 [`ErrorCode::InvalidArgument`]。
pub fn compute_exposure_gain_field(
    upper: &ImageSpan<'_>,
    lower: &ImageSpan<'_>,
    options: &mut ExposurePipelineOptions<'_>,
) -> Result<ExposureGainField> {
    let prepass = match options.statistics_computer.as_deref_mut() {
        Some(computer) => computer.histogram(*upper, *lower, &options.histogram_prepass)?,
        None => compute_exposure_histogram_prepass(upper, lower, &options.histogram_prepass)?,
    };

    if prepass.width != upper.descriptor.width as usize
        || prepass.height != upper.descriptor.height as usize
        || prepass.columns.len() != prepass.width
        || prepass
            .mask_row_stride
            .checked_mul(prepass.height)
            .is_none_or(|n| prepass.comparison_mask.len() < n)
    {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "Invalid exposure prepass dimensions",
        ));
    }
    prepass.mask_view().validate()?;
    solve_exposure_from_columns(
        prepass.height,
        &prepass.columns,
        options.block_analysis,
        options.device_type,
        options.temporal_state.as_deref_mut(),
        |statistics_options| match options.statistics_computer.as_deref_mut() {
            Some(computer) => {
                computer.columns(*upper, *lower, &prepass.mask_view(), statistics_options)
            }
            None => compute_exposure_column_statistics(
                upper,
                lower,
                &prepass.mask_view(),
                statistics_options,
            ),
        },
    )
}

/// Solve the product gain field with a comparison mask owned by the statistics backend.
/// The callback consumes the geometry computed from this frame's histograms.
///
/// # Errors
/// Propagates statistics, block analysis, and temporal history errors.
pub fn solve_exposure_from_columns(
    height: usize,
    histograms: &[ExposureHistogramColumnStatistics],
    mut block_options: ExposureBlockAnalysisOptions,
    device_type: i32,
    history: Option<&mut ExposureTemporalState>,
    collect_colors: impl FnOnce(&ExposureStatisticsOptions) -> Result<Vec<ExposureColumnStatistics>>,
) -> Result<ExposureGainField> {
    let width = histograms.len();
    // 块数不能多于列数：多了之后块划分退化成空块，而窄图上这真的会发生。
    if block_options.block_count > width {
        block_options.block_count = width;
    }
    let mut analysis = analysis::analyze_columns(height, histograms, &block_options)?;

    let mut statistics_options = ExposureStatisticsOptions {
        upper_valid_height: vec![0; width],
        lower_valid_height: vec![0; width],
        column_to_block: analysis.layout.column_to_block.clone(),
        histogram_blocks: Vec::with_capacity(analysis.blocks.len()),
    };
    for (x, column) in histograms.iter().enumerate().take(width) {
        statistics_options.upper_valid_height[x] = column.upper_valid_height;
        statistics_options.lower_valid_height[x] = column.lower_valid_height;
    }
    statistics_options
        .histogram_blocks
        .extend(
            analysis
                .blocks
                .iter()
                .map(|source| ExposureHistogramBlockInfo {
                    cosine_similarity: source.histogram.cosine_similarity,
                    peak: source.histogram.peak_mass,
                    mean_upper: source.mean_upper,
                    mean_lower: source.mean_lower,
                    valid: source.state,
                }),
        );

    let columns = collect_colors(&statistics_options)?;
    let block_statistics =
        aggregate_exposure_block_statistics(&columns, &analysis.layout.block_end_columns)?;
    if block_statistics.len() != analysis.blocks.len() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            "曝光统计块数与分析块数不一致",
        ));
    }

    let previous_history = history.as_deref().filter(|state| state.initialized);
    if previous_history.is_some_and(|state| state.previous_gains.len() != analysis.blocks.len()) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "曝光时域历史的块数与当前分析不一致",
        ));
    }

    let block_count = analysis.blocks.len();
    let mut gains = vec![ExposureBlockGains::default(); block_count];
    for (index, (block, statistics)) in analysis
        .blocks
        .iter_mut()
        .zip(block_statistics.iter())
        .enumerate()
    {
        let metrics = SceneMetrics {
            cosine_similarity: block.histogram.cosine_similarity,
            peak_mass: block.histogram.peak_mass,
            spread_mass: block.histogram.spread_mass,
            valid: block.state,
            // 首尾两块是边界块：它们只有一侧有邻居，求解权重因此不同。
            //
            // 这一行在最终增益场上**不可观测**，但不要因此删掉它：实测中首尾两块总是
            // state 0，求解结果随后被 interpolate_invalid_exposure_gains 用邻块锚点覆盖，
            // 所以标记打不打都一样。把标记挪到第 1 块与倒数第 2 块则立刻改变输出——通路
            // 是活的，只是端点被流水线自己挡住了。
            boundary: index == 0 || index + 1 == block_count,
        };
        let weights = adjust_solve_weights(&metrics);
        let previous = previous_history
            .and_then(|state| state.previous_gains.get(index).copied())
            .unwrap_or_default();
        let solved = solve_exposure_block_gains(statistics, &weights, block, &previous);
        gains[index] = solved.gains;
        // 求解会把块提升到状态 3/4 或退回 0，后续的插值与平滑都读这个状态。
        block.state = solved.state;
    }

    let mut field = post_process_exposure_gains(&mut gains, &mut analysis, width, history)?;
    field.device_type = device_type;
    Ok(field)
}
