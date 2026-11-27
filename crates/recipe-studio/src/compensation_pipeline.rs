// SPDX-License-Identifier: LicenseRef-Proprietary

//! 传统补偿（CPST）的一帧编排。
//!
//! **这里只有顺序，没有算法。** 直方图采集、颜色统计两个像素核在 host provider；归约、
//! 边界搜索、灰度统计、块可信度、求解与后处理都在本配方的其他模块里。这个模块负责把它们
//! 按参考实现的顺序串起来，并在两处做**类型转接**——那两处不是自由发挥，而是新旧分层
//! 不同的必然结果：
//!
//! 1. 直方图统计连比较图一起返回；归约只吃向量部分。比较图接着要交给颜色统计当掩码用，
//!    所以它单独留着，不进 [`CompensationHistogram`]。
//! 2. 颜色统计的像素核不认识"块可信度"——那是分析，由 [`trusted_color_blocks`] 从灰度
//!    统计的 metadata 推出，再连同逐列几何一起传进去。
//!
//! ## 跨帧状态必须整份换出去
//!
//! [`analyze_compensation_images`] 不改调用方的 state，而是在结果里给出**新的**一份。
//! 失败时调用方手里那份原封不动——半更新的历史比没更新更难查。
//!
//! 最后一步（摆成 `ColumnCompensationView` 与逐帧驱动）在 C++ 里单独放在关闭了浮点收缩
//! 的 `column_compensation_build.cpp`，这里由 [`crate::column_compensation_build`] 实现并
//! 在本模块重新导出。

use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::{ColorColumnGeometry, HistogramStatistics, ImageSpan};

use crate::compensation_gains::{CompensationColorStatistics, trusted_color_blocks};
use crate::compensation_histogram::{
    CompensationBoundary, CompensationHistogram, calculate_gray_statistics, reduce_histogram,
    search_boundary,
};
use crate::compensation_postprocess::{
    CompensationHistory, CompensationSolvedFrame, solve_compensation_frame,
};
use crate::compensation_statistics::{
    CompensationCollectedStatistics, CompensationPixelStatistics, HostCompensationPixelStatistics,
};

pub use crate::column_compensation_build::{
    ColumnCompensationStorage, CompensationAdvancedFrame, CompensationFrameDriver,
    build_column_compensation,
};

fn invalid(message: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, message)
}

/// 补偿的跨帧状态。
#[derive(Clone, Debug, PartialEq)]
pub struct CompensationImageState {
    /// 64 个块的中心列。
    pub centers: Vec<i32>,
    /// 与 `history.means` 不同：这是**未经滤波**的当帧块均值，参考实现里它们存在两个
    /// 不同的缓冲区里。混用会让时域滤波少一帧延迟。
    pub current_means: [Vec<f32>; 2],
    /// 后处理的历史。
    pub history: CompensationHistory,
    /// 是否首帧。
    pub first_frame: bool,
}

impl Default for CompensationImageState {
    fn default() -> Self {
        Self {
            centers: Vec::new(),
            current_means: [Vec::new(), Vec::new()],
            history: CompensationHistory::default(),
            first_frame: true,
        }
    }
}

/// 补偿分析的配置。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompensationImageOptions {
    /// DSP 网格上的块宽。
    pub block_width: usize,
    /// 渲染宽度。
    pub render_width: usize,
    /// 遮罩阈值。
    pub masked_threshold: f32,
    /// 有效阈值。
    pub valid_threshold: f32,
    /// 曲线滤波系数。
    pub curve_alpha: f32,
    /// extent。
    pub extent: f32,
    /// 是否导出 DSP 宽度的列增益。构造时为 false；AI 分析那条路要置 true。
    pub include_dsp: bool,
}

impl Default for CompensationImageOptions {
    fn default() -> Self {
        Self {
            block_width: 0,
            render_width: 0,
            masked_threshold: 0.18,
            valid_threshold: 0.22,
            curve_alpha: 0.0,
            extent: 0.0,
            include_dsp: false,
        }
    }
}

/// 参考实现构造器里那套 CPU 状态与分析配置。
#[derive(Clone, Debug, PartialEq)]
pub struct CompensationInitialization {
    /// 初始状态。
    pub state: CompensationImageState,
    /// 分析配置。
    pub options: CompensationImageOptions,
    /// DSP 网格宽。
    pub dsp_width: usize,
    /// DSP 网格高。
    pub dsp_height: usize,
}

impl Default for CompensationInitialization {
    fn default() -> Self {
        Self {
            state: CompensationImageState::default(),
            options: CompensationImageOptions::default(),
            dsp_width: 1920,
            dsp_height: 0,
        }
    }
}

/// 参考实现构造器里那套 CPU 状态与分析配置。
///
/// `extent_height` 为 0 时用 `render_height` 参与 extent 的计算；给了非零值只改 extent，
/// **不改 DSP 几何**。extent 必须大于 1——参考实现会把非正的 cap 长度当成分配尺寸，然后
/// 通过未检查的指针写进去；这里直接拒绝那种几何，而不是提供一个构造不安全的入口。
///
/// # Errors
///
/// 尺寸非法、DSP 高度超出纹理上限或 extent 不大于 1 返回 [`ErrorCode::InvalidArgument`]。
pub fn initialize_compensation(
    render_width: usize,
    render_height: usize,
    extent_height: usize,
) -> Result<CompensationInitialization> {
    if render_width == 0
        || render_height == 0
        || render_width > 16384
        || render_height > 16384
        || extent_height > 16384
    {
        return Err(invalid("补偿的尺寸无效"));
    }
    let mut out = CompensationInitialization::default();
    // DSP 高度按宽度等比缩到 dsp_width，**向上取整**；写成四舍五入会在某些宽高比上少
    // 一行，而统计是按行累加的。
    let dsp_height = ((render_height as f32 * out.dsp_width as f32) / render_width as f32).ceil();
    if dsp_height > 16384.0 {
        return Err(invalid("补偿的 DSP 高度超出纹理上限"));
    }
    out.dsp_height = dsp_height as usize;

    let extent_base = if extent_height != 0 {
        extent_height
    } else {
        render_height
    };
    let extent = ((render_width as f32 * 0.038) / extent_base as f32) * 4.0;
    // extent 不大于 1 时参考实现会写穿 cap 缓冲，这里直接拒绝。
    if extent <= 1.0 {
        return Err(invalid("补偿要求 extent 大于 1"));
    }
    // 曲线滤波系数随分辨率变化：span 是按 7680 归一的块跨度，下限 5。
    let span = (out.dsp_width as f32 * 50.0) / 7680.0;
    let alpha = (-2.995_732_3_f32 / f64::from(span).max(5.0) as f32).exp();

    out.options.block_width = out.dsp_width / 64;
    out.options.render_width = render_width;
    out.options.masked_threshold = 0.18;
    out.options.valid_threshold = 0.22;
    out.options.curve_alpha = alpha;
    out.options.extent = extent;
    out.options.include_dsp = false;

    let block_width = out.options.block_width;
    out.state.centers = (0..64)
        .map(|index| (index * block_width + block_width / 2) as i32)
        .collect();
    for values in &mut out.state.history.gains.values {
        *values = vec![0.0; 64];
    }
    out.state.history.gains.classes = vec![1; 64];
    out.state.history.similarity = vec![0.0; 64];
    for eye in 0..2 {
        out.state.current_means[eye] = vec![0.0; 64];
        out.state.history.means[eye] = vec![0.0; 64];
        out.state.history.normalized_histogram[eye] = vec![0.0; 64 * 24];
    }
    Ok(out)
}

/// 一帧分析的结果。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationAnalyzedImages {
    /// 下一帧的状态。
    pub state: CompensationImageState,
    /// 边界搜索的结果。
    pub boundary: CompensationBoundary,
    /// 求解结果。
    pub frame: CompensationSolvedFrame,
}

/// 一帧补偿分析。输入是**已经准备好的 DSP 统计图**，不是原始鱼眼。
///
/// `statistics` 为 `None` 时用 host provider 的像素核；`collected` 给出时直接使用后端
/// 已采集的直方图（以及可选的延迟颜色采集与借出的比较遮罩）。
///
/// # Errors
///
/// 返回采集核与各求解步骤的错误。
pub fn analyze_compensation_images(
    first: &ImageSpan<'_>,
    second: &ImageSpan<'_>,
    state: &CompensationImageState,
    options: &CompensationImageOptions,
    statistics: Option<&mut dyn CompensationPixelStatistics>,
    collected: Option<&CompensationCollectedStatistics>,
) -> Result<CompensationAnalyzedImages> {
    let mut host_collector = HostCompensationPixelStatistics;
    let collector: &mut dyn CompensationPixelStatistics = match statistics {
        Some(collector) => collector,
        None => &mut host_collector,
    };
    let owned: HistogramStatistics;
    let histogram = if let Some(collected) = collected {
        &collected.histogram
    } else {
        owned = collector.histogram(
            first,
            second,
            options.masked_threshold,
            options.valid_threshold,
        )?;
        &owned
    };

    // 转接一：归约只吃向量部分；比较图另有用处，见模块文档。
    let partial = CompensationHistogram {
        valid_left: histogram.valid_left.clone(),
        valid_right: histogram.valid_right.clone(),
        matches: histogram.matches.clone(),
        gray: histogram.gray.clone(),
        histogram: histogram.histogram.clone(),
    };

    let summary = reduce_histogram(&partial)?;
    let boundary = search_boundary(
        &summary,
        &partial,
        first.descriptor.height as usize,
        options.block_width,
        &state.centers,
        options.curve_alpha,
    )?;
    let gray = calculate_gray_statistics(
        &boundary.filtered,
        &boundary.blocks,
        &boundary.areas,
        options.block_width,
        &state.current_means,
        0.35,
    )?;

    // 转接二：块可信度是分析，由配方推出来再喂给像素核。
    let trusted = trusted_color_blocks(&gray, &boundary.blocks)?;
    let geometry = ColorColumnGeometry {
        valid_left: partial.valid_left.clone(),
        valid_right: partial.valid_right.clone(),
        column_blocks: boundary.blocks.column_blocks.clone(),
        block_trusted: trusted,
    };

    let color = if let Some(CompensationCollectedStatistics {
        collect_color: Some(collect),
        ..
    }) = collected
    {
        collect(&geometry)?
    } else {
        let comparison = match collected {
            Some(collected) => collected.comparison(),
            None => histogram.comparison.span(),
        };
        collector.color(first, second, &comparison, &geometry)?
    };
    let color_statistics = CompensationColorStatistics {
        counts: color.counts,
        y: color.y,
        cr: color.cr,
        cb: color.cb,
    };

    let frame = solve_compensation_frame(
        &color_statistics,
        &gray,
        &boundary.blocks,
        &boundary.areas,
        &state.history,
        &boundary.filtered,
        options.render_width,
        options.include_dsp,
        options.extent,
        state.first_frame,
    )?;

    // 整份换出去，调用方手里那份不动。
    Ok(CompensationAnalyzedImages {
        state: CompensationImageState {
            centers: boundary.blocks.centers.clone(),
            current_means: frame.output.means.clone(),
            history: frame.history.clone(),
            first_frame: false,
        },
        boundary,
        frame,
    })
}
