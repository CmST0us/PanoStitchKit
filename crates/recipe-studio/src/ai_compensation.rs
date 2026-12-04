// SPDX-License-Identifier: LicenseRef-Proprietary

//! AI 重叠那一帧的补偿分析：**一次分析，两个产物**。
//!
//! 这是"七张逐列补偿表由谁算、怎么进到柱面那一步"这个问题的答案，而答案来自参考实现的
//! 形状，不是新发明的编排：Studio 的 `DjiAiOverlapStitcher::process` 里，AI 对齐 warp 之后
//! 紧接着是 `updateWarpedMaskBoundaries(a, b, 0.99)`，然后 `processAndBlend(...)`——而
//! `processAndBlend` 先做**一次**补偿分析（常规 CPST + 边缘两条），再用分析出来的参数
//! **在融合循环里**做补偿。那一次分析的产物有两份：
//!
//! - `parameters`（逐行 alpha、逐列交错增益、边缘增益）→ 喂补偿融合；
//! - `cylinder_cpst`（七张表）→ 喂柱面那一步的 `cylinder_cpst` kernel。
//!
//! 所以七张表**不是**某个 stage 的输出面，而是这一次分析的第二个产物：不需要侧通道把
//! stage 的输出偷出来，不需要两趟计划，不需要用上一帧的统计，也不需要给
//! `StageRequirement` 加一种多描述符输出。
//!
//! ## 为什么两条分析必须在同一个对象里
//!
//! 两条分析各有**跨帧历史**，而参考实现要求两份历史的首帧标志一致
//! （`analyzeDjiAiCompensationSeams` 里那条 `ordinary_state.first_frame !=
//! edge_state.first_frame` 的拒绝）。分开放会让其中一条被重置而另一条没有，那不会报错，
//! 只会让某几帧的补偿量来自两份不同的历史。这里用帧计数表达同一条约束——它比布尔更强，
//! 两条错开任意多帧都会被拦住。
//!
//! ## 输入是**对齐 warp 之后、未校正的**那一对
//!
//! 不是原始鱼眼，也不是补偿之后的图。参考实现写得很清楚：补偿分析在未校正的 warp 图上
//! 做，且不修改它们。喂补偿之后的图会让增益在时域上自乘，画面逐帧变暗。

use std::sync::{Arc, Mutex};

use pano_core::ident::FrameId;
use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, Status, domain};
use pano_provider_host::{
    AiCompensation, CompensationPreparedImages, ImageSpan, prepare_compensation_images,
};

use crate::compensation_pipeline::{ColumnCompensationStorage, CompensationFrameDriver};
use crate::compensation_statistics::{
    CompensationCollectedStatistics, CompensationPixelStatistics,
};
use crate::edge_compensation::{
    EdgeFrameOptions, EdgeFrameState, analyze_edge_frame, initialize_edge_compensation,
};

/// 重叠区在源图上占的比例。逐位取自参考实现（`DjiAiCompensationAnalyzer::initialize`：
/// `float(height)*0.3802083432674408f` 再 `& ~1u`）。**取偶不是对齐要求**：4:2:0 的色度
/// 按 2×2 取，奇数高度会让最后一行没有配对的色度行。
pub(crate) fn overlap_height(render_height: usize) -> u32 {
    ((render_height as f32 * 0.380_208_34) as u32) & !1
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, message)
}

/// 一帧分析的两个产物。它们来自同一次分析。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AiCompensationFrame {
    /// 补偿融合用。三组缓冲的长度分别是 height、width×4、width×3。
    pub parameters: AiCompensation,
    /// 柱面 CPST 的七张表用。`view()` 出来的切片指向它自己持有的数组。
    pub tables: ColumnCompensationStorage,
}

/// 拼接编排通过它拿到本帧的补偿，而不是自己去认识驱动。
///
/// 单独抽出来是因为**分析的输入只在编排内部存在**：要分析的是对齐 warp 之后的那一对，
/// 而那一对是拼接中途才有的，调用方没法预先算好递进来。有了这个口，调用方也能塞一份写死
/// 的补偿进去。
pub trait AiCompensationAnalyzing {
    /// 分析一帧。
    ///
    /// # Errors
    ///
    /// 由实现决定。
    fn analyze(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
    ) -> Result<AiCompensationFrame>;
}

/// 前置结果的持有者：借出两张统计图的视图。
///
/// C++ 用"两个 span + 一个类型擦除的 owner"表达；Rust 里视图借自持有者，所以由持有者
/// 借出。常驻后端（像素留在 GPU 上）可以只给出描述符正确、`data` 为空的视图——那时像素
/// 工作由 [`CompensationCollectedStatistics::collect_color`] 完成，没有人读这两张图的像素。
pub trait LentStatisticsViews: Send + Sync {
    /// 两张统计图（裁剪 + 缩到 DSP 网格 + 一次 σ=1.5 高斯之后）的视图。
    fn statistics(&self) -> [ImageSpan<'_>; 2];
}

impl LentStatisticsViews for CompensationPreparedImages {
    fn statistics(&self) -> [ImageSpan<'_>; 2] {
        [self.statistics[0].span(), self.statistics[1].span()]
    }
}

/// 补偿统计量的**前置**结果：裁剪 + 缩到 DSP 网格 + 一次 σ=1.5 高斯。
#[derive(Clone)]
pub struct AiCompensationPreparedViews {
    /// 两张统计图的持有者。
    pub owner: Arc<dyn LentStatisticsViews>,
}

impl AiCompensationPreparedViews {
    /// 两张统计图的视图。
    #[must_use]
    pub fn statistics(&self) -> [ImageSpan<'_>; 2] {
        self.owner.statistics()
    }
}

impl std::fmt::Debug for AiCompensationPreparedViews {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [first, second] = self.statistics();
        f.debug_struct("AiCompensationPreparedViews")
            .field("statistics", &[first.descriptor, second.descriptor])
            .finish_non_exhaustive()
    }
}

/// 一帧分析的全部输入：前置视图与已采集的统计。
///
/// 常驻后端的 `prepare_analysis` 可以只给出描述符与持有者；那时
/// `collected.collect_color` 负责像素工作。`prepare` / `prepare_views` 仍然返回可读的
/// host 视图。
#[derive(Debug)]
pub struct AiCompensationAnalysisInputs {
    /// 前置视图。
    pub prepared: AiCompensationPreparedViews,
    /// 已采集的统计。
    pub collected: CompensationCollectedStatistics,
}

/// 前置的几何：源图上的垂直裁剪窗口与 DSP 网格。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AiCompensationWindow {
    /// 裁剪窗口在源图上的起始行。
    pub top: u32,
    /// 裁剪窗口高度。
    pub roi_height: u32,
    /// DSP 网格宽。
    pub width: u32,
    /// DSP 网格高。
    pub height: u32,
}

/// 前置统计的阈值。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AiCompensationThresholds {
    /// 常规补偿的遮罩阈值。
    pub masked: f32,
    /// 常规补偿的有效阈值。
    pub valid: f32,
    /// 边缘补偿的图像差阈值。
    pub edge: f32,
}

/// 补偿统计量的前置口。
///
/// **它是一个口，因为那次模糊是平台事实。** Apple 那条产品用 MPS（四抽头线性采样近似
/// 十一抽头核，中间落在 `RGBA16Float` 上），RK3588 那条用 GLSL 的 5×5 显式核。两者是
/// **不同的滤波器**，不是同一个滤波器的不同舍入。而这张模糊图是逐列增益求解的输入，
/// 增益按列平滑，所以差异在成片上是整幅的低频偏色。
///
/// 做成口而不是一个开关：**哪一份是产品，由这台机器上的 GPU 决定**。写成参数块里的布尔
/// 就等于让调用方声明"我在对哪个旧实现"，那个值在计划里没有来源。缩放那一步两边**逐位
/// 相同**（同一条定点规则），所以只有模糊需要分平台。
pub trait AiCompensationStatistics: CompensationPixelStatistics {
    /// 裁剪 + 缩放 + 模糊。`window.top` / `window.roi_height` 是源图上的垂直裁剪窗口；
    /// `window.width` / `window.height` 是 DSP 网格。
    ///
    /// # Errors
    ///
    /// 由实现决定。
    fn prepare(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
    ) -> Result<CompensationPreparedImages>;

    /// 前置并给出可读的视图。默认实现持有 [`AiCompensationStatistics::prepare`] 的结果。
    ///
    /// # Errors
    ///
    /// 返回 [`AiCompensationStatistics::prepare`] 的错误。
    fn prepare_views(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
    ) -> Result<AiCompensationPreparedViews> {
        let prepared = self.prepare(first, second, window)?;
        Ok(AiCompensationPreparedViews {
            owner: Arc::new(prepared),
        })
    }

    /// 前置，并在统计图上采集边缘输入与直方图统计。
    ///
    /// # Errors
    ///
    /// 返回前置与各采集核的错误。
    fn prepare_analysis(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
        thresholds: &AiCompensationThresholds,
    ) -> Result<AiCompensationAnalysisInputs> {
        let prepared = self.prepare_views(first, second, window)?;
        let [left, right] = prepared.statistics();
        let edges = self.edge(&left, &right, thresholds.edge)?;
        let histogram = self.histogram(&left, &right, thresholds.masked, thresholds.valid)?;
        Ok(AiCompensationAnalysisInputs {
            prepared,
            collected: CompensationCollectedStatistics {
                histogram,
                edge: edges,
                ..CompensationCollectedStatistics::default()
            },
        })
    }
}

/// 共享的前置口。C++ 用 `shared_ptr` 让驱动与后端共同持有同一个对象；这里用互斥量
/// 承担可变访问。
pub type SharedAiCompensationStatistics = Arc<Mutex<dyn AiCompensationStatistics + Send>>;

/// 主机那一份：直接是 `prepare_compensation_images`（逐位对齐 MPS）。
#[derive(Clone, Copy, Debug, Default)]
pub struct HostAiCompensationStatistics;

impl CompensationPixelStatistics for HostAiCompensationStatistics {}

impl AiCompensationStatistics for HostAiCompensationStatistics {
    fn prepare(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        window: &AiCompensationWindow,
    ) -> Result<CompensationPreparedImages> {
        prepare_compensation_images(
            first,
            second,
            window.top,
            window.roi_height,
            window.width,
            window.height,
        )
    }
}

/// 主机那一份前置口。不注入别的实现时就是它——Apple 那条产品路径要的正是这一份。
///
/// 它无状态，每次给出一份新的与共享同一份等价；每会话一个的是**驱动**，不是这个口。
#[must_use]
pub fn host_compensation_statistics() -> SharedAiCompensationStatistics {
    Arc::new(Mutex::new(HostAiCompensationStatistics))
}

/// 同步的前置钩子：几何与阈值仍由驱动给出。后端可以在其中把上游的 GPU 工作与归约一起
/// 完成。
pub type AiCompensationPreparation<'a> = dyn FnMut(&AiCompensationWindow, &AiCompensationThresholds) -> Result<AiCompensationAnalysisInputs>
    + 'a;

fn lock_poisoned() -> Error {
    Error::new(
        domain::CONTRACTS,
        ErrorCode::InternalError,
        "AI 补偿统计口的互斥量已中毒",
    )
}

/// 一个片段一份。两条分析的历史都住在这里。
pub struct AiCompensationDriver {
    ordinary: CompensationFrameDriver,
    edge_state: EdgeFrameState,
    edge_options: EdgeFrameOptions,
    initial_edge_state: EdgeFrameState,
    edge_threshold: f32,
    render_width: usize,
    render_height: usize,
    edge_caps: [Vec<f32>; 2],
    correct_statistics_before_edge: bool,
    roi_height: u32,
    dsp_width: usize,
    dsp_height: usize,
    frames: usize,
    statistics: SharedAiCompensationStatistics,
}

impl std::fmt::Debug for AiCompensationDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AiCompensationDriver")
            .field("render_width", &self.render_width)
            .field("render_height", &self.render_height)
            .field("roi_height", &self.roi_height)
            .field("dsp_width", &self.dsp_width)
            .field("dsp_height", &self.dsp_height)
            .field("frames", &self.frames)
            .finish_non_exhaustive()
    }
}

impl AiCompensationDriver {
    /// 建一台驱动。
    ///
    /// `render_width` / `render_height` 是**对齐 warp 之后那一对**的尺寸，也就是参考实现
    /// `DjiAiOverlapStitcher::initialize` 收的 rw/rh。
    ///
    /// `use_lsc` 对应参考实现每帧传进来的 `use_lsc`：它只改边缘求解器的
    /// `disable_brightness_boost`。做成构造参数而不是每帧参数，是因为它在一个片段里不变
    /// （由片段的色彩处理选项决定），每帧传一遍就多一个可以分叉的来源。`statistics` 为
    /// `None` 时用主机那一份（见 [`host_compensation_statistics`]）。
    ///
    /// # Errors
    ///
    /// 几何非法、重叠窗口为空、前一条重叠带编号非法或两条补偿的 DSP 网格不一致返回
    /// [`ErrorCode::InvalidArgument`]；其余返回两条补偿初始化的错误。
    pub fn create(
        render_width: usize,
        render_height: usize,
        use_lsc: bool,
        preceding_overlap: i32,
        statistics: Option<SharedAiCompensationStatistics>,
    ) -> Result<Self> {
        let roi = overlap_height(render_height);
        Self::with_roi(
            render_width,
            render_height,
            roi,
            false,
            use_lsc,
            preceding_overlap,
            statistics,
        )
    }

    /// 传统光流在整张重叠带上分析，并把边缘补偿延伸到柱面两侧。
    ///
    /// # Errors
    /// 尺寸或补偿几何无效时返回错误。
    pub fn for_optical_flow(
        width: usize,
        height: usize,
        statistics: Option<SharedAiCompensationStatistics>,
    ) -> Result<Self> {
        Self::with_roi(width, height, height as u32, true, false, 0, statistics)
    }

    fn with_roi(
        render_width: usize,
        render_height: usize,
        roi: u32,
        exterior_edge: bool,
        use_lsc: bool,
        preceding_overlap: i32,
        statistics: Option<SharedAiCompensationStatistics>,
    ) -> Result<Self> {
        if render_width == 0 || render_height == 0 || render_width > 16384 || render_height > 16384
        {
            return Err(invalid("AI 补偿的渲染几何不合法"));
        }
        if !(0..=1).contains(&preceding_overlap) {
            return Err(invalid("前一条重叠带的编号只能是 0 或 1"));
        }
        if roi == 0 {
            return Err(invalid("AI 补偿的重叠窗口是空的"));
        }

        // 常规那条：`render_height` 用**重叠窗口**的高度，extent 用整幅高度。两者不同不是
        // 笔误——`initialize_compensation` 写着 extent_height 只改 extent、不改 DSP 几何，
        // 而参考实现正是这么调的（`initializeDjiCompensation(width, roi, height)`）。
        // `include_dsp` 在 AI 这条路上是**开着的**。
        let ordinary =
            CompensationFrameDriver::create(render_width, roi as usize, render_height, true)?;
        let mut edge = initialize_edge_compensation(render_width, roi as usize)?;
        edge.options.preceding_overlap = preceding_overlap;
        // 每帧传进来的 `use_lsc` 在参考实现里只改这一个字段。
        edge.options.solver.disable_brightness_boost = use_lsc;

        // **统计网格必须是同一张。** 参考实现调 prepare 时宽度取自常规那一侧
        // （`ordinary_initial_.dsp_width`）、高度取自边缘那一侧（`edge_options.height`）——
        // 两边各自算 `ceil(roi × 1920 / width)`，给对了参数时相等。给错了两个数就会分叉，
        // 而**没有谁会报错**：prepare 按其中一个缩，两条分析都照着跑，结果只是整段增益
        // 错位。所以在这里核对，而不是相信两处算式。
        let edge_caps = if exterior_edge && edge.options.extent > 1.0 {
            let rows = ((edge.options.extent - 1.0) * render_height as f32).ceil() as usize;
            // Studio 的边缘 alpha 独立于主补偿曲线，第一行从 0 开始。
            let ascending: Vec<_> = (0..rows)
                .map(|y| 0.3 * (y as f32 / rows as f32).powf(2.5))
                .collect();
            let descending = ascending.iter().rev().copied().collect();
            [ascending, descending]
        } else {
            Default::default()
        };
        let dsp_width = edge.dsp_width;
        let dsp_height = edge.options.height;
        if ordinary.dsp_width() != dsp_width || ordinary.dsp_height() != dsp_height {
            return Err(invalid(format!(
                "常规与边缘两条补偿的 DSP 网格不一致（{}x{} vs {}x{}）",
                ordinary.dsp_width(),
                ordinary.dsp_height(),
                dsp_width,
                dsp_height
            )));
        }
        // 不给口时用主机那一份。analyze 里没有"没有口"这种合法状态。
        let statistics = statistics.unwrap_or_else(host_compensation_statistics);
        Ok(Self {
            ordinary,
            edge_state: edge.state.clone(),
            edge_options: edge.options,
            initial_edge_state: edge.state,
            edge_threshold: edge.image_difference_threshold,
            render_width,
            render_height,
            edge_caps,
            correct_statistics_before_edge: exterior_edge,
            roi_height: roi,
            dsp_width,
            dsp_height,
            frames: 0,
            statistics,
        })
    }

    /// 用给定的前置钩子分析一帧。`preparation` 为 `None` 时走前置口的
    /// [`AiCompensationStatistics::prepare_analysis`]。
    ///
    /// # Errors
    ///
    /// 输入尺寸或格式与建驱动时不符返回 [`ErrorCode::InvalidArgument`]；两条历史错开返回
    /// [`ErrorCode::InternalError`]；其余返回前置、边缘与常规分析的错误。失败时两条历史
    /// 都不推进。
    pub fn analyze_with_preparation(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        mut preparation: Option<&mut AiCompensationPreparation<'_>>,
    ) -> Result<AiCompensationFrame> {
        first.validate()?;
        second.validate()?;
        let stats = self.statistics.clone();
        let corrected_edge = self.correct_statistics_before_edge;
        self.analyze_prepared(
            first.descriptor,
            second.descriptor,
            &mut |window, thresholds| match preparation.as_deref_mut() {
                Some(prepare) => prepare(window, thresholds),
                None if corrected_edge => {
                    let mut stats = stats.lock().map_err(|_| lock_poisoned())?;
                    let prepared = stats.prepare_views(first, second, window)?;
                    let [left, right] = prepared.statistics();
                    let histogram =
                        stats.histogram(&left, &right, thresholds.masked, thresholds.valid)?;
                    Ok(AiCompensationAnalysisInputs {
                        prepared,
                        collected: CompensationCollectedStatistics {
                            histogram,
                            ..Default::default()
                        },
                    })
                }
                None => stats
                    .lock()
                    .map_err(|_| lock_poisoned())?
                    .prepare_analysis(first, second, window, thresholds),
            },
        )
    }

    fn analyze_prepared(
        &mut self,
        a: pano_contracts::ImageDescriptor,
        b: pano_contracts::ImageDescriptor,
        prepare: &mut AiCompensationPreparation<'_>,
    ) -> Result<AiCompensationFrame> {
        if a.width as usize != self.render_width
            || a.height as usize != self.render_height
            || b.width as usize != self.render_width
            || b.height as usize != self.render_height
        {
            return Err(invalid("AI 补偿的输入尺寸与建驱动时的渲染几何不一致"));
        }
        if a.sample != b.sample || a.channels != b.channels || !a.has_alpha || !b.has_alpha {
            return Err(invalid("AI 补偿的两路必须同格式且带 alpha"));
        }
        // 两条历史必须走在同一帧上。参考实现用两个首帧标志是否相等表达这条；这里用帧
        // 计数，错开任意多帧都会被拦住。
        if self.ordinary.frame_count() != self.frames {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InternalError,
                "常规与边缘两条补偿历史错开了",
            )
            .with("ordinary", self.ordinary.frame_count())
            .with("edge", self.frames));
        }

        // 重叠窗口在源图上居中。整数除法与参考实现一致。
        let window = AiCompensationWindow {
            top: ((self.render_height - self.roi_height as usize) / 2) as u32,
            roi_height: self.roi_height,
            width: self.dsp_width as u32,
            height: self.dsp_height as u32,
        };
        let options = self.ordinary.options();
        let thresholds = AiCompensationThresholds {
            masked: options.masked_threshold,
            valid: options.valid_threshold,
            edge: self.edge_threshold,
        };
        // 前置走那个口，不直接调主机那份实现：**那次模糊是平台事实**。钩子调用时不持有
        // 前置口的锁——后端的钩子可能正要锁同一个对象。
        let prepared = prepare(&window, &thresholds)?;
        let AiCompensationAnalysisInputs {
            prepared,
            mut collected,
        } = prepared;
        // 常规增益与后续边缘分析共享这一帧的缩放和模糊结果。
        let [left, right] = prepared.statistics();

        // 普通光流先将同一帧的常规增益施加到 DSP 图，再统计两路的残余色差。
        let pending = {
            let mut stats = self.statistics.lock().map_err(|_| lock_poisoned())?;
            self.ordinary
                .prepare_frame(&left, &right, Some(&mut *stats), Some(&collected))?
        };
        let edge_input = if self.correct_statistics_before_edge {
            use crate::exposure_field::{
                ExposureGain, ExposureGainField, apply_exposure_compensation,
            };
            let [upper, lower] = pending.dsp_factors.map(|factors| {
                factors
                    .chunks_exact(4)
                    .map(|p| ExposureGain {
                        y_gain: p[0],
                        cr_gain: p[1],
                        cb_gain: p[2],
                        mean_gray: p[3],
                    })
                    .collect()
            });
            let field = ExposureGainField {
                upper,
                lower,
                device_type: 1,
                ..Default::default()
            };
            let corrected = apply_exposure_compensation(&left, &right, &field)?;
            self.statistics.lock().map_err(|_| lock_poisoned())?.edge(
                &corrected.upper.span(),
                &corrected.lower.span(),
                thresholds.edge,
            )?
        } else {
            std::mem::take(&mut collected.edge)
        };
        let mut edge_profile = ProfileScope::new("compensation.edge_solve");
        let edge = analyze_edge_frame(&edge_input, &self.edge_state, &self.edge_options)?;
        edge_profile.finish();
        let ordinary = pending.frame;

        // 逐行 alpha 是**片段级**的那一份：它只由几何与 extent 决定，参考实现每帧重建
        // 一次得到的是同一串数。
        let [first_factors, second_factors] = ordinary.render_factors;
        let [first_edge, second_edge, _, _] = edge.postprocessed.columns.filtered;
        let alpha = self.ordinary.alpha();
        let mut tables = ordinary.storage;
        if !self.edge_caps[0].is_empty() {
            tables.edge_alphas.clone_from(&self.edge_caps);
            tables.edge_gains = edge.postprocessed.columns.gains;
        }
        let out = AiCompensationFrame {
            parameters: AiCompensation {
                vertical_alpha: alpha.main.clone(),
                horizontal_factors: [first_factors, second_factors],
                edge_gains: [first_edge, second_edge],
            },
            tables,
        };

        // 三组缓冲的长度是融合那一步的硬约束（融合会逐条查）。在这里再查一遍不是重复：
        // 这里能指出**是哪一组**不对，而那一步只能说"补偿缓冲尺寸不对"。
        for eye in 0..2 {
            if out.parameters.vertical_alpha[eye].len() != self.render_height {
                return Err(invalid("逐行 alpha 的长度不等于渲染高度"));
            }
            if out.parameters.horizontal_factors[eye].len() != self.render_width * 4 {
                return Err(invalid("交错列增益的长度不等于宽×4"));
            }
            if out.parameters.edge_gains[eye].len() != self.render_width * 3 {
                return Err(invalid("边缘增益的长度不等于宽×3"));
            }
        }

        // 两条都成了才提交边缘的历史，并推进帧计数。
        self.ordinary.commit(pending.next_state);
        self.edge_state = edge.next;
        self.frames += 1;
        Ok(out)
    }

    /// 等价于重建：两条历史一起清掉。seek 与几何变化之后必须调用。
    pub fn reset(&mut self) {
        self.ordinary.reset();
        self.edge_state.clone_from(&self.initial_edge_state);
        self.frames = 0;
    }

    /// 已成功分析的帧数。
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames
    }

    /// 重叠区在源图上的垂直窗口高度。诊断与对照用。
    #[must_use]
    pub fn roi_height(&self) -> u32 {
        self.roi_height
    }

    /// 统计网格宽。
    #[must_use]
    pub fn statistics_width(&self) -> usize {
        self.dsp_width
    }

    /// 统计网格高。
    #[must_use]
    pub fn statistics_height(&self) -> usize {
        self.dsp_height
    }
}

impl AiCompensationAnalyzing for AiCompensationDriver {
    fn analyze(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
    ) -> Result<AiCompensationFrame> {
        self.analyze_with_preparation(first, second, None)
    }
}

/// 片段级的持有者。
///
/// **几何在第一帧才知道**：要分析的是裁出 core 之后那一对，而 core 的高度由两个裁剪比例
/// 决定，调用方手里只有整条 seam 的尺寸。所以驱动是第一帧懒建的；之后尺寸变了如实拒绝，
/// 而不是悄悄重建——重建会清掉跨帧历史，表现为某一帧的补偿量突变，而画面上那是一次亮度
/// 跳变，不是报错。
#[derive(Debug, Default)]
pub struct AiCompensationSession {
    #[cfg(all(feature = "gles", feature = "cuda", target_os = "linux"))]
    device_frames: usize,
    driver: Option<AiCompensationDriver>,
    use_lsc: bool,
    preceding_overlap: i32,
    statistics: Option<SharedAiCompensationStatistics>,
}

impl std::fmt::Debug for dyn AiCompensationStatistics + Send {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AiCompensationStatistics")
    }
}

impl AiCompensationSession {
    /// 建一个会话。参数含义见 [`AiCompensationDriver::create`]。
    #[must_use]
    pub fn new(
        use_lsc: bool,
        preceding_overlap: i32,
        statistics: Option<SharedAiCompensationStatistics>,
    ) -> Self {
        Self {
            #[cfg(all(feature = "gles", feature = "cuda", target_os = "linux"))]
            device_frames: 0,
            driver: None,
            use_lsc,
            preceding_overlap,
            statistics,
        }
    }

    /// 用给定的前置钩子分析一帧；第一帧时按输入尺寸建驱动。
    ///
    /// # Errors
    ///
    /// 返回建驱动与 [`AiCompensationDriver::analyze_with_preparation`] 的错误。
    pub fn analyze_with_preparation(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        preparation: Option<&mut AiCompensationPreparation<'_>>,
    ) -> Result<AiCompensationFrame> {
        self.driver_for(first.descriptor)?
            .analyze_with_preparation(first, second, preparation)
    }

    #[cfg(feature = "gles")]
    pub(crate) fn analyze_textures(
        &mut self,
        desc: pano_contracts::ImageDescriptor,
        prepare: &mut AiCompensationPreparation<'_>,
    ) -> Result<AiCompensationFrame> {
        self.driver_for(desc)?.analyze_prepared(desc, desc, prepare)
    }

    fn driver_for(
        &mut self,
        desc: pano_contracts::ImageDescriptor,
    ) -> Result<&mut AiCompensationDriver> {
        if self.driver.is_none() {
            self.driver = Some(AiCompensationDriver::create(
                desc.width as usize,
                desc.height as usize,
                self.use_lsc,
                self.preceding_overlap,
                self.statistics.clone(),
            )?);
        }
        self.driver
            .as_mut()
            .ok_or_else(|| invalid("Missing compensation driver"))
    }

    #[cfg(all(feature = "gles", feature = "cuda", target_os = "linux"))]
    pub(crate) fn device_configuration(&self) -> (bool, i32) {
        (self.use_lsc, self.preceding_overlap)
    }

    #[cfg(all(feature = "gles", feature = "cuda", target_os = "linux"))]
    pub(crate) fn commit_device_frame(&mut self) {
        self.device_frames += 1;
    }

    /// 清跨帧历史，**保留几何**。seek 之后用它。
    pub fn reset(&mut self) {
        #[cfg(all(feature = "gles", feature = "cuda", target_os = "linux"))]
        {
            self.device_frames = 0;
        }
        if let Some(driver) = &mut self.driver {
            driver.reset();
        }
    }

    /// 驱动是否已经建好。
    #[must_use]
    pub fn ready(&self) -> bool {
        #[cfg(all(feature = "gles", feature = "cuda", target_os = "linux"))]
        if self.device_frames > 0 {
            return true;
        }
        self.driver.is_some()
    }

    /// 已成功分析的帧数。
    #[must_use]
    pub fn frame_count(&self) -> usize {
        #[cfg(all(feature = "gles", feature = "cuda", target_os = "linux"))]
        if self.device_frames > 0 {
            return self.device_frames;
        }
        self.driver
            .as_ref()
            .map_or(0, AiCompensationDriver::frame_count)
    }
}

impl AiCompensationAnalyzing for AiCompensationSession {
    fn analyze(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
    ) -> Result<AiCompensationFrame> {
        self.analyze_with_preparation(first, second, None)
    }
}

/// Published render-domain tables retain their leases until the matching consumer takes them.
#[derive(Clone, Debug)]
pub(crate) struct ResidentCompensationTables {
    pub(crate) images:
        [pano_contracts::ImageSurface; crate::compensation_tables::COMPENSATION_TABLE_COUNT],
    pub(crate) ext_alpha_height: i32,
}

impl PartialEq for ResidentCompensationTables {
    fn eq(&self, other: &Self) -> bool {
        self.ext_alpha_height == other.ext_alpha_height
            && self
                .images
                .iter()
                .zip(&other.images)
                .all(|(a, b)| a.lease().same_publication(b.lease()))
    }
}

/// 本帧的七张表从 `ai.compose` 交到 `cylinder`：同一个配方内部的一次交接。
///
/// 那七张表是补偿分析的**第二个产物**，而分析发生在 ai.compose 那一步（它的融合要用同一次
/// 分析的另一半）。柱面那一步要用它们，但它们做不成 stage 的输出面——七个描述符各不相同，
/// 而且它们依赖同一帧 `PanoRect` 的输出，那是执行器一次 `run()` 中途才有的。
///
/// **交接必须是可核对的，否则它就是一条静默的侧通道。** 三步各有守卫，而三步恰好就是
/// 执行器本来的顺序（绑定 → provider → 下一步的绑定）：
///
/// 1. [`expect`](Self::expect)：ai.compose 的**绑定**声明本帧是哪一帧，并清掉上一帧没被
///    取走的那一份。帧身份用整个 [`FrameId`]（clip + epoch + sequence）——只用序号会让
///    seek 之后的第 5 帧与上一段的第 5 帧看起来是同一帧。
/// 2. [`publish`](Self::publish)：分析那一步交出七张表。没人声明过本帧时如实拒绝，那说明
///    绑定与 provider 的顺序不对。
/// 3. [`take`](Self::take)：柱面那一步取走，**取走即清空**。帧号不符、或者还没交出来时
///    返回空，调用方如实报错，而不是拿上一帧的表（拿上一帧不报错，只会让整幅的颜色补偿
///    慢一帧，运动画面上表现为拖影）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationTableExchange {
    tables: Option<ColumnCompensationStorage>,
    resident: Option<ResidentCompensationTables>,
    frame: FrameId,
    expecting: bool,
}

impl CompensationTableExchange {
    /// 声明本帧，并清掉上一帧没被取走的那一份。
    pub fn expect(&mut self, frame: &FrameId) {
        self.frame = *frame;
        self.expecting = true;
        self.tables = None;
        self.resident = None;
    }

    /// 交出本帧的七张表。
    ///
    /// # Errors
    ///
    /// 没有谁声明过本帧时返回 [`ErrorCode::InternalError`]。
    pub fn publish(&mut self, tables: ColumnCompensationStorage) -> Status {
        if !self.expecting {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::InternalError,
                "没有谁声明过本帧，七张补偿表无处交接",
            ));
        }
        self.resident = None;
        self.tables = Some(tables);
        Ok(())
    }

    #[cfg(feature = "gles")]
    pub(crate) fn publish_resident(&mut self, tables: ResidentCompensationTables) -> Status {
        if !self.expecting {
            return Err(invalid(
                "Resident compensation tables have no matching frame",
            ));
        }
        self.tables = None;
        self.resident = Some(tables);
        Ok(())
    }

    pub(crate) fn take_resident(&mut self, frame: &FrameId) -> Option<ResidentCompensationTables> {
        if self.frame != *frame || !self.expecting {
            return None;
        }
        let tables = self.resident.take()?;
        self.expecting = false;
        Some(tables)
    }

    /// 取走本帧的七张表，取走即清空。帧号不符或还没交出来时返回 `None`。
    pub fn take(&mut self, frame: &FrameId) -> Option<ColumnCompensationStorage> {
        if self.tables.is_none() || !self.expecting || self.frame != *frame {
            return None;
        }
        self.expecting = false;
        self.tables.take()
    }

    /// 是否有人声明了本帧。
    #[must_use]
    pub fn expecting(&self) -> bool {
        self.expecting
    }

    /// 是否有已交出、未取走的表。
    #[must_use]
    pub fn pending(&self) -> bool {
        self.tables.is_some() || self.resident.is_some()
    }

    /// 声明的帧。
    #[must_use]
    pub fn frame(&self) -> &FrameId {
        &self.frame
    }

    /// 清掉声明与未取走的表。
    pub fn clear(&mut self) {
        self.tables = None;
        self.resident = None;
        self.expecting = false;
    }
}

#[cfg(test)]
mod optical_flow_tests {
    use super::*;

    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    #[test]
    fn metal_ai_flow_statistics_preserve_compensation_across_frames() -> Result<()> {
        use crate::metal_compensation::MetalCompensation;
        use pano_contracts::{ChannelOrder, ImageDescriptor, SampleType};
        use pano_provider_host::ImageBuffer;

        let (w, h) = (1920, 64);
        let desc = ImageDescriptor {
            width: w,
            height: h,
            channels: ChannelOrder::Bgra,
            sample: SampleType::Unorm8,
            bits_per_sample: 8,
            has_alpha: true,
            ..Default::default()
        };
        let mut eyes = [ImageBuffer::allocate(desc)?, ImageBuffer::allocate(desc)?];
        let mut host = AiCompensationDriver::create(w as usize, h as usize, false, 0, None)?;
        let stats = MetalCompensation::create(false, true)?.shared_statistics();
        let mut metal =
            AiCompensationDriver::create(w as usize, h as usize, false, 0, Some(stats))?;
        for frame in 0..3 {
            for (eye, image) in eyes.iter_mut().enumerate() {
                for (i, pixel) in image.pixels.chunks_exact_mut(4).enumerate() {
                    let (x, y) = (i % w as usize, i / w as usize);
                    let phase = x / 8 + y * 3 + frame * 7;
                    let delta = (eye * (1 + x / 200)) as u8;
                    let alpha = match (x + y + eye * 3) % 160 {
                        0..=9 => 0,
                        10..=11 => 128,
                        12..=15 => 252,
                        16..=19 => 253,
                        _ => 255,
                    };
                    pixel.copy_from_slice(&[
                        ((phase * 3) as u8).saturating_sub(delta),
                        phase as u8,
                        ((phase / 2 + y) as u8).saturating_add(delta),
                        alpha,
                    ]);
                }
            }
            let expected = host.analyze(&eyes[0].span(), &eyes[1].span())?;
            let actual = metal.analyze(&eyes[0].span(), &eyes[1].span())?;
            assert!(
                actual.parameters == expected.parameters,
                "blend gains at frame {frame}"
            );
            assert!(
                actual.tables == expected.tables,
                "cylinder tables at frame {frame}"
            );
        }
        Ok(())
    }

    #[test]
    fn optical_flow_measures_edges_after_correcting_the_statistics_images() -> Result<()> {
        use pano_contracts::{ChannelOrder, ImageDescriptor, SampleType};
        use pano_provider_host::{
            EdgeFrameInput, HalfRounding, ImageBuffer, collect_edge_frame_input,
        };

        struct Statistics;
        impl CompensationPixelStatistics for Statistics {
            fn edge(
                &mut self,
                a: &ImageSpan<'_>,
                b: &ImageSpan<'_>,
                threshold: f32,
            ) -> Result<EdgeFrameInput> {
                for eye in [a, b] {
                    // The ordinary DSP pass removes translucent texels before the edge solver.
                    assert_eq!(eye.pixel(0, 4), &[0, 0, 0, 0]);
                    assert_eq!(eye.pixel(100, 4)[3], 255);
                }
                collect_edge_frame_input(a, b, threshold, HalfRounding::Portable)
            }
        }
        impl AiCompensationStatistics for Statistics {
            fn prepare(
                &mut self,
                a: &ImageSpan<'_>,
                b: &ImageSpan<'_>,
                w: &AiCompensationWindow,
            ) -> Result<CompensationPreparedImages> {
                HostAiCompensationStatistics.prepare(a, b, w)
            }
        }
        let (w, h) = (1920, 24);
        let mut input = ImageBuffer::allocate(ImageDescriptor {
            width: w,
            height: h,
            sample: SampleType::Unorm8,
            bits_per_sample: 8,
            channels: ChannelOrder::Bgra,
            has_alpha: true,
            ..Default::default()
        })?;
        for (i, p) in input.pixels.chunks_exact_mut(4).enumerate() {
            let alpha = if i % (w as usize) < 32 { 128 } else { 255 };
            p.copy_from_slice(&[64, 72, 80, alpha]);
        }
        let mut driver = AiCompensationDriver::for_optical_flow(
            w as usize,
            h as usize,
            Some(Arc::new(Mutex::new(Statistics))),
        )?;
        driver.analyze(&input.span(), &input.span())?;
        assert_eq!(driver.frame_count(), 1);
        Ok(())
    }

    #[test]
    fn ordinary_correction_matches_studio_at_the_band_edge_and_in_a_shadow() -> Result<()> {
        use pano_contracts::{ChannelOrder, ImageDescriptor, SampleType};
        use pano_provider_host::{
            ImageBuffer, compensation_correct::correct_optical_flow_compensation,
        };

        let (w, h) = (32, 292);
        let desc = ImageDescriptor {
            width: w as u32,
            height: h as u32,
            channels: ChannelOrder::Bgra,
            sample: SampleType::Unorm8,
            bits_per_sample: 8,
            has_alpha: true,
            ..Default::default()
        };
        let mut eyes = [ImageBuffer::allocate(desc)?, ImageBuffer::allocate(desc)?];
        let mut gains = AiCompensation {
            vertical_alpha: [vec![1.; h], vec![1.; h]],
            horizontal_factors: std::array::from_fn(|_| [1., 1., 1., 0.].repeat(w)),
            edge_gains: [vec![0.; w * 3], vec![0.; w * 3]],
        };
        // Two dark pixels and their correction factors from the same Studio frame.
        let (x, y) = (27, 132);
        let sample = (y * w + x) * 4;
        let input = [[14, 10, 10, 255], [5, 8, 13, 255]];
        let factors = [
            [0.98045474, 0.9999995, 0.9999995, 0.20406651],
            [1.0147446, 1.000001, 1.000001, 0.18686539],
        ];
        for eye in 0..2 {
            eyes[eye].pixels[sample..sample + 4].copy_from_slice(&input[eye]);
            eyes[eye].pixels[..4].copy_from_slice(&[100, 100, 100, 255]);
            gains.horizontal_factors[eye][4 * x..4 * x + 4].copy_from_slice(&factors[eye]);
            gains.vertical_alpha[eye][y] = [0.9990545, 0.99949646][eye];
            gains.edge_gains[eye][3 * x] = [4.477021e-6, 5.022825e-6][eye];
            gains.edge_gains[eye][0] = 0.1;
        }
        let check = |out: &[ImageBuffer; 2]| {
            assert_eq!(&out[0].pixels[..4], &[108, 108, 108, 255]);
            assert_eq!(&out[0].pixels[sample..sample + 4], &[13, 9, 9, 255]);
            assert_eq!(&out[1].pixels[sample..sample + 4], &[4, 7, 12, 255]);
        };
        check(&correct_optical_flow_compensation(
            &eyes[0].span(),
            &eyes[1].span(),
            &gains,
        )?);
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        check(
            &crate::metal_compensation::MetalCompensation::create(false, true)?
                .correct_optical_flow(&eyes[0].span(), &eyes[1].span(), &gains)?,
        );
        Ok(())
    }

    #[test]
    fn full_overlap_exports_both_studio_edge_caps() -> Result<()> {
        let optical = AiCompensationDriver::for_optical_flow(7680, 292, None)?;
        assert_eq!(optical.roi_height(), 292);
        let [left, right] = &optical.edge_caps;
        assert_eq!(left.len(), 146);
        assert!(left.iter().eq(right.iter().rev()));
        assert!((left[73] - 0.05303301).abs() < 1e-7);
        // AI samples the center of its larger stitched band.
        let ai = AiCompensationDriver::create(7680, 768, false, 0, None)?;
        assert_eq!(ai.roi_height(), 292);
        assert!(ai.edge_caps[0].is_empty());
        Ok(())
    }
}
