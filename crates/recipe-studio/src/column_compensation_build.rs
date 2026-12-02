// SPDX-License-Identifier: LicenseRef-Proprietary

//! 一帧补偿的最后一步：把求解结果摆成 `ColumnCompensationView`，以及把"构造 → 分析 →
//! 摆成 view"串起来的逐帧驱动（C++ `column_compensation_build.cpp`，声明在
//! `compensation_pipeline.hpp`；公开项在 [`crate::compensation_pipeline`] 中重新导出）。
//!
//! **单独一个模块是为了浮点收缩。** 旧实现的 `buildRenderFrame` 顶上写着
//! `#pragma clang fp contract(off)`，而它里面唯一的浮点运算就是 alpha 帽长度的
//! `ceil((extent - 1) * height)`。那条算式可以被重组成 `fma(extent, h, -h)`，重组后在某些
//! extent 上 ceil 的结果差一——那会让 alpha 表整体长一格或短一格，表现是接缝一侧的补偿
//! 淡入错位一行，不是一个错误。C++ 把这一份单独关掉收缩；Rust 不做隐式收缩，这里逐位
//! 一致。
//!
//! 映射本身没有运算，但它正是这条链上最容易错的一环：求解结果的六个平面是「左 Y/Cr/Cb，
//! 右 Y/Cr/Cb」，而边缘补偿那条路的六个平面是「左 Y、右 Y、左 Cr、右 Cr、左 Cb、右 Cb」——
//! 两种顺序都存在，接错不报错。
//!
//! ## AI 与传统光流的边缘表
//!
//! 参考实现 `ai_compensateWarpedSeams 0x4ed98..0x4ed9c` 把 load 出来的 s0 当 d0 存，高 32
//! 位清掉了 Stitcher +0x14c，于是那个 getter **省略全部 edge key**。所以
//! AI 的边缘表用 1 宽占位。传统光流另外交出两眼的边缘因子和 alpha。

use pano_contracts::column_compensation::{ColumnAlphas, ColumnCompensationView, ColumnFactors};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::ImageSpan;

use crate::compensation_alpha::{
    CompensationAlphaLayout, CompensationAlphaOptions, create_compensation_alpha_layout,
};
use crate::compensation_pipeline::{
    CompensationImageOptions, CompensationImageState, analyze_compensation_images,
    initialize_compensation,
};
use crate::compensation_postprocess::CompensationSmoothedColumns;
use crate::compensation_statistics::{CompensationCollectedStatistics, CompensationPixelStatistics};
use crate::compensation_validation::cpp_max;

fn shape_error(what: &str) -> Error {
    Error::new(domain::RUNTIME, ErrorCode::InvalidArgument, what)
}

/// `ColumnCompensationView` 全是切片，底下的数组要有人持有。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ColumnCompensationStorage {
    /// 因子表宽度。
    pub factor_width: usize,
    /// alpha 帽的长度。
    pub ext_alpha_height: i32,
    /// **左 Y/Cr/Cb，然后右 Y/Cr/Cb**，与 [`CompensationSmoothedColumns::gains`] 同序。
    pub factors: [Vec<f32>; 6],
    /// 两路的逐列灰度。柱面着色器不读它，但它占一张表的编号。
    pub gray: [Vec<f32>; 2],
    /// 两路的 alpha 帽。长度即 `ext_alpha_height`。
    pub alphas: [Vec<f32>; 2],
    /// 传统光流的边缘六平面，按左 Y、右 Y、左 Cr、右 Cr、左 Cb、右 Cb 排列。
    pub edge_gains: [Vec<f32>; 6],
    /// 接缝以外逐行衰减的边缘权重；AI 模式为空。
    pub edge_alphas: [Vec<f32>; 2],
}

impl ColumnCompensationStorage {
    /// 指向本存储的逐列补偿视图。
    #[must_use]
    pub fn view(&self) -> ColumnCompensationView<'_> {
        let factors = |offset: usize| ColumnFactors {
            luma: &self.factors[offset],
            chroma_red: &self.factors[offset + 1],
            chroma_blue: &self.factors[offset + 2],
        };
        let edge = |eye: usize| ColumnFactors {
            luma: &self.edge_gains[eye],
            chroma_red: &self.edge_gains[2 + eye],
            chroma_blue: &self.edge_gains[4 + eye],
        };
        ColumnCompensationView {
            factor_width: self.factor_width,
            ext_alpha_height: self.ext_alpha_height,
            edge_ext_alpha_height: self.edge_alphas[0].len() as i32,
            edge_master: edge(0),
            edge_slave: edge(1),
            edge_alphas: ColumnAlphas {
                master: &self.edge_alphas[0],
                slave: &self.edge_alphas[1],
            },
            master: factors(0),
            slave: factors(3),
            alphas: ColumnAlphas {
                master: &self.alphas[0],
                slave: &self.alphas[1],
            },
            mean_gray: ColumnAlphas {
                master: &self.gray[0],
                slave: &self.gray[1],
            },
        }
    }
}

/// 把求解结果摆成逐列补偿表。
///
/// `columns` 来自 `CompensationSolvedFrame::output.columns`；`alpha` 来自
/// [`create_compensation_alpha_layout`]。
///
/// `ext_alpha_height` 由 `ceil(max(0, (extent_scale - 1) * alpha_source_height))` 算出，并与
/// `alpha.caps` 的实际长度**对照**。旧实现特意让这两条算式分开走（getter 用减法再乘，
/// initMask 用融合的 cap 尺寸），长度不一致时拒绝而不是取其中一个——两个来源分叉时，取
/// 哪一个都会让 alpha 在接缝一侧错位一整段。
///
/// # Errors
///
/// 平面长度与因子宽度不符返回 [`ErrorCode::InvalidArgument`]；alpha 帽长度与 extent
/// 推出的长度不一致返回 [`ErrorCode::InvalidFormat`]；视图契约校验失败时返回它的错误。
pub fn build_column_compensation(
    columns: &CompensationSmoothedColumns,
    alpha: &CompensationAlphaLayout,
    factor_width: usize,
    alpha_source_height: usize,
    extent_scale: f32,
) -> Result<ColumnCompensationStorage> {
    if factor_width == 0 {
        return Err(shape_error("逐列补偿的因子宽度为零"));
    }
    for (plane, values) in columns.gains.iter().enumerate() {
        if values.len() != factor_width {
            return Err(shape_error("逐列补偿的因子平面长度与因子宽度不符")
                .with("plane", plane)
                .with("expected", factor_width)
                .with("actual", values.len()));
        }
    }
    for (eye, values) in columns.gray.iter().enumerate() {
        if values.len() != factor_width {
            return Err(shape_error("逐列灰度的长度与因子宽度不符")
                .with("eye", eye)
                .with("expected", factor_width)
                .with("actual", values.len()));
        }
    }

    // 旧实现的算式，一字不改：减法与乘法分开，然后 ceil，再夹到非负。
    let extra_scale = extent_scale - 1.0;
    let extra = cpp_max(0.0, (extra_scale * alpha_source_height as f32).ceil()) as usize;
    if alpha.caps[0].len() != extra || alpha.caps[1].len() != extra {
        // 两个来源分叉。取哪一个都会让 alpha 在接缝一侧错位一整段，所以拒绝。
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidFormat,
            "alpha 帽长度与 extent 推出的长度不一致",
        )
        .with("expected", extra)
        .with("caps0", alpha.caps[0].len())
        .with("caps1", alpha.caps[1].len()));
    }

    let storage = ColumnCompensationStorage {
        factor_width,
        ext_alpha_height: extra as i32,
        factors: columns.gains.clone(),
        gray: columns.gray.clone(),
        alphas: alpha.caps.clone(),
        ..Default::default()
    };
    // 组装完就过一遍契约：长度、有限性都在那里查。这里再查一遍等于两份说法。
    storage.view().validate()?;
    Ok(storage)
}

/// 一帧推进的**两个**产物。
///
/// 它们来自**同一次求解**，不是两条路各算一遍：CPST 那七张表用的是平面导出
/// （`storage.factors`，左 Y/Cr/Cb 然后右 Y/Cr/Cb），而 AI 融合那一路用的是交错的逐列
/// 增益（每列 Y/Cr/Cb/灰度）。参考实现里这两份都取自 `CompensationSolvedFrame::output.columns`，
/// 各自喂不同的消费者——分两次分析会让两份增益来自两份历史，而那不会报错，只会让接缝
/// 与柱面的补偿量差一帧。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompensationAdvancedFrame {
    /// 七张表的存储。
    pub storage: ColumnCompensationStorage,
    /// 交错的逐列增益，左、右各一份，长度 `render_width * 4`。对应
    /// `CompensationColumnGains::render[0..1]`，也就是 host provider
    /// `AiCompensation::horizontal_factors`。
    pub render_factors: [Vec<f32>; 2],
}

/// 先提供本帧 DSP 增益，待边缘分析也成功后再同时推进历史。
pub(crate) struct PendingCompensationFrame {
    pub frame: CompensationAdvancedFrame,
    pub dsp_factors: [Vec<f32>; 2],
    pub next_state: CompensationImageState,
}

/// 一条片段的逐帧补偿驱动。
///
/// 把"构造 → 分析 → 摆成 view"三步串成一条有状态的驱动：这一层只有顺序与**跨帧状态**
/// （块均值的历史、归一化直方图、上一帧的增益、首帧标志），而算法都在别处。
///
/// 三件不报错就发现不了的事：
///
/// 1. **状态整份换出去，失败时原封不动。** [`analyze_compensation_images`] 本来就不改
///    调用方的 state（它在结果里给出新的一份）；这里守住"摆 view 也成功了才换"。
/// 2. **首帧标志跟着那一份状态一起换。** 它由 [`analyze_compensation_images`] 在返回的
///    状态里落下，驱动只负责"整帧成功了才把那一份换进来"——半帧成功换进去会让第二帧
///    拿一份没有历史的滤波结果，而时域滤波第二帧才生效。
/// 3. **alpha 布局是片段级的**，只建一次。每帧重建不会报错，只是白算——而它里面有 `pow`
///    与双向指数平滑。
#[derive(Clone, Debug)]
pub struct CompensationFrameDriver {
    dsp_width: usize,
    dsp_height: usize,
    state: CompensationImageState,
    options: CompensationImageOptions,
    alpha: CompensationAlphaLayout,
    initial_state: CompensationImageState,
    render_width: usize,
    alpha_height: usize,
    frames: usize,
}

impl CompensationFrameDriver {
    /// 建一台驱动。
    ///
    /// `render_width` / `render_height` 与 `extent_height` 的含义见
    /// [`initialize_compensation`]。它们决定 DSP 几何与 extent，而 extent 必须大于 1。
    ///
    /// `include_dsp` 对应参考实现里 AI 那条路显式置上的 `include_dsp`
    /// （`DjiAiCompensationAnalyzer::initialize`：`options.include_dsp=true`）。它现在改不了
    /// 任何被消费的东西：`extend_gains` 与 `smooth_column_gains` 里它只决定要不要填、要不要
    /// 滤 `columns.dsp` 那四个缓冲，而平面导出、灰度与 `columns.render` 都不读它们。仍然
    /// 照参考实现置上：哪天有人要用 DSP 那份列增益，它得是算过的，而不是空的。
    ///
    /// # Errors
    ///
    /// 返回 [`initialize_compensation`] 与 alpha 布局构造的错误。
    pub fn create(
        render_width: usize,
        render_height: usize,
        extent_height: usize,
        include_dsp: bool,
    ) -> Result<Self> {
        let mut initialization =
            initialize_compensation(render_width, render_height, extent_height)?;
        // AI 那条路显式置上它。置在这里而不是让调用方自己去改 `options()`：那个 getter
        // 是只读的，而"分析用哪份选项"必须只有一个来源。
        initialization.options.include_dsp = include_dsp;
        // **alpha 布局是片段级的。** 高度用的是 `extent_height` 非零时的那一个：
        // `initialize_compensation` 的说明写着「给了非零值只改 extent，**不改 DSP 几何**」，
        // 而 alpha 帽的长度是按 extent 与**这个**高度算的。
        let alpha_height = if extent_height != 0 {
            extent_height
        } else {
            render_height
        };
        let alpha_options = CompensationAlphaOptions {
            height: alpha_height,
            extent_scale: initialization.options.extent,
            ..CompensationAlphaOptions::default()
        };
        let alpha = create_compensation_alpha_layout(&alpha_options)?;
        Ok(Self {
            dsp_width: initialization.dsp_width,
            dsp_height: initialization.dsp_height,
            state: initialization.state.clone(),
            options: initialization.options,
            alpha,
            initial_state: initialization.state,
            render_width,
            alpha_height,
            frames: 0,
        })
    }

    /// 推进一帧。输入是**已经准备好的 DSP 统计图**，不是原始鱼眼。
    ///
    /// 返回的 storage 自己持有底下的数组；`view()` 出来的切片指向它。
    ///
    /// # Errors
    ///
    /// 返回分析与摆表的错误；失败时驱动的状态不变。
    pub fn advance(
        &mut self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        statistics: Option<&mut dyn CompensationPixelStatistics>,
        collected: Option<&CompensationCollectedStatistics>,
    ) -> Result<CompensationAdvancedFrame> {
        let pending = self.prepare_frame(first, second, statistics, collected)?;
        self.commit(pending.next_state);
        Ok(pending.frame)
    }

    pub(crate) fn prepare_frame(
        &self,
        first: &ImageSpan<'_>,
        second: &ImageSpan<'_>,
        statistics: Option<&mut dyn CompensationPixelStatistics>,
        collected: Option<&CompensationCollectedStatistics>,
    ) -> Result<PendingCompensationFrame> {
        let analyzed = analyze_compensation_images(
            first,
            second,
            &self.state,
            &self.options,
            statistics,
            collected,
        )?;
        let storage = build_column_compensation(
            &analyzed.frame.output.columns,
            &self.alpha,
            self.render_width,
            self.alpha_height,
            self.options.extent,
        )?;
        // 两步都成了才换状态。
        //
        // 这个顺序目前可证等价于先换再摆：摆表的失败路径要么来自平面长度（分析按
        // render_width 出的，恒一致），要么来自 alpha 帽长度（片段级的那一份，恒一致）。
        // 留着这个顺序不是多余的仪式：哪天在摆 view 之后再加一步，它立刻就是载重的。
        //
        // 首帧标志**不在这里落**——分析返回的那一份里它已经是 false 了。
        let [first_factors, second_factors, _, _] = analyzed.frame.output.columns.columns.render;
        // 取的是 `render[0..1]`——`render[2..3]` 是给双向滤波用的副本，不是另一只眼。
        let frame = CompensationAdvancedFrame {
            storage,
            render_factors: [first_factors, second_factors],
        };
        let [left_dsp, right_dsp, _, _] = analyzed.frame.output.columns.columns.dsp;
        Ok(PendingCompensationFrame {
            frame,
            dsp_factors: [left_dsp, right_dsp],
            next_state: analyzed.state,
        })
    }

    pub(crate) fn commit(&mut self, next: CompensationImageState) {
        self.state = next;
        self.frames += 1;
    }

    /// 等价于重建一个分析器：清掉历史与首帧标志。
    pub fn reset(&mut self) {
        self.state.clone_from(&self.initial_state);
        self.frames = 0;
    }

    /// 已成功推进的帧数。
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames
    }

    /// DSP 网格宽。这台驱动的输入**必须**是这个网格上的统计条带；暴露出来是为了让
    /// "两条分析看的是同一张网格"这件事可以被核对。
    #[must_use]
    pub fn dsp_width(&self) -> usize {
        self.dsp_width
    }

    /// DSP 网格高。
    #[must_use]
    pub fn dsp_height(&self) -> usize {
        self.dsp_height
    }

    /// 分析配置。
    #[must_use]
    pub fn options(&self) -> &CompensationImageOptions {
        &self.options
    }

    /// 片段级的 alpha 布局。诊断与对照用。
    #[must_use]
    pub fn alpha(&self) -> &CompensationAlphaLayout {
        &self.alpha
    }
}
