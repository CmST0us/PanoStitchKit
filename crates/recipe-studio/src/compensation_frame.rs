// SPDX-License-Identifier: LicenseRef-Proprietary

//! 一帧补偿的完整求解（C++ `compensation_frame.cpp`，声明在 `compensation_postprocess.hpp`）。
//!
//! 单独成文件是因为它不在关闭浮点收缩的那一组里：这里只有编排，没有浮点运算。
//! 公开入口在 [`crate::compensation_postprocess`] 中重新导出。

use pano_core::profile::ProfileScope;
use pano_core::{Error, ErrorCode, Result, domain};

use crate::compensation_gains::{
    CompensationAreas, CompensationBlocks, CompensationColorStatistics,
    CompensationGainFactorOptions, CompensationGainOptions, CompensationGrayStatistics,
    adjust_gain_factors, calculate_gains,
};
use crate::compensation_histogram::CompensationHistogramSummary;
use crate::compensation_postprocess::{
    CompensationHistory, CompensationSolvedFrame, CompensationTemporalOptions, postprocess_gains,
    refresh_history,
};

/// 一帧补偿的完整求解。
///
/// 顺序固定：求解权重 → 求解增益 → 后处理 → 刷新历史。历史刷新在最后，且只在前三步全部
/// 成功之后。调用方的输入都不被修改，刷新后的历史、灰度统计与直方图归约随结果给出。
///
/// # Errors
///
/// 统计宽度不一致或任一步骤的输入非法返回 [`ErrorCode::InvalidArgument`]。
#[expect(
    clippy::too_many_arguments,
    reason = "逐项对应 C++ 的 solveCompensationFrame 参数表"
)]
pub fn solve_compensation_frame(
    color: &CompensationColorStatistics,
    gray: &CompensationGrayStatistics,
    blocks: &CompensationBlocks,
    areas: &CompensationAreas,
    history: &CompensationHistory,
    summary: &CompensationHistogramSummary,
    render_width: usize,
    include_dsp: bool,
    extent: f32,
    first_frame: bool,
) -> Result<CompensationSolvedFrame> {
    let _profile = ProfileScope::new("cpu.solveCompensationFrame");
    if summary.gray[0].len() * 4 != color.counts.len() {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            "Compensation statistics widths differ",
        ));
    }
    let factors = adjust_gain_factors(gray, areas, &CompensationGainFactorOptions::default())?;
    let gains = calculate_gains(
        color,
        gray,
        blocks,
        areas,
        &factors,
        &history.gains,
        &CompensationGainOptions::default(),
    )?;
    let temporal = CompensationTemporalOptions {
        first_frame,
        y_scale: 0.7,
        chroma_scale: 0.4,
    };
    let output = postprocess_gains(
        &gains,
        gray,
        blocks,
        areas,
        history,
        &summary.gray,
        render_width,
        include_dsp,
        extent,
        &temporal,
    )?;
    let mut result = CompensationSolvedFrame {
        factors,
        output,
        history: history.clone(),
        gray: gray.clone(),
        summary: summary.clone(),
    };
    result.gray.means.clone_from(&result.output.means);
    refresh_history(
        &result.output.gains,
        &mut result.gray,
        &mut result.summary,
        &mut result.history,
        first_frame,
    )?;
    Ok(result)
}
