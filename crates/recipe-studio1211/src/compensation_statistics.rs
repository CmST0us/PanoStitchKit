// SPDX-License-Identifier: LicenseRef-Proprietary

//! 补偿统计的采集接口：一帧不可变的归约结果，以及后端可替换的像素采集器。
//!
//! 像素采集属于后端工作；求解器与时域状态留在配方里。后端可以把自己的比较遮罩借给
//! 配方，但所有权与遮罩必须一起走，不能以一个未被钉住的原生句柄单独传递。

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use pano_core::Result;
use pano_provider_host::{
    ColorColumnGeometry, ColorStatistics, EdgeFrameInput, HalfRounding, HistogramStatistics,
    ImageSpan, collect_color_statistics, collect_edge_frame_input, collect_histogram_statistics,
};

/// 延迟的颜色统计采集。
///
/// 常驻后端要等 CPU 侧的边界求解给出几何后才采集颜色。回调自己持有它的 GPU 输入，因此
/// 不需要伪造一个 host 像素视图。
pub type CollectColorFn =
    Box<dyn Fn(&ColorColumnGeometry) -> Result<ColorStatistics> + Send + Sync>;

/// 后端借出的比较遮罩。实现者同时持有遮罩的所有权，借出的视图在它存活期间有效。
pub trait LentComparison: Send + Sync {
    /// 借出的比较遮罩视图。
    fn comparison(&self) -> ImageSpan<'_>;
}

/// 一帧不可变的归约结果。后端可以借出它的比较遮罩；所有权与遮罩一起走。
#[derive(Default)]
pub struct CompensationCollectedStatistics {
    /// 延迟的颜色统计采集；`None` 表示后端没有提供。
    pub collect_color: Option<CollectColorFn>,
    /// 直方图统计。
    pub histogram: HistogramStatistics,
    /// 边缘补偿的整帧输入。
    pub edge: EdgeFrameInput,
    /// 后端借出的比较遮罩（C++ 的 `comparisonView` 与持有它的 `owner`）。为 `None` 时
    /// 使用直方图统计自带的比较图。
    pub comparison_view: Option<Arc<dyn LentComparison>>,
    /// 其余需要与这一帧统计同生命周期的后端资源。
    pub owner: Option<Arc<dyn Any + Send + Sync>>,
}

impl CompensationCollectedStatistics {
    /// 比较遮罩：后端借出的优先，否则是直方图统计里的比较图。
    #[must_use]
    pub fn comparison(&self) -> ImageSpan<'_> {
        match &self.comparison_view {
            Some(lent) => lent.comparison(),
            None => self.histogram.comparison.span(),
        }
    }
}

impl fmt::Debug for CompensationCollectedStatistics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompensationCollectedStatistics")
            .field("collect_color", &self.collect_color.is_some())
            .field("histogram", &self.histogram)
            .field("edge", &self.edge)
            .field("comparison_view", &self.comparison_view.is_some())
            .field("owner", &self.owner.is_some())
            .finish()
    }
}

/// 像素采集器。默认实现就是 host provider 的可移植核；后端覆盖其中需要加速的部分。
pub trait CompensationPixelStatistics {
    /// 直方图统计。
    ///
    /// # Errors
    ///
    /// 返回采集核的错误。
    fn histogram(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        masked: f32,
        valid: f32,
    ) -> Result<HistogramStatistics> {
        collect_histogram_statistics(a, b, masked, valid, HalfRounding::Portable)
    }

    /// 颜色统计。
    ///
    /// # Errors
    ///
    /// 返回采集核的错误。
    fn color(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        mask: &ImageSpan<'_>,
        geometry: &ColorColumnGeometry,
    ) -> Result<ColorStatistics> {
        collect_color_statistics(a, b, mask, geometry, HalfRounding::Portable)
    }

    /// 边缘补偿的整帧输入。
    ///
    /// # Errors
    ///
    /// 返回采集核的错误。
    fn edge(
        &mut self,
        a: &ImageSpan<'_>,
        b: &ImageSpan<'_>,
        threshold: f32,
    ) -> Result<EdgeFrameInput> {
        collect_edge_frame_input(a, b, threshold, HalfRounding::Portable)
    }
}

/// 全部使用默认（host provider）实现的采集器。
#[derive(Clone, Copy, Debug, Default)]
pub struct HostCompensationPixelStatistics;

impl CompensationPixelStatistics for HostCompensationPixelStatistics {}
