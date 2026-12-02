// SPDX-License-Identifier: LicenseRef-Proprietary

//! AI 路径上无状态的图像处理接口。
//!
//! 时序估计与补偿留在配方里；这里只抽出"准备模型输入、重采样运动图、按光流 warp、补偿
//! 融合"这几步纯图像工作，让 GPU 后端可以整体替换它们。默认实现（[`AiImageProcessing`]
//! 的缺省方法）直接调用宿主算法。
//!
//! warp 结果以 [`AiWarpedViews`] 借出：两张视图的存储由一个共享的持有者保活。持有者
//! 释放之前，后端不能复用那块 scratch——GPU 后端在持有者的 `Drop` 里撤销"视图仍存活"
//! 的标记，与 C++ 的 `shared_ptr<void>` 删除器语义一致。

use std::sync::Arc;

use pano_core::Result;
use pano_provider_host::seam_blend::{
    WarpedMaskBoundaries, blend_compensated_seam, studio_compensated_seam_blend,
};
use pano_provider_host::{AiCompensation, CompensationDevice, ImageBuffer, ImageSpan};

use crate::ai_flow::{AiFlowResult, AiPreparedModelInputs};
use crate::optical_flow::FlowWarpedPair;

/// 借出 warp 后两张视图的存储。
///
/// 实现者在自身存活期间保证两张视图有效；它被释放时才允许后端复用存储。
pub trait AiWarpedStorage: Send + Sync {
    /// 上方视图。
    fn upper(&self) -> ImageSpan<'_>;
    /// 下方视图。
    fn lower(&self) -> ImageSpan<'_>;
}

impl AiWarpedStorage for FlowWarpedPair {
    fn upper(&self) -> ImageSpan<'_> {
        self.upper.span()
    }

    fn lower(&self) -> ImageSpan<'_> {
        self.lower.span()
    }
}

/// warp 后的两张视图及其共享持有者。
///
/// 持有者保活存储，并在两张视图都释放之前阻止 scratch 被复用。克隆只增加引用计数。
#[derive(Clone)]
pub struct AiWarpedViews {
    owner: Arc<dyn AiWarpedStorage>,
}

impl AiWarpedViews {
    /// 用一个持有者构造。
    #[must_use]
    pub fn new(owner: Arc<dyn AiWarpedStorage>) -> Self {
        Self { owner }
    }

    /// 上方视图。
    #[must_use]
    pub fn upper(&self) -> ImageSpan<'_> {
        self.owner.upper()
    }

    /// 下方视图。
    #[must_use]
    pub fn lower(&self) -> ImageSpan<'_> {
        self.owner.lower()
    }
}

impl core::fmt::Debug for AiWarpedViews {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("AiWarpedViews")
            .field("upper", &self.upper())
            .field("lower", &self.lower())
            .finish()
    }
}

/// 把一对拥有存储的 warp 结果包成共享持有的视图。
///
/// # Errors
///
/// 原样传递 `value` 中的错误。
pub fn owned_ai_warped_views(value: Result<FlowWarpedPair>) -> Result<AiWarpedViews> {
    let owner: Arc<dyn AiWarpedStorage> = Arc::new(value?);
    Ok(AiWarpedViews::new(owner))
}

/// 无状态的图像工作；时序估计与补偿留在配方里。
///
/// 实现可能在多个持有者之间共享（C++ 的 `shared_ptr<AiImageProcessing>`），因此方法收
/// `&self`，需要可变状态的后端自行加锁。
pub trait AiImageProcessing: Send + Sync {
    /// Whether warp and compensated blend can operate directly on BGRA8 seam inputs,
    /// preserving their channel order throughout both operations.
    fn supports_bgra_composition(&self) -> bool {
        false
    }

    /// 准备模型输入。
    ///
    /// # Errors
    ///
    /// 输入非法或后端失败时返回错误。
    fn prepare(
        &self,
        first: ImageSpan<'_>,
        second: ImageSpan<'_>,
        filter_edges: bool,
    ) -> Result<AiPreparedModelInputs>;

    /// 把模型输入重采样为 `width`×`height` 的运动图。
    ///
    /// # Errors
    ///
    /// 输入或尺寸非法、后端失败时返回错误。
    fn motion(
        &self,
        model_input: ImageSpan<'_>,
        width: usize,
        height: usize,
    ) -> Result<ImageBuffer>;

    /// 从两眼有效覆盖区计算每列允许的垂直位移。
    ///
    /// # Errors
    ///
    /// 输入几何或像素格式无效、后端计算失败时返回错误。
    fn warp_thresholds(&self, first: &ImageSpan<'_>, second: &ImageSpan<'_>) -> Result<Vec<f32>> {
        crate::ai_flow::calculate_ai_flow_thresholds(first, second)
    }

    /// 按光流结果 warp 两路。
    ///
    /// # Errors
    ///
    /// 输入与光流不一致或后端失败时返回错误。
    fn warp(
        &self,
        first: ImageSpan<'_>,
        second: ImageSpan<'_>,
        flow: &AiFlowResult,
    ) -> Result<FlowWarpedPair>;

    /// 按光流结果 warp 两路，结果以共享持有的视图借出。
    ///
    /// 缺省实现把 [`AiImageProcessing::warp`] 的结果包起来；常驻显存的后端可以直接借出
    /// 自己的存储，省掉一次回读。
    ///
    /// # Errors
    ///
    /// 同 [`AiImageProcessing::warp`]。
    fn warp_views(
        &self,
        first: ImageSpan<'_>,
        second: ImageSpan<'_>,
        flow: &AiFlowResult,
    ) -> Result<AiWarpedViews> {
        owned_ai_warped_views(self.warp(first, second, flow))
    }

    /// 先做光度补偿再沿接缝融合。缺省实现是宿主算法，配置为 studio 的补偿融合。
    ///
    /// # Errors
    ///
    /// 输入、边界、接缝或补偿参数不一致时返回错误。
    fn blend(
        &self,
        first: ImageSpan<'_>,
        second: ImageSpan<'_>,
        boundaries: &WarpedMaskBoundaries,
        seam: &[i32],
        gains: &AiCompensation,
        device: CompensationDevice,
    ) -> Result<ImageBuffer> {
        blend_compensated_seam(
            &first,
            &second,
            boundaries,
            seam,
            gains,
            device,
            studio_compensated_seam_blend(),
        )
    }
}
