// SPDX-License-Identifier: LicenseRef-Proprietary

//! 其他平台保留 SDK 接口，加载模型时报告此模式需要 Apple Silicon。

use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::{ImageBuffer, ImageSpan};

/// Studio 1.2.41 分层光流接缝处理器。
pub struct Phase3Stitcher(std::convert::Infallible);

impl Phase3Stitcher {
    /// 从资源根加载模型。
    ///
    /// # Errors
    ///
    /// 当前平台返回 Unsupported。
    pub fn open(_: &std::path::Path) -> Result<Self> {
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "Phase 3 需要 Apple Silicon",
        ))
    }
    /// 清空连续帧历史。
    pub fn reset(&mut self) {
        match self.0 {}
    }
    /// 取出最近一帧的两侧增益。
    pub fn take_transition(
        &mut self,
    ) -> Option<crate::column_compensation_build::ColumnCompensationStorage> {
        match self.0 {}
    }
    /// 融合上下接缝。
    ///
    /// # Errors
    ///
    /// 此平台无法创建处理器。
    pub fn stitch(&mut self, _: &ImageSpan<'_>, _: &ImageSpan<'_>, _: bool) -> Result<ImageBuffer> {
        match self.0 {}
    }
}
