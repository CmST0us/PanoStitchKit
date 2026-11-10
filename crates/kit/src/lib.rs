// SPDX-License-Identifier: LicenseRef-Proprietary

//! 公共用例层。
//!
//! 一条清晰的路径：[`Context`] → [`Asset`] + [`Composition`] → [`PreparedComposition`]
//! → [`PanoramaSession`]。每一步的失败都是可处理的返回值，成功构造的对象已经满足
//! 不变量，不存在"已构造但未初始化"的中间态。
//!
//! 不含着色器、码流解析与模型选择分支。

pub mod composition;
pub mod session;

pub use composition::{
    Composition, ErrorEnvelope, NumericalKind, NumericalPolicy, OutputIntent, Projection, RecipeId,
};
pub use session::{Asset, Context, FrameResult, PanoramaSession, PreparedComposition};
