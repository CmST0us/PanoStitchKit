// SPDX-License-Identifier: LicenseRef-Proprietary

//! 成像意图是不可变的值。
//!
//! 运行时可以在合法候选中优化，但不得偷偷改变 [`Composition`] 声明的功能、输出与数值
//! 要求：Main10 不会因为编码器不支持就变成 8-bit，高精度不会因为缺模型就退回普通配方。
//! 策略只选择实现，不放宽约束。

use core::fmt;

use pano_contracts::ImageDescriptor;
use pano_core::{Error, ErrorCode, Status, domain};
use pano_runtime::ExecutionPolicy;

/// 配方标识与版本。数值复刻属于版本化配方，不是全局开关。
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct RecipeId {
    /// 名字。
    pub name: String,
    /// 主版本。
    pub major: u32,
    /// 次版本。
    pub minor: u32,
}

impl RecipeId {
    /// 名字非空。
    #[must_use]
    pub fn valid(&self) -> bool {
        !self.name.is_empty()
    }

    /// 形如 `studio1211 v1.2`。
    #[must_use]
    pub fn describe(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for RecipeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} v{}.{}", self.name, self.major, self.minor)
    }
}

/// 输出投影。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Projection {
    /// 等距柱状投影。
    #[default]
    Equirectangular,
    /// 取景平面/虚拟相机投影（DirectReframe）。
    Reframe,
}

/// 输出意图。尺寸与颜色是硬约束。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutputIntent {
    /// 投影。
    pub projection: Projection,
    /// 宽。
    pub width: u32,
    /// 高。
    pub height: u32,
    /// 输出格式。
    pub format: ImageDescriptor,
}

impl OutputIntent {
    /// 尺寸非零、格式合法且与意图尺寸一致。
    #[must_use]
    pub fn valid(&self) -> bool {
        if self.width == 0 || self.height == 0 {
            return false;
        }
        if !self.format.valid() {
            return false;
        }
        // 输出格式的尺寸必须与意图一致：让两者悄悄不同，成片会是裁剪或拉伸的。
        self.format.width == self.width && self.format.height == self.height
    }
}

/// `BoundedError` 的上界。
///
/// 阈值来自实测：单次调用最多差 1 ulp，而四个模块复合之后跨平台逐字比过的输出最大差
/// 4 ulp、不同样本比例 0.483%。`Composition` 承诺的是整条链，所以默认上界取后者：
/// **单样本 4 ulp、不同样本比例 0.5%**。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorEnvelope {
    /// 单个样本允许差几个最后一位。
    pub max_units_in_last_place: u32,
    /// 允许有多大比例的样本出现差异。0.005 = 0.5%。**两个都要。**
    pub max_differing_fraction: f64,
}

impl Default for ErrorEnvelope {
    fn default() -> Self {
        Self {
            max_units_in_last_place: 4,
            max_differing_fraction: 0.005,
        }
    }
}

impl ErrorEnvelope {
    /// ulp 非零，比例在 (0, 1]。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.max_units_in_last_place != 0
            && self.max_differing_fraction > 0.0
            && self.max_differing_fraction <= 1.0
    }
}

/// 数值承诺的种类。三者是不同的承诺，不能用一个"高质量"枚举代替。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum NumericalKind {
    /// 固定算法版本、模型与资源摘要，在已验证环境中逐位复现。
    Reference,
    /// 在**给定指标**下的有界误差。必须带上界，否则它比 `Native` 更糟。
    BoundedError,
    /// 平台原生计算，不承诺跨平台逐位一致。
    #[default]
    Native,
}

/// 数值承诺。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NumericalPolicy {
    /// 种类。
    pub kind: NumericalKind,
    /// `Reference` 时必填：它标识一组已验证的配置，而不是"尽量准"。
    pub reference_profile: String,
    /// `BoundedError` 时必填。
    pub envelope: Option<ErrorEnvelope>,
}

impl NumericalPolicy {
    /// 各种类的必填项齐全；`Native` 两样都不该带。
    #[must_use]
    pub fn valid(&self) -> bool {
        match self.kind {
            NumericalKind::Reference => !self.reference_profile.is_empty(),
            NumericalKind::BoundedError => self.envelope.is_some_and(|envelope| envelope.valid()),
            // native 两样都不该带：带了说明调用方以为它有承诺。
            NumericalKind::Native => self.reference_profile.is_empty() && self.envelope.is_none(),
        }
    }
}

/// 完整的成像意图。不可变、可序列化，不含设备指针、模型实例或活动任务。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Composition {
    /// 配方。
    pub recipe: RecipeId,
    /// 输出意图。
    pub output: OutputIntent,
    /// 数值承诺。
    pub numerics: NumericalPolicy,
    /// 执行策略。
    pub execution: ExecutionPolicy,
}

impl Composition {
    /// 校验配方、输出与数值承诺。
    ///
    /// # Errors
    ///
    /// 任一项不完整时返回 [`ErrorCode::InvalidArgument`]。
    pub fn validate(&self) -> Status {
        if !self.recipe.valid() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "Composition 缺少配方标识",
            ));
        }
        if !self.output.valid() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "输出意图不完整或与格式尺寸不一致",
            ));
        }
        if !self.numerics.valid() {
            return Err(Error::new(
                domain::KIT,
                ErrorCode::InvalidArgument,
                "reference 数值策略必须指定已验证的 profile",
            ));
        }
        Ok(())
    }
}
