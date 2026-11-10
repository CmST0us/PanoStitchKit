// SPDX-License-Identifier: LicenseRef-Proprietary

//! 逐列光度补偿因子：柱面渲染按它逐列调整颜色。
//!
//! 这些表由**补偿求解**产生（属于配方），由 **provider** 消费（上传成查表纹理）。两边
//! 都不该认识对方。
//!
//! 表的形状是 width×1 的 float 行。Metal 与 GLES 都把它们打包成 RGBA32F 纹理，每个
//! 通道放一路——但**取值方式不同**：Metal 用线性采样器，GL ES 3.1 不保证 float32 纹理
//! 可线性过滤，所以 GLES 侧在着色器里用 texelFetch 手工复刻同一条插值规则。这个差别
//! 属于 provider，不属于契约。
//!
//! `ext_alpha_height == 0` 表示这一路不参与：provider 仍要建一张占位纹理，否则着色器
//! 的纹理绑定编号会错位。编号错位不会报错，只会让某个 stage 采到别人的表。

use pano_core::{Error, ErrorCode, Status, domain};

/// 一路的三通道因子。长度各为 `factor_width`。
#[derive(Clone, Copy, Debug, Default)]
pub struct ColumnFactors<'a> {
    /// 亮度。
    pub luma: &'a [f32],
    /// 红色度。
    pub chroma_red: &'a [f32],
    /// 蓝色度。
    pub chroma_blue: &'a [f32],
}

/// 两路的 alpha。长度各为对应的 alpha 宽度。
#[derive(Clone, Copy, Debug, Default)]
pub struct ColumnAlphas<'a> {
    /// camera 0 / master。
    pub master: &'a [f32],
    /// camera 1 / slave。
    pub slave: &'a [f32],
}

/// 一整组逐列补偿表。
#[derive(Clone, Copy, Debug, Default)]
pub struct ColumnCompensationView<'a> {
    /// 因子表宽度。
    pub factor_width: usize,
    /// alpha 表的高度，同时也是它的样本数。0 表示主 alpha 不参与。
    pub ext_alpha_height: i32,
    /// 边缘 alpha 的高度。0 表示整组边缘补偿都不参与。
    pub edge_ext_alpha_height: i32,
    /// master 因子。
    pub master: ColumnFactors<'a>,
    /// slave 因子。
    pub slave: ColumnFactors<'a>,
    /// 主 alpha。
    pub alphas: ColumnAlphas<'a>,
    /// 边缘 master 因子。
    pub edge_master: ColumnFactors<'a>,
    /// 边缘 slave 因子。
    pub edge_slave: ColumnFactors<'a>,
    /// 边缘 alpha。
    pub edge_alphas: ColumnAlphas<'a>,
    /// 两路的平均灰度。当前的柱面着色器**不使用**它，但 Metal provider 仍然上传——
    /// 绑定编号必须对齐。长度各为 `factor_width`；留空表示调用方不提供，provider 建
    /// 占位纹理。
    pub mean_gray: ColumnAlphas<'a>,
}

fn check_row(row: &[f32], expected: usize, what: &str) -> Status {
    if row.len() != expected {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidArgument,
            format!("逐列补偿表 {what} 的长度不符"),
        )
        .with("expected", expected)
        .with("actual", row.len()));
    }
    // 非有限值会以"某一列整体变黑或过曝"的形式出现，而不是报错。
    if row.iter().any(|value| !value.is_finite()) {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            format!("逐列补偿表 {what} 含非有限值"),
        ));
    }
    Ok(())
}

fn check_factors(factors: &ColumnFactors<'_>, expected: usize, what: &str) -> Status {
    check_row(factors.luma, expected, &format!("{what}.luma"))?;
    check_row(factors.chroma_red, expected, &format!("{what}.chromaRed"))?;
    check_row(factors.chroma_blue, expected, &format!("{what}.chromaBlue"))
}

fn positive_width(height: i32) -> usize {
    usize::try_from(height).unwrap_or(0).max(1)
}

impl ColumnCompensationView<'_> {
    /// 主 alpha 是否参与。
    #[must_use]
    pub fn has_alpha(&self) -> bool {
        self.ext_alpha_height != 0
    }

    /// 边缘补偿是否参与。
    #[must_use]
    pub fn has_edge(&self) -> bool {
        self.edge_ext_alpha_height != 0
    }

    /// 主 alpha 表的宽度；不参与时是占位纹理的 1。
    #[must_use]
    pub fn alpha_width(&self) -> usize {
        positive_width(self.ext_alpha_height)
    }

    /// 边缘 alpha 表的宽度；不参与时是占位纹理的 1。
    #[must_use]
    pub fn edge_alpha_width(&self) -> usize {
        positive_width(self.edge_ext_alpha_height)
    }

    /// 边缘因子表的宽度；边缘不参与时是占位纹理的 1。
    #[must_use]
    pub fn edge_factor_width(&self) -> usize {
        if self.has_edge() {
            self.factor_width
        } else {
            1
        }
    }

    /// 校验每张表的长度与取值。
    ///
    /// # Errors
    ///
    /// 长度不符返回 [`ErrorCode::InvalidArgument`]；含非有限值返回
    /// [`ErrorCode::InvalidFormat`]。
    pub fn validate(&self) -> Status {
        if self.factor_width == 0 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "逐列补偿的因子宽度为零",
            ));
        }
        if self.ext_alpha_height < 0 || self.edge_ext_alpha_height < 0 {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::InvalidArgument,
                "逐列补偿的 alpha 高度为负",
            ));
        }
        check_factors(&self.master, self.factor_width, "master")?;
        check_factors(&self.slave, self.factor_width, "slave")?;
        if self.has_alpha() {
            let width = self.alpha_width();
            check_row(self.alphas.master, width, "alpha.master")?;
            check_row(self.alphas.slave, width, "alpha.slave")?;
        }
        // mean_gray 是可选的：给了就得对，没给就当占位。
        if !self.mean_gray.master.is_empty() || !self.mean_gray.slave.is_empty() {
            check_row(self.mean_gray.master, self.factor_width, "meanGray.master")?;
            check_row(self.mean_gray.slave, self.factor_width, "meanGray.slave")?;
        }
        if self.has_edge() {
            check_factors(&self.edge_master, self.factor_width, "edgeMaster")?;
            check_factors(&self.edge_slave, self.factor_width, "edgeSlave")?;
            let width = self.edge_alpha_width();
            check_row(self.edge_alphas.master, width, "edgeAlpha.master")?;
            check_row(self.edge_alphas.slave, width, "edgeAlpha.slave")?;
        }
        Ok(())
    }
}
