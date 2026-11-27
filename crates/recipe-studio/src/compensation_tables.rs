// SPDX-License-Identifier: LicenseRef-Proprietary

//! `cylinder_cpst` 的七张逐列补偿表：**槽位顺序**与**打包格式**的唯一一份定义。
//!
//! 为什么要单独一个文件：这七张表在四个地方被按下标取用——host 适配把它们拆回二十行、
//! Metal 适配把它们绑成十个纹理编号、GLES 适配同样、两个用例各自造一套测试数据。顺序错
//! 一格**不会报错**，只会让补偿加到别的通道上。这不是假想的风险：GLES 适配第一版把
//! `mean_gray` 绑成了 `edgeFactor00`、把 `edgeAlpha` 整个丢掉，板子上表现为 32768 个半字里
//! 7166 个不同（边缘补偿那一片），只有把参考图逐半字比出来才看得见。
//!
//! 所以这里既给槽位枚举，也给打包实现。上传属于 provider（要 pool 与 access），这一层
//! 只负责"哪一张、多宽、几个通道、字节怎么排"。
//!
//! ## 十个图输入里的位置
//!
//! `cylinder_cpst` 的图输入是 slave、master、seam，然后才是这七张表，所以表 i 的图输入
//! 下标是 `3 + i`。[`cylinder_cpst_image_index`] 是这句话的唯一出处。
//!
//! ## 不参与的那几张仍然要建
//!
//! `ext_alpha_height == 0` / `edge_ext_alpha_height == 0` 表示那一路不参与，但纹理还得
//! 建成 1 宽的占位——少一张会让后面每一张的绑定编号错位，而错位不报错。`mean_gray` 更
//! 特殊：两个着色器都不读它（Metal 里明确 `(void)mean_gray;`），它纯粹是为了占住编号
//! 而存在。

use pano_contracts::{ChannelOrder, ColumnCompensationView, ImageDescriptor, Rect, SampleType};
use pano_core::{Error, ErrorCode, Result, Status, domain};

/// 七张表的槽位。**数值就是顺序**，不要重排。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CompensationTableSlot {
    /// master 的 y / cr / cb。
    Factor00 = 0,
    /// slave 的 y / cr / cb。
    Factor01 = 1,
    /// 两路的主 alpha。
    Alpha = 2,
    /// 两路的平均灰度；着色器不读，只占编号。
    MeanGray = 3,
    /// master 的边缘 y / cr / cb。
    EdgeFactor00 = 4,
    /// slave 的边缘 y / cr / cb。
    EdgeFactor01 = 5,
    /// 两路的边缘 alpha。
    EdgeAlpha = 6,
}

impl CompensationTableSlot {
    /// 按顺序排列的全部槽位。
    pub const ALL: [Self; COMPENSATION_TABLE_COUNT] = [
        Self::Factor00,
        Self::Factor01,
        Self::Alpha,
        Self::MeanGray,
        Self::EdgeFactor00,
        Self::EdgeFactor01,
        Self::EdgeAlpha,
    ];
}

/// 表的张数。
pub const COMPENSATION_TABLE_COUNT: usize = 7;

/// 七张表之前的那三张图（slave、master、seam）。
pub const CYLINDER_CPST_FIRST_TABLE_INPUT: u32 = 3;

/// 某一张表在 `cylinder_cpst` 十个图输入里的下标。
#[must_use]
pub const fn cylinder_cpst_image_index(slot: CompensationTableSlot) -> u32 {
    CYLINDER_CPST_FIRST_TABLE_INPUT + slot as u32
}

/// 某一张表占几个通道。**只看槽位，不看内容**：三通道因子占 4 个通道（第四个不用），
/// 两路 alpha 占 2 个。适配层验收输入描述符时用的就是这一份。
#[must_use]
pub const fn compensation_table_channels(slot: CompensationTableSlot) -> u32 {
    match slot {
        CompensationTableSlot::Factor00
        | CompensationTableSlot::Factor01
        | CompensationTableSlot::EdgeFactor00
        | CompensationTableSlot::EdgeFactor01 => 4,
        CompensationTableSlot::Alpha
        | CompensationTableSlot::MeanGray
        | CompensationTableSlot::EdgeAlpha => 2,
    }
}

/// 某一张表的名字。诊断与缓存槽名用。
#[must_use]
pub const fn compensation_table_name(slot: CompensationTableSlot) -> &'static str {
    match slot {
        CompensationTableSlot::Factor00 => "factor00",
        CompensationTableSlot::Factor01 => "factor01",
        CompensationTableSlot::Alpha => "alpha",
        CompensationTableSlot::MeanGray => "mean_gray",
        CompensationTableSlot::EdgeFactor00 => "edge_factor00",
        CompensationTableSlot::EdgeFactor01 => "edge_factor01",
        CompensationTableSlot::EdgeAlpha => "edge_alpha",
    }
}

/// 一张表的形状。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompensationTableSpec {
    /// 诊断与缓存槽名用，例如 "factor00"。
    pub name: &'static str,
    /// 4 或 2。三通道因子占 4 个通道（第四个不用），两路 alpha 占 2 个。
    pub channels: u32,
    /// 采样数，也就是纹理宽度。不参与时是占位的 1。
    pub width: u32,
    /// 这一张是占位（那一路不参与）。占位表的内容不被着色器读。
    pub placeholder: bool,
}

/// 某一张表的三路来源。名字与通道数不在这里重复，这里只回答"内容从视图的哪几个字段
/// 来"。第三路为空表示这张表只有两路（alpha 一类）。
fn rows_for<'a>(
    compensation: &ColumnCompensationView<'a>,
    slot: CompensationTableSlot,
) -> [&'a [f32]; 3] {
    match slot {
        CompensationTableSlot::Factor00 => [
            compensation.master.luma,
            compensation.master.chroma_red,
            compensation.master.chroma_blue,
        ],
        CompensationTableSlot::Factor01 => [
            compensation.slave.luma,
            compensation.slave.chroma_red,
            compensation.slave.chroma_blue,
        ],
        CompensationTableSlot::Alpha => {
            [compensation.alphas.master, compensation.alphas.slave, &[]]
        }
        CompensationTableSlot::MeanGray => [
            compensation.mean_gray.master,
            compensation.mean_gray.slave,
            &[],
        ],
        CompensationTableSlot::EdgeFactor00 => [
            compensation.edge_master.luma,
            compensation.edge_master.chroma_red,
            compensation.edge_master.chroma_blue,
        ],
        CompensationTableSlot::EdgeFactor01 => [
            compensation.edge_slave.luma,
            compensation.edge_slave.chroma_red,
            compensation.edge_slave.chroma_blue,
        ],
        CompensationTableSlot::EdgeAlpha => [
            compensation.edge_alphas.master,
            compensation.edge_alphas.slave,
            &[],
        ],
    }
}

fn copy_row(row: &[f32], spec: &CompensationTableSpec, channel: u32, packed: &mut [f32]) -> Status {
    // 空的一路当占位：内容留 0。mean_gray 是可选的，alpha 与边缘不参与时也是这条路。
    if row.is_empty() {
        return Ok(());
    }
    let width = spec.width as usize;
    if row.len() < width || (row.len() != width && !spec.placeholder) {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            format!("逐列补偿表 {} 的某一路长度与表宽不符", spec.name),
        )
        .with("table", spec.name)
        .with("channel", channel)
        .with("width", width)
        .with("actual", row.len()));
    }
    let channels = spec.channels as usize;
    let channel = channel as usize;
    for (pixel, &value) in packed.chunks_exact_mut(channels).zip(&row[..width]) {
        pixel[channel] = value;
    }
    Ok(())
}

/// 七张表的形状。只看宽度与参与标志，不看内容，所以不会失败。
#[must_use]
pub fn compensation_table_specs(
    compensation: &ColumnCompensationView<'_>,
) -> [CompensationTableSpec; COMPENSATION_TABLE_COUNT] {
    let factor_width = compensation.factor_width as u32;
    let alpha_width = compensation.alpha_width() as u32;
    let edge_factor_width = compensation.edge_factor_width() as u32;
    let edge_alpha_width = compensation.edge_alpha_width() as u32;
    let has_alpha = compensation.has_alpha();
    let has_edge = compensation.has_edge();
    // mean_gray 没有"参与"标志：给了就是给了，没给就是占位。
    let has_mean_gray =
        !compensation.mean_gray.master.is_empty() || !compensation.mean_gray.slave.is_empty();
    let widths = [
        factor_width,
        factor_width,
        alpha_width,
        factor_width,
        edge_factor_width,
        edge_factor_width,
        edge_alpha_width,
    ];
    let placeholder = [
        false,
        false,
        !has_alpha,
        !has_mean_gray,
        !has_edge,
        !has_edge,
        !has_edge,
    ];
    let mut specs = [CompensationTableSpec::default(); COMPENSATION_TABLE_COUNT];
    for (index, slot) in CompensationTableSlot::ALL.into_iter().enumerate() {
        specs[index] = CompensationTableSpec {
            name: compensation_table_name(slot),
            channels: compensation_table_channels(slot),
            width: widths[index],
            placeholder: placeholder[index],
        };
    }
    specs
}

/// 一张表的图描述符：width×1 的 float32，rgba 或 rg。
#[must_use]
pub fn compensation_table_descriptor(spec: &CompensationTableSpec) -> ImageDescriptor {
    ImageDescriptor {
        width: spec.width,
        height: 1,
        sample: SampleType::Float32,
        channels: if spec.channels == 4 {
            ChannelOrder::Rgba
        } else {
            ChannelOrder::Rg
        },
        bits_per_sample: 32,
        valid_region: Rect {
            x: 0,
            y: 0,
            width: spec.width,
            height: 1,
        },
        ..ImageDescriptor::default()
    }
}

/// 打包一张表：`width * channels` 个 float，逐列交错。缺的通道是 0。
///
/// # Errors
///
/// 表宽为零或某一路长度与表宽不符返回 [`ErrorCode::InvalidArgument`]。
pub fn pack_compensation_table(
    compensation: &ColumnCompensationView<'_>,
    slot: CompensationTableSlot,
) -> Result<Vec<f32>> {
    let spec = compensation_table_specs(compensation)[slot as usize];
    if spec.width == 0 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            format!("逐列补偿表 {} 的宽度为零", spec.name),
        ));
    }
    let rows = rows_for(compensation, slot);
    let mut packed = vec![0.0f32; spec.width as usize * spec.channels as usize];
    for (channel, row) in (0u32..).zip(rows) {
        if channel >= spec.channels {
            break;
        }
        copy_row(row, &spec, channel, &mut packed)?;
    }
    Ok(packed)
}

/// 七张表一次打包。描述符与数值同序，直接对应 `Oq101BindingResources::
/// compensationTables`。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PackedColumnCompensation {
    /// 七张表的形状。
    pub specs: [CompensationTableSpec; COMPENSATION_TABLE_COUNT],
    /// 七张表的图描述符。
    pub descriptors: [ImageDescriptor; COMPENSATION_TABLE_COUNT],
    /// 七张表的打包数值。
    pub values: [Vec<f32>; COMPENSATION_TABLE_COUNT],
}

/// 校验并打包全部七张表。
///
/// # Errors
///
/// 视图未通过契约校验时返回其错误；任一张表打包失败返回
/// [`ErrorCode::InvalidArgument`]。
pub fn pack_compensation_tables(
    compensation: &ColumnCompensationView<'_>,
) -> Result<PackedColumnCompensation> {
    // 先过契约校验。少了这一步，长度不符会在下面变成"某一路是 0"，那在画面上是一片
    // 轻微偏色，不是一个错误。
    compensation.validate()?;
    let mut packed = PackedColumnCompensation {
        specs: compensation_table_specs(compensation),
        ..PackedColumnCompensation::default()
    };
    for (index, slot) in CompensationTableSlot::ALL.into_iter().enumerate() {
        packed.values[index] = pack_compensation_table(compensation, slot)?;
        packed.descriptors[index] = compensation_table_descriptor(&packed.specs[index]);
    }
    Ok(packed)
}
