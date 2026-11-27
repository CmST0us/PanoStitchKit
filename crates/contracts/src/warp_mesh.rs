// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把两路输入按网格重映射到全景时，provider 需要的输入视图。
//!
//! 网格由**配方**产生（哪一代固件、哪种镜头模型、行区间怎么分），由**provider** 消费
//! （上传成顶点缓冲再光栅化）。两边都不该认识对方——配方不知道 GL 还是 Metal，
//! provider 不知道 OQ101 还是 OQ102。
//!
//! 因此视图是**自描述**的：连网格拓扑（顶点位置与索引）都由调用方给出，provider 不去
//! 推导。

use pano_core::{Error, ErrorCode, Status, domain};

fn mesh_error(what: &str) -> Error {
    Error::new(domain::CONTRACTS, ErrorCode::InvalidArgument, what)
}

/// 重映射网格。
///
/// 两路（master = camera 0、slave = camera 1）共用同一套顶点与索引，各自一套 UV。行
/// 区间表示每一路实际覆盖的网格行范围——两路在中间重叠，边缘各自留空。
#[derive(Clone, Copy, Debug, Default)]
pub struct WarpMeshView<'a> {
    /// 网格列数。
    pub width: usize,
    /// 网格行数。
    pub height: usize,
    /// 顶点位置，每个顶点四个 float（clip space x/y/z/w），长度 width*height*4。
    pub positions: &'a [f32],
    /// triangle strip 索引。
    pub indices: &'a [u32],
    /// master 的 UV，每个顶点两个 float，长度 width*height*2。
    pub master_uv: &'a [f32],
    /// slave 的 UV，每个顶点两个 float，长度 width*height*2。
    pub slave_uv: &'a [f32],
    /// master 行区间起点。半开区间 [begin, end)；区间外的 UV 保持 (0,0)，由遮罩裁掉。
    pub master_row_begin: usize,
    /// master 行区间终点。
    pub master_row_end: usize,
    /// slave 行区间起点。
    pub slave_row_begin: usize,
    /// slave 行区间终点。
    pub slave_row_end: usize,
}

impl WarpMeshView<'_> {
    /// 校验尺寸、长度、索引与行区间。
    ///
    /// # Errors
    ///
    /// 长度或区间不符返回 [`ErrorCode::InvalidArgument`]；顶点数溢出或索引越界返回
    /// [`ErrorCode::OutOfBounds`]。
    pub fn validate(&self) -> Status {
        // 至少 2×2 才能构成一个四边形；1 行或 1 列的网格光栅不出任何像素。
        if self.width < 2 || self.height < 2 {
            return Err(mesh_error("重映射网格的宽高都必须至少为 2"));
        }
        let Some(vertices) = self.width.checked_mul(self.height) else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::OutOfBounds,
                "重映射网格的顶点数溢出",
            ));
        };
        if Some(self.positions.len()) != vertices.checked_mul(4) {
            return Err(mesh_error("顶点位置长度不等于 width*height*4"));
        }
        if Some(self.master_uv.len()) != vertices.checked_mul(2) {
            return Err(mesh_error("master UV 长度不等于 width*height*2"));
        }
        if Some(self.slave_uv.len()) != vertices.checked_mul(2) {
            return Err(mesh_error("slave UV 长度不等于 width*height*2"));
        }
        if self.indices.is_empty() {
            return Err(mesh_error("重映射网格没有索引"));
        }
        // 索引越界会让驱动读到别的顶点，表现为几何错乱而不是错误码。
        if self.indices.iter().any(|&index| index as usize >= vertices) {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::OutOfBounds,
                "重映射网格的索引超出顶点数",
            ));
        }
        let rows_ok = |begin: usize, end: usize| begin <= end && end <= self.height;
        if !rows_ok(self.master_row_begin, self.master_row_end)
            || !rows_ok(self.slave_row_begin, self.slave_row_end)
        {
            return Err(mesh_error("重映射网格的行区间不合法或超出网格高度"));
        }
        Ok(())
    }
}

/// 单通道覆盖遮罩。
#[derive(Clone, Copy, Debug)]
pub struct CoverageMaskView<'a> {
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
    /// 每像素一个字节。长度必须精确等于 width*height——不接受行尾 padding，因为遮罩是
    /// 解压产物，多出来的字节意味着解压出错而不是对齐。
    pub samples: &'a [u8],
    /// 为真时码值是 sRGB 编码的，采样必须先做 EOTF 再在线性域滤波。Studio 的 PNG 回退
    /// 是**直接按码值采样**，两者不同，混用会让接缝亮度错。
    pub srgb_encoded: bool,
}

impl Default for CoverageMaskView<'_> {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            samples: &[],
            srgb_encoded: true,
        }
    }
}

impl CoverageMaskView<'_> {
    /// 校验尺寸与样本数。
    ///
    /// # Errors
    ///
    /// 尺寸为空或样本数不符返回 [`ErrorCode::InvalidArgument`]；溢出返回
    /// [`ErrorCode::OutOfBounds`]。
    pub fn validate(&self) -> Status {
        if self.width == 0 || self.height == 0 {
            return Err(mesh_error("覆盖遮罩的尺寸为空"));
        }
        let Some(count) = self.width.checked_mul(self.height) else {
            return Err(Error::new(
                domain::CONTRACTS,
                ErrorCode::OutOfBounds,
                "覆盖遮罩的样本数溢出",
            ));
        };
        if self.samples.len() != count {
            return Err(mesh_error("覆盖遮罩的样本数不等于 width*height"));
        }
        Ok(())
    }
}

/// 两路遮罩。
#[derive(Clone, Copy, Debug, Default)]
pub struct WarpMaskPair<'a> {
    /// camera 0 / master。
    pub master: CoverageMaskView<'a>,
    /// camera 1 / slave。
    pub slave: CoverageMaskView<'a>,
}

impl WarpMaskPair<'_> {
    /// 依次校验两路。
    ///
    /// # Errors
    ///
    /// 与 [`CoverageMaskView::validate`] 相同。
    pub fn validate(&self) -> Status {
        self.master.validate()?;
        self.slave.validate()
    }
}
