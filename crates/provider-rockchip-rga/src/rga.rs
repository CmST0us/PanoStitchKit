// SPDX-License-Identifier: LicenseRef-Proprietary

//! RGA：Rockchip 的 2D 加速器。把一块 DMA-BUF 转成另一块，零拷贝。
//!
//! 它不是 compute provider——没有 shader，没有 kernel。能做的是格式转换、缩放与色彩
//! 空间转换，全程在 DMA-BUF 之间直接进行，CPU 不碰像素。
//!
//! ## 三件填错了不会报错的事
//!
//! - **跨度的单位**：RGBA8 传的是**像素**跨度（`stride_bytes / 4`），YUV 传的是
//!   **字节**跨度——包括 MPP 那个 256 字节对齐的怪值（3840 宽时是 4864）。两者混用
//!   不报错，只是把图错位。
//! - **色彩空间**：YUV↔RGB 必须显式指定 BT.709 limited，而且这个字段属于**目的**
//!   通道——写在源通道上会被静默忽略，转换按 RGA 的默认（BT.601）进行，一切正常
//!   返回。legacy 的 RGB→YUV 放对了，YUV→RGB 放错了；D-6 改正后两个方向都写在目的
//!   通道上（见 `rga_im2d.rs` 里的实测数据）。
//! - **AFBC**：RGA 不接受 AFBC 的源或目的。必须明确拒绝——压缩面只能走 GLES 直接
//!   导入。
//!
//! ## 尺寸会改变结果，不只是性能
//!
//! RGA 有多个核，能力不同；调度器按尺寸、格式与缓冲地址挑核。**小图可能挑不到支持
//! 某项功能的核**，于是同一段代码在 3840×2160 上成功、在 50×34 上报 "no core match"
//! 或 MMU 地址错误。因此契约测试用的是接近生产的尺寸，不是几十像素的玩具图——后者
//! 测出来的拒绝路径是调度器的，不是这一层的。
//!
//! ## 定序
//!
//! [`convert_dmabuf`] 是同步的（`IM_SYNC`）：返回时目的缓冲在设备端已完成。源缓冲
//! 必须在调用前就设备端完成——这一点 RGA 不会替调用方检查。

use pano_core::{Error, ErrorCode, Status, domain};
use pano_interop_dmabuf::{Image, PixelFormat};

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[path = "rga_im2d.rs"]
mod imp;
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
#[path = "rga_unavailable.rs"]
mod imp;

/// 这台机器上 RGA 的可用性。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RgaSupport {
    /// 是否可用。
    pub available: bool,
    /// librga 自报的版本串，只用于诊断。取不到时为空。
    pub version: String,
}

/// 查询 RGA 是否可用。
///
/// 构建时没有 librga 的那一份总是报告不可用。
#[must_use]
pub fn query_rga_support() -> RgaSupport {
    imp::query_rga_support()
}

/// 同步的格式转换 / 缩放。
///
/// 源与目的必须是**两块不同的**分配——RGA 对同一块缓冲原地转换的行为未定义，所以
/// 这里直接拒绝。
///
/// # Errors
///
/// 任一端布局非法时透传 [`Image::validate`] 的错误；源与目的是同一块分配时返回
/// [`ErrorCode::InvalidArgument`]；任一端是 AFBC 或构建时没有 RGA 时返回
/// [`ErrorCode::Unsupported`]；RGA 报告失败时返回 [`ErrorCode::IoError`]。
pub fn convert_dmabuf(source: &Image, destination: &Image) -> Status {
    validate_pair(source, destination)?;
    imp::convert_dmabuf(source, destination)
}

/// 与设备无关的那部分校验。
///
/// 两份实现都先做它：调用方的描述错在哪儿，在有 RGA 的机器和没有的机器上应该给出
/// 同一个答案，否则"在 Mac 上能过、到板子上才炸"。
fn validate_pair(source: &Image, destination: &Image) -> Status {
    source.validate()?;
    destination.validate()?;
    if source.fd == destination.fd {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InvalidArgument,
            "RGA 的源与目的必须是两块不同的分配",
        ));
    }
    if source.format == PixelFormat::AfbcYuv420_10bit
        || destination.format == PixelFormat::AfbcYuv420_10bit
    {
        // 不是"暂未实现"——RGA 本身不接受 AFBC 面。压缩面只能走 GLES 直接导入。
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "RGA 不接受 AFBC 面；压缩面必须走 GLES 直接导入",
        ));
    }
    Ok(())
}
