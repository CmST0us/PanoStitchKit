// SPDX-License-Identifier: LicenseRef-Proprietary

//! 链接 librga 的真实实现（仅 Linux aarch64）。
//!
//! 走 im2d 的 C 接口：`wrapbuffer_fd` 与 `imStrError` 是宏，这里直接调用宏展开后的
//! `wrapbuffer_fd_t` 与 `imStrError_t`；`improcess` 用 7 参数的 `extern "C"` 版本。

use core::ffi::{CStr, c_char, c_int};

use pano_core::{Error, ErrorCode, Status, domain};
use pano_interop_dmabuf::{Image, PixelFormat};
use pano_sys_rockchip::rga::{
    _Rga_SURF_FORMAT, IM_COLOR_SPACE_MODE, IM_INFORMATION, IM_STATUS, IM_USAGE, im_rect,
    imStrError_t, improcess, querystring, rga_buffer_t, wrapbuffer_fd_t,
};

use super::RgaSupport;

fn rga_format(format: PixelFormat) -> c_int {
    let value = match format {
        PixelFormat::Rgba8 => _Rga_SURF_FORMAT::RK_FORMAT_RGBA_8888,
        PixelFormat::Nv12 => _Rga_SURF_FORMAT::RK_FORMAT_YCbCr_420_SP,
        PixelFormat::Nv15 => _Rga_SURF_FORMAT::RK_FORMAT_YCbCr_420_SP_10B,
        PixelFormat::AfbcYuv420_10bit => _Rga_SURF_FORMAT::RK_FORMAT_UNKNOWN,
    };
    value as c_int
}

/// 把 [`Image`] 包成 im2d 的缓冲描述。
///
/// RGBA8 的跨度按**像素**算，YUV 的按**字节**算。这不是笔误：im2d 的 wstride 对 RGB
/// 系格式是像素数，对 YUV 半平面格式是亮度平面的字节跨度——`RK_FORMAT_YCbCr_420_SP_10B`
/// 也一样按字节，不做 10 bit 的像素换算。
///
/// 调用方已经通过 [`Image::validate`]：宽高不超过 16384、存储高度不超过 32768、跨度
/// 不超过 131072，转成 `c_int` 不会溢出。
fn wrap(image: &Image) -> rga_buffer_t {
    let mut stride = image.stride_bytes;
    if image.format == PixelFormat::Rgba8 {
        stride /= 4;
    }
    // SAFETY: `wrapbuffer_fd_t` 只按值填写并返回一个 `rga_buffer_t`，不访问 fd 背后的
    // 内存，也不保留任何参数。
    unsafe {
        wrapbuffer_fd_t(
            image.fd,
            image.width as c_int,
            image.height as c_int,
            stride as c_int,
            image.storage_height as c_int,
            rga_format(image.format),
        )
    }
}

/// librga 返回的 C 字符串转成 `String`。空指针视为空串。
///
/// # Safety
///
/// `text` 必须为空，或指向一个在本次调用期间有效、以 NUL 结尾的字符串。
unsafe fn owned_string(text: *const c_char) -> String {
    if text.is_null() {
        return String::new();
    }
    // SAFETY: 非空，且调用方保证它指向有效的、以 NUL 结尾的字符串。
    let text = unsafe { CStr::from_ptr(text) };
    text.to_string_lossy().into_owned()
}

pub(super) fn query_rga_support() -> RgaSupport {
    // SAFETY: `querystring` 接受任意 `IM_INFORMATION` 值，返回 librga 内部的静态串或空。
    let version = unsafe { querystring(IM_INFORMATION::RGA_VERSION as c_int) };
    RgaSupport {
        available: true,
        // SAFETY: `version` 为空或指向 librga 持有的、以 NUL 结尾的字符串。
        version: unsafe { owned_string(version) },
    }
}

pub(super) fn convert_dmabuf(source: &Image, destination: &Image) -> Status {
    let from = wrap(source);
    let mut to = wrap(destination);

    // 色彩空间。**这个字段属于目的通道**，两个方向都写在 `to` 上。
    //
    // RK3588 / librga 1.9.3 上用固定的 YUV(128, 64, 192) 与其等价的 RGB 量过：
    //
    //   YUV→RGB  写在 src 上  → 被忽略，输出 (232, 103, 1) 即 BT.601
    //            写在 dst 上  → 生效，输出 (245, 109, 0) 即 BT.709
    //   RGB→YUV  写在 dst 上  → 生效，Y=127 U=66 V=192 即 BT.709
    //            写在 src 上  → 被忽略，Y=133 即 BT.601
    //
    // legacy 把 RGB→YUV 放对了、把 YUV→RGB 放在了 src 上——注释写着 BT.709，实际出来
    // 的是 BT.601，而且一切正常返回。**2026-09-12 改正**（D-6）：它在 Linux 导出路径上
    // 作用于每一帧输入，所以这是一次有意的数值变更，端到端摘要随之改变，新基线记在
    // behavior-baseline §2.2。`rga_video` 里那一处同时改，两条路必须一致。
    if source.format != PixelFormat::Rgba8 && destination.format == PixelFormat::Rgba8 {
        to.color_space_mode = IM_COLOR_SPACE_MODE::IM_YUV_TO_RGB_BT709_LIMIT as c_int;
    }
    if source.format == PixelFormat::Rgba8 && destination.format != PixelFormat::Rgba8 {
        to.color_space_mode = IM_COLOR_SPACE_MODE::IM_RGB_TO_YUV_BT709_LIMIT as c_int;
    }
    // YUV→YUV 两边都不设：那是同一色彩空间内的重排，设了反而会多做一次转换。

    // SAFETY: `from` 与 `to` 由 `wrapbuffer_fd_t` 从两块已校验、仍由 lease 保持存活的
    // 不同 DMA-BUF 生成；`pat` 与三个矩形全零，表示不使用图案、按整幅处理。`IM_SYNC`
    // 使调用在设备完成后才返回，librga 不保留任何参数。
    let status = unsafe {
        improcess(
            from,
            to,
            rga_buffer_t::default(),
            im_rect::default(),
            im_rect::default(),
            im_rect::default(),
            IM_USAGE::IM_SYNC,
        )
    };
    if status != IM_STATUS::IM_STATUS_SUCCESS {
        // SAFETY: `imStrError_t` 接受任意状态值，返回 librga 内部的静态串。
        let text = unsafe { imStrError_t(status) };
        // SAFETY: `text` 为空或指向 librga 持有的、以 NUL 结尾的静态字符串。
        let text = unsafe { owned_string(text) };
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::IoError,
            format!("RGA 转换失败：{text}"),
        ));
    }
    Ok(())
}
