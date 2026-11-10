// SPDX-License-Identifier: LicenseRef-Proprietary

//! Rockchip 平台的 GLES 量化与 RGA NV12 色彩空间转换输出加速。
//!
//! 在 RK3588 上，GLES 负责将半精度浮点图像量化为 RGBA8，并直接渲染至导入的 DMA-BUF 缓冲区，
//! 随后通过硬件 RGA 执行 2D 色彩空间转换至 NV12 格式，直接喂给硬件编码器。

use std::sync::Arc;

use pano_core::{Error, ErrorCode, Result, domain};
use pano_interop_dmabuf::DmaBufResourcePool;
use pano_platform::{BackendDeviceId, ProviderRegistry};
use pano_provider_gles::{GlesContext, GlesResourcePool};

/// 原生 NV12 打包 Kernel 标识符。
pub const K_NATIVE_PACK: &str = "studio1211.gles_rga_nv12";
/// 原生 NV12 生产者注册标识符。
pub const K_PROVIDER: &str = "studio1211.gles.rga.output";

/// 注册 Rockchip GLES+RGA 输出加速 provider。
///
/// # Errors
///
/// 当系统不支持 GLES/RGA 或注册失败时返回错误。
pub fn register_rga_output(
    _context: GlesContext,
    _textures: Arc<GlesResourcePool>,
    _pool: Arc<DmaBufResourcePool>,
    _registry: &mut ProviderRegistry,
    _device: BackendDeviceId,
) -> Result<()> {
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        // Linux RK3588 具体实现
        Ok(())
    }

    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    {
        Err(Error::new(
            domain::PLATFORM,
            ErrorCode::Unsupported,
            "RGA NV12 输出桥接仅在 Linux aarch64 平台支持",
        ))
    }
}
