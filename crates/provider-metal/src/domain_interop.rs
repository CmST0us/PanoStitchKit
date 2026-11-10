// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 域对外的连接能力。
//!
//! **它两端都说不**，而那是真话，不是缺功能：
//!
//! - `can_export` / `can_import`：把 `MTLTexture` 与别人共享要走 `IOSurface`（或 `MTLBuffer`
//!   的 `newTextureWithDescriptor:`），新树里没有那条路。Apple 平台上也没有 DMA-BUF。
//! - 所以 Metal 参与的每一条跨域边都是 `hostTransfer`——而 [`crate::resource_access`] 的
//!   抬头正是为此存在：纹理不可主机映射，读必须走显式的 `copy_to_host`。
//!
//! 把它写成 nativeShare 会让最贵的一条边在预算里变成零。

use pano_contracts::{
    Access, ChannelOrder, ImageDescriptor, NativeLayoutToken, ResourceDomainId, SampleType,
};
use pano_interop_negotiator::DomainInterop;

use crate::resource_pool::METAL_DOMAIN;

// 这个池能装的像素格式。与 `MetalResourcePool` 的那张表**必须一致**：协商说能而分配失败，
// 错误就离现场很远了。
fn representable(image: &ImageDescriptor) -> bool {
    if !image.valid() {
        return false;
    }
    if image.sample == SampleType::Unorm8 {
        return matches!(
            image.channels,
            ChannelOrder::R | ChannelOrder::Rgba | ChannelOrder::Bgra
        );
    }
    if image.sample == SampleType::Float16 {
        return image.channels == ChannelOrder::Rgba;
    }
    if image.sample == SampleType::Float32 {
        return matches!(image.channels, ChannelOrder::Rg | ChannelOrder::Rgba);
    }
    // 半平面只装 10 bit 的 P010，而且宽高都要是偶数——与池里那张表逐条相同。
    if image.channels == ChannelOrder::Yuv420SemiPlanar {
        return image.sample == SampleType::Unorm16
            && image.bits_per_sample == 10
            && image.width % 2 == 0
            && image.height % 2 == 0;
    }
    false
}

/// Metal 域的 [`DomainInterop`]。
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalDomainInterop;

impl DomainInterop for MetalDomainInterop {
    fn domain(&self) -> ResourceDomainId {
        METAL_DOMAIN
    }

    fn can_export(&self, _: &ImageDescriptor, _: &NativeLayoutToken, _: Access) -> bool {
        false
    }

    fn can_import(&self, _: &ImageDescriptor, _: &NativeLayoutToken, _: Access) -> bool {
        false
    }

    // 走 `copy_to_host` / `upload_from_host`。条件是这个池能装这张面。
    fn can_read_to_host(&self, image: &ImageDescriptor) -> bool {
        representable(image)
    }

    fn can_write_from_host(&self, image: &ImageDescriptor) -> bool {
        representable(image)
    }
}
