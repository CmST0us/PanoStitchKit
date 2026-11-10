// SPDX-License-Identifier: LicenseRef-Proprietary

//! DMA-BUF 域对外的连接能力。
//!
//! 这是**唯一能真正原生共享的一端**：一块 DMA-BUF 就是一个 fd，谁能导入这个 fd 谁就
//! 直接读到同一块物理内存。所以它的 `can_export` 是 yes，而由谁导入得去问那一端。
//!
//! ## 它导入别人吗？不
//!
//! 把别人的一块内存变成一个 DMA-BUF 需要一个 exporter（udmabuf、或者驱动自己的导出
//! 口），这里没有。所以 `can_import` 是 no——**不是"暂不支持"，是这一端确实没有那条
//! 路**。
//!
//! ## 主机映射是真的，但要 SYNC
//!
//! 那是 [`crate::DmaBufResourceAccess`] 的事；在协商这一层它只意味着"能读到主机内存"
//! 为真。

use pano_contracts::{
    Access, ChannelOrder, ImageDescriptor, NativeLayoutToken, ResourceDomainId, SampleType,
};
use pano_interop_negotiator::DomainInterop;

use crate::resource_pool::DMABUF_DOMAIN;

/// 这个域里有对应排布的格式。与资源池能分配的那一组**必须一致**。
fn representable(image: &ImageDescriptor) -> bool {
    if !image.valid() {
        return false;
    }
    if image.channels == ChannelOrder::Yuv420SemiPlanar {
        // NV12 / NV15：半平面，色度是半高，所以高度必须是偶数。
        return image.height % 2 == 0
            && (image.sample == SampleType::Unorm8 || image.sample == SampleType::Unorm16);
    }
    (image.channels == ChannelOrder::Rgba || image.channels == ChannelOrder::Bgra)
        && image.sample == SampleType::Unorm8
}

/// DMA-BUF 域的协商 adapter。
#[derive(Clone, Copy, Debug, Default)]
pub struct DmaBufDomainInterop;

impl DomainInterop for DmaBufDomainInterop {
    fn domain(&self) -> ResourceDomainId {
        DMABUF_DOMAIN
    }

    /// 一个 fd 谁都能收——**前提是这张面的格式在这个域里有对应的排布**。
    fn can_export(
        &self,
        image: &ImageDescriptor,
        layout: &NativeLayoutToken,
        _intended_use: Access,
    ) -> bool {
        if !representable(image) {
            return false;
        }
        // **布局要么是线性，要么是这个域自己产的。** 别的 producer 的 token 意味着这块
        // 内存不是由这个域排布的。
        layout.linear() || layout.producer() == DMABUF_DOMAIN.name()
    }

    fn can_import(
        &self,
        _image: &ImageDescriptor,
        _layout: &NativeLayoutToken,
        _intended_use: Access,
    ) -> bool {
        false
    }

    fn can_read_to_host(&self, image: &ImageDescriptor) -> bool {
        representable(image)
    }

    fn can_write_from_host(&self, image: &ImageDescriptor) -> bool {
        representable(image)
    }
}
