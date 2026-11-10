// SPDX-License-Identifier: LicenseRef-Proprietary

//! 主机域对外的连接能力。
//!
//! 主机内存是唯一保证可映射的域，但**简单不等于全是 yes**：
//!
//! - 它**不能原生共享**给别的域。"导入主机内存"是那一端的能力，不是主机这一端的；
//!   声明 yes 会让协商得出一条实际上不存在的零拷贝边。
//! - 它**不能导入**别人的面：主机域的面就是分配出来的字节，没有"把别人的 fd 当成自己
//!   的一块"的机制。
//!
//! 所以主机域参与的每一条跨域边都是 `HostTransfer`——那正是它该被计入预算的原因。

use pano_contracts::{
    Access, ChannelOrder, ImageDescriptor, NativeLayoutToken, ResourceDomainId, bytes_per_pixel,
    domains,
};
use pano_interop_negotiator::DomainInterop;

/// 这个池能不能装这样一张面。与 `HostResourcePool::acquire_image` 是**同一组条件**。
fn representable(image: &ImageDescriptor) -> bool {
    if !image.valid() {
        return false;
    }
    if image.channels == ChannelOrder::Yuv420SemiPlanar {
        return image.height % 2 == 0;
    }
    bytes_per_pixel(image.sample, image.channels) != 0
}

/// 主机域的协商 adapter。
#[derive(Clone, Copy, Debug, Default)]
pub struct HostDomainInterop;

impl DomainInterop for HostDomainInterop {
    fn domain(&self) -> ResourceDomainId {
        domains::HOST
    }

    fn can_export(
        &self,
        _image: &ImageDescriptor,
        _layout: &NativeLayoutToken,
        _intended_use: Access,
    ) -> bool {
        false
    }

    fn can_import(
        &self,
        _image: &ImageDescriptor,
        _layout: &NativeLayoutToken,
        _intended_use: Access,
    ) -> bool {
        false
    }

    /// 读写主机内存就是读写它自己；唯一的条件是布局能被这个池表达。
    fn can_read_to_host(&self, image: &ImageDescriptor) -> bool {
        representable(image)
    }

    fn can_write_from_host(&self, image: &ImageDescriptor) -> bool {
        representable(image)
    }
}
