// SPDX-License-Identifier: LicenseRef-Proprietary

//! 资源连接是能力图上的一条边，不是一个假设。
//!
//! "两边都有 GPU" 不能推出它们共享内存；一个 fd 或一个设备指针本身也不构成可导入的
//! 证明。每一条边都要由两端的 adapter 各自确认：源域能导出这种布局吗？目标域能按这种
//! 布局导入吗？用途和同步要求满足吗？
//!
//! 拼接只接受零字节的原生共享。复制类型可用于描述不兼容的第三方 adapter。

use core::fmt;

use pano_core::{Result, Status};

use crate::access::Access;
use crate::buffer::{BufferDescriptor, BufferSurface, MappedBufferView};
use crate::image::{ImageDescriptor, ImageSurface, MappedImageView};
use crate::native_layout::NativeLayoutToken;
use crate::resource::{ResourceLease, WritableLease};
use crate::resource_domain::ResourceDomainId;

/// 协商结果的种类。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InteropKind {
    /// 目标域直接导入源资源，无复制。
    NativeShare,
    /// 设备内复制。有带宽成本，但不经过 CPU。
    DeviceCopy,
    /// 经由主机内存传输，拼接无法直接使用。
    HostTransfer,
    /// 没有合法路径。
    #[default]
    Unsupported,
}

impl InteropKind {
    /// 稳定名称。
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::NativeShare => "nativeShare",
            Self::DeviceCopy => "deviceCopy",
            Self::HostTransfer => "hostTransfer",
            Self::Unsupported => "unsupported",
        }
    }
}

impl fmt::Display for InteropKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// 一次连接请求。协商依据的是这些事实，不是资源域的名字。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InteropRequest {
    /// 源域。
    pub source: ResourceDomainId,
    /// 目标域。
    pub target: ResourceDomainId,
    /// 图像描述。
    pub image: ImageDescriptor,
    /// 源布局。
    pub layout: NativeLayoutToken,
    /// 目标端打算怎么用它。只读采样与作为 render target 的要求不同。
    pub intended_use: Access,
}

impl Default for InteropRequest {
    fn default() -> Self {
        Self {
            source: ResourceDomainId::default(),
            target: ResourceDomainId::default(),
            image: ImageDescriptor::default(),
            layout: NativeLayoutToken::default(),
            intended_use: Access::DEVICE_READ,
        }
    }
}

/// 协商结果。
///
/// 运行时据此在执行计划里插入显式的 Transfer / Convert 节点，并把字节数计入预算——
/// 而不是让某个 `data()` getter 偷偷做回读。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InteropEdge {
    /// 种类。
    pub kind: InteropKind,
    /// 估算的传输字节数。`NativeShare` 为 0。
    pub estimated_bytes: u64,
    /// 目标端得到的布局。原生共享时可能仍是源的 tiled 布局。
    pub result_layout: NativeLayoutToken,
    /// 不支持时说明原因，来自拒绝的那一端 adapter。
    pub reason: String,
}

impl InteropEdge {
    /// 存在合法路径。
    #[must_use]
    pub fn usable(&self) -> bool {
        self.kind == InteropKind::NativeShare && self.estimated_bytes == 0
    }

    /// 这条边需要复制。
    #[must_use]
    pub fn copies(&self) -> bool {
        matches!(
            self.kind,
            InteropKind::DeviceCopy | InteropKind::HostTransfer
        )
    }
}

/// 跨资源域连接的协商方。由平台层聚合各 adapter 的实现。
pub trait ResourceInterop: Send + Sync {
    /// 判定一条边。实现方必须真的询问两端能力，不能按域名猜测。
    ///
    /// # Errors
    ///
    /// 协商本身无法进行时失败；"不支持"以 [`InteropKind::Unsupported`] 的边返回。
    fn negotiate(&self, request: &InteropRequest) -> Result<InteropEdge>;
}

/// 映射与显式传输。
///
/// 直接 host 映射与显式传输是两种不同能力，分别协商。业务算法不通过 `map_read()`
/// 偷偷完成 GPU → CPU 回退：执行计划需要 CPU 阶段时，先插入显式的 copy / map 节点。
/// 设备私有纹理允许不可映射，此时 `map_read` 必须返回 unsupported，而不是内部悄悄做
/// 一次 readback。
///
/// ## 写入只有一条路：出示写租约
///
/// 这里**没有** `map_write(&ImageSurface)`：[`ImageSurface`] 持有的 [`ResourceLease`]
/// 可复制，接受只读租约的写入口会让同一块内存上同时存在任意多个写者。写入口只接受
/// [`WritableLease`]：它不可复制、只能移动。调用方的流程是：申请写租约 → 映射 → 写
/// → `publish()` 换成只读租约。
pub trait ResourceAccess: Send + Sync {
    /// 只读映射。仅在资源声明了 hostMappable 时成功。作用域即映射生存期。
    ///
    /// # Errors
    ///
    /// 不可映射、租约无效或映射失败时返回错误。
    fn map_read(&self, surface: &ImageSurface) -> Result<Box<dyn MappedImageView>>;

    /// 缓冲的只读映射。与图像**分开声明**：一个域可以让缓冲可映射而纹理不可，反过来
    /// 也成立。
    ///
    /// # Errors
    ///
    /// 同 [`ResourceAccess::map_read`]。
    fn map_read_buffer(&self, surface: &BufferSurface) -> Result<Box<dyn MappedBufferView>>;

    /// 写租约的映射。**参数是写租约本身**，不是从它造出来的一份 [`ImageSurface`]。
    ///
    /// 与 `map_read` 不同，这里**不检查 `ready()`**：这块内存的内容正要由调用方产生。
    ///
    /// # Errors
    ///
    /// 不可映射、租约无效或描述与分配不符时返回错误。
    fn map_output(
        &self,
        lease: &WritableLease,
        descriptor: &ImageDescriptor,
    ) -> Result<Box<dyn MappedImageView>>;

    /// 缓冲写租约的映射。
    ///
    /// # Errors
    ///
    /// 同 [`ResourceAccess::map_output`]。
    fn map_output_buffer(
        &self,
        lease: &WritableLease,
        descriptor: &BufferDescriptor,
    ) -> Result<Box<dyn MappedBufferView>>;

    /// 显式传输到主机内存。目标是写租约，返回已发布的只读租约——拷贝完成前目标内容
    /// 未定义，所以"何时可读"只能由这一端给出。
    ///
    /// # Errors
    ///
    /// 源或目标无效、传输失败时返回错误。
    fn copy_to_host(
        &self,
        source: &ImageSurface,
        descriptor: &ImageDescriptor,
        destination: WritableLease,
    ) -> Result<ResourceLease>;

    /// 主机 → 本域的图像上传。机制由各 provider 自己选，**调用方不做这个选择**。
    ///
    /// 返回 `Status` 而不是已发布的租约：上传之后调用方常常还要往同一块面里写别的
    /// 东西，发布的时机由它掌握。
    ///
    /// # Errors
    ///
    /// 源不可读、目标无效或描述不符时返回错误。
    fn upload_from_host(
        &self,
        source: &ImageSurface,
        destination: &WritableLease,
        descriptor: &ImageDescriptor,
    ) -> Status;

    /// 主机 → 本域的缓冲上传。与图像分开不是重复：可映射性对纹理与缓冲是两件事。
    ///
    /// # Errors
    ///
    /// 同 [`ResourceAccess::upload_from_host`]。
    fn upload_buffer_from_host(
        &self,
        source: &BufferSurface,
        destination: &WritableLease,
        descriptor: &BufferDescriptor,
    ) -> Status;
}

#[cfg(test)]
mod tests {
    use super::{InteropEdge, InteropKind};

    #[test]
    fn only_zero_byte_native_shares_can_connect_stages() {
        for (kind, bytes, usable) in [
            (InteropKind::NativeShare, 0, true),
            (InteropKind::NativeShare, 1, false),
            (InteropKind::DeviceCopy, 0, false),
            (InteropKind::HostTransfer, 0, false),
            (InteropKind::Unsupported, 0, false),
        ] {
            let edge = InteropEdge {
                kind,
                estimated_bytes: bytes,
                ..Default::default()
            };
            assert_eq!(edge.usable(), usable, "{kind} ({bytes} bytes)");
        }
    }
}
