// SPDX-License-Identifier: LicenseRef-Proprietary

//! 跨资源域连接的真实协商方。
//!
//! 契约写着「每一条边都要由两端的 adapter 各自确认」。这里就是那个确认的地方。
//!
//! ## 它不认识任何域的名字
//!
//! 判断完全来自两端 adapter 的回答。`negotiate()` 里没有一处 `if domain == ...`——
//! 同一块 GPU 上的 CUDA 域与 VAAPI 域也不能默认互通。名字只用于诊断。它也不链接任何
//! provider：各域的 adapter 由各自的 provider 提供，由组合层登记。
//!
//! ## 四种结论，三种都要计入预算
//!
//! - `NativeShare`：两端都说能直连，且布局对得上。零字节。
//! - `DeviceCopy`：同一台设备内复制。有带宽成本，不过 CPU。
//! - `HostTransfer`：经由主机内存。最贵，且**必须由策略显式允许**。
//! - `Unsupported`：没有合法路径。诊断里写明是哪一端拒绝的。
//!
//! 顺序是固定的：先问原生共享，再问设备内复制，最后才是主机搬运。反过来会让一条本可
//! 零拷贝的边悄悄退化成一次 8K 回读，而那不报错，只是慢十倍。

use std::sync::Arc;

use pano_contracts::{
    Access, ImageDescriptor, InteropEdge, InteropKind, InteropRequest, NativeLayoutToken,
    ResourceDomainId, ResourceInterop, image_byte_size,
};
use pano_core::{Error, ErrorCode, Result, Status, domain};

/// 一个资源域对外的连接能力。由该域的 provider 实现——**它自己最清楚**能不能导出/
/// 导入某种布局，而那件事没法从域名推断。
pub trait DomainInterop: Send + Sync {
    /// 所属资源域。
    fn domain(&self) -> ResourceDomainId;

    /// 这个域能把这样一张面按这种布局交给别人直连吗。"能"的含义是**别人拿到的就是
    /// 这块内存**，不是一份拷贝。
    fn can_export(
        &self,
        image: &ImageDescriptor,
        layout: &NativeLayoutToken,
        intended_use: Access,
    ) -> bool;

    /// 这个域能按这种布局直连别人的面吗。
    fn can_import(
        &self,
        image: &ImageDescriptor,
        layout: &NativeLayoutToken,
        intended_use: Access,
    ) -> bool;

    /// 这个域的面能被读到主机内存吗（显式传输，不是偷偷回读）。
    fn can_read_to_host(&self, image: &ImageDescriptor) -> bool;

    /// 能从主机内存写进这个域吗。
    fn can_write_from_host(&self, image: &ImageDescriptor) -> bool;

    /// 能在设备内直接复制到那个域吗。今天没有任何 adapter 回答 yes，但契约里有
    /// `DeviceCopy`，协商方必须有能力得出那个结论。
    fn can_device_copy_to(&self, target: ResourceDomainId, image: &ImageDescriptor) -> bool {
        let _ = (target, image);
        false
    }

    /// 一次主机搬运的字节数。默认按描述算紧密排布；有 padding 的域可以重写。
    fn host_transfer_bytes(&self, image: &ImageDescriptor) -> u64 {
        // 字节数只有一处算法：`image_byte_size`（Contracts）。
        image_byte_size(image)
    }
}

/// 协商方。
#[derive(Clone, Default)]
pub struct Negotiator {
    adapters: Vec<Arc<dyn DomainInterop>>,
}

impl core::fmt::Debug for Negotiator {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Negotiator")
            .field("domains", &self.domains())
            .finish()
    }
}

impl Negotiator {
    /// 空协商方。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 登记一个域的 adapter。同一个域重复登记会被**拒绝**：两份不同的回答会让协商结果
    /// 取决于登记顺序。
    ///
    /// # Errors
    ///
    /// adapter 没有声明资源域或该域已登记时返回 [`ErrorCode::InvalidArgument`]。
    pub fn add(&mut self, adapter: Arc<dyn DomainInterop>) -> Status {
        let domain = adapter.domain();
        if !domain.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "域 adapter 必须声明它属于哪个资源域",
            ));
        }
        if self.find(domain).is_some() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "这个资源域已经登记过 adapter 了",
            )
            .with("domain", domain.name()));
        }
        self.adapters.push(adapter);
        Ok(())
    }

    /// 已登记的域。诊断用。
    #[must_use]
    pub fn domains(&self) -> Vec<ResourceDomainId> {
        self.adapters
            .iter()
            .map(|adapter| adapter.domain())
            .collect()
    }

    fn find(&self, domain: ResourceDomainId) -> Option<&dyn DomainInterop> {
        self.adapters
            .iter()
            .find(|adapter| adapter.domain() == domain)
            .map(|adapter| &**adapter)
    }
}

impl ResourceInterop for Negotiator {
    fn negotiate(&self, request: &InteropRequest) -> Result<InteropEdge> {
        if !request.source.valid() || !request.target.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "协商需要两个有效的资源域",
            ));
        }
        if !request.image.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "协商需要一份有效的图像描述",
            ));
        }
        let (Some(source), Some(target)) = (self.find(request.source), self.find(request.target))
        else {
            // **没登记不等于不支持。** 说清是哪一端没人回答。
            let missing = if self.find(request.source).is_none() {
                request.source
            } else {
                request.target
            };
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::NotReady,
                "有一端的资源域没有登记 adapter，无法协商",
            )
            .with("source", request.source.name())
            .with("target", request.target.name())
            .with("missing", missing.name()));
        };

        // ---- 同域 ----
        if request.source == request.target {
            return Ok(InteropEdge {
                kind: InteropKind::NativeShare,
                estimated_bytes: 0,
                result_layout: request.layout.clone(),
                reason: String::new(),
            });
        }

        // ---- 原生共享：**两端都要说能** ----
        let exports = source.can_export(&request.image, &request.layout, request.intended_use);
        let imports = target.can_import(&request.image, &request.layout, request.intended_use);
        if exports && imports {
            // 原生共享时目标拿到的**仍然是源的布局**。
            return Ok(InteropEdge {
                kind: InteropKind::NativeShare,
                estimated_bytes: 0,
                result_layout: request.layout.clone(),
                reason: String::new(),
            });
        }

        // ---- 设备内复制 ----
        if source.can_device_copy_to(request.target, &request.image) {
            // 复制之后目标按自己的布局存放，所以结果布局是线性（由目标解释）。
            return Ok(InteropEdge {
                kind: InteropKind::DeviceCopy,
                estimated_bytes: source.host_transfer_bytes(&request.image),
                result_layout: NativeLayoutToken::default(),
                reason: String::new(),
            });
        }

        // ---- 主机搬运：**必须由策略显式允许** ----
        let readable = source.can_read_to_host(&request.image);
        let writable = target.can_write_from_host(&request.image);
        if !request.allow_host_transfer {
            return Ok(InteropEdge {
                kind: InteropKind::Unsupported,
                reason: format!(
                    "没有原生共享或设备内复制的路径，而策略不允许经由主机内存（源{}，目标{}）",
                    if exports { "可导出" } else { "不可导出" },
                    if imports { "可导入" } else { "不可导入" }
                ),
                ..InteropEdge::default()
            });
        }
        if !readable || !writable {
            return Ok(InteropEdge {
                kind: InteropKind::Unsupported,
                reason: format!(
                    "连主机搬运也不可行：{}{}{}",
                    if readable {
                        ""
                    } else {
                        "源读不到主机内存"
                    },
                    if !readable && !writable { "，且" } else { "" },
                    if writable { "" } else { "目标写不进去" }
                ),
                ..InteropEdge::default()
            });
        }
        // **一次搬运算两遍字节**：读出来一遍、写进去一遍。
        Ok(InteropEdge {
            kind: InteropKind::HostTransfer,
            estimated_bytes: source
                .host_transfer_bytes(&request.image)
                .saturating_add(target.host_transfer_bytes(&request.image)),
            result_layout: NativeLayoutToken::default(),
            reason: String::new(),
        })
    }
}
