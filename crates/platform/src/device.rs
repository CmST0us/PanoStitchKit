// SPDX-License-Identifier: LicenseRef-Proprietary

//! 设备身份。
//!
//! 设备身份有三层，混用它们会得出"都有 GPU 所以能共享内存"这种结论。
//!
//! - [`PhysicalDeviceId`] —— 物理硬件。
//! - [`BackendDeviceId`] —— 通过某套 API 看到的那个设备。同一块 GPU 的 CUDA 设备与
//!   VAAPI 设备是两个 backend device。
//! - [`ResourceDomainId`] —— 内存可达性。同一 backend device 也可能有多个域。
//!
//! 同一 `PhysicalDeviceId` 不蕴含同一 `ResourceDomainId`：能否共享必须由两端 adapter
//! 逐边确认。

use core::fmt;

use pano_contracts::ResourceDomainId;
use pano_core::Identifier;

/// [`PhysicalDeviceId`] 的标签。
pub enum PhysicalDeviceTag {}
/// [`BackendDeviceId`] 的标签。
pub enum BackendDeviceTag {}

/// 物理硬件。
pub type PhysicalDeviceId = Identifier<PhysicalDeviceTag>;
/// 通过某套 API 看到的设备。
pub type BackendDeviceId = Identifier<BackendDeviceTag>;

/// 一台 backend device 的描述。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceDescriptor {
    /// 物理硬件。
    pub physical: PhysicalDeviceId,
    /// backend device。
    pub backend: BackendDeviceId,
    /// 诊断用。不要按名字判断能力——那正是能力图存在的原因。
    pub name: String,
    /// 驱动，诊断用。
    pub driver: String,
    /// 该 backend device 上可用的资源域。
    pub domains: Vec<ResourceDomainId>,
}

impl DeviceDescriptor {
    /// physical 与 backend 都已指定。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.physical.valid() && self.backend.valid()
    }

    /// 是否提供该资源域。
    #[must_use]
    pub fn has_domain(&self, domain: ResourceDomainId) -> bool {
        self.domains.contains(&domain)
    }

    /// 人类可读的描述。
    #[must_use]
    pub fn describe(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DeviceDescriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} [physical={} backend={}",
            self.name,
            self.physical.value(),
            self.backend.value()
        )?;
        if !self.driver.is_empty() {
            write!(f, " driver={}", self.driver)?;
        }
        f.write_str(" domains=")?;
        for (index, domain) in self.domains.iter().enumerate() {
            if index != 0 {
                f.write_str(",")?;
            }
            f.write_str(domain.name())?;
        }
        f.write_str("]")
    }
}
