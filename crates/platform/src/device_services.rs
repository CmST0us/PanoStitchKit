// SPDX-License-Identifier: LicenseRef-Proprietary

//! 每台后端设备一份资源服务。
//!
//! ## 为什么不能只有一份
//!
//! 执行器从每个 stage 所在设备的 allocator 取输出面。只有一份服务时，**所有** stage
//! 的输出都来自同一个域——于是 Metal 或 GLES 的 stage 会拿到一张主机内存的面，GPU
//! provider 只能拒绝。计划里每个 stage 都带着 `BackendDeviceId`，所以按设备取服务不
//! 需要任何新的信息——只需要有地方放。
//!
//! ## 为什么 access 在这里，而不在 `DeviceResourceServices` 里
//!
//! 那个契约刻意只给"一组已绑定的最小句柄"。但**装配的人需要**——把主机字节送进某个
//! 域要同时握住那个域的 allocator 与 access。所以它落在平台这一层。

use std::sync::Arc;

use pano_contracts::{DeviceResourceServices, ResourceAccess};
use pano_core::{Error, ErrorCode, Result, Status, domain};

use crate::device::BackendDeviceId;

/// 一台设备的服务，以及它的映射口。
///
/// `access` 允许为空：不是每台登记的设备都需要外部上传（纯粹的中间结果就不需要）。
/// 空的时候 [`DeviceServicesSet::access_for`] 给出可解释的失败。
#[derive(Clone)]
pub struct DeviceServicesEntry {
    /// 设备。
    pub device: BackendDeviceId,
    /// 资源服务。
    pub services: Arc<dyn DeviceResourceServices>,
    /// 映射口。
    pub access: Option<Arc<dyn ResourceAccess>>,
}

impl DeviceServicesEntry {
    /// 设备标识有效。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.device.valid()
    }
}

impl core::fmt::Debug for DeviceServicesEntry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DeviceServicesEntry")
            .field("device", &self.device)
            .field("access", &self.access.is_some())
            .finish_non_exhaustive()
    }
}

/// 按设备登记的服务集合。
#[derive(Clone, Debug, Default)]
pub struct DeviceServicesSet {
    entries: Vec<DeviceServicesEntry>,
}

impl DeviceServicesSet {
    /// 空集合。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 单设备的简写。**计划里的每个 stage 都必须在这台设备上**，否则 `for_device` 会
    /// 如实失败。登记失败时（设备标识无效）得到空集合，与 C++ 一致。
    #[must_use]
    pub fn single(
        device: BackendDeviceId,
        services: Arc<dyn DeviceResourceServices>,
        access: Option<Arc<dyn ResourceAccess>>,
    ) -> Self {
        let mut set = Self::default();
        let _ = set.add(device, services, access);
        set
    }

    /// 登记一台设备。
    ///
    /// # Errors
    ///
    /// 设备标识无效或重复登记时返回 [`ErrorCode::InvalidArgument`]。
    pub fn add(
        &mut self,
        device: BackendDeviceId,
        services: Arc<dyn DeviceResourceServices>,
        access: Option<Arc<dyn ResourceAccess>>,
    ) -> Status {
        let entry = DeviceServicesEntry {
            device,
            services,
            access,
        };
        if !entry.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "设备服务登记缺少设备标识或服务",
            ));
        }
        if self
            .entries
            .iter()
            .any(|existing| existing.device == device)
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "同一台设备登记了两份资源服务",
            )
            .with("device", device.value()));
        }
        self.entries.push(entry);
        Ok(())
    }

    /// 取某台设备的服务。没有它时是**可解释的失败**，不是回退到"第一台"——回退会让
    /// 一个 GPU stage 悄悄拿到主机内存的输出面。
    ///
    /// # Errors
    ///
    /// 未登记时返回 [`ErrorCode::Unsupported`]。
    pub fn for_device(&self, device: BackendDeviceId) -> Result<&Arc<dyn DeviceResourceServices>> {
        self.entries
            .iter()
            .find(|entry| entry.device == device)
            .map(|entry| &entry.services)
            .ok_or_else(|| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "这台设备没有登记资源服务，它的输出面无从分配",
                )
                .with("device", device.value())
            })
    }

    /// 取某台设备的映射口。没登记 access 的设备在这里**如实失败**——回退到别的设备的
    /// access 会把一次上传写进另一个域，而那不会报错。
    ///
    /// # Errors
    ///
    /// 未登记设备或未登记映射口时返回 [`ErrorCode::Unsupported`]。
    pub fn access_for(&self, device: BackendDeviceId) -> Result<&Arc<dyn ResourceAccess>> {
        let Some(entry) = self.entries.iter().find(|entry| entry.device == device) else {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "这台设备没有登记资源服务",
            )
            .with("device", device.value()));
        };
        entry.access.as_ref().ok_or_else(|| {
            Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                "这台设备登记了服务但没有登记映射口，主机字节无从写进它的域",
            )
            .with("device", device.value())
        })
    }

    /// 会话级的那一份：第一个登记的设备。
    #[must_use]
    pub fn primary(&self) -> Option<&Arc<dyn DeviceResourceServices>> {
        self.entries.first().map(|entry| &entry.services)
    }

    /// 任何一台设备丢失都算丢失。只看主设备会让一块掉了的 GPU 变成"还在跑"。
    #[must_use]
    pub fn any_device_lost(&self) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.services.device_lost())
    }

    /// 排空**所有**设备的执行器。
    ///
    /// 第一个失败就返回，但**之前的已经排完了**。继续排剩下的会把第一个失败的原因
    /// 盖掉，而那是唯一说得出"哪台设备出了问题"的东西。
    ///
    /// # Errors
    ///
    /// 返回第一个失败，附上设备号。
    pub fn drain_all(&self) -> Status {
        for entry in &self.entries {
            entry
                .services
                .executor()
                .drain()
                .map_err(|error| error.with("device", entry.device.value()))?;
        }
        Ok(())
    }

    /// 取消**所有**设备的执行器。
    pub fn cancel_all(&self) {
        for entry in &self.entries {
            entry.services.executor().cancel();
        }
    }

    /// 设备数。
    #[must_use]
    pub fn size(&self) -> usize {
        self.entries.len()
    }

    /// 是否为空。
    #[must_use]
    pub fn empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 全部登记。
    #[must_use]
    pub fn entries(&self) -> &[DeviceServicesEntry] {
        &self.entries
    }
}
