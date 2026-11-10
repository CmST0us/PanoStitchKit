// SPDX-License-Identifier: LicenseRef-Proprietary

//! 绑定后的设备会话。
//!
//! 一个原生包可以实现多个窄协议并共享同一个 `DeviceSession`；不要求每种平台都实现一个
//! 含几十个方法的 `PlatformBackend`，也不为每种能力重复创建设备上下文。

use std::sync::Arc;

use pano_contracts::DeviceResourceServices;
use pano_core::{Error, ErrorCode, Result, domain};

use crate::device::BackendDeviceId;
use crate::registry::{Protocol, ProviderRegistry};

/// 一台设备的服务与它所在的注册表。
#[derive(Clone)]
pub struct DeviceSession<'a> {
    device: BackendDeviceId,
    services: Arc<dyn DeviceResourceServices>,
    registry: &'a ProviderRegistry,
}

impl<'a> DeviceSession<'a> {
    /// 绑定。
    #[must_use]
    pub fn new(
        device: BackendDeviceId,
        services: Arc<dyn DeviceResourceServices>,
        registry: &'a ProviderRegistry,
    ) -> Self {
        Self {
            device,
            services,
            registry,
        }
    }

    /// 设备。
    #[must_use]
    pub fn device(&self) -> BackendDeviceId {
        self.device
    }

    /// 资源服务。
    #[must_use]
    pub fn services(&self) -> &dyn DeviceResourceServices {
        &*self.services
    }

    /// 取用绑定在本设备上的某项能力。依赖在这里解析完，算法拿到的是具体实例而不是
    /// 一个注册表。
    ///
    /// # Errors
    ///
    /// 设备已丢失返回 [`ErrorCode::DeviceLost`]；没有注册该能力时返回
    /// [`ErrorCode::Unsupported`]。
    pub fn bind<P: Protocol + ?Sized>(&self) -> Result<Arc<P>> {
        if self.services.device_lost() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::DeviceLost,
                "设备已丢失，不能再绑定能力",
            )
            .with("device", self.device.value()));
        }
        self.registry.acquire::<P>(self.device)
    }
}
