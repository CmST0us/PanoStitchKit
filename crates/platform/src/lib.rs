// SPDX-License-Identifier: LicenseRef-Proprietary

//! 聚合设备与能力，绑定资源服务。
//!
//! 依赖 `pano-contracts`；不包含任何供应商代码，也不决定配方、画质与回退政策。平台层
//! 提供机制，运行时决定策略：这里回答"有什么、能不能连"，不回答"该用哪个、画质降
//! 不降"。

pub mod catalog;
pub mod device;
pub mod device_services;
pub mod device_session;
pub mod registry;
pub mod upload;

pub use catalog::{CapabilityCandidate, CapabilityGraph, CapabilityRequirement, DeviceCatalog};
pub use device::{BackendDeviceId, DeviceDescriptor, PhysicalDeviceId};
pub use device_services::{DeviceServicesEntry, DeviceServicesSet};
pub use device_session::DeviceSession;
pub use registry::{
    Protocol, ProviderFactory, ProviderInstance, ProviderLifetime, ProviderRegistration,
    ProviderRegistry,
};
pub use upload::{DomainTransfer, DomainUploader};
