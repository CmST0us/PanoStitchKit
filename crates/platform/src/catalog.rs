// SPDX-License-Identifier: LicenseRef-Proprietary

//! 设备目录与能力图。
//!
//! 平台层提供机制，运行时决定策略：这里回答"有什么、能不能连"，不回答"该用哪个、画质
//! 降不降"。

use pano_contracts::{
    CapabilityId, ComputeProviding, ComputeRequest, ExcludedCandidate, ImageOperationRequest,
    ImageProcessing, InferenceProviding, InferenceRequest, MissingCapability,
    MissingCapabilityReport, ResourceDomainId,
};
use pano_core::{Error, ErrorCode, Result, StageId, Status, domain};

use crate::device::{BackendDeviceId, DeviceDescriptor};
use crate::registry::ProviderRegistry;

/// 设备目录。
#[derive(Clone, Debug, Default)]
pub struct DeviceCatalog {
    devices: Vec<DeviceDescriptor>,
}

impl DeviceCatalog {
    /// 空目录。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 登记一台设备。
    ///
    /// # Errors
    ///
    /// 描述缺少标识或重复登记同一个 backend device 时返回
    /// [`ErrorCode::InvalidArgument`]。
    pub fn add(&mut self, device: DeviceDescriptor) -> Status {
        if !device.valid() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "设备描述缺少 physical 或 backend 标识",
            ));
        }
        if self
            .devices
            .iter()
            .any(|existing| existing.backend == device.backend)
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "重复注册同一个 backend device",
            )
            .with("backend", device.backend.value()));
        }
        self.devices.push(device);
        Ok(())
    }

    /// 全部设备。
    #[must_use]
    pub fn devices(&self) -> &[DeviceDescriptor] {
        &self.devices
    }

    /// 按 backend device 取描述。
    ///
    /// # Errors
    ///
    /// 未知设备返回 [`ErrorCode::InvalidArgument`]。
    pub fn device(&self, backend: BackendDeviceId) -> Result<DeviceDescriptor> {
        self.devices
            .iter()
            .find(|descriptor| descriptor.backend == backend)
            .cloned()
            .ok_or_else(|| {
                Error::new(
                    domain::PLATFORM,
                    ErrorCode::InvalidArgument,
                    "未知的 backend device",
                )
                .with("backend", backend.value())
            })
    }

    /// 两个 backend device 是否在同一块物理硬件上。
    ///
    /// 这只说明"是同一块卡"，不说明它们共享内存——后者必须走 `ResourceInterop` 逐边
    /// 协商。
    #[must_use]
    pub fn same_hardware(&self, a: BackendDeviceId, b: BackendDeviceId) -> bool {
        // 与 C++ 一致：同一 backend 出现多次时取最后一个。
        let left = self.devices.iter().rev().find(|d| d.backend == a);
        let right = self.devices.iter().rev().find(|d| d.backend == b);
        match (left, right) {
            (Some(left), Some(right)) => left.physical == right.physical,
            _ => false,
        }
    }

    /// 拥有该资源域的 backend device。
    #[must_use]
    pub fn devices_with_domain(&self, domain: ResourceDomainId) -> Vec<BackendDeviceId> {
        self.devices
            .iter()
            .filter(|descriptor| descriptor.has_domain(domain))
            .map(|descriptor| descriptor.backend)
            .collect()
    }
}

/// 某项能力在某个设备上的一个候选。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapabilityCandidate {
    /// provider 注册名。
    pub provider: String,
    /// 能力。
    pub capability: CapabilityId,
    /// 所在设备。
    pub device: BackendDeviceId,
}

/// 一项能力要求。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapabilityRequirement {
    /// 需要它的 stage。
    pub stage: StageId,
    /// 能力。
    pub capability: CapabilityId,
    /// 具体要求的说明。
    pub description: String,
    /// 空表示不限定设备。
    pub device: Option<BackendDeviceId>,
}

/// 已探测的能力图。它只陈述"谁在哪儿提供了什么"，筛选与排序留给 Runtime。
#[derive(Clone, Copy, Debug)]
pub struct CapabilityGraph<'a> {
    catalog: &'a DeviceCatalog,
    registry: &'a ProviderRegistry,
}

impl<'a> CapabilityGraph<'a> {
    /// 以目录与注册表构造。
    #[must_use]
    pub fn new(catalog: &'a DeviceCatalog, registry: &'a ProviderRegistry) -> Self {
        Self { catalog, registry }
    }

    /// 设备目录。
    #[must_use]
    pub fn catalog(&self) -> &'a DeviceCatalog {
        self.catalog
    }

    /// 该能力的全部候选。
    #[must_use]
    pub fn candidates(&self, capability: CapabilityId) -> Vec<CapabilityCandidate> {
        self.registry
            .candidates(capability)
            .into_iter()
            .map(|registration| CapabilityCandidate {
                provider: registration.id,
                capability: registration.capability,
                device: registration.device,
            })
            .collect()
    }

    /// 该能力在指定设备上的候选。
    #[must_use]
    pub fn candidates_on(
        &self,
        capability: CapabilityId,
        device: BackendDeviceId,
    ) -> Vec<CapabilityCandidate> {
        self.candidates(capability)
            .into_iter()
            .filter(|candidate| candidate.device == device)
            .collect()
    }

    /// 是否有任何 provider 提供该能力。
    #[must_use]
    pub fn provides(&self, capability: CapabilityId) -> bool {
        !self.registry.candidates(capability).is_empty()
    }

    /// 这个候选愿意承担这次 kernel 请求吗。
    ///
    /// **能力不等于能做这一步。** 只按能力筛候选，就会挑到一个注册了能力但一个 kernel
    /// 都不认的实现——编译成功，执行失败，而诊断里写的还是它。
    ///
    /// # Errors
    ///
    /// 找不到这个名字的 provider 时返回错误而不是 false：那是注册表与能力图不一致。
    pub fn accepts_compute(
        &self,
        candidate: &CapabilityCandidate,
        request: &ComputeRequest,
    ) -> Result<bool> {
        let provider = self
            .registry
            .acquire_named::<dyn ComputeProviding>(&candidate.provider)?;
        Ok(provider.supports(request))
    }

    /// 这个候选愿意承担这次推理请求吗。
    ///
    /// # Errors
    ///
    /// 同 [`CapabilityGraph::accepts_compute`]。
    pub fn accepts_inference(
        &self,
        candidate: &CapabilityCandidate,
        request: &InferenceRequest,
    ) -> Result<bool> {
        let provider = self
            .registry
            .acquire_named::<dyn InferenceProviding>(&candidate.provider)?;
        Ok(provider.supports(request))
    }

    /// 这个候选愿意承担这次 2D 操作吗。
    ///
    /// # Errors
    ///
    /// 同 [`CapabilityGraph::accepts_compute`]。
    pub fn accepts_image_operation(
        &self,
        candidate: &CapabilityCandidate,
        request: &ImageOperationRequest,
    ) -> Result<bool> {
        let provider = self
            .registry
            .acquire_named::<dyn ImageProcessing>(&candidate.provider)?;
        Ok(provider.supports(request))
    }

    /// 逐项检查所需能力。缺失时给出可执行的诊断：哪个 stage、缺什么、有哪些候选被
    /// 排除以及为什么。
    #[must_use]
    pub fn check(&self, requirements: &[CapabilityRequirement]) -> MissingCapabilityReport {
        let mut report = MissingCapabilityReport::default();
        for requirement in requirements {
            let found = match requirement.device {
                Some(device) => self.candidates_on(requirement.capability, device),
                None => self.candidates(requirement.capability),
            };
            if !found.is_empty() {
                continue;
            }
            report.missing.push(MissingCapability {
                stage: requirement.stage,
                capability: requirement.capability,
                requirement: requirement.description.clone(),
            });
            // 同一能力在别的设备上存在时，把它记成"被设备约束排除"，而不是让调用方
            // 以为这项能力根本不存在。
            if let Some(device) = requirement.device {
                for elsewhere in self.candidates(requirement.capability) {
                    report.excluded.push(ExcludedCandidate {
                        provider: elsewhere.provider,
                        reason: format!(
                            "只在 backend device {} 上可用，本次要求绑定到 {}",
                            elsewhere.device.value(),
                            device.value()
                        ),
                    });
                }
            }
        }
        report
    }
}
