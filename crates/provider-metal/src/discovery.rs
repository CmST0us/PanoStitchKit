// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 后端的设备发现。与 GLES 那条同一形状：探测一次、立刻释放，没有设备时返回
//! `None` 而不是错误。
//!
//! - `PhysicalDeviceId`：取设备名。Apple 的设备名在同一台机器上是唯一的。
//! - `BackendDeviceId`：固定为 "metal"。
//! - `ResourceDomainId`：只声明 host 域；`IOSurface` / 共享存储的可达性由 adapter 逐边协商。

use pano_contracts::domains;
use pano_platform::device::{BackendDeviceId, DeviceDescriptor, PhysicalDeviceId};

use crate::context::MetalContext;

// 把名字映射成一个稳定的 64 位身份。
//
// 说清它**不是**什么：这是一个身份**令牌**，不是硬件指纹。同一台机器上重复运行会得到同一
// 个值，所以可以跨会话比较；但两个不同 API 看到同一块卡时给出的名字通常不同，因此**不能**
// 用它去判断 GLES 设备与 CUDA 设备是不是同一块硬件。
//
// 0 被 Identifier 保留给"未指定"，所以碰到 0 时退到 1。
fn identity_token(name: &str) -> u64 {
    let mut hash: u64 = 14_695_981_039_346_656_037;
    for &byte in name.as_bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211);
    }
    if hash == 0 { 1 } else { hash }
}

/// 一次探测的结果。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceProbe {
    /// 设备名。
    pub device_name: String,
}

impl DeviceProbe {
    /// 设备描述。
    #[must_use]
    pub fn descriptor(&self) -> DeviceDescriptor {
        DeviceDescriptor {
            physical: PhysicalDeviceId::new(identity_token(&self.device_name)),
            backend: BackendDeviceId::new(identity_token("metal")),
            name: self.device_name.clone(),
            driver: "Metal".to_owned(),
            domains: vec![domains::HOST],
        }
    }
}

/// 探测系统默认的 Metal 设备。没有时返回 `None`。
#[must_use]
pub fn probe_device() -> Option<DeviceProbe> {
    let context = MetalContext::new();
    // 空着色器源码：探测只要设备与队列，不编译任何东西。
    context.initialize("", true).ok()?;
    let device_name = context.device_name();
    if device_name.is_empty() {
        return None;
    }
    Some(DeviceProbe { device_name })
}
