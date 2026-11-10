// SPDX-License-Identifier: LicenseRef-Proprietary

//! GLES 后端的设备发现。
//!
//! 探测只做一次设备查询就立刻释放：**不建立长期资源**。发现阶段建出一个上下文并留着，
//! 会让"看看有什么"变成"占住一块 GPU"，而调用方此时还没决定用不用它。
//!
//! 没有可用设备**不是错误**：返回 `None`。调用方据此决定走 CPU 实现或另一个 provider。
//!
//! ## 与 `DeviceDescriptor` 的对应
//!
//! - `PhysicalDeviceId` 取 renderer 字符串——这是 GLES 能给出的全部硬件身份，不足以跨
//!   API 认出同一块卡。因此**不要**用它去推断 GLES 设备与 CUDA 设备是不是同一块硬件。
//! - `BackendDeviceId` 固定为 "gles"：一个进程里只有一条 GLES 链路。
//! - 资源域只声明 host。DMA-BUF 的可达性必须由两端 adapter 逐边协商，不能凭"都是
//!   GPU"推断。

use pano_contracts::domains;
use pano_platform::{BackendDeviceId, DeviceDescriptor, PhysicalDeviceId};

use crate::context::GlesContext;

/// 把名字映射成一个稳定的 64 位身份令牌（FNV-1a）。
///
/// 它**不是**硬件指纹：同一台机器上重复运行会得到同一个值，但两个不同 API 看到同一块
/// 卡时给出的名字通常不同。0 被保留给"未指定"，所以碰到 0 时退到 1。
fn identity_token(name: &str) -> u64 {
    let mut hash: u64 = 14_695_981_039_346_656_037;
    for &byte in name.as_bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211);
    }
    if hash == 0 { 1 } else { hash }
}

/// GLES 设备的可诊断属性。比 `DeviceDescriptor` 多出来的几项是**选择依据**，不是身份。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceProbe {
    /// `GL_RENDERER`。
    pub renderer: String,
    /// `GL_VENDOR`。
    pub vendor: String,
    /// `GL_VERSION`。
    pub api_version: String,
    /// `GL_MAX_TEXTURE_SIZE`。
    pub max_texture_size: usize,
    /// `GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS`。
    pub max_compute_invocations: usize,
    /// 为 true 时这条链路能跑出正确结果，但比 host provider 还慢——调用方据此拒绝把它
    /// 当硬件加速用。
    pub software_rasterizer: bool,
}

impl DeviceProbe {
    /// 平台层的设备描述。
    #[must_use]
    pub fn descriptor(&self) -> DeviceDescriptor {
        DeviceDescriptor {
            // renderer 是 GLES 能给出的全部硬件身份；跨 API 的 sameHardware() 判断因此只会
            // 是"不同"——那是保守的正确答案，不是缺陷。
            physical: PhysicalDeviceId::new(identity_token(&self.renderer)),
            backend: BackendDeviceId::new(identity_token("gles")),
            name: self.renderer.clone(),
            driver: self.api_version.clone(),
            // 只声明 host 域。凭"都是 GPU"推断出来的共享会在跨厂商时静默产生错图。
            domains: vec![domains::HOST],
        }
    }
}

/// 探测 GLES 设备。没有可用 GLES 时返回 `None`，不是错误。
#[must_use]
pub fn probe_device() -> Option<DeviceProbe> {
    // 建一个上下文、读完信息就析构。探测不留资源。
    let mut context = GlesContext::new();
    context.initialize().ok()?;
    let info = context.device_info();
    Some(DeviceProbe {
        renderer: info.renderer.clone(),
        vendor: info.vendor.clone(),
        api_version: info.api_version.clone(),
        max_texture_size: info.max_texture_size,
        max_compute_invocations: info.max_compute_invocations,
        software_rasterizer: info.software_rasterizer,
    })
}
