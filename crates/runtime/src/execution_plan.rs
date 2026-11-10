// SPDX-License-Identifier: LicenseRef-Proprietary

//! 执行计划是可解释的结论，不是一个 backend 名字。
//!
//! 它必须能回答：每个 stage 用了哪个 provider、在哪个设备和资源域上、阶段之间是共享
//! 还是复制、复制了多少字节、预留了多少内存。据此才能验证"主图没有 CPU 往返"这类
//! 说法——把这三件不同的事统一打印成 zero-copy=true，等于宣布它们不可验证。

use core::fmt::Write as _;

use pano_contracts::{
    CapabilityId, ComputeRequest, ImageDescriptor, ImageOperationRequest, InferenceRequest,
    InteropKind, ResourceDomainId,
};
use pano_core::StageId;
use pano_platform::BackendDeviceId;

/// 计划中的一个 stage：逻辑要求已经绑定到具体实现。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedStage {
    /// stage。
    pub stage: StageId,
    /// 名字。
    pub name: String,
    /// 能力。
    pub capability: CapabilityId,
    /// 具体 provider。
    pub provider: String,
    /// 所在设备。
    pub device: BackendDeviceId,
    /// 输出所在资源域。
    pub domain: ResourceDomainId,
    /// 输出描述。
    pub output: ImageDescriptor,
    /// 该 stage 产出几张同描述的输出面。
    pub output_count: u32,
    /// 该 stage 是否由加速实现承担。软件替代必须能被看见。
    pub accelerated: bool,
    /// 该 stage **所有**输出面的字节数合计，计入预算。
    pub output_bytes: u64,
    /// 编译期用过的 kernel 探针。它是这一步形状的**唯一来源**：编译时用它筛候选，执行
    /// 时用它派发。
    pub compute_probe: Option<ComputeRequest>,
    /// 推理探针。
    pub inference_probe: Option<InferenceRequest>,
    /// 2D 探针。
    pub image_probe: Option<ImageOperationRequest>,
    /// 跨设备 kernel 的输入设备。
    pub input_device: Option<BackendDeviceId>,
    /// 跨设备 kernel 的输入域。
    pub input_domain: Option<ResourceDomainId>,
}

impl Default for PlannedStage {
    fn default() -> Self {
        Self {
            stage: StageId::default(),
            name: String::new(),
            capability: CapabilityId::default(),
            provider: String::new(),
            device: BackendDeviceId::default(),
            domain: ResourceDomainId::default(),
            output: ImageDescriptor::default(),
            output_count: 1,
            accelerated: false,
            output_bytes: 0,
            compute_probe: None,
            inference_probe: None,
            image_probe: None,
            input_device: None,
            input_domain: None,
        }
    }
}

impl PlannedStage {
    /// 消费输入的设备：声明了输入设备时是它，否则是本 stage 的设备。
    #[must_use]
    pub fn consuming_device(&self) -> BackendDeviceId {
        self.input_device.unwrap_or(self.device)
    }

    /// 消费输入的资源域。
    #[must_use]
    pub fn consuming_domain(&self) -> ResourceDomainId {
        self.input_domain.unwrap_or(self.domain)
    }
}

/// 两个 stage 之间的连接。`NativeShare` 之外的每一条都要计入传输量。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedTransfer {
    /// 上游 stage。
    pub from: StageId,
    /// 下游 stage。
    pub to: StageId,
    /// 连接种类。
    pub kind: InteropKind,
    /// 传输字节数。
    pub bytes: u64,
}

impl Default for PlannedTransfer {
    fn default() -> Self {
        Self {
            from: StageId::default(),
            to: StageId::default(),
            kind: InteropKind::NativeShare,
            bytes: 0,
        }
    }
}

// 稳定的顺序敏感散列。同一份计划在任何机器上得到同一个指纹。
fn mix(hash: &mut u64, value: u64) {
    *hash ^= value
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(*hash << 6)
        .wrapping_add(*hash >> 2);
}

fn mix_text(hash: &mut u64, text: &str) {
    for byte in text.bytes() {
        mix(hash, u64::from(byte));
    }
}

fn interop_ordinal(kind: InteropKind) -> u64 {
    match kind {
        InteropKind::NativeShare => 0,
        InteropKind::DeviceCopy => 1,
        InteropKind::HostTransfer => 2,
        InteropKind::Unsupported => 3,
    }
}

/// 冻结后的计划。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExecutionPlan {
    stages: Vec<PlannedStage>,
    transfers: Vec<PlannedTransfer>,
    reserved_bytes: u64,
    prefer_high_capacity_cores: bool,
    fingerprint: u64,
}

impl ExecutionPlan {
    /// 冻结并计算指纹。
    #[must_use]
    pub fn new(
        stages: Vec<PlannedStage>,
        transfers: Vec<PlannedTransfer>,
        reserved_bytes: u64,
        prefer_high_capacity_cores: bool,
    ) -> Self {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for stage in &stages {
            mix(&mut hash, u64::from(stage.stage.value()));
            mix_text(&mut hash, &stage.provider);
            mix_text(&mut hash, stage.capability.name());
            mix(&mut hash, u64::from(stage.capability.version()));
            mix(&mut hash, stage.device.value());
            mix_text(&mut hash, stage.domain.name());
            if stage.input_device.is_some() {
                mix(&mut hash, stage.consuming_device().value());
                mix_text(&mut hash, stage.consuming_domain().name());
            }
            // 张数进指纹：同样的描述出一张还是出两张，是两份不同的计划。
            mix(&mut hash, u64::from(stage.output_count));
            mix(&mut hash, u64::from(stage.output.width));
            mix(&mut hash, u64::from(stage.output.height));
            mix(&mut hash, u64::from(stage.output.bits_per_sample));
            mix(&mut hash, u64::from(stage.accelerated));
        }
        for transfer in &transfers {
            mix(&mut hash, u64::from(transfer.from.value()));
            mix(&mut hash, u64::from(transfer.to.value()));
            mix(&mut hash, interop_ordinal(transfer.kind));
            mix(&mut hash, transfer.bytes);
        }
        mix(&mut hash, reserved_bytes);
        // 策略也进指纹：换了 CPU 偏好就是换了一份计划。
        mix(&mut hash, u64::from(prefer_high_capacity_cores));
        Self {
            stages,
            transfers,
            reserved_bytes,
            prefer_high_capacity_cores,
            fingerprint: hash,
        }
    }

    /// 全部 stage，按执行顺序。
    #[must_use]
    pub fn stages(&self) -> &[PlannedStage] {
        &self.stages
    }

    /// 全部连接。
    #[must_use]
    pub fn transfers(&self) -> &[PlannedTransfer] {
        &self.transfers
    }

    /// 预留的内存总量。
    #[must_use]
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// 执行线程要不要收窄到容量最大的那一组 CPU 上。来自策略，**冻结在计划里**。
    #[must_use]
    pub fn prefer_high_capacity_cores(&self) -> bool {
        self.prefer_high_capacity_cores
    }

    fn bytes_of(&self, kind: InteropKind) -> u64 {
        self.transfers
            .iter()
            .filter(|transfer| transfer.kind == kind)
            .fold(0u64, |total, transfer| total.saturating_add(transfer.bytes))
    }

    /// 经主机内存传输的字节数。
    #[must_use]
    pub fn host_transfer_bytes(&self) -> u64 {
        self.bytes_of(InteropKind::HostTransfer)
    }

    /// 设备内复制的字节数。
    #[must_use]
    pub fn device_copy_bytes(&self) -> u64 {
        self.bytes_of(InteropKind::DeviceCopy)
    }

    /// 是否存在主机传输。
    #[must_use]
    pub fn has_host_transfer(&self) -> bool {
        self.host_transfer_bytes() != 0
    }

    /// 计划指纹。相同的图、策略与 provider 集合得到相同指纹。
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// 多行的人类可读描述。
    #[must_use]
    pub fn describe(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "plan fingerprint={:x}", self.fingerprint);
        for stage in &self.stages {
            let _ = writeln!(
                out,
                "  stage {} {}: {} on device {}/{} -> {}{}",
                stage.stage.value(),
                stage.name,
                stage.provider,
                stage.device.value(),
                stage.domain.name(),
                stage.output,
                if stage.accelerated {
                    " [accelerated]"
                } else {
                    " [software]"
                }
            );
        }
        for stage in &self.stages {
            if stage.input_device.is_some() {
                let _ = writeln!(
                    out,
                    "  stage {} input device {}/{}",
                    stage.stage.value(),
                    stage.consuming_device().value(),
                    stage.consuming_domain().name()
                );
            }
        }
        for transfer in &self.transfers {
            let _ = write!(
                out,
                "  edge {} -> {}: {}",
                transfer.from.value(),
                transfer.to.value(),
                transfer.kind
            );
            if transfer.bytes != 0 {
                let _ = write!(out, " {} bytes", transfer.bytes);
            }
            out.push('\n');
        }
        // 三个结论分别报告，不合并成一个 zero-copy 布尔值。
        let _ = write!(
            out,
            "  reserved={} bytes\n  hostTransfer={} bytes\n  deviceCopy={} bytes\n  \
             performance: not measured by the compiler",
            self.reserved_bytes,
            self.host_transfer_bytes(),
            self.device_copy_bytes()
        );
        out
    }
}
