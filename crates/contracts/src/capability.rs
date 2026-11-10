// SPDX-License-Identifier: LicenseRef-Proprietary

//! 能力是可查询的事实，不是按厂商名字的猜测。
//!
//! 这里刻意不建立"整条流水线 backend"的枚举。编解码、图像处理、通用计算、推理和
//! 资源互操作是不同的能力维度：一块 NVIDIA GPU 上 CUDA 提供计算、NVDEC/NVENC 提供
//! 专用编解码，它们不是同一个开关的两个取值。把它们并成一个 backend 枚举，就等于
//! 宣布"选了 CUDA 就一定有硬件编码"。

use core::fmt;
use core::fmt::Write as _;

use pano_core::StageId;

/// 可扩展的能力标识。插件声明自己提供哪些能力的哪个版本。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CapabilityId {
    name: &'static str,
    version: u16,
}

impl CapabilityId {
    /// 以名称与版本构造。
    #[must_use]
    pub const fn new(name: &'static str, version: u16) -> Self {
        Self { name, version }
    }

    /// 名称。
    #[must_use]
    pub const fn name(self) -> &'static str {
        self.name
    }

    /// 版本。
    #[must_use]
    pub const fn version(self) -> u16 {
        self.version
    }

    /// 是否已指定。
    #[must_use]
    pub const fn valid(self) -> bool {
        !self.name.is_empty()
    }

    /// 形如 `VideoDecoding/v1`。
    #[must_use]
    pub fn describe(self) -> String {
        self.to_string()
    }
}

impl fmt::Display for CapabilityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/v{}", self.name, self.version)
    }
}

/// 内置能力。
pub mod capabilities {
    use super::CapabilityId;

    /// 视频解码（注册的是解码器工厂）。
    pub const VIDEO_DECODING: CapabilityId = CapabilityId::new("VideoDecoding", 1);
    /// 视频编码（注册的是编码器工厂）。
    pub const VIDEO_ENCODING: CapabilityId = CapabilityId::new("VideoEncoding", 1);
    /// 固定功能 2D 图像处理。
    pub const IMAGE_PROCESSING: CapabilityId = CapabilityId::new("ImageProcessing", 1);
    /// 按名字派发的 kernel。
    pub const COMPUTE_PROVIDING: CapabilityId = CapabilityId::new("ComputeProviding", 1);
    /// 推理。
    pub const INFERENCE_PROVIDING: CapabilityId = CapabilityId::new("InferenceProviding", 1);
    /// 跨资源域协商。
    pub const RESOURCE_INTEROP: CapabilityId = CapabilityId::new("ResourceInterop", 1);
    /// 映射与传输。
    pub const RESOURCE_ACCESS: CapabilityId = CapabilityId::new("ResourceAccess", 1);
    /// 设备资源服务。
    pub const DEVICE_RESOURCE_SERVICES: CapabilityId =
        CapabilityId::new("DeviceResourceServices", 1);
}

/// prepare 阶段找不到合法路径时的一项缺失。
///
/// 诊断必须回答三个问题：缺的是哪个 stage 的什么能力、有哪些候选、每个候选为什么被
/// 排除。"不支持"三个字不构成可执行的诊断。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MissingCapability {
    /// 需要这项能力的 stage。
    pub stage: StageId,
    /// 缺失的能力。
    pub capability: CapabilityId,
    /// 对这项能力的具体要求，例如 "HEVC Main10 编码" 或 "完整高精度模型组"。
    pub requirement: String,
}

/// 被排除的候选。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExcludedCandidate {
    /// provider 注册名。
    pub provider: String,
    /// 为什么排除。来自做出判断的那一方，不是由上层推测。
    pub reason: String,
}

/// 缺失能力的完整诊断。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MissingCapabilityReport {
    /// 缺失项。
    pub missing: Vec<MissingCapability>,
    /// 被排除的候选。
    pub excluded: Vec<ExcludedCandidate>,
}

impl MissingCapabilityReport {
    /// 没有任何缺失与排除。
    #[must_use]
    pub fn empty(&self) -> bool {
        self.missing.is_empty() && self.excluded.is_empty()
    }

    /// 多行的人类可读描述。
    #[must_use]
    pub fn describe(&self) -> String {
        if self.empty() {
            return "no missing capability".to_owned();
        }
        let mut out = String::from("missing capabilities:");
        for entry in &self.missing {
            let _ = write!(
                out,
                "\n  stage {} needs {}: {}",
                entry.stage.value(),
                entry.capability,
                entry.requirement
            );
        }
        if !self.excluded.is_empty() {
            out.push_str("\nexcluded candidates:");
            for candidate in &self.excluded {
                let _ = write!(out, "\n  {}: {}", candidate.provider, candidate.reason);
            }
        }
        out
    }
}
