// SPDX-License-Identifier: LicenseRef-Proprietary

//! 原生布局对核心是不透明的。
//!
//! tiling、DRM modifier、压缩布局、texture target 这些东西只有产生它们的 adapter 能
//! 解释。运行时把 token 原样传进协商，据此判断两端能否直连；它不解析 Linux 或 GPU
//! 的字段，也不因为两个 token 的宽高相同就认为布局兼容。只有拿到有效线性视图之后，
//! 地址和 stride 才有意义。

use core::fmt;

/// adapter 拥有的布局描述。核心只做相等判断与传递。
///
/// 相同 producer 且相同 payload 才算同一布局。不同 producer 的 token 一律视为不同，
/// 即使 payload 数值相等——它们的编码互不相干。
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct NativeLayoutToken {
    producer: String,
    payload: u64,
}

impl NativeLayoutToken {
    /// 线性布局：没有原生 tiling，任何拿到映射的一方都能按 stride 解释。
    #[must_use]
    pub const fn linear_layout() -> Self {
        Self {
            producer: String::new(),
            payload: 0,
        }
    }

    /// `producer` 是产生该布局的 adapter 标识，`payload` 是它自己的编码。
    #[must_use]
    pub fn new(producer: impl Into<String>, payload: u64) -> Self {
        Self {
            producer: producer.into(),
            payload,
        }
    }

    /// 是否线性布局。
    #[must_use]
    pub fn linear(&self) -> bool {
        self.producer.is_empty()
    }

    /// 产生该布局的 adapter。
    #[must_use]
    pub fn producer(&self) -> &str {
        &self.producer
    }

    /// adapter 自己的编码。
    #[must_use]
    pub fn payload(&self) -> u64 {
        self.payload
    }

    /// 人类可读的描述。
    #[must_use]
    pub fn describe(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for NativeLayoutToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.linear() {
            return f.write_str("linear");
        }
        write!(f, "{}#{}", self.producer, self.payload)
    }
}
