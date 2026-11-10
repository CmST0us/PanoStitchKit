// SPDX-License-Identifier: LicenseRef-Proprietary

//! 资源域。
//!
//! 资源域回答的问题是："这块内存/纹理，谁能直接读它？"
//!
//! 这里刻意不用 `enum { CPU, DMA, Metal, CUDA }`。封闭枚举会让每接入一种新硬件就要
//! 改核心定义，更糟的是它诱导人写出 `if domain == CUDA` 这类按名字而不是按能力做
//! 决定的代码。同一块 GPU 上的 CUDA 域与 VAAPI 域也不能默认互通——"都有 GPU"不是
//! 同一内存空间的证明。

use core::fmt;

/// 可扩展的资源域标识。名字只用于诊断与相等判断，核心不解析它的内容。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ResourceDomainId(&'static str);

impl ResourceDomainId {
    /// 以稳定名称构造。
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }

    /// 域名。
    #[must_use]
    pub const fn name(self) -> &'static str {
        self.0
    }

    /// 是否已指定。
    #[must_use]
    pub const fn valid(self) -> bool {
        !self.0.is_empty()
    }
}

impl fmt::Display for ResourceDomainId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// 内置资源域。
pub mod domains {
    use super::ResourceDomainId;

    /// 可被 CPU 直接寻址的主机内存。这是唯一保证可映射的域。
    pub const HOST: ResourceDomainId = ResourceDomainId::new("host");
}
