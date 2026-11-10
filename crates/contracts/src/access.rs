// SPDX-License-Identifier: LicenseRef-Proprietary

//! 访问能力。
//!
//! 访问能力是分别协商的。"支持 Buffer" 不能推导出"可以 CPU 映射"，更不能推导出
//! "可以导出给别的设备"。这四件事互相独立：
//!
//! ```text
//! 直接 host 映射 ≠ 设备内复制 ≠ host readback ≠ 跨域共享
//! ```
//!
//! 把它们合成一个 bool 是这类系统里最贵的错误之一：它会让"零拷贝"这种说法失去
//! 可验证性。

use core::fmt;
use core::ops::{BitAnd, BitOr, BitOrAssign, Not};

/// 访问能力的位集合。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Access(u32);

impl Access {
    /// 空集合。
    pub const NONE: Self = Self(0);
    /// 设备可读。
    pub const DEVICE_READ: Self = Self(1 << 0);
    /// 设备可写。
    pub const DEVICE_WRITE: Self = Self(1 << 1);
    /// 存在有效的直接 host 映射。设备私有纹理通常不具备。
    pub const HOST_MAPPABLE: Self = Self(1 << 2);
    /// 可以作为设备内复制的源。
    pub const DEVICE_COPY_SOURCE: Self = Self(1 << 3);
    /// 可以作为设备内复制的目标。
    pub const DEVICE_COPY_TARGET: Self = Self(1 << 4);
    /// 可以导出给其他资源域。能否真正导入由目标域的 adapter 判定。
    pub const EXPORTABLE: Self = Self(1 << 5);
    /// 可以作为渲染目标。纹理有，Buffer 通常没有。
    pub const RENDER_TARGET: Self = Self(1 << 6);

    /// 以原始位构造。
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// 原始位。
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// `self` 是否包含 `required` 的全部位。
    #[must_use]
    pub const fn contains(self, required: Self) -> bool {
        self.0 & required.0 == required.0
    }

    /// 是否非空。
    #[must_use]
    pub const fn any(self) -> bool {
        self.0 != 0
    }

    /// 人类可读的描述，如 `deviceRead|hostMappable`。
    #[must_use]
    pub fn describe(self) -> String {
        self.to_string()
    }
}

impl BitOr for Access {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for Access {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl Not for Access {
    type Output = Self;
    fn not(self) -> Self {
        Self(!self.0)
    }
}

impl BitOrAssign for Access {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl fmt::Display for Access {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.any() {
            return f.write_str("none");
        }
        let flags = [
            (Self::DEVICE_READ, "deviceRead"),
            (Self::DEVICE_WRITE, "deviceWrite"),
            (Self::HOST_MAPPABLE, "hostMappable"),
            (Self::DEVICE_COPY_SOURCE, "copySrc"),
            (Self::DEVICE_COPY_TARGET, "copyDst"),
            (Self::EXPORTABLE, "exportable"),
            (Self::RENDER_TARGET, "renderTarget"),
        ];
        let mut first = true;
        for (flag, name) in flags {
            if self.contains(flag) {
                if !first {
                    f.write_str("|")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        Ok(())
    }
}
