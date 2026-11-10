// SPDX-License-Identifier: LicenseRef-Proprietary

//! 非图像的设备缓冲。
//!
//! 纹理不必可字节寻址，Buffer 不必能作为 render target，因此两者是不同类型而不是同一
//! 个"内存块"加几个标志位。配方的 kernel 需要**网格、遮罩、逐列补偿因子**这些既不是
//! 图像、也塞不进一段标量参数的东西，它们走这里。
//!
//! ## 它与 `ImageSurface` 共用同一套资源机制
//!
//! 同样的 [`ResourceLease`]：同样的资源域、同样的 [`Completion`]（持有句柄不等于可以
//! 读）、同样由 `ResourceInterop` 协商跨域。**不要**为缓冲另起一套生命周期规则——两套
//! 规则的交界处是所有 use-after-free 的温床。
//!
//! ## 描述里没有"用途"标志位
//!
//! 用途由**谁在用它**决定——kernel 的名字约定了第几个缓冲是什么，provider 对着名字
//! 校验。

use core::fmt;

use crate::completion::Completion;
use crate::resource::ResourceLease;
use crate::resource_domain::ResourceDomainId;

/// 一段设备缓冲的逻辑描述。这里没有地址，也没有后端的用途枚举。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BufferDescriptor {
    /// 字节数。
    pub byte_size: u64,
    /// 元素跨度。为 0 表示这段字节不按元素寻址（例如一整块 uniform）。非零时
    /// `byte_size` 必须是它的整数倍——否则末尾会留下半个元素，而那在着色器里读出来
    /// 是垃圾而不是错误。
    pub element_stride: u32,
}

impl BufferDescriptor {
    /// 非空且按元素整除。
    #[must_use]
    pub fn valid(&self) -> bool {
        if self.byte_size == 0 {
            return false;
        }
        if self.element_stride == 0 {
            return true;
        }
        self.byte_size % u64::from(self.element_stride) == 0
    }

    /// 元素个数。不按元素寻址时为 0。
    #[must_use]
    pub fn element_count(&self) -> usize {
        if self.element_stride == 0 {
            0
        } else {
            (self.byte_size / u64::from(self.element_stride)) as usize
        }
    }

    /// 人类可读的描述。
    #[must_use]
    pub fn describe(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for BufferDescriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} 字节", self.byte_size)?;
        if self.element_stride != 0 {
            write!(f, "（{} × {}）", self.element_count(), self.element_stride)?;
        }
        Ok(())
    }
}

/// 一段缓冲的存储。句柄不透明：它持有租约，不暴露原生对象。
#[derive(Clone, Debug, Default)]
pub struct BufferSurface {
    descriptor: BufferDescriptor,
    lease: ResourceLease,
}

impl BufferSurface {
    /// 以描述与租约构造。
    #[must_use]
    pub fn new(descriptor: BufferDescriptor, lease: ResourceLease) -> Self {
        Self { descriptor, lease }
    }

    /// 描述与租约都有效。
    #[must_use]
    pub fn valid(&self) -> bool {
        self.descriptor.valid() && self.lease.valid()
    }

    /// 逻辑描述。
    #[must_use]
    pub fn descriptor(&self) -> &BufferDescriptor {
        &self.descriptor
    }

    /// 租约。
    #[must_use]
    pub fn lease(&self) -> &ResourceLease {
        &self.lease
    }

    /// 所在资源域。
    #[must_use]
    pub fn domain(&self) -> ResourceDomainId {
        self.lease.domain()
    }

    /// 字节何时可读。与图像同一条规则：持有句柄不等于可以读。
    #[must_use]
    pub fn ready(&self) -> &Completion {
        self.lease.ready()
    }
}

/// 一次有效的 host 映射所产生的线性视图。
///
/// 生存期即映射的作用域：析构即 unmap。缓存一致性由 adapter 负责，与设备任务是否
/// 完成无关。
pub trait MappedBufferView {
    /// 映射首地址。在本视图存活期间有效。
    fn data(&self) -> *mut u8;
    /// 映射字节数。
    fn byte_size(&self) -> u64;
    /// 逻辑描述。
    fn descriptor(&self) -> &BufferDescriptor;
}
