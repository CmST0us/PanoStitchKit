// SPDX-License-Identifier: LicenseRef-Proprietary

//! 引用计数所有权。

use core::fmt;
use core::mem::ManuallyDrop;
use core::ptr::NonNull;

use pano_sys_apple as sys;

use crate::runtime::{Encode, MessageArguments, RawId, Sel, msg_send};
use crate::sel;

/// 持有一个对象的一份 +1 引用。析构时发送 `release`。
///
/// 相当于 C++ 中的 `RetainedMetalObject` 与 ARC 的强引用。`Id` 不是 `Send`：大多数
/// Objective-C 对象并不保证跨线程安全，需要跨线程的调用方在自己的类型上按具体类的
/// 线程语义另行论证。
///
/// # Invariants
///
/// `ptr` 指向一个存活的对象，且本值拥有它的一份引用计数。
pub struct Id {
    ptr: NonNull<sys::objc_object>,
}

impl Id {
    /// 接管一个已经是 +1 的引用（`alloc`/`new`/`copy` 系列方法的返回值）。nil 返回
    /// `None`。
    ///
    /// # Safety
    ///
    /// `ptr` 为 nil，或指向一个存活的对象，且调用方拥有它的一份引用并把它转交给返回值。
    #[must_use]
    pub unsafe fn from_retained(ptr: RawId) -> Option<Self> {
        // INVARIANT: 调用方保证非空指针指向存活对象且转交了一份引用。
        NonNull::new(ptr).map(|ptr| Self { ptr })
    }

    /// 对一个不归调用方所有的对象发送 `retain` 并持有它。nil 返回 `None`。
    ///
    /// # Safety
    ///
    /// `ptr` 为 nil，或指向一个存活的对象。
    #[must_use]
    pub unsafe fn retain(ptr: RawId) -> Option<Self> {
        let ptr = NonNull::new(ptr)?;
        // SAFETY: 对象存活；`retain` 返回接收者本身。
        let retained: RawId = unsafe { msg_send(ptr.as_ptr(), sel!("retain"), ()) };
        // SAFETY: `retain` 刚给出一份 +1 引用。
        unsafe { Self::from_retained(retained) }
    }

    /// 原始指针。所有权不变。
    #[must_use]
    pub fn as_ptr(&self) -> RawId {
        self.ptr.as_ptr()
    }

    /// 放弃所有权，返回原始指针。调用方负责之后的 `release`。
    #[must_use]
    pub fn into_raw(self) -> RawId {
        ManuallyDrop::new(self).ptr.as_ptr()
    }

    /// 向这个对象发送消息。
    ///
    /// # Safety
    ///
    /// 同 [`msg_send`]：对象响应 `sel`，`A` 与 `R` 与方法声明逐一一致，且方法本身的前置
    /// 条件成立。
    pub unsafe fn send<R: Encode, A: MessageArguments>(&self, sel: Sel, args: A) -> R {
        // SAFETY: 按类型不变量对象存活；其余前置条件由调用方保证。
        unsafe { msg_send(self.as_ptr(), sel, args) }
    }
}

impl Clone for Id {
    fn clone(&self) -> Self {
        // SAFETY: 按类型不变量对象存活；`retain` 返回接收者本身并增加一份引用。
        let retained: RawId = unsafe { msg_send(self.as_ptr(), sel!("retain"), ()) };
        // INVARIANT: `retain` 的返回值就是同一个非空对象，新值拥有刚增加的那份引用。
        Self {
            ptr: NonNull::new(retained).unwrap_or(self.ptr),
        }
    }
}

impl Drop for Id {
    fn drop(&mut self) {
        // SAFETY: 按类型不变量对象存活且本值拥有一份引用，这里归还它。
        unsafe { msg_send::<(), ()>(self.as_ptr(), sel!("release"), ()) };
    }
}

impl fmt::Debug for Id {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Id").field(&self.ptr).finish()
    }
}
