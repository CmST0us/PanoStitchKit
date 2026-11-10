// SPDX-License-Identifier: LicenseRef-Proprietary

//! 自动释放池。

use core::ptr;

use crate::runtime::{Class, RawId, msg_send};
use crate::sel;

/// 一段作用域的自动释放池，与 C++ 的 `AutoreleasePool` 相同：构造时
/// `[[NSAutoreleasePool alloc] init]`，析构时 `release`（即排空）。
///
/// Foundation 尚未加载时池为空操作，与 C++ 一致。池是线程局部的栈结构，所以本类型
/// 不是 `Send`；池必须按创建的逆序销毁，用 [`autoreleasepool`] 可以保证这一点。
///
/// 池中被 autorelease 的对象在池销毁后失效：从池内拿到的、不归调用方所有的指针不得
/// 带出作用域，需要时用 [`Id::retain`](crate::Id::retain) 持有。
///
/// # Invariants
///
/// `pool` 为空，或是本值创建且尚未释放的 `NSAutoreleasePool` 实例。
#[derive(Debug)]
pub struct AutoreleasePool {
    pool: RawId,
}

impl AutoreleasePool {
    /// 压入一个新的池。
    #[must_use]
    pub fn new() -> Self {
        let Some(class) = Class::get(c"NSAutoreleasePool") else {
            // INVARIANT: 空池。
            return Self {
                pool: ptr::null_mut(),
            };
        };
        // SAFETY: `NSAutoreleasePool` 响应 `+alloc`，返回 `id`。
        let allocated: RawId = unsafe { class.send(sel!("alloc"), ()) };
        // SAFETY: `allocated` 是刚分配的实例（或 nil），`-init` 返回 `id`。
        let pool: RawId = unsafe { msg_send(allocated, sel!("init"), ()) };
        // INVARIANT: `pool` 是本值创建的池或空。
        Self { pool }
    }
}

impl Default for AutoreleasePool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        if self.pool.is_null() {
            return;
        }
        // SAFETY: 按类型不变量 `pool` 是本值创建且未释放的池；`release` 排空并销毁它。
        unsafe { msg_send::<(), ()>(self.pool, sel!("release"), ()) };
    }
}

/// 在一个新的自动释放池中执行 `body`，返回后排空该池。
///
/// `body` 的返回值不应包含池内 autorelease 的原始指针。
pub fn autoreleasepool<T>(body: impl FnOnce() -> T) -> T {
    let _pool = AutoreleasePool::new();
    body()
}
