// SPDX-License-Identifier: LicenseRef-Proprietary

//! Objective-C 运行时的薄封装，供 Metal、VideoToolbox 与 Core ML provider 共用。
//!
//! 与 C++ 的 `objc_runtime.hpp` 一样，这里**不**使用 Objective-C 语法，而是通过
//! `objc_getClass`、`sel_registerName` 与 `objc_msgSend` 调用。理由也一样：调用方
//! 都是普通的 Rust 代码，非 Apple 平台上本 crate 为空，调用方用
//! `cfg(target_vendor = "apple")` 选择"如实报告不可用"的实现。
//!
//! # 组成
//!
//! - [`Sel`]、[`sel!`]：选择子与按调用点缓存的选择子。
//! - [`Class`]：类对象查找。
//! - [`msg_send`]、[`Id::send`]：带类型的消息发送。返回类型与参数类型由调用方给出，
//!   必须与目标方法的声明完全一致——`objc_msgSend` 没有类型信息，写错会得到一个按
//!   错误 ABI 解读的寄存器值，而不是编译错误。
//! - [`Id`]：持有一个 +1 引用计数的对象，析构时发送 `release`。
//! - [`AutoreleasePool`]、[`autoreleasepool`]：一段作用域的自动释放池。
//! - [`foundation`]：`NSString`、`NSError`、`NSURL`、`NSNumber`、`NSArray`、
//!   `NSDictionary`、`NSProcessInfo` 的常用操作。
//!
//! # 所有权约定
//!
//! 遵循 Cocoa 的命名规则：`alloc`、`new`、`copy`、`mutableCopy` 开头的方法返回 +1
//! 引用，用 [`Id::from_retained`] 接管；其余方法返回的对象不归调用方所有（通常已被
//! autorelease），要越过当前自动释放池使用时用 [`Id::retain`] 显式持有。
//!
//! # 平台
//!
//! 所有消息都经由 `objc_msgSend` 发送，与 C++ 实现一致。这在 arm64 上对任意返回类型
//! 都正确；在 `x86_64` 上，按内存返回的大结构体需要 `objc_msgSend_stret`，本 crate
//! 与 C++ 一样不处理这种情况，调用方不应以大结构体作为返回类型。
//!
//! 需要 Foundation 类的操作要求 Foundation 已加载（链接或 `dlopen`）；类查找失败时
//! 这些操作返回 `None` 而不是向空类发送消息。

#![cfg(target_vendor = "apple")]

pub mod foundation;
mod id;
mod pool;
mod runtime;

pub use id::Id;
pub use pool::{AutoreleasePool, autoreleasepool};
pub use runtime::{
    Bool, Class, Encode, MessageArguments, RawId, Sel, SelectorCache, bool_from, msg_send,
};

#[doc(hidden)]
pub use runtime::selector_name as __selector_name;

/// 注册一个选择子，并在调用点缓存结果。
///
/// 参数是选择子名的字符串字面量，例如 `sel!("setTexture:atIndex:")`。名字中含 NUL
/// 时编译失败。
#[macro_export]
macro_rules! sel {
    ($name:literal) => {{
        const NAME: &::core::ffi::CStr = $crate::__selector_name(concat!($name, "\0").as_bytes());
        static CACHE: $crate::SelectorCache = $crate::SelectorCache::new(NAME);
        CACHE.get()
    }};
}
