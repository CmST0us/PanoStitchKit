// SPDX-License-Identifier: LicenseRef-Proprietary

//! 选择子、类与带类型的消息发送。

use core::ffi::CStr;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicPtr, Ordering};

use pano_sys_apple as sys;

use crate::id::Id;

/// 原始对象指针（Objective-C 的 `id`）。可以为 nil。
pub type RawId = sys::id;

/// Objective-C 的 `BOOL`。arm64 上是 `bool`，`x86_64` 上是 `signed char`。
pub type Bool = sys::BOOL;

/// 把 [`Bool`] 转成 `bool`。两种平台表示都按"非零即真"解释。
#[must_use]
pub fn bool_from(value: Bool) -> bool {
    i32::from(value) != 0
}

/// 一个已注册的选择子。
///
/// # Invariants
///
/// `0` 是 `sel_registerName` 的返回值。运行时保证它非空：注册失败时运行时直接终止
/// 进程而不是返回空指针。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Sel(sys::SEL);

// SAFETY: 选择子是运行时内部驻留的不可变全局值，任何线程都可以使用。
unsafe impl Send for Sel {}
// SAFETY: 同上，选择子没有可变状态。
unsafe impl Sync for Sel {}

impl Sel {
    /// 按名字注册（或查找已注册的）选择子。
    #[must_use]
    pub fn register(name: &CStr) -> Self {
        // SAFETY: `name` 是以 NUL 结尾的有效 C 字符串；`sel_registerName` 线程安全。
        let raw = unsafe { sys::sel_registerName(name.as_ptr()) };
        // INVARIANT: 运行时对注册失败直接终止进程，返回值非空。
        Self(raw)
    }

    /// 原始选择子。
    #[must_use]
    pub fn as_raw(self) -> sys::SEL {
        self.0
    }
}

/// 按调用点缓存的选择子，由 [`sel!`](crate::sel) 使用。
///
/// 第一次 [`SelectorCache::get`] 时注册，之后直接读缓存。并发的首次调用会各自注册
/// 一次，但 `sel_registerName` 对同名返回同一个值，所以结果一致。
#[derive(Debug)]
pub struct SelectorCache {
    name: &'static CStr,
    cached: AtomicPtr<sys::objc_selector>,
}

impl SelectorCache {
    /// 构造一个尚未注册的缓存。
    #[must_use]
    pub const fn new(name: &'static CStr) -> Self {
        Self {
            name,
            cached: AtomicPtr::new(ptr::null_mut()),
        }
    }

    /// 已注册的选择子。
    #[must_use]
    pub fn get(&self) -> Sel {
        let cached = self.cached.load(Ordering::Relaxed);
        if !cached.is_null() {
            // INVARIANT: 缓存里只会写入 `Sel::register` 的非空返回值。
            return Sel(cached);
        }
        let sel = Sel::register(self.name);
        self.cached.store(sel.0, Ordering::Relaxed);
        sel
    }
}

/// 把 `sel!` 的字面量转成 `CStr`。只在常量求值中调用，名字非法时编译失败。
#[doc(hidden)]
#[must_use]
#[expect(
    clippy::panic,
    reason = "只在常量求值中调用，失败即编译错误，运行时不可达"
)]
pub const fn selector_name(bytes: &'static [u8]) -> &'static CStr {
    match CStr::from_bytes_with_nul(bytes) {
        Ok(name) => name,
        Err(_) => panic!("选择子名字里不能有 NUL"),
    }
}

/// 一个类对象。
///
/// # Invariants
///
/// `0` 指向运行时中已注册的类。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Class(NonNull<sys::objc_class>);

// SAFETY: 已注册的类对象在进程生存期内不会被注销，`objc_msgSend` 对类对象的调用由运行时
// 保证线程安全。
unsafe impl Send for Class {}
// SAFETY: 同上。
unsafe impl Sync for Class {}

impl Class {
    /// 按名字查找类。类所在的框架尚未加载时返回 `None`。
    #[must_use]
    pub fn get(name: &CStr) -> Option<Self> {
        // SAFETY: `name` 是以 NUL 结尾的有效 C 字符串；`objc_getClass` 线程安全，找不到时
        // 返回空指针。
        let raw = unsafe { sys::objc_getClass(name.as_ptr()) };
        // INVARIANT: 非空的返回值就是已注册的类。
        NonNull::new(raw).map(Self)
    }

    /// 以对象指针的形式表示这个类，作为消息的接收者。
    #[must_use]
    pub fn as_id(self) -> RawId {
        self.0.as_ptr().cast()
    }

    /// `[[cls alloc] <init>]`：分配一个实例并用 `init` 初始化，返回 +1 引用。任一步返回
    /// nil 时为 `None`。
    ///
    /// # Safety
    ///
    /// `init` 必须是该类的一个返回 `id` 的 `init…` 方法，`A` 与其参数类型逐一一致，且参数
    /// 满足该方法的前置条件。
    pub unsafe fn alloc_init<A: MessageArguments>(self, init: Sel, args: A) -> Option<Id> {
        // SAFETY: 所有 `NSObject` 子类都响应 `+alloc`，返回 `id`。
        let allocated: RawId = unsafe { self.send(crate::sel!("alloc"), ()) };
        if allocated.is_null() {
            return None;
        }
        // SAFETY: 接收者是刚分配的实例；签名与参数由调用方保证。
        let initialized: RawId = unsafe { msg_send(allocated, init, args) };
        // SAFETY: `init…` 消耗 `alloc` 的引用并返回一份 +1 引用（或 nil）。
        unsafe { Id::from_retained(initialized) }
    }

    /// 向类对象发送消息。
    ///
    /// # Safety
    ///
    /// 同 [`msg_send`]：类必须响应 `sel`，且 `A`、`R` 必须与方法声明的参数与返回类型
    /// 逐一一致。
    pub unsafe fn send<R: Encode, A: MessageArguments>(self, sel: Sel, args: A) -> R {
        // SAFETY: 接收者是有效的类对象；其余前置条件由调用方保证。
        unsafe { msg_send(self.as_id(), sel, args) }
    }
}

/// 可以按 C ABI 原样经由 `objc_msgSend` 传递或返回的类型。
///
/// # Safety
///
/// 实现者的内存布局必须与对应的 C 类型完全一致（标量、指针，或 `#[repr(C)]`
/// 结构体），并且任何位型在 Objective-C 一侧都是该类型的合法值。
pub unsafe trait Encode: Copy {}

macro_rules! encode {
    ($($ty:ty),* $(,)?) => {
        $(
            // SAFETY: 标量与 C 的同名类型布局一致。
            unsafe impl Encode for $ty {}
        )*
    };
}

encode!(
    (),
    bool,
    i8,
    i16,
    i32,
    i64,
    isize,
    u8,
    u16,
    u32,
    u64,
    usize,
    f32,
    f64
);

// SAFETY: 原始指针与 C 指针布局一致。
unsafe impl<T> Encode for *const T {}
// SAFETY: 原始指针与 C 指针布局一致。
unsafe impl<T> Encode for *mut T {}
// SAFETY: `Sel` 是 `SEL` 的透明包装。
unsafe impl Encode for Sel {}
// SAFETY: `Class` 是非空 `Class` 指针的透明包装。
unsafe impl Encode for Class {}

/// 一组消息参数：`()` 或由 [`Encode`] 类型组成的元组（最多 9 个）。
///
/// 9 个参数的形式用于 Metal blit encoder 的 `copyFromTexture:…destinationBytesPerImage:`
/// 与 `copyFromBuffer:…destinationOrigin:` 两条消息。
///
/// # Safety
///
/// 实现者必须把参数按顺序、按值传给 `objc_msgSend`。
pub unsafe trait MessageArguments: Sized {
    /// 以 `R` 为返回类型发送消息。
    ///
    /// # Safety
    ///
    /// 同 [`msg_send`]。
    unsafe fn invoke<R: Encode>(receiver: RawId, sel: Sel, args: Self) -> R;
}

macro_rules! message_arguments {
    ($($name:ident: $ty:ident),*) => {
        // SAFETY: 参数按声明顺序、按值转发给 `objc_msgSend`。
        unsafe impl<$($ty: Encode),*> MessageArguments for ($($ty,)*) {
            unsafe fn invoke<R: Encode>(receiver: RawId, sel: Sel, args: Self) -> R {
                type Function<$($ty,)* R> = unsafe extern "C" fn(RawId, sys::SEL $(, $ty)*) -> R;
                let ($($name,)*) = args;
                let untyped: unsafe extern "C" fn() = sys::objc_msgSend;
                // SAFETY: 函数指针之间的转换大小相同；`objc_msgSend` 是按目标方法的签名被
                // 调用的跳板，调用方保证 `R` 与参数类型就是那个签名。
                let function = unsafe {
                    core::mem::transmute::<unsafe extern "C" fn(), Function<$($ty,)* R>>(untyped)
                };
                // SAFETY: 调用方保证接收者有效（或为 nil）、响应 `sel` 且签名一致。
                unsafe { function(receiver, sel.0 $(, $name)*) }
            }
        }
    };
}

message_arguments!();
message_arguments!(a: A);
message_arguments!(a: A, b: B);
message_arguments!(a: A, b: B, c: C);
message_arguments!(a: A, b: B, c: C, d: D);
message_arguments!(a: A, b: B, c: C, d: D, e: E);
message_arguments!(a: A, b: B, c: C, d: D, e: E, f: F);
message_arguments!(a: A, b: B, c: C, d: D, e: E, f: F, g: G);
message_arguments!(a: A, b: B, c: C, d: D, e: E, f: F, g: G, h: H);
message_arguments!(a: A, b: B, c: C, d: D, e: E, f: F, g: G, h: H, i: I);

/// 发送一条消息。
///
/// 参数以元组给出：无参数用 `()`，一个参数用 `(x,)`。向 nil 发送消息是合法的，
/// 返回零值（标量与指针）。
///
/// # Safety
///
/// - `receiver` 为 nil，或指向一个仍然存活的对象；
/// - 接收者响应 `sel`；
/// - `A` 的各元素与 `R` 必须与该方法声明的参数与返回类型逐一一致（包括 `NSInteger`
///   与 `NSUInteger` 的符号、结构体的布局）；
/// - 方法本身的前置条件（指针参数的有效期、线程要求等）由调用方满足。
pub unsafe fn msg_send<R: Encode, A: MessageArguments>(receiver: RawId, sel: Sel, args: A) -> R {
    // SAFETY: 前置条件由调用方保证。
    unsafe { A::invoke(receiver, sel, args) }
}
