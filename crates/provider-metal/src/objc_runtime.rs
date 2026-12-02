// SPDX-License-Identifier: LicenseRef-Proprietary

//! Metal 的 Objective-C 运行期垫片。
//!
//! 与 C++ 的 `objc_runtime.hpp` 对应。那边用 dlopen + `objc_msgSend` 而不用 Objective-C
//! 语法，理由是让 provider 在非 Apple 平台上也能编译；这里同理：Apple 上消息经
//! `pano-objc` 发送，其余平台上同一组入口编译成"向 nil 发消息"的语义（返回零值）。
//! 后者永远不会被真正走到——非 Apple 上 [`crate::MetalContext::initialize`] 如实返回
//! unsupported，没有任何 Metal 对象可以被创建出来。
//!
//! 生存期用 RAII 管：[`AutoreleasePool`] 覆盖一段作用域，[`Retained`] 持有一个显式
//! retain 的对象。**顺序很重要**——错误清理必须发生在 pool 与局部对象析构之后，否则先
//! dlclose 掉 Metal/Foundation 会让它们的 release 失去 ABI。

use core::ffi::{CStr, c_char, c_void};
use core::ptr;
use std::ffi::CString;

use pano_core::{Error, ErrorCode, domain};

/// 一个 Objective-C 对象（`id`）。可以为 nil。
///
/// C++ 在接口上用 `void*` 传递 Metal 对象，这里与之一致：provider 的调用方不需要知道
/// Objective-C 运行时的类型。
pub type MetalObject = *mut c_void;

// Metal 结构体的稳定内存镜像。字段顺序与大小由 ABI 决定，下面的常量断言钉住它们——
// 这些结构按值传给 objc_msgSend，布局错了不会编译报错。

/// `MTLOrigin`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MtlOrigin {
    /// x。
    pub x: usize,
    /// y。
    pub y: usize,
    /// z。
    pub z: usize,
}

/// `MTLSize`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MtlSize {
    /// 宽。
    pub width: usize,
    /// 高。
    pub height: usize,
    /// 深。
    pub depth: usize,
}

/// `MTLRegion`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MtlRegion {
    /// 原点。
    pub origin: MtlOrigin,
    /// 尺寸。
    pub size: MtlSize,
}

/// `MTLViewport`。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct MtlViewport {
    /// 原点 x。
    pub origin_x: f64,
    /// 原点 y。
    pub origin_y: f64,
    /// 宽。
    pub width: f64,
    /// 高。
    pub height: f64,
    /// 近平面。
    pub near_z: f64,
    /// 远平面。
    pub far_z: f64,
}

const _: () = assert!(size_of::<MtlOrigin>() == 3 * size_of::<usize>());
const _: () = assert!(size_of::<MtlSize>() == 3 * size_of::<usize>());
const _: () = assert!(size_of::<MtlRegion>() == 6 * size_of::<usize>());
const _: () = assert!(size_of::<MtlViewport>() == 6 * size_of::<f64>());

#[cfg(target_vendor = "apple")]
// SAFETY: `#[repr(C)]`，字段都是 `NSUInteger`，与 `MTLOrigin` 布局一致。
unsafe impl pano_objc::Encode for MtlOrigin {}
#[cfg(target_vendor = "apple")]
// SAFETY: `#[repr(C)]`，字段都是 `NSUInteger`，与 `MTLSize` 布局一致。
unsafe impl pano_objc::Encode for MtlSize {}
#[cfg(target_vendor = "apple")]
// SAFETY: `#[repr(C)]`，由两个已实现 `Encode` 的结构组成，与 `MTLRegion` 布局一致。
unsafe impl pano_objc::Encode for MtlRegion {}
#[cfg(target_vendor = "apple")]
// SAFETY: `#[repr(C)]`，六个 `double`，与 `MTLViewport` 布局一致。
unsafe impl pano_objc::Encode for MtlViewport {}

/// 从原点开始的一块二维区域。
#[must_use]
pub const fn region_2d(width: usize, height: usize) -> MtlRegion {
    MtlRegion {
        origin: MtlOrigin { x: 0, y: 0, z: 0 },
        size: MtlSize {
            width,
            height,
            depth: 1,
        },
    }
}

// MTLPixelFormat / MTLTextureUsage 的稳定数值。用字面量而不是引入 Metal 头文件：这个
// 垫片的全部意义就是不依赖那些头文件。

/// `MTLPixelFormatRGBA8Unorm`。
pub const PIXEL_FORMAT_RGBA8_UNORM: usize = 70;
/// `MTLPixelFormatBGRA8Unorm`。
pub const PIXEL_FORMAT_BGRA8_UNORM: usize = 80;
/// `MTLPixelFormatBGRA8Unorm_sRGB`。
pub const PIXEL_FORMAT_BGRA8_UNORM_SRGB: usize = 81;
/// `MTLPixelFormatRGBA16Float`。
pub const PIXEL_FORMAT_RGBA16_FLOAT: usize = 115;
/// MTLPixelFormatBGR10A2Unorm, the view of Core Video's 'l10r'.
pub const PIXEL_FORMAT_BGR10A2_UNORM: usize = 94;
/// `MTLPixelFormatRG32Float`。
pub const PIXEL_FORMAT_RG32_FLOAT: usize = 105;
/// `MTLPixelFormatRGBA32Float`。
pub const PIXEL_FORMAT_RGBA32_FLOAT: usize = 125;
/// `MTLTextureUsageShaderRead | ShaderWrite | RenderTarget`。
pub const TEXTURE_USAGE_READ_WRITE_RENDER: usize = 7;

#[cfg(target_vendor = "apple")]
mod imp {
    use core::ffi::CStr;
    use core::ptr;

    pub use pano_objc::AutoreleasePool;
    /// `BOOL` 转 `bool`。
    pub(crate) use pano_objc::bool_from as truthy;
    pub(crate) use pano_objc::{Bool, Encode, MessageArguments, Sel};

    use super::MetalObject;

    /// 发送一条消息。
    ///
    /// # Safety
    ///
    /// 同 [`pano_objc::msg_send`]：`receiver` 为 nil 或存活的对象，它响应 `sel`，且 `A`、
    /// `R` 与方法声明逐一一致。
    pub(crate) unsafe fn send<R: Encode, A: MessageArguments>(
        receiver: MetalObject,
        sel: Sel,
        args: A,
    ) -> R {
        // SAFETY: 前置条件由调用方保证。
        unsafe { pano_objc::msg_send(receiver.cast(), sel, args) }
    }

    /// 类对象。找不到时为 nil。
    pub(crate) fn class(name: &CStr) -> MetalObject {
        pano_objc::Class::get(name).map_or(ptr::null_mut(), |class| class.as_id().cast())
    }
}

#[cfg(not(target_vendor = "apple"))]
mod imp {
    use core::ffi::CStr;
    use core::ptr;

    use super::MetalObject;

    /// 非 Apple 上的选择子占位。
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Sel;

    /// 非 Apple 上的 `BOOL`。
    pub(crate) type Bool = bool;

    /// 可以作为消息返回值的类型。非 Apple 上消息一律按"发给 nil"返回零值。
    pub(crate) trait Encode: Copy {
        /// 零值。
        const NIL: Self;
    }

    impl Encode for () {
        const NIL: Self = ();
    }
    impl Encode for bool {
        const NIL: Self = false;
    }
    impl Encode for usize {
        const NIL: Self = 0;
    }
    impl Encode for u64 {
        const NIL: Self = 0;
    }
    impl Encode for f64 {
        const NIL: Self = 0.0;
    }
    impl<T> Encode for *mut T {
        const NIL: Self = ptr::null_mut();
    }
    impl<T> Encode for *const T {
        const NIL: Self = ptr::null();
    }

    /// 空的自动释放池。
    #[derive(Debug, Default)]
    pub struct AutoreleasePool;

    impl AutoreleasePool {
        /// 非 Apple 上什么都不做。
        #[must_use]
        pub const fn new() -> Self {
            Self
        }
    }

    /// 非 Apple 上不存在 Objective-C 运行时：相当于向 nil 发消息。
    ///
    /// # Safety
    ///
    /// 无额外要求；保持与 Apple 版本相同的签名。
    pub(crate) unsafe fn send<R: Encode, A>(_receiver: MetalObject, _sel: Sel, _args: A) -> R {
        R::NIL
    }

    /// `BOOL` 转 `bool`。
    pub(crate) const fn truthy(value: Bool) -> bool {
        value
    }

    /// 非 Apple 上没有任何类。
    pub(crate) fn class(_name: &CStr) -> MetalObject {
        ptr::null_mut()
    }
}

/// 一段作用域的自动释放池。持有它期间产生的 autoreleased 对象（例如
/// [`crate::borrow_shared_buffer`] 返回的缓冲）在它析构时释放；provider 外的调用方用它
/// 界定那些对象的生存期。
pub use imp::AutoreleasePool;
#[cfg(not(target_vendor = "apple"))]
pub(crate) use imp::Sel;
pub(crate) use imp::{Bool, class, send, truthy};

/// 注册（并在调用点缓存）一个选择子。
#[cfg(target_vendor = "apple")]
macro_rules! sel {
    ($name:literal) => {
        ::pano_objc::sel!($name)
    };
}

/// 非 Apple 上的选择子占位。
#[cfg(not(target_vendor = "apple"))]
macro_rules! sel {
    ($name:literal) => {
        $crate::objc_runtime::Sel
    };
}

pub(crate) use sel;

/// `BOOL` 的 `NO`。
pub(crate) fn no() -> Bool {
    Bool::from(false)
}

/// 一个显式持有的 Metal 对象。[`Retained::reset`] 释放旧的再接管新的。
///
/// # Invariants
///
/// `0` 为 nil，或是本值拥有一份引用计数的存活对象。
#[derive(Debug)]
pub(crate) struct Retained(MetalObject);

impl Retained {
    /// 空。
    pub(crate) const fn null() -> Self {
        Self(ptr::null_mut())
    }

    /// 释放旧的对象并接管 `object`。
    ///
    /// # Safety
    ///
    /// `object` 为 nil，或是调用方拥有一份 +1 引用的存活对象，所有权转交给本值。
    pub(crate) unsafe fn reset(&mut self, object: MetalObject) {
        self.clear();
        // INVARIANT: 调用方转交了一份 +1 引用（或 nil）。
        self.0 = object;
    }

    /// 接管一个 +1 引用。
    ///
    /// # Safety
    ///
    /// 同 [`Retained::reset`]。
    pub(crate) unsafe fn adopt(object: MetalObject) -> Self {
        // INVARIANT: 调用方转交了一份 +1 引用（或 nil）。
        Self(object)
    }

    /// 原始指针，所有权不变。
    pub(crate) const fn get(&self) -> MetalObject {
        self.0
    }

    /// 放弃所有权，返回原始指针。
    pub(crate) fn release(&mut self) -> MetalObject {
        // INVARIANT: 置空后本值不再拥有任何对象。
        core::mem::replace(&mut self.0, ptr::null_mut())
    }

    /// 归还当前持有的引用并置空。
    pub(crate) fn clear(&mut self) {
        let object = self.release();
        if !object.is_null() {
            // SAFETY: 按类型不变量本值拥有它的一份引用，这里归还；`release` 无返回值。
            unsafe { send::<(), _>(object, sel!("release"), ()) };
        }
    }
}

impl Drop for Retained {
    fn drop(&mut self) {
        self.clear();
    }
}

/// 向 `object` 发送 `release`。nil 时什么都不做。
///
/// # Safety
///
/// `object` 为 nil，或调用方拥有它的一份引用并在此归还。
pub(crate) unsafe fn release(object: MetalObject) {
    if object.is_null() {
        return;
    }
    // SAFETY: 调用方拥有一份引用并在此归还；`release` 无返回值。
    unsafe { send::<(), _>(object, sel!("release"), ()) };
}

/// `[NSString stringWithUTF8String:]`，返回 autoreleased 对象。名字含 NUL 或 `NSString`
/// 不可用时为 nil。调用方必须持有一个自动释放池。
pub(crate) fn ns_string(text: &str) -> MetalObject {
    let Ok(text) = CString::new(text) else {
        return ptr::null_mut();
    };
    let string_class = class(c"NSString");
    if string_class.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `NSString` 响应 `+stringWithUTF8String:`，参数是以 NUL 结尾的 UTF-8，
    // 返回 `id`；`text` 在调用期间存活。
    unsafe {
        send(
            string_class,
            sel!("stringWithUTF8String:"),
            (text.as_ptr(),),
        )
    }
}

/// `NSString` → `String`。空对象返回空串。
///
/// # Safety
///
/// `string_object` 为 nil 或一个存活的 `NSString`。
pub(crate) unsafe fn objective_c_string(string_object: MetalObject) -> String {
    if string_object.is_null() {
        return String::new();
    }
    // SAFETY: 接收者是存活的 NSString；`UTF8String` 返回 `const char *`。
    let utf8: *const c_char = unsafe { send(string_object, sel!("UTF8String"), ()) };
    if utf8.is_null() {
        return String::new();
    }
    // SAFETY: `UTF8String` 返回以 NUL 结尾的字符串，在当前自动释放池内有效。
    let text = unsafe { CStr::from_ptr(utf8) };
    text.to_string_lossy().into_owned()
}

/// `NSError` 的可读描述。没有错误对象时给出明确的占位文本，而不是空串——空串会让上层
/// 报出"失败了但没有原因"。
///
/// # Safety
///
/// `error` 为 nil 或一个存活的 `NSError`。
pub(crate) unsafe fn error_description(error: MetalObject) -> String {
    if error.is_null() {
        return "Metal 没有返回详细错误".to_owned();
    }
    // SAFETY: 接收者是存活的 NSError；`localizedDescription` 返回 NSString。
    let description: MetalObject = unsafe { send(error, sel!("localizedDescription"), ()) };
    // SAFETY: `description` 为 nil 或 NSString。
    let text = unsafe { objective_c_string(description) };
    if text.is_empty() {
        "Metal 没有返回可读的错误描述".to_owned()
    } else {
        text
    }
}

/// dlopen/dlsym 失败的诊断，带上加载器给出的原文。
#[cfg(target_vendor = "apple")]
pub(crate) fn dynamic_library_error(label: &str, detail: Option<&str>) -> Error {
    let detail = detail.unwrap_or("未知的 dyld 错误");
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        format!("无法加载 {label}：{detail}"),
    )
}

/// 非 Apple 平台上每个入口返回的错误。
pub(crate) fn unavailable() -> Error {
    Error::new(
        domain::PLATFORM,
        ErrorCode::Unsupported,
        "Metal 只在 Apple 平台可用",
    )
}

/// 一个简短的错误构造。
pub(crate) fn platform_error(code: ErrorCode, message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, code, message)
}
