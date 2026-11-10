// SPDX-License-Identifier: LicenseRef-Proprietary

//! Foundation 的常用操作。
//!
//! 构造函数一律走 `alloc` + `init…`，返回 +1 引用的 [`Id`]，不依赖当前是否有自动释放
//! 池。读取类函数接受原始指针，因为参数常常是别的方法返回的、不归调用方所有的对象；
//! 它们是 `unsafe` 的，调用方要保证对象的类型与存活。
//!
//! `NSError **` 出参的写法：声明 `let mut error: RawId = core::ptr::null_mut();`，
//! 以 `&raw mut error` 作为参数传入。写回的错误对象是 autorelease 的，必须在当前
//! 自动释放池销毁之前读取。

use core::ffi::{CStr, c_char};

use crate::id::Id;
use crate::runtime::{Bool, Class, Encode, MessageArguments, RawId, Sel, bool_from, msg_send};
use crate::sel;

/// Foundation 的 `NSInteger`（64 位平台）。
pub type NSInteger = isize;

/// Foundation 的 `NSUInteger`（64 位平台）。
pub type NSUInteger = usize;

/// `NSUTF8StringEncoding`。
pub const NS_UTF8_STRING_ENCODING: NSUInteger = 4;

/// 按类名查找并 `alloc` + `init`；类缺失时为 `None`。
///
/// # Safety
///
/// 同 [`Class::alloc_init`]。
unsafe fn alloc_init<A: MessageArguments>(class: &CStr, init: Sel, args: A) -> Option<Id> {
    let class = Class::get(class)?;
    // SAFETY: 前置条件由调用方保证。
    unsafe { class.alloc_init(init, args) }
}

/// 用 UTF-8 文本创建 `NSString`。文本按字节长度传入，所以可以含 NUL。
#[must_use]
pub fn string(text: &str) -> Option<Id> {
    // SAFETY: `-initWithBytes:length:encoding:` 的签名是 `(const void *, NSUInteger,
    // NSStringEncoding) -> id`；`text` 在调用期间有效，NSString 复制这些字节。
    unsafe {
        alloc_init(
            c"NSString",
            sel!("initWithBytes:length:encoding:"),
            (
                text.as_ptr().cast::<core::ffi::c_void>(),
                text.len(),
                NS_UTF8_STRING_ENCODING,
            ),
        )
    }
}

/// `NSString` → `String`。nil 或无法取得 UTF-8 表示时返回空串，与 C++ 的
/// `objectiveCString` 一致。
///
/// # Safety
///
/// `object` 为 nil，或指向一个存活的 `NSString`。
#[must_use]
pub unsafe fn to_string(object: RawId) -> String {
    if object.is_null() {
        return String::new();
    }
    // SAFETY: `-UTF8String` 的签名是 `() -> const char *`；对象是存活的 NSString。
    let utf8: *const c_char = unsafe { msg_send(object, sel!("UTF8String"), ()) };
    if utf8.is_null() {
        return String::new();
    }
    // SAFETY: `UTF8String` 返回以 NUL 结尾的字符串，至少在字符串对象与当前自动释放池
    // 存活期间有效；这里立即复制。
    let text = unsafe { CStr::from_ptr(utf8) };
    text.to_string_lossy().into_owned()
}

/// `NSError` 的 `localizedDescription`。`error` 为 nil 时返回 `None`；描述本身可能
/// 为空串，调用方按自己的语境给出占位文本。
///
/// # Safety
///
/// `error` 为 nil，或指向一个存活的 `NSError`。
#[must_use]
pub unsafe fn localized_description(error: RawId) -> Option<String> {
    if error.is_null() {
        return None;
    }
    // SAFETY: `-localizedDescription` 的签名是 `() -> NSString *`；对象是存活的 NSError。
    let description: RawId = unsafe { msg_send(error, sel!("localizedDescription"), ()) };
    // SAFETY: 返回值为 nil 或 NSString，在当前自动释放池内存活。
    Some(unsafe { to_string(description) })
}

/// 用文件系统路径创建 `NSURL`（`-initFileURLWithPath:`）。
#[must_use]
pub fn file_url(path: &str) -> Option<Id> {
    let path = string(path)?;
    // SAFETY: `-initFileURLWithPath:` 的签名是 `(NSString *) -> id`，参数是存活的
    // NSString。
    unsafe { alloc_init(c"NSURL", sel!("initFileURLWithPath:"), (path.as_ptr(),)) }
}

/// `@(value)`，`value` 为 `size_t`（`-initWithUnsignedLong:`）。
#[must_use]
pub fn number_with_unsigned_long(value: usize) -> Option<Id> {
    // SAFETY: `-initWithUnsignedLong:` 的签名是 `(unsigned long) -> id`，64 位平台上
    // `unsigned long` 与 `usize` 相同。
    unsafe { alloc_init(c"NSNumber", sel!("initWithUnsignedLong:"), (value,)) }
}

/// `@(value)`，`value` 为 `long long`（`-initWithLongLong:`）。
#[must_use]
pub fn number_with_long_long(value: i64) -> Option<Id> {
    // SAFETY: `-initWithLongLong:` 的签名是 `(long long) -> id`。
    unsafe { alloc_init(c"NSNumber", sel!("initWithLongLong:"), (value,)) }
}

/// `NSNumber` 的 `longLongValue`。nil 返回 0。
///
/// # Safety
///
/// `number` 为 nil，或指向一个存活的 `NSNumber`。
#[must_use]
pub unsafe fn long_long_value(number: RawId) -> i64 {
    // SAFETY: `-longLongValue` 的签名是 `() -> long long`；向 nil 发送返回 0。
    unsafe { msg_send(number, sel!("longLongValue"), ()) }
}

/// 一个空的 `NSMutableArray`。
#[must_use]
pub fn mutable_array() -> Option<Id> {
    // SAFETY: `-init` 的签名是 `() -> id`。
    unsafe { alloc_init(c"NSMutableArray", sel!("init"), ()) }
}

/// `[array addObject:object]`。
///
/// # Safety
///
/// `array` 指向一个存活的 `NSMutableArray`，`object` 指向一个存活的对象（不能为 nil，
/// 否则 Foundation 抛出异常）。
pub unsafe fn array_add(array: RawId, object: RawId) {
    // SAFETY: `-addObject:` 的签名是 `(id) -> void`；前置条件由调用方保证。
    unsafe { msg_send::<(), _>(array, sel!("addObject:"), (object,)) };
}

/// `[array insertObject:object atIndex:index]`。
///
/// # Safety
///
/// `array` 指向一个存活的 `NSMutableArray`，`object` 非 nil 且存活，`index` 不超过
/// 数组长度。
pub unsafe fn array_insert(array: RawId, object: RawId, index: NSUInteger) {
    // SAFETY: `-insertObject:atIndex:` 的签名是 `(id, NSUInteger) -> void`；前置条件由
    // 调用方保证。
    unsafe { msg_send::<(), _>(array, sel!("insertObject:atIndex:"), (object, index)) };
}

/// `array.count`。nil 返回 0。
///
/// # Safety
///
/// `array` 为 nil，或指向一个存活的 `NSArray`。
#[must_use]
pub unsafe fn array_count(array: RawId) -> NSUInteger {
    // SAFETY: `-count` 的签名是 `() -> NSUInteger`。
    unsafe { msg_send(array, sel!("count"), ()) }
}

/// `array[index]`。返回的对象由数组持有。
///
/// # Safety
///
/// `array` 指向一个存活的 `NSArray`，且 `index` 小于其长度（否则 Foundation 抛出
/// 异常）。
#[must_use]
pub unsafe fn array_object_at(array: RawId, index: NSUInteger) -> RawId {
    // SAFETY: `-objectAtIndexedSubscript:` 的签名是 `(NSUInteger) -> id`；前置条件由
    // 调用方保证。
    unsafe { msg_send(array, sel!("objectAtIndexedSubscript:"), (index,)) }
}

/// `[left isEqualToArray:right]`。`left` 为 nil 时为假。
///
/// # Safety
///
/// `left` 为 nil 或存活的 `NSArray`；`right` 为 nil 或存活的 `NSArray`。
#[must_use]
pub unsafe fn arrays_equal(left: RawId, right: RawId) -> bool {
    // SAFETY: `-isEqualToArray:` 的签名是 `(NSArray *) -> BOOL`。
    let equal: Bool = unsafe { msg_send(left, sel!("isEqualToArray:"), (right,)) };
    bool_from(equal)
}

/// 一个空的 `NSMutableDictionary`。
#[must_use]
pub fn mutable_dictionary() -> Option<Id> {
    // SAFETY: `-init` 的签名是 `() -> id`。
    unsafe { alloc_init(c"NSMutableDictionary", sel!("init"), ()) }
}

/// `dictionary[key] = value`（`-setObject:forKey:`）。
///
/// # Safety
///
/// `dictionary` 指向一个存活的 `NSMutableDictionary`；`value` 与 `key` 非 nil 且存活，
/// `key` 遵循 `NSCopying`。
pub unsafe fn dictionary_set(dictionary: RawId, key: RawId, value: RawId) {
    // SAFETY: `-setObject:forKey:` 的签名是 `(id, id<NSCopying>) -> void`；前置条件由
    // 调用方保证。
    unsafe { msg_send::<(), _>(dictionary, sel!("setObject:forKey:"), (value, key)) };
}

/// `dictionary[key]`（`-objectForKey:`）。没有该键时返回 nil；返回的对象由字典持有。
///
/// # Safety
///
/// `dictionary` 为 nil 或存活的 `NSDictionary`；`key` 存活。
#[must_use]
pub unsafe fn dictionary_get(dictionary: RawId, key: RawId) -> RawId {
    // SAFETY: `-objectForKey:` 的签名是 `(id) -> id`。
    unsafe { msg_send(dictionary, sel!("objectForKey:"), (key,)) }
}

/// `dictionary.count`。nil 返回 0。
///
/// # Safety
///
/// `dictionary` 为 nil，或指向一个存活的 `NSDictionary`。
#[must_use]
pub unsafe fn dictionary_count(dictionary: RawId) -> NSUInteger {
    // SAFETY: `-count` 的签名是 `() -> NSUInteger`。
    unsafe { msg_send(dictionary, sel!("count"), ()) }
}

/// Foundation 的 `NSOperatingSystemVersion`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct OperatingSystemVersion {
    /// 主版本号。
    pub major: NSInteger,
    /// 次版本号。
    pub minor: NSInteger,
    /// 修订号。
    pub patch: NSInteger,
}

// SAFETY: `#[repr(C)]`，字段与 `NSOperatingSystemVersion` 的三个 `NSInteger` 一一对应。
unsafe impl Encode for OperatingSystemVersion {}

/// 当前系统版本是否不低于 `version`（`-[NSProcessInfo isOperatingSystemAtLeastVersion:]`）。
///
/// 这是 Objective-C 中 `@available` 在运行时的等价物。Foundation 未加载时返回假。
#[must_use]
pub fn operating_system_at_least(version: OperatingSystemVersion) -> bool {
    let Some(class) = Class::get(c"NSProcessInfo") else {
        return false;
    };
    // SAFETY: `+processInfo` 的签名是 `() -> NSProcessInfo *`，返回共享实例。
    let info: RawId = unsafe { class.send(sel!("processInfo"), ()) };
    // SAFETY: `-isOperatingSystemAtLeastVersion:` 的签名是
    // `(NSOperatingSystemVersion) -> BOOL`；结构体按值传递，布局见上；向 nil 发送返回假。
    let at_least: Bool =
        unsafe { msg_send(info, sel!("isOperatingSystemAtLeastVersion:"), (version,)) };
    bool_from(at_least)
}
