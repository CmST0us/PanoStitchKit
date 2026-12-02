// SPDX-License-Identifier: LicenseRef-Proprietary

//! `CoreFoundation` / `CoreMedia` 的共用支撑：所有权包装、`OSStatus` 转错误、时间换算、
//! P010 的 pixel buffer 属性、颜色标签映射。
//!
//! 编码器与解码器都要用。放在一处不是为了少打字——这几件事各写一遍时**很容易只改
//! 一边**：比如颜色标签的映射在编码侧加了 BT.2020 而解码侧没加，结果是同一条流编出去
//! 和解回来的标签不一致，而那不报错。C++ 里编码器属性那一侧另有一份相同的映射表，
//! 这里两侧共用这一份。

use core::ffi::c_void;

use pano_contracts::{ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, TransferFunction};
use pano_core::{ClockId, Error, ErrorCode, MediaTime, domain};
use pano_sys_apple as sys;

/// 读一个只读的 SDK 常量（`extern` 静态量）。
macro_rules! sdk_constant {
    ($name:ident) => {{
        // SAFETY: 这是 SDK 导出的只读常量，进程启动时由动态链接器初始化，之后不再改变；
        // 按值读取不产生引用。
        unsafe { ::pano_sys_apple::$name }
    }};
}
pub(crate) use sdk_constant;

/// `noErr`。
pub(crate) const NO_ERR: sys::OSStatus = 0;

/// `kCVReturnSuccess`。bindgen 没有为 `CVReturn` 的匿名枚举生成这个值，它在 SDK 中
/// 定义为 0。
pub(crate) const CV_RETURN_SUCCESS: sys::CVReturn = 0;

/// 10-bit 4:2:0 半平面 video-range（P010）。
pub(crate) const P010_VIDEO_RANGE: sys::OSType =
    sys::kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;

/// 10-bit 4:2:0 半平面 full-range（P010 full）。
pub(crate) const P010_FULL_RANGE: sys::OSType =
    sys::kCVPixelFormatType_420YpCbCr10BiPlanarFullRange;

/// 8-bit 4:2:0 半平面 video-range（NV12）。
pub(crate) const NV12_VIDEO_RANGE: sys::OSType =
    sys::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;

/// 8-bit 4:2:0 半平面 full-range（NV12 full）。
pub(crate) const NV12_FULL_RANGE: sys::OSType =
    sys::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange;

/// 按位深（8/10）与范围（Limited/Full）选择 `CoreVideo` 双平面格式。
pub(crate) const fn semi_planar_pixel_format(bits_per_sample: u8, range: ColorRange) -> sys::OSType {
    let full = matches!(range, ColorRange::Full);
    match (bits_per_sample, full) {
        (8, false) => NV12_VIDEO_RANGE,
        (8, true) => NV12_FULL_RANGE,
        (_, true) => P010_FULL_RANGE,
        (_, false) => P010_VIDEO_RANGE,
    }
}

/// 可以作为 CF 对象交给 `CFRetain` / `CFRelease` 的原始指针。
pub(crate) trait CfPointer: Copy {
    /// 是否为空。
    fn is_null(self) -> bool;
    /// 作为 `CFTypeRef`。
    fn as_type_ref(self) -> sys::CFTypeRef;
    /// 从 `CFTypeRef` 转回。
    fn from_type_ref(value: sys::CFTypeRef) -> Self;
}

impl<T> CfPointer for *const T {
    fn is_null(self) -> bool {
        <*const T>::is_null(self)
    }
    fn as_type_ref(self) -> sys::CFTypeRef {
        self.cast()
    }
    fn from_type_ref(value: sys::CFTypeRef) -> Self {
        value.cast()
    }
}

impl<T> CfPointer for *mut T {
    fn is_null(self) -> bool {
        <*mut T>::is_null(self)
    }
    fn as_type_ref(self) -> sys::CFTypeRef {
        self.cast_const().cast()
    }
    fn from_type_ref(value: sys::CFTypeRef) -> Self {
        value.cast_mut().cast()
    }
}

/// CoreFoundation 的所有权包装。CF 的 Create/Copy 规则是"谁创建谁释放"，而这些路径上
/// 有十几个中途返回——手写 `CFRelease` 少一处就是泄漏，而泄漏不报错。
///
/// # Invariants
///
/// `raw` 非空，且本对象持有它的一个 +1 引用。
pub(crate) struct CfRef<T: CfPointer> {
    raw: T,
}

impl<T: CfPointer> CfRef<T> {
    /// 接管一个 +1 引用。`raw` 为空时返回 `None`。
    ///
    /// # Safety
    ///
    /// `raw` 为空，或是调用方持有的 +1 引用（Create/Copy 规则）的 CF 对象；该引用的
    /// 所有权转交给返回值。
    pub(crate) unsafe fn from_create(raw: T) -> Option<Self> {
        if raw.is_null() {
            return None;
        }
        // INVARIANT: 非空，且调用方按 Safety 约定转交了 +1 引用。
        Some(Self { raw })
    }

    /// 对一个借来的对象再持有一份引用。`raw` 为空时返回 `None`。
    ///
    /// # Safety
    ///
    /// `raw` 为空，或是在本调用期间有效的 CF 对象。
    pub(crate) unsafe fn retain(raw: T) -> Option<Self> {
        if raw.is_null() {
            return None;
        }
        // SAFETY: 调用方保证 `raw` 是有效的 CF 对象；`CFRetain` 返回同一个对象。
        let retained = unsafe { sys::CFRetain(raw.as_type_ref()) };
        // INVARIANT: `CFRetain` 刚给出的 +1 引用归本对象所有。
        Some(Self {
            raw: T::from_type_ref(retained),
        })
    }

    /// 原始指针。引用仍归本对象所有。
    pub(crate) fn get(&self) -> T {
        self.raw
    }
}

impl<T: CfPointer> Clone for CfRef<T> {
    fn clone(&self) -> Self {
        // SAFETY: 按不变量 `raw` 是有效的 CF 对象；`CFRetain` 是线程安全的。
        let retained = unsafe { sys::CFRetain(self.raw.as_type_ref()) };
        // INVARIANT: `CFRetain` 刚给出的 +1 引用归新对象所有。
        Self {
            raw: T::from_type_ref(retained),
        }
    }
}

impl<T: CfPointer> Drop for CfRef<T> {
    fn drop(&mut self) {
        // SAFETY: 按不变量本对象持有 `raw` 的一个 +1 引用，这里归还它，之后不再使用。
        unsafe { sys::CFRelease(self.raw.as_type_ref()) };
    }
}

/// `OSStatus` 转成错误：哪一步失败、状态码是多少。
pub(crate) fn os_status_error(stage: &str, status: i32, code: ErrorCode) -> Error {
    Error::new(
        domain::PLATFORM,
        code,
        format!("{stage} 失败，OSStatus {status}"),
    )
}

/// `kCFAllocatorDefault`。
pub(crate) fn default_allocator() -> sys::CFAllocatorRef {
    sdk_constant!(kCFAllocatorDefault)
}

/// 一个空的、键值按 CF 类型保留的可变字典。
pub(crate) fn new_mutable_dictionary() -> Option<CfRef<sys::CFMutableDictionaryRef>> {
    let allocator = default_allocator();
    // SAFETY: 分配器是默认分配器；两组回调是 SDK 导出的常量，只取地址不读写；返回 +1
    // 引用或空。
    let raw = unsafe {
        sys::CFDictionaryCreateMutable(
            allocator,
            0,
            &raw const sys::kCFTypeDictionaryKeyCallBacks,
            &raw const sys::kCFTypeDictionaryValueCallBacks,
        )
    };
    // SAFETY: `CFDictionaryCreateMutable` 是 Create 规则，返回 +1 引用或空。
    unsafe { CfRef::from_create(raw) }
}

/// 往字典里放一个值。
///
/// # Safety
///
/// `key` 与 `value` 都是有效的 CF 对象。
pub(crate) unsafe fn dictionary_set(
    dictionary: &CfRef<sys::CFMutableDictionaryRef>,
    key: sys::CFStringRef,
    value: sys::CFTypeRef,
) {
    // SAFETY: 字典按不变量有效；调用方保证键值有效；字典按 CF 类型回调各自保留它们。
    unsafe { sys::CFDictionarySetValue(dictionary.get(), key.cast(), value) };
}

/// 一个 64 位整数的 `CFNumber`。
pub(crate) fn number_i64(value: i64) -> Option<CfRef<sys::CFNumberRef>> {
    let allocator = default_allocator();
    // SAFETY: `value` 是本栈帧上的 i64，类型标记与之一致；返回 +1 引用或空。
    let raw = unsafe {
        sys::CFNumberCreate(
            allocator,
            sys::CFNumberType::from(sys::kCFNumberSInt64Type),
            (&raw const value).cast::<c_void>(),
        )
    };
    // SAFETY: `CFNumberCreate` 是 Create 规则。
    unsafe { CfRef::from_create(raw) }
}

/// 一个双精度浮点数的 `CFNumber`。
pub(crate) fn number_f64(value: f64) -> Option<CfRef<sys::CFNumberRef>> {
    let allocator = default_allocator();
    // SAFETY: `value` 是本栈帧上的 f64，类型标记与之一致；返回 +1 引用或空。
    let raw = unsafe {
        sys::CFNumberCreate(
            allocator,
            sys::CFNumberType::from(sys::kCFNumberDoubleType),
            (&raw const value).cast::<c_void>(),
        )
    };
    // SAFETY: `CFNumberCreate` 是 Create 规则。
    unsafe { CfRef::from_create(raw) }
}

fn set_dictionary_int(
    dictionary: &CfRef<sys::CFMutableDictionaryRef>,
    key: sys::CFStringRef,
    value: i64,
) -> bool {
    let Some(number) = number_i64(value) else {
        return false;
    };
    // SAFETY: `key` 是 SDK 导出的常量字符串；`number` 是刚创建的有效对象。
    unsafe { dictionary_set(dictionary, key, number.get().cast()) };
    true
}

/// 4:2:0 半平面（8-bit NV12 或 10-bit P010，video/full range）、带 `IOSurface` backing 与 Metal
/// 兼容位的 pixel buffer 属性。
pub(crate) fn semi_planar_pixel_buffer_attributes(
    width: u32,
    height: u32,
    bits_per_sample: u8,
    range: ColorRange,
) -> Option<CfRef<sys::CFMutableDictionaryRef>> {
    pixel_buffer_attributes(
        width,
        height,
        semi_planar_pixel_format(bits_per_sample, range),
    )
}

pub(crate) fn pixel_buffer_attributes(
    width: u32,
    height: u32,
    pixel_format: sys::OSType,
) -> Option<CfRef<sys::CFMutableDictionaryRef>> {
    let attributes = new_mutable_dictionary()?;
    if !set_dictionary_int(
        &attributes,
        sdk_constant!(kCVPixelBufferPixelFormatTypeKey),
        i64::from(pixel_format),
    ) || !set_dictionary_int(
        &attributes,
        sdk_constant!(kCVPixelBufferWidthKey),
        i64::from(width),
    ) || !set_dictionary_int(
        &attributes,
        sdk_constant!(kCVPixelBufferHeightKey),
        i64::from(height),
    ) {
        return None;
    }
    // 空 IOSurface 字典表示由 CoreVideo 创建 IOSurface backing；Metal 兼容位让调用方
    // 之后能直接建两平面纹理。
    let io_surface = new_mutable_dictionary()?;
    let io_surface_key = sdk_constant!(kCVPixelBufferIOSurfacePropertiesKey);
    // SAFETY: 键是 SDK 常量；值是刚创建的有效字典。
    unsafe {
        dictionary_set(
            &attributes,
            io_surface_key,
            io_surface.get().cast_const().cast(),
        );
    }
    let metal_key = sdk_constant!(kCVPixelBufferMetalCompatibilityKey);
    let enabled: sys::CFTypeRef = sdk_constant!(kCFBooleanTrue).cast();
    // SAFETY: 键是 SDK 常量；值是 SDK 导出的 `kCFBooleanTrue`。
    unsafe { dictionary_set(&attributes, metal_key, enabled) };
    Some(attributes)
}

/// 创建一个 4:2:0 半平面（8-bit NV12 或 10-bit P010，Limited/Full）、`IOSurface` backing、
/// Metal 兼容的 `CVPixelBufferPool`。
///
/// 返回 **+1 引用**的池，调用方负责 `CFRelease`。
///
/// # Errors
///
/// 属性构造失败或 `CVPixelBufferPoolCreate` 返回非零时返回错误。
pub fn create_semi_planar_pixel_buffer_pool(
    width: u32,
    height: u32,
    bits_per_sample: u8,
    range: ColorRange,
) -> pano_core::Result<sys::CVPixelBufferPoolRef> {
    create_pixel_buffer_pool(
        width,
        height,
        semi_planar_pixel_format(bits_per_sample, range),
    )
}

/// Create a Metal-compatible IOSurface pixel buffer pool for the given Core Video format.
/// The caller owns the returned reference.
///
/// # Errors
/// Returns an error if Core Video rejects the requested pool.
pub fn create_pixel_buffer_pool(
    width: u32,
    height: u32,
    format: sys::OSType,
) -> pano_core::Result<sys::CVPixelBufferPoolRef> {
    let attributes = pixel_buffer_attributes(width, height, format).ok_or_else(|| {
        Error::new(
            domain::PLATFORM,
            ErrorCode::InternalError,
            "无法构造半平面像素缓冲属性",
        )
    })?;
    let mut pool: sys::CVPixelBufferPoolRef = core::ptr::null_mut();
    // SAFETY: allocator/poolAttributes 取默认（NULL）；pixelBufferAttributes 是刚构造的
    // 有效 CFDictionary；pool 是出参。成功时返回 +1 引用，由调用方释放。
    let status = unsafe {
        sys::CVPixelBufferPoolCreate(
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            attributes.get().cast_const().cast(),
            &raw mut pool,
        )
    };
    if status != CV_RETURN_SUCCESS || pool.is_null() {
        return Err(Error::new(
            domain::PLATFORM,
            ErrorCode::InsufficientMemory,
            "无法创建原生半平面缓冲池",
        )
        .with("CVReturn", status.to_string()));
    }
    Ok(pool)
}

/// 创建一个 P010 video-range、`IOSurface` backing、Metal 兼容的 `CVPixelBufferPool`。
///
/// 返回 **+1 引用**的池，调用方负责 `CFRelease`。
///
/// # Errors
///
/// 属性构造失败或 `CVPixelBufferPoolCreate` 返回非零时返回错误。
pub fn create_p010_pixel_buffer_pool(
    width: u32,
    height: u32,
) -> pano_core::Result<sys::CVPixelBufferPoolRef> {
    create_semi_planar_pixel_buffer_pool(width, height, 10, ColorRange::Limited)
}

/// 原色对应的 `CoreMedia` 常量。未指定时没有对应值。
pub(crate) fn primaries_value(value: ColorPrimaries) -> Option<sys::CFStringRef> {
    match value {
        ColorPrimaries::Bt709 => Some(sdk_constant!(
            kCMFormatDescriptionColorPrimaries_ITU_R_709_2
        )),
        ColorPrimaries::Bt2020 => {
            Some(sdk_constant!(kCMFormatDescriptionColorPrimaries_ITU_R_2020))
        }
        ColorPrimaries::P3 => Some(sdk_constant!(kCMFormatDescriptionColorPrimaries_P3_D65)),
        ColorPrimaries::Unspecified => None,
    }
}

/// 传递函数对应的 `CoreMedia` 常量。未指定时没有对应值。
pub(crate) fn transfer_value(value: TransferFunction) -> Option<sys::CFStringRef> {
    match value {
        TransferFunction::Bt709 => Some(sdk_constant!(
            kCMFormatDescriptionTransferFunction_ITU_R_709_2
        )),
        TransferFunction::Pq => Some(sdk_constant!(
            kCMFormatDescriptionTransferFunction_SMPTE_ST_2084_PQ
        )),
        TransferFunction::Hlg => Some(sdk_constant!(
            kCMFormatDescriptionTransferFunction_ITU_R_2100_HLG
        )),
        TransferFunction::SRgb => Some(sdk_constant!(kCMFormatDescriptionTransferFunction_sRGB)),
        TransferFunction::Linear => {
            Some(sdk_constant!(kCMFormatDescriptionTransferFunction_Linear))
        }
        TransferFunction::Unspecified => None,
    }
}

/// YCbCr 矩阵对应的 `CoreMedia` 常量。
pub(crate) fn matrix_value(value: ColorMatrix) -> Option<sys::CFStringRef> {
    match value {
        ColorMatrix::Bt709 => Some(sdk_constant!(kCMFormatDescriptionYCbCrMatrix_ITU_R_709_2)),
        ColorMatrix::Bt2020Ncl => Some(sdk_constant!(kCMFormatDescriptionYCbCrMatrix_ITU_R_2020)),
        ColorMatrix::Bt601 => Some(sdk_constant!(kCMFormatDescriptionYCbCrMatrix_ITU_R_601_4)),
        ColorMatrix::Identity | ColorMatrix::Unspecified => None,
    }
}

/// 给 `CVPixelBuffer` 贴上颜色标签。**取值未指定时什么都不贴**——贴一个猜出来的值会把
/// "调用方没想清楚"变成一个看起来正常的结果。
///
/// # Safety
///
/// `buffer` 是在本调用期间有效的 `CVPixelBuffer`。
pub(crate) unsafe fn attach_color_spec(buffer: sys::CVPixelBufferRef, color: &ColorSpec) {
    let attach = |key: sys::CFStringRef, value: Option<sys::CFStringRef>| {
        let Some(value) = value else {
            return;
        };
        // SAFETY: 调用方保证 `buffer` 有效；键与值都是 SDK 常量字符串。
        unsafe {
            sys::CVBufferSetAttachment(
                buffer,
                key,
                value.cast(),
                sys::kCVAttachmentMode_ShouldPropagate,
            );
        }
    };
    attach(
        sdk_constant!(kCVImageBufferColorPrimariesKey),
        primaries_value(color.primaries),
    );
    attach(
        sdk_constant!(kCVImageBufferTransferFunctionKey),
        transfer_value(color.transfer),
    );
    attach(
        sdk_constant!(kCVImageBufferYCbCrMatrixKey),
        matrix_value(color.matrix),
    );
}

/// `CMTime` 转 `MediaTime`。非数值或 timescale 非正时返回无效时间。
pub(crate) fn from_cm_time(value: sys::CMTime, clock: ClockId) -> MediaTime {
    // `CMTIME_IS_NUMERIC` 宏的展开。
    let flags = value.flags;
    let numeric = flags & (sys::kCMTimeFlags_Valid | sys::kCMTimeFlags_ImpliedValueFlagsMask)
        == sys::kCMTimeFlags_Valid;
    let timescale = value.timescale;
    if !numeric || timescale <= 0 {
        return MediaTime::default();
    }
    MediaTime::new_unchecked(value.value, timescale, clock)
}

/// `MediaTime` 转 `CMTime`。无效时间转成 `kCMTimeInvalid`。
pub(crate) fn to_cm_time(value: MediaTime) -> sys::CMTime {
    if !value.valid() {
        return sdk_constant!(kCMTimeInvalid);
    }
    // SAFETY: 纯值运算，没有指针参数。
    unsafe { sys::CMTimeMake(value.value(), value.timescale()) }
}
