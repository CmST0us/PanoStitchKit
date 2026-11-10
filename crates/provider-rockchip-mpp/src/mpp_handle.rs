// SPDX-License-Identifier: LicenseRef-Proprietary

//! MPP 原生对象的 RAII 封装。只在链接 `librockchip_mpp` 的平台编译。
//!
//! MPP 的 context、buffer group、buffer、frame 与 packet 都是手动生命期：异常路径上
//! 漏一个就泄漏一块 DRM 缓冲，而那要到缓冲池耗尽才表现出来（表现为超时，不是明确的
//! 错误）。所以每一种都包成一个在 `Drop` 里释放的类型，解码器与编码器只用这些类型。
//!
//! `mpp_buffer.h` 里的便利宏（`mpp_buffer_get`、`mpp_buffer_put`、
//! `mpp_buffer_group_get_internal`、`mpp_buffer_sync_ro_begin` 等）在这里按宏展开后的
//! 符号调用，tag 与 caller 是固定的诊断字符串。

use core::ffi::{CStr, c_void};
use core::marker::PhantomData;
use core::ptr::{self, NonNull};

use pano_core::{Error, ErrorCode, Result, domain};
use pano_sys_rockchip::mpp;

/// MPP 的返回码类型。
pub(crate) type Ret = mpp::MPP_RET::Type;
/// 成功。
pub(crate) const OK: Ret = mpp::MPP_RET::MPP_OK;
/// 通用失败：函数表里缺少入口时用它。
const NOK: Ret = mpp::MPP_RET::MPP_NOK;

/// 宏展开时的 `MODULE_TAG`。
const TAG: &CStr = c"pano_mpp";
/// 宏展开时的 `__FUNCTION__`。只用于 MPP 自己的诊断日志。
const CALLER: &CStr = c"pano_provider_rockchip_mpp";

/// MPP 的编解码上下文与它的函数表。
///
/// # Invariants
///
/// `context` 由 `mpp_create` 创建、非空且由本对象独占；`api` 是同一次 `mpp_create`
/// 给出的函数表，生存期与 `context` 相同。
pub(crate) struct Context {
    context: NonNull<c_void>,
    api: NonNull<mpp::MppApi>,
}

impl Context {
    /// `mpp_create`。失败时返回 `None`。
    pub(crate) fn create() -> Option<Self> {
        let mut context: mpp::MppCtx = ptr::null_mut();
        let mut api: *mut mpp::MppApi = ptr::null_mut();
        // SAFETY: 两个出参都是本地变量的有效地址。
        let result = unsafe { mpp::mpp_create(&raw mut context, &raw mut api) };
        let context = NonNull::new(context)?;
        let Some(api) = NonNull::new(api).filter(|_| result == OK) else {
            // SAFETY: context 刚由 mpp_create 创建、尚未交给任何人，这里是唯一一次销毁。
            unsafe { mpp::mpp_destroy(context.as_ptr()) };
            return None;
        };
        // INVARIANT: context 与 api 都非空，且来自同一次成功的 mpp_create。
        Some(Self { context, api })
    }

    fn api(&self) -> &mpp::MppApi {
        // SAFETY: 按类型不变量，api 指向与 context 同生存期的有效函数表；引用借用 self。
        unsafe { self.api.as_ref() }
    }

    fn raw(&self) -> mpp::MppCtx {
        self.context.as_ptr()
    }

    /// `mpp_init`。
    pub(crate) fn init(
        &self,
        kind: mpp::MppCtxType::Type,
        coding: mpp::MppCodingType::Type,
    ) -> Ret {
        // SAFETY: 按类型不变量，context 有效且尚未销毁。
        unsafe { mpp::mpp_init(self.raw(), kind, coding) }
    }

    /// `MppApi::control`。
    ///
    /// # Safety
    ///
    /// `param` 必须是 `command` 要求的那种对象（或该命令接受的空指针），并在调用期间
    /// 有效。
    pub(crate) unsafe fn control(&self, command: mpp::MpiCmd::Type, param: *mut c_void) -> Ret {
        let Some(control) = self.api().control else {
            return NOK;
        };
        // SAFETY: context 有效（类型不变量）；param 的要求由调用方按本函数的安全约定
        // 保证。
        unsafe { control(self.raw(), command, param) }
    }

    /// `MppApi::decode_put_packet`。
    pub(crate) fn decode_put_packet(&self, packet: &Packet) -> Ret {
        let Some(put) = self.api().decode_put_packet else {
            return NOK;
        };
        // SAFETY: context 有效（类型不变量）；packet 由 `Packet` 持有、非空且有效。
        unsafe { put(self.raw(), packet.raw()) }
    }

    /// `MppApi::decode_get_frame`。取到的帧（可能为空）写进 `frame`。
    pub(crate) fn decode_get_frame(&self, frame: &mut Frame) -> Ret {
        let Some(get) = self.api().decode_get_frame else {
            return NOK;
        };
        // SAFETY: context 有效（类型不变量）；出参是 `Frame` 内部指针的地址，`Frame`
        // 此前为空，取到的帧由它在 Drop 里释放。
        unsafe { get(self.raw(), frame.out()) }
    }

    /// `MppApi::encode_put_frame`。
    pub(crate) fn encode_put_frame(&self, frame: &Frame) -> Ret {
        let Some(put) = self.api().encode_put_frame else {
            return NOK;
        };
        // SAFETY: context 有效（类型不变量）；frame 由 `Frame` 持有、已初始化。
        unsafe { put(self.raw(), frame.raw()) }
    }

    /// `MppApi::encode_get_packet`。MPP 交回的 packet 指针覆盖 `packet` 里原来的那个
    /// ——与 C++ 传 `&work.packet` 一致：经 `KEY_OUTPUT_PACKET` 挂上去的就是同一个。
    pub(crate) fn encode_get_packet(&self, packet: &mut Packet) -> Ret {
        let Some(get) = self.api().encode_get_packet else {
            return NOK;
        };
        // SAFETY: context 有效（类型不变量）；出参是 `Packet` 内部指针的地址，交回的
        // packet 由 `Packet` 在 Drop 里释放。
        unsafe { get(self.raw(), packet.out()) }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: 按类型不变量，context 由本对象独占，这里是唯一一次销毁。
        unsafe { mpp::mpp_destroy(self.raw()) };
    }
}

/// 一个 DRM buffer group。
///
/// # Invariants
///
/// `group` 由 `mpp_buffer_group_get` 创建、非空且由本对象独占。
pub(crate) struct Group {
    group: NonNull<c_void>,
}

impl Group {
    /// `mpp_buffer_group_get_internal(&group, type)`。
    pub(crate) fn internal(kind: mpp::MppBufferType::Type) -> Option<Self> {
        let mut group: mpp::MppBufferGroup = ptr::null_mut();
        // SAFETY: 出参是本地变量的地址；tag 与 caller 是 'static 的 C 字符串。
        let result = unsafe {
            mpp::mpp_buffer_group_get(
                &raw mut group,
                kind,
                mpp::MppBufferMode::MPP_BUFFER_INTERNAL,
                TAG.as_ptr(),
                CALLER.as_ptr(),
            )
        };
        let group = NonNull::new(group)?;
        // INVARIANT: 非空，来自刚才的 mpp_buffer_group_get，独占。
        let made = Self { group };
        (result == OK).then_some(made)
    }

    /// 原始句柄。只用于把 group 交给 MPP 的 control 命令。
    pub(crate) fn raw(&self) -> mpp::MppBufferGroup {
        self.group.as_ptr()
    }

    /// `mpp_buffer_group_limit_config`。
    pub(crate) fn limit(&self, size: usize, count: i32) -> Ret {
        // SAFETY: 按类型不变量，group 有效。
        unsafe { mpp::mpp_buffer_group_limit_config(self.raw(), size, count) }
    }

    /// `mpp_buffer_get(group, &buffer, size)`。
    pub(crate) fn get(&self, size: usize) -> Option<OwnedBuffer> {
        let mut buffer: mpp::MppBuffer = ptr::null_mut();
        // SAFETY: group 有效（类型不变量）；出参是本地变量的地址；tag 与 caller 是
        // 'static 的 C 字符串。
        let result = unsafe {
            mpp::mpp_buffer_get_with_tag(
                self.raw(),
                &raw mut buffer,
                size,
                TAG.as_ptr(),
                CALLER.as_ptr(),
            )
        };
        let buffer = OwnedBuffer::adopt(buffer)?;
        (result == OK).then_some(buffer)
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        // SAFETY: 按类型不变量，group 由本对象独占，这里是唯一一次归还。
        unsafe { mpp::mpp_buffer_group_put(self.raw()) };
    }
}

/// 借来的一块 MPP 缓冲。生存期由拥有它的帧或 [`OwnedBuffer`] 决定。
///
/// # Invariants
///
/// `buffer` 非空，并在 `'a` 期间保持有效。
#[derive(Clone, Copy)]
pub(crate) struct BufferView<'a> {
    buffer: NonNull<c_void>,
    owner: PhantomData<&'a ()>,
}

impl BufferView<'_> {
    fn raw(self) -> mpp::MppBuffer {
        self.buffer.as_ptr()
    }

    /// `mpp_buffer_get_fd`。
    pub(crate) fn fd(self) -> i32 {
        // SAFETY: 按类型不变量，buffer 有效。
        unsafe { mpp::mpp_buffer_get_fd_with_caller(self.raw(), CALLER.as_ptr()) }
    }

    /// `mpp_buffer_get_size`。
    pub(crate) fn size(self) -> usize {
        // SAFETY: 按类型不变量，buffer 有效。
        unsafe { mpp::mpp_buffer_get_size_with_caller(self.raw(), CALLER.as_ptr()) }
    }

    /// `mpp_buffer_get_ptr`。映射失败时为空。
    pub(crate) fn ptr(self) -> *mut u8 {
        // SAFETY: 按类型不变量，buffer 有效。
        unsafe { mpp::mpp_buffer_get_ptr_with_caller(self.raw(), CALLER.as_ptr()) }.cast()
    }

    /// `mpp_buffer_sync_begin` / `mpp_buffer_sync_ro_begin`。
    pub(crate) fn sync_begin(self, read_only: bool) -> Ret {
        // SAFETY: 按类型不变量，buffer 有效。
        unsafe { mpp::mpp_buffer_sync_begin_f(self.raw(), i32::from(read_only), CALLER.as_ptr()) }
    }

    /// `mpp_buffer_sync_end` / `mpp_buffer_sync_ro_end`。
    pub(crate) fn sync_end(self, read_only: bool) -> Ret {
        // SAFETY: 按类型不变量，buffer 有效。
        unsafe { mpp::mpp_buffer_sync_end_f(self.raw(), i32::from(read_only), CALLER.as_ptr()) }
    }

    /// `mpp_buffer_inc_ref`，成功时得到一份独立的引用。
    pub(crate) fn retain(self) -> Option<OwnedBuffer> {
        // SAFETY: 按类型不变量，buffer 有效。
        let result = unsafe { mpp::mpp_buffer_inc_ref_with_caller(self.raw(), CALLER.as_ptr()) };
        // INVARIANT: 引用计数刚加一，这一份由新的 OwnedBuffer 独占并在 Drop 里归还。
        (result == OK).then_some(OwnedBuffer {
            buffer: self.buffer,
        })
    }
}

/// 自己持有一份引用的 MPP 缓冲。
///
/// # Invariants
///
/// `buffer` 非空，本对象持有它的一份引用，并且只在 Drop 里归还一次。
pub(crate) struct OwnedBuffer {
    buffer: NonNull<c_void>,
}

// SAFETY: MPP 的缓冲引用计数由库内部加锁维护，`mpp_buffer_put` 可以在任何线程调用；
// 本类型除了归还引用之外只读不可变的属性（fd、size、ptr），不在线程之间共享可变状态。
unsafe impl Send for OwnedBuffer {}
// SAFETY: 同上：通过 `&OwnedBuffer` 只能读取不可变的属性。
unsafe impl Sync for OwnedBuffer {}

impl OwnedBuffer {
    fn adopt(buffer: mpp::MppBuffer) -> Option<Self> {
        // INVARIANT: 调用方刚从 MPP 拿到这份引用（get 或 import），交给本对象独占。
        NonNull::new(buffer).map(|buffer| Self { buffer })
    }

    /// `mpp_buffer_import(&buffer, &info)`：把一个外部 fd 包成 MPP 缓冲。
    pub(crate) fn import(info: &mut mpp::MppBufferInfo) -> Option<Self> {
        let mut buffer: mpp::MppBuffer = ptr::null_mut();
        // SAFETY: info 是调用方的有效结构；出参是本地变量的地址；group 传空即宏
        // `mpp_buffer_import` 的展开；tag 与 caller 是 'static 的 C 字符串。
        let result = unsafe {
            mpp::mpp_buffer_import_with_tag(
                ptr::null_mut(),
                info,
                &raw mut buffer,
                TAG.as_ptr(),
                CALLER.as_ptr(),
            )
        };
        let buffer = Self::adopt(buffer)?;
        (result == OK).then_some(buffer)
    }

    /// 借出一个视图。
    pub(crate) fn view(&self) -> BufferView<'_> {
        // INVARIANT: buffer 在本对象存活期间有效，视图的生存期借用 self。
        BufferView {
            buffer: self.buffer,
            owner: PhantomData,
        }
    }

    fn raw(&self) -> mpp::MppBuffer {
        self.buffer.as_ptr()
    }
}

impl Drop for OwnedBuffer {
    fn drop(&mut self) {
        // SAFETY: 按类型不变量，本对象持有一份引用，这里是唯一一次归还。
        unsafe { mpp::mpp_buffer_put_with_caller(self.raw(), CALLER.as_ptr()) };
    }
}

/// 一个 `MppFrame`。可以为空：`decode_get_frame` 可能什么也不交回。
///
/// # Invariants
///
/// `frame` 为空，或指向一个由本对象独占、尚未 deinit 的帧。
pub(crate) struct Frame {
    frame: mpp::MppFrame,
}

impl Frame {
    /// 空帧，等 `decode_get_frame` 填。
    pub(crate) fn empty() -> Self {
        // INVARIANT: 空指针满足不变量。
        Self {
            frame: ptr::null_mut(),
        }
    }

    /// `mpp_frame_init`。
    pub(crate) fn init() -> Option<Self> {
        let mut made = Self::empty();
        // SAFETY: 出参是本对象内部指针的地址；成功时帧由本对象独占。
        let result = unsafe { mpp::mpp_frame_init(&raw mut made.frame) };
        (result == OK && !made.frame.is_null()).then_some(made)
    }

    fn out(&mut self) -> *mut mpp::MppFrame {
        &raw mut self.frame
    }

    fn raw(&self) -> mpp::MppFrame {
        self.frame
    }

    /// 非空时借出一个只读视图。
    pub(crate) fn view(&self) -> Option<FrameView<'_>> {
        // INVARIANT: 非空时帧由本对象独占且有效，视图的生存期借用 self。
        NonNull::new(self.frame).map(|frame| FrameView {
            frame,
            owner: PhantomData,
        })
    }

    /// 提前释放。之后本对象为空。
    pub(crate) fn release(&mut self) {
        if !self.frame.is_null() {
            // SAFETY: 按类型不变量，非空的帧由本对象独占；deinit 把指针置空，不会重复
            // 释放。
            unsafe { mpp::mpp_frame_deinit(&raw mut self.frame) };
            // INVARIANT: 释放之后置空。
            self.frame = ptr::null_mut();
        }
    }

    /// `mpp_frame_set_width` 等一组设置。帧必须非空。
    pub(crate) fn configure(&self, setup: &FrameSetup<'_>) {
        let frame = self.raw();
        if frame.is_null() {
            return;
        }
        // SAFETY: frame 非空且由本对象独占（类型不变量）。
        unsafe { mpp::mpp_frame_set_width(frame, setup.width) };
        // SAFETY: 同上。
        unsafe { mpp::mpp_frame_set_height(frame, setup.height) };
        // SAFETY: 同上。
        unsafe { mpp::mpp_frame_set_hor_stride(frame, setup.hor_stride) };
        // SAFETY: 同上。
        unsafe { mpp::mpp_frame_set_ver_stride(frame, setup.ver_stride) };
        // SAFETY: 同上。
        unsafe { mpp::mpp_frame_set_fmt(frame, setup.format) };
        // SAFETY: 同上。
        unsafe { mpp::mpp_frame_set_pts(frame, setup.pts) };
        // SAFETY: 同上。
        unsafe { mpp::mpp_frame_set_eos(frame, u32::from(setup.eos)) };
        // SAFETY: frame 有效；buffer 由调用方持有并在帧提交、取回 packet 之前保持
        // 有效（`FrameSetup` 借用它）。
        unsafe { mpp::mpp_frame_set_buffer(frame, setup.buffer.raw()) };
    }

    /// `mpp_meta_set_packet(mpp_frame_get_meta(frame), KEY_OUTPUT_PACKET, packet)`。
    pub(crate) fn attach_output_packet(&self, packet: &Packet) -> Ret {
        let frame = self.raw();
        if frame.is_null() || packet.raw().is_null() {
            return NOK;
        }
        // SAFETY: frame 非空且有效（类型不变量）。
        let meta = unsafe { mpp::mpp_frame_get_meta(frame) };
        if meta.is_null() {
            return NOK;
        }
        // SAFETY: meta 属于这个有效的帧；packet 非空且由调用方的 `Packet` 持有。
        unsafe {
            mpp::mpp_meta_set_packet(meta, mpp::MppMetaKey_e::KEY_OUTPUT_PACKET, packet.raw())
        }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        self.release();
    }
}

/// 编码一帧时要设置的字段。
pub(crate) struct FrameSetup<'a> {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) hor_stride: u32,
    pub(crate) ver_stride: u32,
    pub(crate) format: mpp::MppFrameFormat::Type,
    pub(crate) pts: i64,
    pub(crate) eos: bool,
    pub(crate) buffer: BufferView<'a>,
}

/// 一个非空帧的只读视图。
///
/// # Invariants
///
/// `frame` 非空，并在 `'a` 期间有效。
#[derive(Clone, Copy)]
pub(crate) struct FrameView<'a> {
    frame: NonNull<c_void>,
    owner: PhantomData<&'a ()>,
}

macro_rules! frame_getter {
    ($name:ident, $function:ident, $ty:ty) => {
        pub(crate) fn $name(self) -> $ty {
            // SAFETY: 按类型不变量，frame 非空且有效。
            unsafe { mpp::$function(self.frame.as_ptr()) }
        }
    };
}

impl<'a> FrameView<'a> {
    frame_getter!(width, mpp_frame_get_width, u32);
    frame_getter!(height, mpp_frame_get_height, u32);
    frame_getter!(hor_stride, mpp_frame_get_hor_stride, u32);
    frame_getter!(ver_stride, mpp_frame_get_ver_stride, u32);
    frame_getter!(hor_stride_pixel, mpp_frame_get_hor_stride_pixel, u32);
    frame_getter!(fbc_hdr_stride, mpp_frame_get_fbc_hdr_stride, u32);
    frame_getter!(offset_x, mpp_frame_get_offset_x, u32);
    frame_getter!(offset_y, mpp_frame_get_offset_y, u32);
    frame_getter!(format, mpp_frame_get_fmt, mpp::MppFrameFormat::Type);
    frame_getter!(pts, mpp_frame_get_pts, i64);
    frame_getter!(eos, mpp_frame_get_eos, u32);
    frame_getter!(info_change, mpp_frame_get_info_change, u32);
    frame_getter!(discard, mpp_frame_get_discard, u32);
    frame_getter!(errinfo, mpp_frame_get_errinfo, u32);
    frame_getter!(buffer_size, mpp_frame_get_buf_size, usize);

    /// 帧上挂的缓冲。缓冲归帧所有，视图的生存期不超过帧。
    pub(crate) fn buffer(self) -> Option<BufferView<'a>> {
        // SAFETY: 按类型不变量，frame 非空且有效。
        let buffer = unsafe { mpp::mpp_frame_get_buffer(self.frame.as_ptr()) };
        // INVARIANT: 缓冲归帧所有，帧在 'a 期间有效，缓冲也就在 'a 期间有效。
        NonNull::new(buffer).map(|buffer| BufferView {
            buffer,
            owner: PhantomData,
        })
    }
}

/// 一个 `MppPacket`。
///
/// # Invariants
///
/// `packet` 为空，或指向一个由本对象独占、尚未 deinit 的 packet。
pub(crate) struct Packet {
    packet: mpp::MppPacket,
}

impl Packet {
    /// `mpp_packet_init(&packet, data, size)`。
    ///
    /// # Safety
    ///
    /// `data` 必须为空（此时 `size` 为 0），或在返回的 packet 存活期间指向至少 `size`
    /// 字节的有效内存；MPP 会读，`MPP_ENC_GET_HDR_SYNC` 还会写。
    pub(crate) unsafe fn wrap(data: *mut u8, size: usize) -> Option<Self> {
        let mut made = Self {
            packet: ptr::null_mut(),
        };
        // SAFETY: 出参是本对象内部指针的地址；data 的要求由调用方按本函数的安全约定
        // 保证。
        let result = unsafe { mpp::mpp_packet_init(&raw mut made.packet, data.cast(), size) };
        // INVARIANT: 成功时 packet 由本对象独占；失败时 Drop 会释放可能分配了的那个。
        (result == OK && !made.packet.is_null()).then_some(made)
    }

    /// `mpp_packet_init_with_buffer(&packet, buffer)`。
    pub(crate) fn with_buffer(buffer: &OwnedBuffer) -> Option<Self> {
        let mut made = Self {
            packet: ptr::null_mut(),
        };
        // SAFETY: 出参是本对象内部指针的地址；buffer 由调用方持有并比 packet 活得久
        // （编码器的输出缓冲与编码器同生存期）。
        let result =
            unsafe { mpp::mpp_packet_init_with_buffer(&raw mut made.packet, buffer.raw()) };
        // INVARIANT: 同 `wrap`。
        (result == OK && !made.packet.is_null()).then_some(made)
    }

    fn raw(&self) -> mpp::MppPacket {
        self.packet
    }

    fn out(&mut self) -> *mut mpp::MppPacket {
        &raw mut self.packet
    }

    /// 是否为空。
    pub(crate) fn is_null(&self) -> bool {
        self.packet.is_null()
    }

    /// `mpp_packet_set_length`。
    pub(crate) fn set_length(&self, length: usize) {
        if !self.is_null() {
            // SAFETY: packet 非空且有效（类型不变量）。
            unsafe { mpp::mpp_packet_set_length(self.raw(), length) };
        }
    }

    /// `mpp_packet_set_pts`。
    pub(crate) fn set_pts(&self, pts: i64) {
        if !self.is_null() {
            // SAFETY: packet 非空且有效（类型不变量）。
            unsafe { mpp::mpp_packet_set_pts(self.raw(), pts) };
        }
    }

    /// `mpp_packet_set_eos`。
    pub(crate) fn set_eos(&self) {
        if !self.is_null() {
            // SAFETY: packet 非空且有效（类型不变量）。
            unsafe { mpp::mpp_packet_set_eos(self.raw()) };
        }
    }

    /// 原始控制参数。只用于 `MPP_ENC_GET_HDR_SYNC`。
    pub(crate) fn as_param(&self) -> *mut c_void {
        self.raw()
    }

    /// `mpp_packet_get_length`。空 packet 为 0。
    pub(crate) fn length(&self) -> usize {
        if self.is_null() {
            return 0;
        }
        // SAFETY: packet 非空且有效（类型不变量）。
        unsafe { mpp::mpp_packet_get_length(self.raw()) }
    }

    /// `mpp_packet_get_pts`。
    pub(crate) fn pts(&self) -> Option<i64> {
        // SAFETY: packet 非空时有效（类型不变量）。
        (!self.is_null()).then(|| unsafe { mpp::mpp_packet_get_pts(self.raw()) })
    }

    /// `mpp_packet_get_eos`。
    pub(crate) fn eos(&self) -> bool {
        // SAFETY: packet 非空时有效（类型不变量）。
        !self.is_null() && unsafe { mpp::mpp_packet_get_eos(self.raw()) } != 0
    }

    /// `mpp_packet_is_partition`。
    pub(crate) fn is_partition(&self) -> bool {
        // SAFETY: packet 非空时有效（类型不变量）。
        !self.is_null() && unsafe { mpp::mpp_packet_is_partition(self.raw()) } != 0
    }

    /// `mpp_packet_is_eoi`。
    pub(crate) fn is_eoi(&self) -> bool {
        // SAFETY: packet 非空时有效（类型不变量）。
        !self.is_null() && unsafe { mpp::mpp_packet_is_eoi(self.raw()) } != 0
    }

    /// `[pos, pos + length)` 的字节。
    pub(crate) fn bytes(&self) -> Option<&[u8]> {
        let length = self.length();
        if self.is_null() {
            return None;
        }
        // SAFETY: packet 非空且有效（类型不变量）。
        let position = unsafe { mpp::mpp_packet_get_pos(self.raw()) }.cast::<u8>();
        if position.is_null() {
            return None;
        }
        // SAFETY: MPP 保证 pos 起 length 个字节属于这个 packet 的数据区，在 packet 存活
        // 且不被修改期间有效；返回的切片借用 self。
        Some(unsafe { core::slice::from_raw_parts(position, length) })
    }
}

impl Drop for Packet {
    fn drop(&mut self) {
        if !self.packet.is_null() {
            // SAFETY: 按类型不变量，非空的 packet 由本对象独占，这里是唯一一次释放。
            unsafe { mpp::mpp_packet_deinit(&raw mut self.packet) };
        }
    }
}

/// 编码器配置对象。
///
/// # Invariants
///
/// `config` 由 `mpp_enc_cfg_init` 创建、非空且由本对象独占。
pub(crate) struct EncoderConfig {
    config: NonNull<c_void>,
}

impl EncoderConfig {
    /// `mpp_enc_cfg_init`。
    pub(crate) fn init() -> Option<Self> {
        let mut config: mpp::MppEncCfg = ptr::null_mut();
        // SAFETY: 出参是本地变量的地址。
        let result = unsafe { mpp::mpp_enc_cfg_init(&raw mut config) };
        let config = NonNull::new(config)?;
        // INVARIANT: 非空，来自刚才的 mpp_enc_cfg_init，独占。
        let made = Self { config };
        (result == OK).then_some(made)
    }

    /// 原始句柄，交给 `MPP_ENC_GET_CFG` / `MPP_ENC_SET_CFG`。
    pub(crate) fn as_param(&self) -> *mut c_void {
        self.config.as_ptr()
    }

    /// `mpp_enc_cfg_set_s32`。
    pub(crate) fn set(&self, key: &CStr, value: i32) -> Ret {
        // SAFETY: config 有效（类型不变量）；key 是有效的 C 字符串。
        unsafe { mpp::mpp_enc_cfg_set_s32(self.config.as_ptr(), key.as_ptr(), value) }
    }
}

impl Drop for EncoderConfig {
    fn drop(&mut self) {
        // SAFETY: 按类型不变量，config 由本对象独占，这里是唯一一次释放。
        unsafe { mpp::mpp_enc_cfg_deinit(self.config.as_ptr()) };
    }
}

/// MPP 返回码不是 OK 时的错误。
pub(crate) fn checked(result: Ret, stage: &str) -> Result<()> {
    if result == OK {
        return Ok(());
    }
    Err(Error::new(
        domain::PLATFORM,
        ErrorCode::IoError,
        format!("{stage}: {result}"),
    ))
}
