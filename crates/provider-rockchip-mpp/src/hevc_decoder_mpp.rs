// SPDX-License-Identifier: LicenseRef-Proprietary

//! 链接 `librockchip_mpp` 的解码器实现。

use core::ffi::c_void;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use pano_core::{Error, ErrorCode, MediaTime, Result, Status, domain};
use pano_interop_dmabuf::{Image, PixelFormat};
use pano_sys_rockchip::mpp;

use super::{DecodedFrame, DecoderOutput, HevcDecoderConfig, HostP010Frame};
use crate::mpp_handle::{BufferView, Context, Frame, FrameView, Group, OK, Packet};
use crate::p010_unpack::unpack_mpp_10bit_row;

/// 输出缓冲池的深度。MPP 的重排窗口加上调用方持有的帧都要放得下——太小时
/// `decode()` 会以超时的形式失败，而不是一个说得清的错误。
const BUFFER_COUNT: i32 = 24;
const SUBMIT_TIMEOUT: Duration = Duration::from_secs(30);

pub(super) fn mpp_available() -> bool {
    true
}

#[derive(Clone, Copy)]
struct Timing {
    presentation_time: MediaTime,
    duration: MediaTime,
}

/// native 输出的 lease：持有的是 MPP 缓冲本身。放掉它缓冲才回到池里；不放池会耗尽，
/// 而耗尽表现为 `decode()` 超时。
struct MppBufferLease {
    _buffer: crate::mpp_handle::OwnedBuffer,
}

/// 链接了 MPP 的解码器状态。
///
/// 字段顺序就是析构顺序：先销毁 context，再归还 buffer group——与 C++ 的析构函数一致。
pub(super) struct Decoder {
    context: Context,
    group: Option<Group>,
    config: HevcDecoderConfig,
    /// MPP 的 pts 字段这里当作**标识符**用，不是时间：真正的时间由这张表带过去。
    /// 直接把 pts 塞进 MPP 再取回来会丢掉 timescale 与时钟身份。
    pending: BTreeMap<i64, Timing>,
    next_id: i64,
    eos: bool,
    finished: bool,
    failure: Option<String>,
}

// SAFETY: Decoder 独占它的 MPP context 与 buffer group；MPP 的对象不绑定创建线程，
// 所有访问都经过 &mut self 串行发生，因此整体移交给另一个线程是安全的。
unsafe impl Send for Decoder {}

fn io_error(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::IoError, message)
}

impl Decoder {
    pub(super) fn create(config: &HevcDecoderConfig) -> Result<Self> {
        let Some(context) = Context::create() else {
            return Err(io_error("MPP 创建失败"));
        };
        // split 模式关掉：我们送的是完整 access unit，不需要 MPP 再找边界。
        let mut split: u32 = 0;
        // SAFETY: MPP_DEC_SET_PARSER_SPLIT_MODE 的参数是一个 RK_U32，指向本地变量。
        let split_result = unsafe {
            context.control(
                mpp::MpiCmd::MPP_DEC_SET_PARSER_SPLIT_MODE,
                (&raw mut split).cast::<c_void>(),
            )
        };
        if split_result != OK
            || context.init(
                mpp::MppCtxType::MPP_CTX_DEC,
                mpp::MppCodingType::MPP_VIDEO_CodingHEVC,
            ) != OK
        {
            return Err(io_error("MPP HEVC 初始化失败"));
        }
        if config.output == DecoderOutput::NativeAfbc {
            let mut format: mpp::MppFrameFormat::Type = mpp::MPP_FRAME_FBC_AFBC_V2;
            // SAFETY: MPP_DEC_SET_OUTPUT_FORMAT 的参数是一个 MppFrameFormat，指向本地变量。
            let result = unsafe {
                context.control(
                    mpp::MpiCmd::MPP_DEC_SET_OUTPUT_FORMAT,
                    (&raw mut format).cast::<c_void>(),
                )
            };
            if result != OK {
                return Err(Error::new(
                    domain::PLATFORM,
                    ErrorCode::Unsupported,
                    "MPP 不接受 AFBC 输出请求",
                ));
            }
        }
        Ok(Self {
            context,
            group: None,
            config: config.clone(),
            pending: BTreeMap::new(),
            next_id: 1,
            eos: false,
            finished: false,
            failure: None,
        })
    }

    /// 第一次失败就记住，之后一律返回同一个原因。解码器失败之后继续喂数据只会得到
    /// 一串互不相关的次生错误。
    fn fail(&mut self, message: &str) -> Error {
        let failure = self.failure.get_or_insert_with(|| message.to_owned());
        io_error(failure)
    }

    fn failed(&self) -> Option<Error> {
        self.failure.as_deref().map(io_error)
    }

    fn afbc(&self) -> bool {
        self.config.output == DecoderOutput::NativeAfbc
    }

    fn native(&self) -> bool {
        self.config.output != DecoderOutput::HostP010
    }

    fn negotiate_buffers(&mut self, frame: FrameView<'_>) -> Status {
        if self.group.is_some() {
            return Err(self.fail("MPP 不支持流中途改变几何"));
        }
        // DRM 类型 + 可缓存：native 输出要把 fd 交出去，host 输出要 CPU 读。
        let kind = mpp::MppBufferType::MPP_BUFFER_TYPE_DRM | mpp::MPP_BUFFER_FLAGS_CACHABLE;
        let Some(group) = Group::internal(kind) else {
            return Err(self.fail("MPP 输出缓冲协商失败"));
        };
        let limited = group.limit(frame.buffer_size(), BUFFER_COUNT) == OK;
        // SAFETY: MPP_DEC_SET_EXT_BUF_GROUP 的参数是一个 buffer group 句柄；group 由
        // 本对象在 context 之后才归还（字段顺序），解码期间一直有效。
        let attached = limited
            && unsafe {
                self.context
                    .control(mpp::MpiCmd::MPP_DEC_SET_EXT_BUF_GROUP, group.raw())
            } == OK;
        self.group = Some(group);
        // SAFETY: MPP_DEC_SET_INFO_CHANGE_READY 不带参数，传空指针。
        let ready = attached
            && unsafe {
                self.context.control(
                    mpp::MpiCmd::MPP_DEC_SET_INFO_CHANGE_READY,
                    core::ptr::null_mut(),
                )
            } == OK;
        if !ready {
            return Err(self.fail("MPP 输出缓冲协商失败"));
        }
        Ok(())
    }

    fn emit_native(
        &mut self,
        frame: FrameView<'_>,
        buffer: BufferView<'_>,
        timing: Timing,
        completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        let afbc = self.afbc();
        let mut image = Image {
            fd: buffer.fd(),
            width: frame.width(),
            height: frame.height(),
            stride_bytes: frame.hor_stride(),
            storage_height: frame.ver_stride(),
            size_bytes: buffer.size(),
            format: if afbc {
                PixelFormat::AfbcYuv420_10bit
            } else {
                PixelFormat::Nv15
            },
            ..Image::default()
        };
        if afbc {
            image.storage_width = frame.fbc_hdr_stride();
            image.crop_left = frame.offset_x();
            image.crop_top = frame.offset_y();
            // 头部跨度与像素跨度必须一致。不一致意味着这块 AFBC 的块布局与我们按
            // storage_width 推出来的不同，按后者解读会得到一张错位的图。
            if image.storage_width != frame.hor_stride_pixel() {
                return Err(self.fail("MPP AFBC 的头部跨度与像素跨度不一致"));
            }
        }
        let Some(retained) = buffer.retain() else {
            return Err(self.fail("MPP DMA-BUF 引用失败"));
        };
        // lease 持有的是 MPP 缓冲本身。放掉它缓冲才回到池里；不放池会耗尽，而耗尽
        // 表现为 decode() 超时。
        image.lease = Some(Arc::new(MppBufferLease { _buffer: retained }));
        if let Err(invalid) = image.validate() {
            self.failure
                .get_or_insert_with(|| "MPP 交出的原生帧描述非法".to_owned());
            return Err(invalid);
        }
        completed.push(DecodedFrame {
            presentation_time: timing.presentation_time,
            duration: timing.duration,
            host: None,
            native: Some(Arc::new(image)),
        });
        Ok(())
    }

    fn emit_host(
        &mut self,
        frame: FrameView<'_>,
        buffer: BufferView<'_>,
        timing: Timing,
        completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        let width = frame.width();
        let height = frame.height();
        let stride = frame.hor_stride() as usize;
        let vertical_stride = frame.ver_stride() as usize;
        let base = buffer.ptr();
        let size = buffer.size();
        let required = stride
            .checked_mul(vertical_stride)
            .and_then(|luma| luma.checked_mul(3))
            .map(|total| total / 2);
        if base.is_null() || required.is_none_or(|required| size < required) {
            return Err(self.fail("MPP 输出缓冲被截断"));
        }
        if buffer.sync_begin(true) != OK {
            return Err(self.fail("MPP 的 CPU 读同步失败"));
        }
        // SAFETY: base 是这块 MPP 缓冲的 CPU 映射，大小为 size 字节；缓冲归帧所有，
        // 帧在本函数返回前不会释放；读同步已开始，期间设备不写。
        let bytes = unsafe { core::slice::from_raw_parts(base.cast_const(), size) };
        let unpacked = unpack_host(bytes, width, height, stride, vertical_stride);
        if buffer.sync_end(true) != OK {
            return Err(self.fail("MPP 的 CPU 读同步结束失败"));
        }
        let host = match unpacked {
            Ok(host) => host,
            Err(error) => {
                self.failure
                    .get_or_insert_with(|| error.message().to_owned());
                return Err(error);
            }
        };
        completed.push(DecodedFrame {
            presentation_time: timing.presentation_time,
            duration: timing.duration,
            host: Some(Arc::new(host)),
            native: None,
        });
        Ok(())
    }

    /// 取一帧。`Ok(true)` 表示从 MPP 取到了东西（帧、EOS 或格式变化）。
    fn receive(&mut self, completed: &mut Vec<DecodedFrame>) -> Result<bool> {
        let mut frame = Frame::empty();
        let result = self.context.decode_get_frame(&mut frame);
        if result != OK && result != mpp::MPP_RET::MPP_ERR_TIMEOUT {
            return Err(self.fail("MPP 取帧失败"));
        }
        let Some(view) = frame.view() else {
            return Ok(false);
        };

        if view.info_change() != 0 {
            self.negotiate_buffers(view)?;
            return Ok(true);
        }

        self.eos = view.eos() != 0;
        let Some(buffer) = view.buffer() else {
            if self.eos {
                return Ok(true);
            }
            return Err(self.fail("MPP 给出了一个非 EOS 的空帧"));
        };
        if view.errinfo() != 0 || view.discard() != 0 {
            return Err(self.fail("MPP 给出了损坏或被丢弃的帧"));
        }
        let Some(timing) = self.pending.get(&view.pts()).copied() else {
            return Err(self.fail("MPP 返回了未知或重复的帧标识"));
        };
        let width = view.width();
        let height = view.height();
        let stride = view.hor_stride();
        let vertical_stride = view.ver_stride();
        let expected = mpp::MppFrameFormat::MPP_FMT_YUV420SP_10BIT
            | if self.afbc() {
                mpp::MPP_FRAME_FBC_AFBC_V2
            } else {
                0
            };
        if view.format() != expected
            || width == 0
            || height == 0
            || width > 16384
            || height > 16384
            || width % 2 != 0
            || height % 2 != 0
            || stride < (width * 10).div_ceil(8)
            || vertical_stride < height
        {
            return Err(self.fail("MPP 给出的 Main10 布局不受支持"));
        }
        // 线性输出不该带裁剪原点：带了说明它其实是压缩布局，按线性解读会错位。
        if !self.afbc() && (view.offset_x() != 0 || view.offset_y() != 0) {
            return Err(self.fail("线性 MPP 帧带有意外的裁剪原点"));
        }

        self.pending.remove(&view.pts());
        if self.native() {
            self.emit_native(view, buffer, timing, completed)?;
        } else {
            self.emit_host(view, buffer, timing, completed)?;
        }
        Ok(true)
    }

    pub(super) fn drain(&mut self, completed: &mut Vec<DecodedFrame>) -> Status {
        if let Some(failed) = self.failed() {
            return Err(failed);
        }
        while self.receive(completed)? {}
        Ok(())
    }

    fn send(
        &mut self,
        bytes: &mut [u8],
        id: i64,
        last: bool,
        completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        let data = if bytes.is_empty() {
            core::ptr::null_mut()
        } else {
            bytes.as_mut_ptr()
        };
        // SAFETY: data 为空且长度为 0，或指向 `bytes` 的 bytes.len() 个字节；`bytes`
        // 在本函数返回之前一直有效，而 packet 在本函数内释放。
        let Some(packet) = (unsafe { Packet::wrap(data, bytes.len()) }) else {
            return Err(self.fail("MPP packet 分配失败"));
        };
        packet.set_pts(id);
        if last {
            packet.set_eos();
        }
        let deadline = Instant::now() + SUBMIT_TIMEOUT;
        while self.context.decode_put_packet(&packet) != OK {
            // 提交不进去多半是输出池满了：先把已解出的帧取走再试。
            self.drain(completed)?;
            if Instant::now() >= deadline {
                return Err(self.fail("MPP packet 提交超时"));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(packet);
        self.drain(completed)
    }

    pub(super) fn decode(
        &mut self,
        access_unit: &[u8],
        presentation_time: MediaTime,
        duration: MediaTime,
        keyframe: bool,
        completed: &mut Vec<DecodedFrame>,
    ) -> Status {
        if let Some(failed) = self.failed() {
            return Err(failed);
        }
        if self.finished || self.eos {
            return Err(self.fail("MPP 解码器已经结束"));
        }
        if !presentation_time.valid() || access_unit.is_empty() {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "MPP 提交需要有效的 PTS 与非空数据",
            ));
        }

        // MPP 收 Annex-B。参数集在**第一帧与每个同步帧**前重发：中途丢失参数集的流在
        // 随机访问时无法独立解码，而解码器不会因此报错，只会给出错误的画面。
        let mut bytes = Vec::with_capacity(access_unit.len() + 64);
        let append_nal = |bytes: &mut Vec<u8>, nal: &[u8]| {
            bytes.extend_from_slice(&[0, 0, 0, 1]);
            bytes.extend_from_slice(nal);
        };
        // 同步帧由**调用方**告知，不从码流推导。推导出来的结果多半一样，但"哪一帧需要
        // 重发参数集"是容器的语义，解码器改写它就等于悄悄换了一条策略。
        if self.next_id == 1 || keyframe {
            let sets = &self.config.parameter_sets;
            append_nal(&mut bytes, &sets.vps);
            append_nal(&mut bytes, &sets.sps);
            append_nal(&mut bytes, &sets.pps);
        }
        let mut rest = access_unit;
        while !rest.is_empty() {
            let Some((prefix, body)) = rest.split_first_chunk::<4>() else {
                return Err(self.fail("HEVC 的 NAL 长度字段被截断"));
            };
            let length = u32::from_be_bytes(*prefix) as usize;
            if length < 2 || length > body.len() {
                return Err(self.fail("HEVC 的 NAL 长度非法"));
            }
            let (nal, tail) = body.split_at(length);
            append_nal(&mut bytes, nal);
            rest = tail;
        }

        if self.next_id == i64::MAX {
            return Err(self.fail("MPP 的帧标识用尽"));
        }
        let id = self.next_id;
        self.next_id += 1;
        self.pending.insert(
            id,
            Timing {
                presentation_time,
                duration,
            },
        );
        self.send(&mut bytes, id, false, completed)
    }

    pub(super) fn finish(&mut self, completed: &mut Vec<DecodedFrame>) -> Status {
        if let Some(failed) = self.failed() {
            return Err(failed);
        }
        if self.finished {
            return Ok(());
        }
        self.send(&mut [], 0, true, completed)?;
        let deadline = Instant::now() + SUBMIT_TIMEOUT;
        while !self.eos {
            let received = self.receive(completed)?;
            if Instant::now() >= deadline {
                return Err(self.fail("MPP 等待 EOS 超时"));
            }
            if !received {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        // 少一帧意味着码流或解码器出了问题。静默少一帧会让后续时间戳整体错位。
        if !self.pending.is_empty() {
            return Err(self.fail("MPP 到达 EOS 时仍有未产出的帧"));
        }
        self.finished = true;
        Ok(())
    }
}

/// 把整帧紧凑 10 bit 解成 P010。`bytes` 至少 `stride * vertical_stride * 3 / 2` 字节，
/// 已由调用方确认。
fn unpack_host(
    bytes: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    vertical_stride: usize,
) -> Result<HostP010Frame> {
    let columns = width as usize;
    let mut host = HostP010Frame {
        width,
        height,
        luma: vec![0; columns * height as usize],
        chroma: vec![0; columns * (height / 2) as usize],
    };
    let truncated = || io_error("MPP 输出缓冲被截断");
    for (y, row) in host.luma.chunks_exact_mut(columns).enumerate() {
        let source = bytes.get(y * stride..).ok_or_else(truncated)?;
        unpack_mpp_10bit_row(source, row, columns)?;
    }
    let chroma_base = stride * vertical_stride;
    for (y, row) in host.chroma.chunks_exact_mut(columns).enumerate() {
        let source = bytes
            .get(chroma_base + y * stride..)
            .ok_or_else(truncated)?;
        unpack_mpp_10bit_row(source, row, columns)?;
    }
    Ok(host)
}
