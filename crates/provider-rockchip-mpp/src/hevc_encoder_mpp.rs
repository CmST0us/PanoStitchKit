// SPDX-License-Identifier: LicenseRef-Proprietary

//! 链接 `librockchip_mpp` 的编码器实现。

use core::cmp::Ordering;
use core::ffi::{CStr, c_void};

use pano_container_hevc::ParameterSets;
use pano_container_hevc::{
    NAL_PPS, NAL_SPS, NAL_VPS, build_configuration_from_parameter_sets, build_configuration_record,
    build_length_prefixed_access_unit, is_irap_nal_type, nal_unit_type, split_annex_b_nal_units,
};
use pano_core::{Error, ErrorCode, MediaTime, Result, domain};
use pano_sys_rockchip::mpp;

use super::{EncodeInput, EncodedAccessUnit, EncoderInput, HevcEncoderConfig};
use crate::mpp_handle::{
    Context, EncoderConfig, Frame, FrameSetup, Group, OK, OwnedBuffer, Packet, checked,
};

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

fn io_error(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::IoError, message)
}

pub(super) fn mpp_encoder_available() -> bool {
    // 库在不在与设备能不能用是两件事，只有问它才知道。创建一个编码上下文再销毁是最轻
    // 的问法——它不碰任何配置，所以不会因为参数不合法而误报不可用。
    let Some(context) = Context::create() else {
        return false;
    };
    context.init(
        mpp::MppCtxType::MPP_CTX_ENC,
        mpp::MppCodingType::MPP_VIDEO_CodingHEVC,
    ) == OK
}

/// 链接了 MPP 的编码器状态。
///
/// 字段顺序就是析构顺序：先销毁 context，再释放配置对象、输入与输出缓冲，最后归还
/// buffer group——与 C++ 的析构函数一致。
pub(super) struct Encoder {
    context: Context,
    _settings: EncoderConfig,
    input: Option<OwnedBuffer>,
    output: OwnedBuffer,
    _group: Group,
    config: HevcEncoderConfig,
    done: bool,
    failure: Option<Error>,
    previous: Option<MediaTime>,
    next_identifier: i64,
    row_stride: u32,
    storage_height: u32,
    format: mpp::MppFrameFormat::Type,
    parameters: ParameterSets,
    configuration: Vec<u8>,
}

// SAFETY: Encoder 独占它的 MPP context、配置对象、缓冲与 buffer group；MPP 的对象不
// 绑定创建线程，所有访问都经过 &mut self 串行发生，因此整体移交给另一个线程是安全的。
unsafe impl Send for Encoder {}

/// 两个时间是否严格递增。**用契约层的 `compare`**，不要自己算——跨时标的比较 legacy
/// 那边是手写的，而手写一次就多一处可以错的地方。
fn strictly_after(later: MediaTime, earlier: MediaTime) -> Result<bool> {
    Ok(later.compare(earlier)? == Ordering::Greater)
}

impl Encoder {
    pub(super) fn create(config: &HevcEncoderConfig) -> Result<Self> {
        let rgba = config.input == EncoderInput::NativeRgba8;
        let ten_bit = config.input == EncoderInput::HostP010;
        // 64 字节行跨度、16 行存储高度——这是 MPP 的要求，也是 DMA-BUF 调用方必须按之
        // 分配的那两个数（`required_row_stride` / `required_storage_height`）。
        //
        // 每样本的字节数按输入档次算：RGBA8 四字节、P010 两字节、NV12 一字节。
        let sample_bytes: u32 = if rgba {
            4
        } else if ten_bit {
            2
        } else {
            1
        };
        let row_stride = (config.width * sample_bytes + 63) & !63;
        let storage_height = (config.height + 15) & !15;
        // MPP 的 RGBA8888 按内存里 R,G,B,A 的字节序解释。**不要**换成别的图形 API 里
        // 那个小端 ABGR 的名字：两者数值不同，而换错了不报错，只是颜色错。
        let format = if rgba {
            mpp::MppFrameFormat::MPP_FMT_RGBA8888
        } else if ten_bit {
            mpp::MppFrameFormat::MPP_FMT_YUV420SP_10BIT
        } else {
            mpp::MppFrameFormat::MPP_FMT_YUV420SP
        };

        let context = Context::create().ok_or_else(|| io_error("create: MPP 创建失败"))?;
        checked(
            context.init(
                mpp::MppCtxType::MPP_CTX_ENC,
                mpp::MppCodingType::MPP_VIDEO_CodingHEVC,
            ),
            "init",
        )?;
        let mut timeout: mpp::MppPollType::Type = 2000;
        // SAFETY: MPP_SET_INPUT_TIMEOUT 的参数是一个 MppPollType，指向本地变量。
        let result = unsafe {
            context.control(
                mpp::MpiCmd::MPP_SET_INPUT_TIMEOUT,
                (&raw mut timeout).cast::<c_void>(),
            )
        };
        checked(result, "input timeout")?;
        // SAFETY: MPP_SET_OUTPUT_TIMEOUT 的参数是一个 MppPollType，指向本地变量。
        let result = unsafe {
            context.control(
                mpp::MpiCmd::MPP_SET_OUTPUT_TIMEOUT,
                (&raw mut timeout).cast::<c_void>(),
            )
        };
        checked(result, "output timeout")?;
        let settings = EncoderConfig::init().ok_or_else(|| io_error("config init: MPP 失败"))?;
        // SAFETY: MPP_ENC_GET_CFG 的参数是一个由 mpp_enc_cfg_init 创建的配置对象。
        let result = unsafe { context.control(mpp::MpiCmd::MPP_ENC_GET_CFG, settings.as_param()) };
        checked(result, "get config")?;
        let set =
            |key: &CStr, value: i32| checked(settings.set(key, value), &key.to_string_lossy());
        set(c"prep:width", config.width as i32)?;
        set(c"prep:height", config.height as i32)?;
        set(c"prep:hor_stride", row_stride as i32)?;
        set(c"prep:ver_stride", storage_height as i32)?;
        set(c"prep:format", format as i32)?;
        // limited range BT.709——**显式写出来**。让它保持默认会让下游的转换各自猜，而
        // 猜错不报错。
        set(
            c"prep:range",
            mpp::MppFrameColorRange::MPP_FRAME_RANGE_MPEG as i32,
        )?;
        set(
            c"prep:colorprim",
            mpp::MppFrameColorPrimaries::MPP_FRAME_PRI_BT709 as i32,
        )?;
        set(
            c"prep:colortrc",
            mpp::MppFrameColorTransferCharacteristic::MPP_FRAME_TRC_BT709 as i32,
        )?;
        set(
            c"prep:colorspace",
            mpp::MppFrameColorSpace::MPP_FRAME_SPC_BT709 as i32,
        )?;
        // 固定 QP：导出要的是可复现的输出，而 ABR 的码率决策依赖运行时间。
        set(
            c"rc:mode",
            mpp::MppEncRcMode_e::MPP_ENC_RC_MODE_FIXQP as i32,
        )?;
        set(c"rc:fps_in_num", config.frame_rate_numerator as i32)?;
        set(c"rc:fps_in_denom", config.frame_rate_denominator as i32)?;
        set(c"rc:fps_out_num", config.frame_rate_numerator as i32)?;
        set(c"rc:fps_out_denom", config.frame_rate_denominator as i32)?;
        set(c"rc:gop", config.keyframe_interval as i32)?;
        set(c"rc:qp_init", config.quantizer as i32)?;
        // h265:profile：1 = Main、2 = Main10。**配了不等于给了**，所以下面还要核对 MPP
        // 实际产出的档次。
        set(c"h265:profile", if ten_bit { 2 } else { 1 })?;
        // SAFETY: MPP_ENC_SET_CFG 的参数是同一个配置对象。
        let result = unsafe { context.control(mpp::MpiCmd::MPP_ENC_SET_CFG, settings.as_param()) };
        checked(result, "set config")?;

        let mut header = vec![0u8; 65536];
        // SAFETY: header 有 header.len() 个可写字节，并且比这个 packet 活得久（packet
        // 在本作用域结束前释放）。
        let header_packet = unsafe { Packet::wrap(header.as_mut_ptr(), header.len()) }
            .ok_or_else(|| io_error("header packet: MPP 失败"))?;
        header_packet.set_length(0);
        // SAFETY: MPP_ENC_GET_HDR_SYNC 的参数是一个指向可写数据区的 packet。
        let result =
            unsafe { context.control(mpp::MpiCmd::MPP_ENC_GET_HDR_SYNC, header_packet.as_param()) };
        checked(result, "header")?;
        let mut parameters = ParameterSets::default();
        for nal in split_annex_b_nal_units(header_packet.bytes().unwrap_or_default()) {
            match nal_unit_type(&nal) {
                NAL_VPS => parameters.vps = nal,
                NAL_SPS => parameters.sps = nal,
                NAL_PPS => parameters.pps = nal,
                _ => {}
            }
        }
        drop(header_packet);
        parameters.nal_length_size = 4;
        let record = build_configuration_from_parameter_sets(
            &parameters.vps,
            &parameters.sps,
            &parameters.pps,
        )?;
        // **核对 MPP 实际产出的档次。** 配了 Main10 不等于它给的是 Main10：位深或色度
        // 格式不符时如实失败，而不是让封装器隐式收下这些样本。
        let wanted_profile = if ten_bit { 2 } else { 1 };
        let wanted_depth = if ten_bit { 2 } else { 0 };
        if record.profile_idc != wanted_profile
            || record.chroma_format_idc != 1
            || record.bit_depth_luma_minus8 != wanted_depth
            || record.bit_depth_chroma_minus8 != wanted_depth
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::Unsupported,
                if ten_bit {
                    "MPP 没有产出 HEVC Main10 4:2:0"
                } else {
                    "MPP 没有产出 HEVC Main 8 bit 4:2:0"
                },
            )
            .with("profileIdc", record.profile_idc)
            .with("bitDepth", u32::from(record.bit_depth_luma_minus8) + 8));
        }
        let configuration = build_configuration_record(&record)?;

        let group = Group::internal(
            mpp::MppBufferType::MPP_BUFFER_TYPE_DRM | mpp::MPP_BUFFER_FLAGS_CACHABLE,
        )
        .ok_or_else(|| io_error("buffer group: MPP 失败"))?;
        // 输出缓冲沿用遗留实现的大小（按 64 对齐的宽度算的 4:2:0 再加 64 KiB）。
        let aligned_frame = ((config.width + 63) & !63) as usize * storage_height as usize * 3 / 2;
        // 输入缓冲按**实际的行跨度**算：P010 一行是两倍宽度，按宽度算会让拷贝越过缓冲
        // 尾部。NV12 时两者相等。
        let input_size = row_stride as usize * storage_height as usize * 3 / 2;
        // native 输入不需要自有的输入缓冲——那一路导入调用方的 fd。
        let input = if config.input.is_native() {
            None
        } else {
            Some(
                group
                    .get(input_size)
                    .ok_or_else(|| io_error("input buffer: MPP 失败"))?,
            )
        };
        let output = group
            .get(aligned_frame + 65536)
            .ok_or_else(|| io_error("output buffer: MPP 失败"))?;
        Ok(Self {
            context,
            _settings: settings,
            input,
            output,
            _group: group,
            config: *config,
            done: false,
            failure: None,
            previous: None,
            next_identifier: 1,
            row_stride,
            storage_height,
            format,
            parameters,
            configuration,
        })
    }

    pub(super) fn config(&self) -> &HevcEncoderConfig {
        &self.config
    }

    pub(super) fn row_stride(&self) -> u32 {
        self.row_stride
    }

    pub(super) fn storage_height(&self) -> u32 {
        self.storage_height
    }

    pub(super) fn done(&self) -> bool {
        self.done
    }

    pub(super) fn encode(
        &mut self,
        input: &EncodeInput<'_>,
        presentation_time: MediaTime,
        duration: MediaTime,
        last: bool,
    ) -> Result<EncodedAccessUnit> {
        if let Some(failure) = &self.failure {
            return Err(failure.clone());
        }
        if self.done {
            return Err(invalid("编码器已经提交过 EOS"));
        }
        if !presentation_time.valid() || !duration.valid() || duration.value() <= 0 {
            return Err(invalid("呈现时间与时长必须有效且时长为正"));
        }
        if let Some(previous) = self.previous {
            if !strictly_after(presentation_time, previous)? {
                return Err(invalid("编码器的呈现时间必须严格递增"));
            }
        }
        match self.encode_device(input, presentation_time, duration, last) {
            Ok(unit) => Ok(unit),
            Err(error) => {
                self.failure = Some(error.clone());
                Err(error)
            }
        }
    }

    /// 把主机帧拷进自有的输入缓冲。padding 先填成合法的黑。
    fn upload(&self, buffer: &OwnedBuffer, input: &EncodeInput<'_>) -> Result<()> {
        let view = buffer.view();
        let bytes = view.ptr();
        if bytes.is_null() {
            return Err(io_error("输入缓冲映射失败"));
        }
        let size = view.size();
        let luma = self.row_stride as usize * self.storage_height as usize;
        if size < luma + luma / 2 {
            return Err(io_error("输入缓冲比一帧小"));
        }
        checked(view.sync_begin(false), "input sync begin")?;
        // SAFETY: bytes 是这块 MPP 缓冲的 CPU 映射，大小为 size 字节；缓冲由本编码器
        // 独占，写同步已开始，期间设备不读；切片在本函数返回前就不再使用。
        let target = unsafe { core::slice::from_raw_parts_mut(bytes, size) };
        let (luma_plane, chroma_plane) = target.split_at_mut(luma);
        let stride = self.row_stride as usize;
        match input {
            EncodeInput::P010(frame) => {
                // **10 bit 的合法黑不是 memset 能写的**：limited range 的黑是 64（10 bit
                // 码值），P010 把它放在 u16 的高位，也就是 64 << 6 = 0x1000；色度中性是
                // 512 << 6 = 0x8000。用 memset 写 16/128 会得到两个毫无意义的 16 位值，
                // 而 padding 区的内容会随帧变、白占码率。
                fill_words(luma_plane, 64 << 6);
                fill_words(
                    chroma_plane.get_mut(..luma / 2).unwrap_or_default(),
                    512 << 6,
                );
                let width = frame.width as usize;
                copy_words(
                    luma_plane,
                    stride,
                    frame.luma,
                    frame.luma_row_stride_bytes / 2,
                    width,
                    frame.height as usize,
                );
                copy_words(
                    chroma_plane,
                    stride,
                    frame.chroma,
                    frame.chroma_row_stride_bytes / 2,
                    width,
                    frame.height as usize / 2,
                );
            }
            EncodeInput::Nv12(frame) => {
                // 先把整块填成合法的黑（Y=16、UV=128），再拷有效区。padding 里留着上一帧
                // 的字节会让编码器在对齐区域上浪费码率，而且那块内容会随帧变。
                luma_plane.fill(16);
                chroma_plane
                    .get_mut(..luma / 2)
                    .unwrap_or_default()
                    .fill(128);
                let width = frame.width as usize;
                copy_bytes(
                    luma_plane,
                    stride,
                    frame.luma,
                    frame.luma_row_stride,
                    width,
                    frame.height as usize,
                );
                copy_bytes(
                    chroma_plane,
                    stride,
                    frame.chroma,
                    frame.chroma_row_stride,
                    width,
                    frame.height as usize / 2,
                );
            }
            EncodeInput::Native(_) => {}
        }
        checked(view.sync_end(false), "input sync end")
    }

    fn encode_device(
        &mut self,
        input: &EncodeInput<'_>,
        presentation_time: MediaTime,
        duration: MediaTime,
        last: bool,
    ) -> Result<EncodedAccessUnit> {
        if self.next_identifier == i64::MAX {
            return Err(io_error("帧标识用尽"));
        }
        let imported;
        let source = if let EncodeInput::Native(image) = input {
            let mut info = mpp::MppBufferInfo {
                type_: mpp::MppBufferType::MPP_BUFFER_TYPE_DRM,
                fd: image.fd,
                size: image.size_bytes,
                ..mpp::MppBufferInfo::default()
            };
            imported =
                OwnedBuffer::import(&mut info).ok_or_else(|| io_error("DMA-BUF 导入: MPP 失败"))?;
            &imported
        } else {
            let Some(own) = &self.input else {
                return Err(io_error("输入缓冲映射失败"));
            };
            self.upload(own, input)?;
            own
        };

        let mut frame = Frame::init().ok_or_else(|| io_error("frame init: MPP 失败"))?;
        // **喂给 MPP 的 pts 是一个序号**，不是媒体时间：它只用来核对取回来的那个 packet
        // 属于刚提交的那一帧。真正的时间戳由我们自己带下去。
        frame.configure(&FrameSetup {
            width: self.config.width,
            height: self.config.height,
            hor_stride: self.row_stride,
            ver_stride: self.storage_height,
            format: self.format,
            pts: self.next_identifier,
            eos: last,
            buffer: source.view(),
        });
        let mut packet =
            Packet::with_buffer(&self.output).ok_or_else(|| io_error("packet init: MPP 失败"))?;
        packet.set_length(0);
        checked(frame.attach_output_packet(&packet), "packet meta")?;
        checked(self.context.encode_put_frame(&frame), "put frame")?;
        frame.release();
        checked(self.context.encode_get_packet(&mut packet), "get packet")?;
        if packet.is_null() || packet.length() == 0 || (packet.is_partition() && !packet.is_eoi()) {
            return Err(io_error("MPP 没有交出一个完整的 access unit"));
        }
        if packet.pts() != Some(self.next_identifier) || packet.eos() != last {
            return Err(io_error("MPP 交回的 packet 序号或 EOS 不符"));
        }

        let nals = split_annex_b_nal_units(packet.bytes().unwrap_or_default());
        drop(packet);
        let mut unit = EncodedAccessUnit::default();
        let mut has_slice = false;
        for nal in &nals {
            let kind = nal_unit_type(nal);
            has_slice = has_slice || kind <= 31;
            unit.keyframe = unit.keyframe || is_irap_nal_type(kind);
        }
        // 第一帧必须是同步帧，否则这条流无法独立解码——而那不会报错，只会让随机访问
        // 失败。
        if !has_slice || (self.next_identifier == 1 && !unit.keyframe) {
            return Err(io_error("MPP 没有给出视频片段或起始同步帧"));
        }
        unit.data = build_length_prefixed_access_unit(&nals)?;
        unit.presentation_time = presentation_time;
        unit.duration = duration;
        if unit.keyframe {
            unit.parameter_sets = Some(self.parameters.clone());
            unit.configuration = Some(self.configuration.clone());
        }
        self.previous = Some(presentation_time);
        self.next_identifier += 1;
        self.done = last;
        Ok(unit)
    }
}

/// 把一段字节按 `u16` 的本机字节序填满。
fn fill_words(bytes: &mut [u8], value: u16) {
    let word = value.to_ne_bytes();
    for pair in bytes.chunks_exact_mut(2) {
        pair.copy_from_slice(&word);
    }
}

/// 逐行拷贝 `u16` 样本进字节缓冲。尺寸已在入口处校验；越界的行直接跳过而不是 panic。
fn copy_words(
    target: &mut [u8],
    target_stride: usize,
    source: &[u16],
    source_stride: usize,
    width: usize,
    rows: usize,
) {
    for y in 0..rows {
        let from = source
            .get(y * source_stride..)
            .and_then(|row| row.get(..width));
        let to = target
            .get_mut(y * target_stride..)
            .and_then(|row| row.get_mut(..width * 2));
        if let (Some(from), Some(to)) = (from, to) {
            for (pair, sample) in to.chunks_exact_mut(2).zip(from) {
                pair.copy_from_slice(&sample.to_ne_bytes());
            }
        }
    }
}

/// 逐行拷贝字节。尺寸已在入口处校验；越界的行直接跳过而不是 panic。
fn copy_bytes(
    target: &mut [u8],
    target_stride: usize,
    source: &[u8],
    source_stride: usize,
    width: usize,
    rows: usize,
) {
    for y in 0..rows {
        let from = source
            .get(y * source_stride..)
            .and_then(|row| row.get(..width));
        let to = target
            .get_mut(y * target_stride..)
            .and_then(|row| row.get_mut(..width));
        if let (Some(from), Some(to)) = (from, to) {
            to.copy_from_slice(from);
        }
    }
}
