// SPDX-License-Identifier: LicenseRef-Proprietary

//! NVENC 编码器的驱动实现。
//!
//! 同步模式、无 B 帧：一次 `nvEncEncodePicture` 恰好产出一个 access unit，lock → 拷出
//! → unlock 在同一函数内闭合。输入/输出缓冲各建一个并复用——同步模式下驱动用完即还，
//! 不需要缓冲环。

use std::{collections::BTreeMap, sync::Arc};

use pano_container_hevc::{
    NAL_PPS, NAL_SPS, NAL_VPS, annex_b_nal_units, build_configuration_from_parameter_sets,
    build_configuration_record, build_length_prefixed_access_unit, is_irap_nal_type, nal_unit_type,
    split_annex_b_nal_units,
};
use pano_core::{Error, ErrorCode, MediaTime, Result, domain, profile::TimelineScope};
use pano_sys_nvidia as sys;

use super::{EncodeInput, EncodedAccessUnit, HevcEncoderConfig};
use crate::context::CudaContext;
use crate::cuda_api::{NvEncApi, check_nvenc};

/// 输出 bitstream 缓冲的大小。8K 一帧的 HEVC 最坏情形（全 I、低 QP）也远小于它。
const BITSTREAM_BUFFER_BYTES: u32 = 16 * 1024 * 1024;
/// 取 VPS/SPS/PPS 的缓冲。参数集总共几百字节，4 KiB 绰绰有余。
const SEQUENCE_PARAM_BYTES: u32 = 4096;

fn io_error(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::IoError, message)
}

fn unsupported(message: impl Into<String>) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::Unsupported, message)
}

fn invalid(message: &str) -> Error {
    Error::new(domain::PLATFORM, ErrorCode::InvalidArgument, message)
}

/// 问一个 caps。失败按 0 处理（调用方据此拒绝）。
fn query_caps(api: &NvEncApi, encoder: *mut core::ffi::c_void, caps: sys::NV_ENC_CAPS) -> i32 {
    let mut param = sys::NV_ENC_CAPS_PARAM {
        version: sys::NV_ENC_CAPS_PARAM_VER,
        capsToQuery: caps,
        ..Default::default()
    };
    let mut value: i32 = 0;
    let Some(get_caps) = api.functions.nvEncGetEncodeCaps else {
        return 0;
    };
    // SAFETY: encoder 是打开的会话；param 按版本填写；value 是本地变量。
    let status = unsafe {
        get_caps(
            encoder,
            sys::NV_ENC_CODEC_HEVC_GUID,
            &raw mut param,
            &raw mut value,
        )
    };
    if status == sys::NV_ENC_SUCCESS {
        value
    } else {
        0
    }
}

/// 打开会话并初始化的公共路径。probe 与 create 都走它，保证"量出来的"与"用得上的"
/// 是同一条配置路径。
fn open_session(
    context: &CudaContext,
    config: &HevcEncoderConfig,
) -> Result<(Arc<NvEncApi>, *mut core::ffi::c_void)> {
    let api = context.api().nvenc.clone().ok_or_else(|| {
        unsupported(
            context
                .api()
                .nvenc_error
                .clone()
                .unwrap_or_else(|| "没有 NVENC".to_owned()),
        )
    })?;
    let _guard = context.enter()?;
    let mut session = sys::NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS {
        version: sys::NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER,
        deviceType: sys::NV_ENC_DEVICE_TYPE_CUDA,
        device: context.raw().cast::<core::ffi::c_void>(),
        apiVersion: sys::NVENCAPI_VERSION,
        ..Default::default()
    };
    let mut encoder: *mut core::ffi::c_void = core::ptr::null_mut();
    let open = api
        .functions
        .nvEncOpenEncodeSessionEx
        .ok_or_else(|| unsupported("NVENC 缺少 nvEncOpenEncodeSessionEx"))?;
    // SAFETY: session 按版本填写；device 是有效的 CUDA 上下文；encoder 是本地槽。
    let status = unsafe { open(&raw mut session, &raw mut encoder) };
    // SAFETY: encoder 是本函数刚打开的会话句柄。
    unsafe { check_nvenc(&api, encoder, status, "NvEncOpenEncodeSessionEx") }?;

    let result = initialize_session(&api, encoder, config);
    if result.is_err() {
        if let Some(destroy) = api.functions.nvEncDestroyEncoder {
            // SAFETY: encoder 刚打开且尚未交给任何存活对象。
            let _ = unsafe { destroy(encoder) };
        }
        return result.map(|()| (api, encoder));
    }
    Ok((api, encoder))
}

fn initialize_session(
    api: &NvEncApi,
    encoder: *mut core::ffi::c_void,
    config: &HevcEncoderConfig,
) -> Result<()> {
    let max_width = query_caps(api, encoder, sys::NV_ENC_CAPS_WIDTH_MAX);
    let max_height = query_caps(api, encoder, sys::NV_ENC_CAPS_HEIGHT_MAX);
    if max_width <= 0
        || max_height <= 0
        || config.width > max_width as u32
        || config.height > max_height as u32
    {
        return Err(unsupported(format!(
            "NVENC 不支持 {}x{}（上限 {max_width}x{max_height}）",
            config.width, config.height
        )));
    }
    if config.ten_bit && query_caps(api, encoder, sys::NV_ENC_CAPS_SUPPORT_10BIT_ENCODE) == 0 {
        return Err(unsupported("这块 GPU 的 NVENC 不支持 10 bit 编码"));
    }

    let profile = if config.ten_bit {
        sys::NV_ENC_HEVC_PROFILE_MAIN10_GUID
    } else {
        sys::NV_ENC_HEVC_PROFILE_MAIN_GUID
    };
    let mut preset = sys::NV_ENC_PRESET_CONFIG {
        version: sys::NV_ENC_PRESET_CONFIG_VER,
        ..Default::default()
    };
    preset.presetCfg.version = sys::NV_ENC_CONFIG_VER;
    let get_preset = api
        .functions
        .nvEncGetEncodePresetConfigEx
        .ok_or_else(|| unsupported("NVENC 缺少 nvEncGetEncodePresetConfigEx"))?;
    // SAFETY: preset 按版本填写；GUID 常量来自头文件。
    let status = unsafe {
        get_preset(
            encoder,
            sys::NV_ENC_CODEC_HEVC_GUID,
            sys::NV_ENC_PRESET_P4_GUID,
            sys::NV_ENC_TUNING_INFO_HIGH_QUALITY,
            &raw mut preset,
        )
    };
    // SAFETY: encoder 是打开的会话句柄（或空），驱动只读它取错误文本。
    unsafe {
        check_nvenc(api, encoder, status, "NvEncGetEncodePresetConfigEx")?;
    }

    let mut encode_config = preset.presetCfg;
    encode_config.version = sys::NV_ENC_CONFIG_VER;
    encode_config.profileGUID = profile;
    encode_config.gopLength = config.keyframe_interval;
    // 无 B 帧：输出顺序与提交顺序一致，DTS == PTS。
    encode_config.frameIntervalP = 1;
    encode_config.rcParams.version = sys::NV_ENC_RC_PARAMS_VER;
    encode_config.rcParams.rateControlMode = sys::NV_ENC_PARAMS_RC_CBR;
    encode_config.rcParams.averageBitRate = config.average_bitrate;
    encode_config.rcParams.maxBitRate = config.average_bitrate;
    // VBV 取一秒：导出场景不需要更紧的缓冲约束。
    let fps = (u64::from(config.frame_rate_numerator)
        / u64::from(config.frame_rate_denominator).max(1))
    .max(1);
    let vbv = (u64::from(config.average_bitrate) / fps).min(u64::from(u32::MAX)) as u32;
    encode_config.rcParams.vbvBufferSize = vbv;
    encode_config.rcParams.vbvInitialDelay = vbv;
    encode_config.rcParams.multiPass = sys::NV_ENC_MULTI_PASS_DISABLED;
    // SAFETY: hevcConfig 是 union 的活跃成员：preset 查询按 HEVC codec GUID 填写了
    // 整个 union，读改这个成员与 C 侧的用法一致。
    unsafe {
        let hevc = &mut encode_config.encodeCodecConfig.hevcConfig;
        hevc.set_chromaFormatIDC(1);
        let (primaries, transfer, matrix) = config.color.h273();
        let vui = &mut hevc.hevcVUIParameters;
        vui.videoSignalTypePresentFlag = 1;
        vui.videoFormat = 5;
        vui.videoFullRangeFlag = u32::from(config.color.range == pano_contracts::ColorRange::Full);
        vui.colourDescriptionPresentFlag = 1;
        vui.colourPrimaries = primaries.into();
        vui.transferCharacteristics = transfer.into();
        vui.colourMatrix = matrix.into();
        // API 13 起位深是显式字段（旧版的 pixelBitDepthMinus8 位域已移除）：不写它
        // 驱动按 8 bit 会话初始化，10 bit 输入缓冲一律拒绝。
        let depth = if config.ten_bit {
            sys::NV_ENC_BIT_DEPTH_10
        } else {
            sys::NV_ENC_BIT_DEPTH_8
        };
        hevc.inputBitDepth = depth;
        hevc.outputBitDepth = depth;
    }
    // SAFETY: hevcConfig 是 union 的活跃成员：preset 查询按 HEVC codec GUID 填写了
    // 整个 union，读改这个成员与 C 侧的用法一致。
    unsafe {
        let hevc = &mut encode_config.encodeCodecConfig.hevcConfig;
        hevc.idrPeriod = config.keyframe_interval;
        // 参数集随每个 IDR 重复：随机访问与 hvcC 提取都依赖它。
        hevc.set_repeatSPSPPS(1);
    }

    let mut init = sys::NV_ENC_INITIALIZE_PARAMS {
        version: sys::NV_ENC_INITIALIZE_PARAMS_VER,
        encodeGUID: sys::NV_ENC_CODEC_HEVC_GUID,
        presetGUID: sys::NV_ENC_PRESET_P4_GUID,
        encodeWidth: config.width,
        encodeHeight: config.height,
        darWidth: config.width,
        darHeight: config.height,
        frameRateNum: config.frame_rate_numerator,
        frameRateDen: config.frame_rate_denominator,
        enableEncodeAsync: 0,
        enablePTD: 1,
        encodeConfig: &raw mut encode_config,
        tuningInfo: sys::NV_ENC_TUNING_INFO_HIGH_QUALITY,
        // 位深由输入缓冲格式决定：只选 Main10 profile GUID 时驱动仍按 8 bit 初始化
        // （Turing 实测），必须在这里显式声明 P010。
        bufferFormat: if config.ten_bit {
            sys::NV_ENC_BUFFER_FORMAT_YUV420_10BIT
        } else {
            sys::NV_ENC_BUFFER_FORMAT_NV12
        },
        ..Default::default()
    };
    let initialize = api
        .functions
        .nvEncInitializeEncoder
        .ok_or_else(|| unsupported("NVENC 缺少 nvEncInitializeEncoder"))?;
    // SAFETY: init 与 encode_config 按版本填写且在本函数内存活。
    let status = unsafe { initialize(encoder, &raw mut init) };
    // SAFETY: encoder 是打开的会话句柄（或空），驱动只读它取错误文本。
    unsafe {
        check_nvenc(api, encoder, status, "NvEncInitializeEncoder")?;
    }

    // 档次核对推迟到第一个同步帧：部分驱动在初始化后、首帧前交出的 SPS 仍是旧的
    // 8 bit 模板（Turing 实测），首帧的参数集才是会话真正使用的。
    Ok(())
}

/// 从驱动取 VPS/SPS/PPS（Annex-B），拆成不带起始码的参数集。
fn sequence_parameter_sets(
    api: &NvEncApi,
    encoder: *mut core::ffi::c_void,
) -> Result<pano_container_hevc::ParameterSets> {
    let mut buffer = vec![0_u8; SEQUENCE_PARAM_BYTES as usize];
    let mut size: u32 = 0;
    let mut payload = sys::NV_ENC_SEQUENCE_PARAM_PAYLOAD {
        version: sys::NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER,
        inBufferSize: SEQUENCE_PARAM_BYTES,
        spsppsBuffer: buffer.as_mut_ptr().cast::<core::ffi::c_void>(),
        outSPSPPSPayloadSize: &raw mut size,
        ..Default::default()
    };
    let get_params = api
        .functions
        .nvEncGetSequenceParams
        .ok_or_else(|| unsupported("NVENC 缺少 nvEncGetSequenceParams"))?;
    // SAFETY: payload 按版本填写；buffer 恰有 inBufferSize 字节且在本函数内存活。
    let status = unsafe { get_params(encoder, &raw mut payload) };
    // SAFETY: encoder 是打开的会话句柄（或空），驱动只读它取错误文本。
    unsafe {
        check_nvenc(api, encoder, status, "NvEncGetSequenceParams")?;
    }
    let Some(bytes) = buffer.get(..size as usize) else {
        return Err(io_error("NVENC 返回的参数集长度超出缓冲"));
    };
    let mut sets = pano_container_hevc::ParameterSets {
        nal_length_size: 4,
        ..Default::default()
    };
    for nal in split_annex_b_nal_units(bytes) {
        match nal_unit_type(&nal) {
            NAL_VPS => sets.vps = nal,
            NAL_SPS => sets.sps = nal,
            NAL_PPS => sets.pps = nal,
            _ => {}
        }
    }
    if sets.vps.is_empty() || sets.sps.is_empty() || sets.pps.is_empty() {
        return Err(io_error("NVENC 的参数集不完整"));
    }
    Ok(sets)
}

/// 探测：按给定配置真的开一路会话再销毁。
pub(super) fn probe(config: &HevcEncoderConfig) -> bool {
    let Ok(context) = CudaContext::initialize(0) else {
        return false;
    };
    let Ok((api, encoder)) = open_session(&context, config) else {
        return false;
    };
    if let Some(destroy) = api.functions.nvEncDestroyEncoder {
        // SAFETY: encoder 刚打开且只销毁一次。
        let _ = unsafe { destroy(encoder) };
    }
    true
}

/// 一次提交的登记。同步模式下恰有一条在途。
#[derive(Clone, Copy)]
struct InFlight {
    presentation_time: MediaTime,
    duration: MediaTime,
    timestamp: u64,
}

struct RegisteredInput {
    handle: sys::NV_ENC_REGISTERED_PTR,
    // The allocation may be reused between frames, but cannot be freed while registered.
    _storage: Arc<crate::CudaResourcePool>,
}

/// NVENC 编码器状态。
///
/// 字段顺序就是析构顺序：先销毁编码器会话，再释放输入/输出缓冲——缓冲属于会话。
pub(super) struct Encoder {
    context: Arc<CudaContext>,
    api: Arc<NvEncApi>,
    /// NVENC 会话句柄。名字不带结构体前缀以免与类型混淆。
    session: *mut core::ffi::c_void,
    input: sys::NV_ENC_INPUT_PTR,
    output: sys::NV_ENC_OUTPUT_PTR,
    input_pitch: u32,
    io_stream: Option<Box<sys::CUstream>>,
    registrations: BTreeMap<(sys::CUdeviceptr, u32), RegisteredInput>,
    config: HevcEncoderConfig,
    parameter_sets: pano_container_hevc::ParameterSets,
    configuration: Vec<u8>,
    in_flight: Option<InFlight>,
    next_timestamp: u64,
    last_timestamp: Option<u64>,
    eos: bool,
    failure: Option<String>,
    /// 首个同步帧上核对过档次。
    profile_verified: bool,
}

// SAFETY: 会话与缓冲句柄不绑定创建线程；所有访问经 &mut self 串行发生，CUDA 上下文由
// enter() 按线程绑定，整体移交给另一个线程是安全的。
unsafe impl Send for Encoder {}

impl Encoder {
    pub(super) fn create(context: Arc<CudaContext>, config: &HevcEncoderConfig) -> Result<Self> {
        let (api, encoder) = open_session(&context, config)?;
        let resources = (|| {
            let parameter_sets = sequence_parameter_sets(&api, encoder)?;
            let record = build_configuration_from_parameter_sets(
                &parameter_sets.vps,
                &parameter_sets.sps,
                &parameter_sets.pps,
            )?;
            let configuration = build_configuration_record(&record)?;
            let output = Self::create_output(&context, &api, encoder)?;
            Ok((parameter_sets, configuration, output))
        })();
        let (parameter_sets, configuration, output) = match resources {
            Ok(resources) => resources,
            Err(error) => {
                if let Some(destroy) = api.functions.nvEncDestroyEncoder {
                    // SAFETY: no buffers or commands remain after a failed initialization.
                    let _ = unsafe { destroy(encoder) };
                }
                return Err(error);
            }
        };
        Ok(Self {
            context,
            api,
            session: encoder,
            input: core::ptr::null_mut(),
            output,
            input_pitch: 0,
            io_stream: None,
            registrations: BTreeMap::new(),
            config: *config,
            parameter_sets,
            configuration,
            in_flight: None,
            next_timestamp: 1,
            last_timestamp: None,
            eos: false,
            failure: None,
            profile_verified: false,
        })
    }

    /// Put producer waits and NVENC preprocessing on one nonblocking stream.
    pub(super) fn device_input_stream(&mut self) -> Result<sys::CUstream> {
        if let Some(stream) = &self.io_stream {
            return Ok(**stream);
        }
        let mut stream = Box::new(core::ptr::null_mut());
        if let Some(set) = self.api.functions.nvEncSetIOCudaStreams {
            let _guard = self.context.enter()?;
            *stream = self.context.create_stream()?;
            // NV_ENC_CUSTREAM_PTR is the address of a CUstream handle. Keep that address
            // stable until the session is destroyed, as well as keeping the stream alive.
            let handle = core::ptr::from_mut(stream.as_mut()).cast();
            // SAFETY: the session and the stream belong to the same retained CUDA context.
            let status = unsafe { set(self.session, handle, handle) };
            if status != sys::NV_ENC_SUCCESS {
                self.context.destroy_stream(*stream);
                *stream = core::ptr::null_mut();
                // Drivers without custom I/O streams document the legacy stream as their default.
                if status != sys::NV_ENC_ERR_UNSUPPORTED_PARAM
                    && status != sys::NV_ENC_ERR_UNIMPLEMENTED
                {
                    // SAFETY: session is live for the driver's extended error query.
                    unsafe {
                        check_nvenc(&self.api, self.session, status, "NvEncSetIOCudaStreams")?;
                    }
                }
            }
        }
        let handle = *stream;
        self.io_stream = Some(stream);
        Ok(handle)
    }

    fn create_output(
        context: &CudaContext,
        api: &NvEncApi,
        encoder: *mut core::ffi::c_void,
    ) -> Result<sys::NV_ENC_OUTPUT_PTR> {
        let _guard = context.enter()?;
        let mut create_output = sys::NV_ENC_CREATE_BITSTREAM_BUFFER {
            version: sys::NV_ENC_CREATE_BITSTREAM_BUFFER_VER,
            size: BITSTREAM_BUFFER_BYTES,
            ..Default::default()
        };
        let create_bs = api
            .functions
            .nvEncCreateBitstreamBuffer
            .ok_or_else(|| unsupported("NVENC 缺少 nvEncCreateBitstreamBuffer"))?;
        // SAFETY: create_output 按版本填写。
        let status = unsafe { create_bs(encoder, &raw mut create_output) };
        // SAFETY: encoder 是打开的会话句柄。
        unsafe {
            check_nvenc(api, encoder, status, "NvEncCreateBitstreamBuffer")?;
        }
        Ok(create_output.bitstreamBuffer)
    }

    /// Host inputs need an NVENC staging surface. CUDA inputs already supply registered storage.
    fn ensure_host_input(&mut self) -> Result<()> {
        if !self.input.is_null() {
            return Ok(());
        }
        let format = if self.config.ten_bit {
            sys::NV_ENC_BUFFER_FORMAT_YUV420_10BIT
        } else {
            sys::NV_ENC_BUFFER_FORMAT_NV12
        };
        let mut create_input = sys::NV_ENC_CREATE_INPUT_BUFFER {
            version: sys::NV_ENC_CREATE_INPUT_BUFFER_VER,
            width: self.config.width,
            height: self.config.height,
            bufferFmt: format,
            ..Default::default()
        };
        let create = self
            .api
            .functions
            .nvEncCreateInputBuffer
            .ok_or_else(|| unsupported("NVENC 缺少 nvEncCreateInputBuffer"))?;
        // SAFETY: create_input 按版本填写。
        let status = unsafe { create(self.session, &raw mut create_input) };
        // SAFETY: encoder 是打开的会话句柄（或空），驱动只读它取错误文本。
        unsafe {
            check_nvenc(&self.api, self.session, status, "NvEncCreateInputBuffer")?;
        }

        self.input = create_input.inputBuffer;
        Ok(())
    }

    pub(super) fn config(&self) -> &HevcEncoderConfig {
        &self.config
    }

    pub(super) fn done(&self) -> bool {
        self.eos
    }

    fn failed(&self) -> Option<Error> {
        self.failure.clone().map(io_error)
    }

    /// 把一帧主机平面写进编码器的输入缓冲。
    fn fill_input(&mut self, frame: &EncodeInput<'_>) -> Result<()> {
        self.ensure_host_input()?;
        let mut lock = sys::NV_ENC_LOCK_INPUT_BUFFER {
            version: sys::NV_ENC_LOCK_INPUT_BUFFER_VER,
            inputBuffer: self.input,
            ..Default::default()
        };
        let lock_input = self
            .api
            .functions
            .nvEncLockInputBuffer
            .ok_or_else(|| unsupported("NVENC 缺少 nvEncLockInputBuffer"))?;
        // SAFETY: lock 按版本填写，input 有效且此刻没有在途编码使用它（同步模式）。
        let status = unsafe { lock_input(self.session, &raw mut lock) };
        // SAFETY: encoder 是打开的会话句柄（或空），驱动只读它取错误文本。
        unsafe {
            check_nvenc(&self.api, self.session, status, "NvEncLockInputBuffer")?;
        }
        self.input_pitch = lock.pitch;
        let result = self.copy_into_locked(&lock, frame);
        let unlock_input = self
            .api
            .functions
            .nvEncUnlockInputBuffer
            .ok_or_else(|| unsupported("NVENC 缺少 nvEncUnlockInputBuffer"))?;
        // SAFETY: input 已锁定且恰好解锁一次。
        let unlocked = unsafe { unlock_input(self.session, self.input) };
        result?;
        // SAFETY: encoder 是打开的会话句柄（或空），驱动只读它取错误文本。
        unsafe { check_nvenc(&self.api, self.session, unlocked, "NvEncUnlockInputBuffer") }
    }

    fn copy_into_locked(
        &self,
        lock: &sys::NV_ENC_LOCK_INPUT_BUFFER,
        frame: &EncodeInput<'_>,
    ) -> Result<()> {
        let pitch = lock.pitch as usize;
        let base = lock.bufferDataPtr.cast::<u8>();
        if base.is_null() || pitch < self.config.width as usize {
            return Err(io_error("NVENC 输入缓冲的映射非法"));
        }
        let height = self.config.height as usize;
        let width = self.config.width as usize;
        // 色度基址按驱动 pitch × 高度偏移；NVENC 的半平面布局色度紧跟亮度整面。
        let chroma_base = pitch * height;
        match frame {
            EncodeInput::Device(_) => Err(invalid("设备帧需要映射资源")),
            EncodeInput::Nv12(frame) => {
                copy_rows(
                    base,
                    pitch,
                    frame.luma,
                    frame.luma_row_stride,
                    width,
                    height,
                )?;
                copy_rows(
                    // SAFETY: chroma_base 在输入缓冲内（驱动按 width×height×3/2 以上
                    // 分配 NV12 面），色度行数减半。
                    unsafe { base.add(chroma_base) },
                    pitch,
                    frame.chroma,
                    frame.chroma_row_stride,
                    width,
                    height / 2,
                )
            }
            EncodeInput::P010(frame) => {
                copy_rows_16(
                    base,
                    pitch,
                    frame.luma,
                    frame.luma_row_stride_bytes,
                    width,
                    height,
                )?;
                copy_rows_16(
                    // SAFETY: 同上，P010 面按 width×height×3 字节以上分配。
                    unsafe { base.add(chroma_base) },
                    pitch,
                    frame.chroma,
                    frame.chroma_row_stride_bytes,
                    width,
                    height / 2,
                )
            }
        }
    }

    /// 锁定输出、拷出 Annex-B、解锁，并转换成协议要的 access unit。
    fn harvest(&mut self) -> Result<EncodedAccessUnit> {
        let flight = self
            .in_flight
            .take()
            .ok_or_else(|| io_error("没有在途的编码帧"))?;
        let mut lock = sys::NV_ENC_LOCK_BITSTREAM {
            version: sys::NV_ENC_LOCK_BITSTREAM_VER,
            outputBitstream: self.output,
            ..Default::default()
        };
        let lock_bs = self
            .api
            .functions
            .nvEncLockBitstream
            .ok_or_else(|| unsupported("NVENC 缺少 nvEncLockBitstream"))?;
        let mut waiting = TimelineScope::new("nvenc.lock_bitstream", flight.presentation_time, 0);
        // SAFETY: lock 按版本填写；output 上恰有一帧已提交的编码（同步模式）。
        let status = unsafe { lock_bs(self.session, &raw mut lock) };
        waiting.finish();
        // SAFETY: encoder 是打开的会话句柄（或空），驱动只读它取错误文本。
        unsafe {
            check_nvenc(&self.api, self.session, status, "NvEncLockBitstream")?;
        }
        if lock.outputTimeStamp != flight.timestamp {
            // 时间对不上说明输出与提交错位；继续走会把时间戳整体错一帧。
            let _ = self.unlock_output();
            return Err(io_error("NVENC 输出的时间标识与提交不符"));
        }
        let size = lock.bitstreamSizeInBytes as usize;
        let data = lock.bitstreamBufferPtr.cast::<u8>();
        if data.is_null() || size == 0 || size > BITSTREAM_BUFFER_BYTES as usize {
            let _ = self.unlock_output();
            return Err(io_error("NVENC 输出的 bitstream 缓冲非法"));
        }
        // SAFETY: 驱动保证锁定期间 bitstreamBufferPtr 起有 size 字节可读。
        let bytes = unsafe { core::slice::from_raw_parts(data, size) };
        let converted = self.convert(bytes, &flight);
        self.unlock_output()?;
        converted
    }

    fn unlock_output(&self) -> Result<()> {
        let unlock = self
            .api
            .functions
            .nvEncUnlockBitstream
            .ok_or_else(|| unsupported("NVENC 缺少 nvEncUnlockBitstream"))?;
        // SAFETY: output 已锁定且恰好解锁一次。
        let status = unsafe { unlock(self.session, self.output) };
        // SAFETY: encoder 是打开的会话句柄（或空），驱动只读它取错误文本。
        unsafe { check_nvenc(&self.api, self.session, status, "NvEncUnlockBitstream") }
    }

    fn convert(&mut self, bytes: &[u8], flight: &InFlight) -> Result<EncodedAccessUnit> {
        // 参数集 NAL 不进样本：hvcC 已携带它们，重复写入会让封装器写出双份参数集。
        let mut keyframe = false;
        let mut picture = Vec::new();
        for nal in annex_b_nal_units(bytes) {
            let kind = nal_unit_type(nal);
            if kind == NAL_VPS || kind == NAL_SPS || kind == NAL_PPS {
                continue;
            }
            // AUD / SEI 保留：它们是码流语义的一部分。
            if is_irap_nal_type(kind) {
                keyframe = true;
            }
            picture.push(nal);
        }
        if picture.is_empty() {
            return Err(io_error("NVENC 产出了一个没有图像 NAL 的 access unit"));
        }
        if keyframe && !self.profile_verified {
            // 核对驱动真的给出了请求的档次：配了不等于给了。首帧的参数集才是会话
            // 真正使用的（初始化后的查询可能仍是旧模板）。
            let sets = sequence_parameter_sets(&self.api, self.session)?;
            let fields = pano_container_hevc::parse_sps_configuration_fields(&sets.sps)?;
            let expected_profile = if self.config.ten_bit { 2 } else { 1 };
            let expected_depth = if self.config.ten_bit { 2 } else { 0 };
            if fields.profile_idc != expected_profile
                || fields.bit_depth_luma_minus8 != expected_depth
                || fields.bit_depth_chroma_minus8 != expected_depth
            {
                return Err(unsupported(format!(
                    "NVENC 交出的档次与配置不符：profile_idc={} bitDepth={}",
                    fields.profile_idc,
                    fields.bit_depth_luma_minus8 + 8
                )));
            }
            let record = build_configuration_from_parameter_sets(&sets.vps, &sets.sps, &sets.pps)?;
            self.configuration = build_configuration_record(&record)?;
            self.parameter_sets = sets;
            self.profile_verified = true;
        }
        let data = build_length_prefixed_access_unit(&picture)?;
        Ok(EncodedAccessUnit {
            data,
            presentation_time: flight.presentation_time,
            duration: flight.duration,
            keyframe,
            configuration: if keyframe {
                Some(self.configuration.clone())
            } else {
                None
            },
            parameter_sets: if keyframe {
                Some(self.parameter_sets.clone())
            } else {
                None
            },
        })
    }

    fn submit(&mut self, timestamp: u64, eos: bool) -> Result<()> {
        let mut params = sys::NV_ENC_PIC_PARAMS {
            version: sys::NV_ENC_PIC_PARAMS_VER,
            inputWidth: self.config.width,
            inputHeight: self.config.height,
            inputPitch: self.input_pitch,
            inputTimeStamp: timestamp,
            inputBuffer: if eos {
                core::ptr::null_mut()
            } else {
                self.input
            },
            outputBitstream: if eos {
                core::ptr::null_mut()
            } else {
                self.output
            },
            bufferFmt: if self.config.ten_bit {
                sys::NV_ENC_BUFFER_FORMAT_YUV420_10BIT
            } else {
                sys::NV_ENC_BUFFER_FORMAT_NV12
            },
            pictureStruct: sys::NV_ENC_PIC_STRUCT_FRAME,
            encodePicFlags: if eos { sys::NV_ENC_PIC_FLAG_EOS } else { 0 },
            ..Default::default()
        };
        let encode = self
            .api
            .functions
            .nvEncEncodePicture
            .ok_or_else(|| unsupported("NVENC 缺少 nvEncEncodePicture"))?;
        // SAFETY: params 按版本填写；input/output 有效（EOS 时为空）。
        let status = unsafe { encode(self.session, &raw mut params) };
        if status == sys::NV_ENC_ERR_NEED_MORE_INPUT {
            // 无 B 帧的同步配置不该出现这个状态；出现了说明配置被驱动改写，如实失败。
            return Err(io_error("NVENC 在无 B 帧同步模式下要求更多输入"));
        }
        // SAFETY: encoder 是打开的会话句柄（或空），驱动只读它取错误文本。
        unsafe { check_nvenc(&self.api, self.session, status, "NvEncEncodePicture") }
    }

    pub(super) fn encode(
        &mut self,
        frame: &EncodeInput<'_>,
        presentation_time: MediaTime,
        duration: MediaTime,
        last: bool,
    ) -> Result<EncodedAccessUnit> {
        if let Some(failed) = self.failed() {
            return Err(failed);
        }
        if self.eos {
            return Err(invalid("NVENC 编码器已经提交过 EOS"));
        }
        if !presentation_time.valid() || !duration.valid() {
            return Err(invalid("NVENC 提交需要有效的 PTS 与时长"));
        }
        let timestamp = self.next_timestamp;
        if let Some(previous) = self.last_timestamp {
            if timestamp <= previous {
                return Err(invalid("NVENC 的时间标识必须严格递增"));
            }
        }
        self.next_timestamp += 1;
        let result = self.encode_inner(frame, presentation_time, duration, timestamp, last);
        if let Err(error) = &result {
            self.failure = Some(error.message().to_owned());
        }
        result
    }

    fn register_input(
        &mut self,
        surface: &crate::resource_pool::EncoderSurface,
        pitch: u32,
    ) -> Result<sys::NV_ENC_REGISTERED_PTR> {
        let planes = surface.planes;
        // Width, height and format are fixed for this encoder session.
        let key = (planes.luma.pointer, pitch);
        if surface.storage.is_some()
            && let Some(entry) = self.registrations.get(&key)
        {
            return Ok(entry.handle);
        }
        let register = self
            .api
            .functions
            .nvEncRegisterResource
            .ok_or_else(|| unsupported("NVENC register"))?;
        let mut reg = sys::NV_ENC_REGISTER_RESOURCE {
            version: sys::NV_ENC_REGISTER_RESOURCE_VER,
            resourceType: sys::NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR,
            width: self.config.width,
            height: self.config.height,
            pitch,
            resourceToRegister: planes.luma.pointer as usize as *mut _,
            bufferFormat: sys::NV_ENC_BUFFER_FORMAT_YUV420_10BIT,
            ..Default::default()
        };
        // SAFETY: 设备帧由队列租约持有直到同步收取码流。
        let status = unsafe { register(self.session, &raw mut reg) };
        // SAFETY: encoder session remains live during error retrieval.
        unsafe { check_nvenc(&self.api, self.session, status, "register CUDA P010") }?;
        if let Some(storage) = &surface.storage {
            self.registrations.insert(
                key,
                RegisteredInput {
                    handle: reg.registeredResource,
                    _storage: storage.clone(),
                },
            );
        }
        Ok(reg.registeredResource)
    }

    fn encode_inner(
        &mut self,
        frame: &EncodeInput<'_>,
        presentation_time: MediaTime,
        duration: MediaTime,
        timestamp: u64,
        last: bool,
    ) -> Result<EncodedAccessUnit> {
        let _guard = self.context.enter()?;
        if let EncodeInput::Device(surface) = frame {
            let pitch = u32::try_from(surface.planes.luma.row_stride)
                .map_err(|_| invalid("NVENC input pitch exceeds u32"))?;
            let f = self.api.functions;
            let map = f
                .nvEncMapInputResource
                .ok_or_else(|| unsupported("NVENC map"))?;
            let unmap = f
                .nvEncUnmapInputResource
                .ok_or_else(|| unsupported("NVENC unmap"))?;
            let unregister = f
                .nvEncUnregisterResource
                .ok_or_else(|| unsupported("NVENC unregister"))?;
            let registered = self.register_input(surface, pitch)?;
            let result = (|| {
                let mut mapped = sys::NV_ENC_MAP_INPUT_RESOURCE {
                    version: sys::NV_ENC_MAP_INPUT_RESOURCE_VER,
                    registeredResource: registered,
                    ..Default::default()
                };
                // SAFETY: 已注册且未注销。
                let status = unsafe { map(self.session, &raw mut mapped) };
                // SAFETY: encoder session remains live during error retrieval.
                unsafe { check_nvenc(&self.api, self.session, status, "map CUDA P010") }?;
                let input = core::mem::replace(&mut self.input, mapped.mappedResource);
                let pitch = core::mem::replace(&mut self.input_pitch, pitch);
                let unit = self.encode_ready(presentation_time, duration, timestamp, last);
                self.input = input;
                self.input_pitch = pitch;
                // SAFETY: 对应上面的成功映射。
                let status = unsafe { unmap(self.session, mapped.mappedResource) };
                // SAFETY: encoder session remains live during error retrieval.
                let released =
                    unsafe { check_nvenc(&self.api, self.session, status, "unmap CUDA P010") };
                released.and(unit)
            })();
            if surface.storage.is_none() {
                // Borrowed decoder mappings cease to be valid when this picture is released.
                // SAFETY: this temporary registration is unmapped and owned by this invocation.
                let status = unsafe { unregister(self.session, registered) };
                unsafe { check_nvenc(&self.api, self.session, status, "unregister CUDA P010") }?;
            }
            return result;
        }
        self.fill_input(frame)?;
        self.encode_ready(presentation_time, duration, timestamp, last)
    }

    fn encode_ready(
        &mut self,
        presentation_time: MediaTime,
        duration: MediaTime,
        timestamp: u64,
        last: bool,
    ) -> Result<EncodedAccessUnit> {
        self.in_flight = Some(InFlight {
            presentation_time,
            duration,
            timestamp,
        });
        let mut submitting = TimelineScope::new("nvenc.encode_picture", presentation_time, 0);
        self.submit(timestamp, false)?;
        submitting.finish();
        self.last_timestamp = Some(timestamp);
        let unit = self.harvest()?;
        if last {
            self.eos = true;
            // EOS 冲刷：无 B 帧时驱动没有积压，这一次提交只确认结束。
            self.submit(0, true)?;
        }
        Ok(unit)
    }
}

/// 逐行拷贝 8 bit 平面。
fn copy_rows(
    target: *mut u8,
    target_pitch: usize,
    source: &[u8],
    source_pitch: usize,
    row_bytes: usize,
    rows: usize,
) -> Result<()> {
    for row in 0..rows {
        let Some(chunk) = source.get(row * source_pitch..row * source_pitch + row_bytes) else {
            return Err(invalid("主机帧的平面比声明的尺寸与行跨度小"));
        };
        // SAFETY: 目标缓冲由 NVENC 按 pitch × 高度分配，第 row 行的偏移落在映射内。
        let destination = unsafe { target.add(row * target_pitch) };
        // SAFETY: 源切片恰有 row_bytes 字节，目标行至少 row_bytes 字节；两者属于
        // 不同的分配。
        unsafe { core::ptr::copy_nonoverlapping(chunk.as_ptr(), destination, row_bytes) };
    }
    Ok(())
}

/// 逐行拷贝 16 bit 平面（行跨度按字节）。
fn copy_rows_16(
    target: *mut u8,
    target_pitch: usize,
    source: &[u16],
    source_pitch_bytes: usize,
    width: usize,
    rows: usize,
) -> Result<()> {
    let row_bytes = width * 2;
    // SAFETY: u16 切片按字节看是 2*len 字节，Vec/映射保证两字节对齐。
    let bytes =
        unsafe { core::slice::from_raw_parts(source.as_ptr().cast::<u8>(), source.len() * 2) };
    copy_rows(
        target,
        target_pitch,
        bytes,
        source_pitch_bytes,
        row_bytes,
        rows,
    )
}

impl Drop for Encoder {
    fn drop(&mut self) {
        if let Ok(_guard) = self.context.enter() {
            if let Some(unregister) = self.api.functions.nvEncUnregisterResource {
                for entry in self.registrations.values() {
                    // SAFETY: encoding is drained, and the pool retains storage through teardown.
                    let _ = unsafe { unregister(self.session, entry.handle) };
                }
            }
            // 清理顺序与 NVIDIA 示例一致：先释放缓冲，再销毁会话。
            if !self.input.is_null()
                && let Some(destroy) = self.api.functions.nvEncDestroyInputBuffer
            {
                // SAFETY: input 有效且只销毁一次；此刻没有在途编码（同步模式）。
                let _ = unsafe { destroy(self.session, self.input) };
            }
            if let Some(destroy) = self.api.functions.nvEncDestroyBitstreamBuffer {
                // SAFETY: output 有效且只销毁一次。
                let _ = unsafe { destroy(self.session, self.output) };
            }
            if let Some(destroy) = self.api.functions.nvEncDestroyEncoder {
                // SAFETY: encoder 有效且只销毁一次；销毁后缓冲句柄不再可用。
                let _ = unsafe { destroy(self.session) };
            }
            if let Some(stream) = self.io_stream.as_deref().copied().filter(|s| !s.is_null()) {
                self.context.destroy_stream(stream);
            }
        }
    }
}
