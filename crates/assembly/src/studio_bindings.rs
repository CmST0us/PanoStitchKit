// SPDX-License-Identifier: LicenseRef-Proprietary

//! 装配 OQ101 绑定的片段级与逐帧资源。
//!
//! 负责从算法资源根加载两眼遮罩，将遮罩、网格及七张补偿表通过跨域上传器导入设备域中，
//! 并挂接至会话的 `Oq101BindingResources`。

use std::path::Path;
use std::sync::Arc;

use pano_camera_dji::{CalibrationSlot, VideoMetadata};
use pano_contracts::{
    ChannelOrder, ColorSpec, ColumnCompensationView, ComputeProviding, ImageDescriptor,
    ImageSurface, Rect, SampleType, TransferFunction,
};
use pano_core::{CameraId, Error, ErrorCode, Result, domain};
use pano_kit::session::PanoramaSession;
use pano_platform::{BackendDeviceId, DomainUploader};
use pano_recipe_studio::{
    ai_compute::{AI_COMPOSE_KERNEL, StudioAiCompute},
    compensation_tables::{COMPENSATION_TABLE_COUNT, pack_compensation_tables},
    oq101_bindings::{Oq101BindingResources, upload_pano_mesh_side},
    pano_mesh::EisDualCameraCpuMesh,
    pano_rect::{PanoRectMaskPair, PanoRectSrgbMask},
    resources::{
        load_oq101_pano_rect_masks, load_oq102_pano_rect_masks, resolve_studio_resources,
    },
};
use pano_sys_ffmpeg as ff;

/// 镜头配件与拼接距离模式（对齐 DJI Studio 1.2.30 全部 12 套光学标定槽位与配件遮罩）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LensMode {
    /// 按素材 `StreamMeta.extri_lens_mode` 与水下检测自动选择光学标定与对应配件遮罩。
    Auto,
    /// 裸机默认（`NativeRefine` + `masks/default`）。
    #[default]
    Default,
    /// 裸机远景（`NativeRefineFar` + 裸机遮罩）。
    Far,
    /// 透明镜头保护镜（`LensGuards` + `masks/lens_protector`）。
    LensProtector,
    /// 隐形潜水壳水下模式（`WaterProofUnderWater` + `masks/under_water`）。
    Underwater,
    /// 隐形潜水壳水上模式（`WaterProofAboveWater` + `masks/above_water`）。
    AboveWater,
    /// 0.7 米拼接距离标定（`Distance0_7m` + 裸机遮罩）。
    Distance0_7m,
    /// 0.9 米拼接距离标定（`Distance0_9m` + 裸机遮罩）。
    Distance0_9m,
    /// 1.1 米拼接距离标定（`Distance1_1m` + 裸机遮罩）。
    Distance1_1m,
    /// 1.25 米拼接距离标定（`Distance1_25m` + 裸机遮罩）。
    Distance1_25m,
    /// 1.4 米拼接距离标定（`Distance1_4m` + 裸机遮罩）。
    Distance1_4m,
    /// 1.6 米拼接距离标定（`Distance1_6m` + 裸机遮罩）。
    Distance1_6m,
}

impl LensMode {
    /// 从 CLI 参数字符串解析镜头/距离模式。
    #[must_use]
    pub fn parse_cli(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "default" | "native" | "native-refine" => Some(Self::Default),
            "far" | "native-refine-far" => Some(Self::Far),
            "lens-protector" | "lens_protector" | "lens-guards" | "lens_guards" => {
                Some(Self::LensProtector)
            }
            "underwater" | "under_water" | "waterproof-underwater" => Some(Self::Underwater),
            "above-water" | "above_water" | "waterproof-above-water" => Some(Self::AboveWater),
            "0.7m" | "0.7" | "distance-0.7m" => Some(Self::Distance0_7m),
            "0.9m" | "0.9" | "distance-0.9m" => Some(Self::Distance0_9m),
            "1.1m" | "1.1" | "distance-1.1m" => Some(Self::Distance1_1m),
            "1.25m" | "1.25" | "distance-1.25m" => Some(Self::Distance1_25m),
            "1.4m" | "1.4" | "distance-1.4m" => Some(Self::Distance1_4m),
            "1.6m" | "1.6" | "distance-1.6m" => Some(Self::Distance1_6m),
            _ => None,
        }
    }

    /// 规范化 CLI 参数名。
    #[must_use]
    pub const fn as_cli_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Default => "default",
            Self::Far => "far",
            Self::LensProtector => "lens-protector",
            Self::Underwater => "underwater",
            Self::AboveWater => "above-water",
            Self::Distance0_7m => "0.7m",
            Self::Distance0_9m => "0.9m",
            Self::Distance1_1m => "1.1m",
            Self::Distance1_25m => "1.25m",
            Self::Distance1_4m => "1.4m",
            Self::Distance1_6m => "1.6m",
        }
    }

    /// 对应 `Stitcher-Mac.bundle/case_00/masks/` 下的子目录名。
    #[must_use]
    pub const fn mask_subdir(self) -> &'static str {
        match self {
            Self::LensProtector => "lens_protector",
            Self::Underwater => "under_water",
            Self::AboveWater => "above_water",
            Self::Auto
            | Self::Default
            | Self::Far
            | Self::Distance0_7m
            | Self::Distance0_9m
            | Self::Distance1_1m
            | Self::Distance1_25m
            | Self::Distance1_4m
            | Self::Distance1_6m => "default",
        }
    }

    /// 结合素材元数据解析实际使用的光学标定槽位。
    #[must_use]
    pub fn resolve_calibration_slot(self, metadata: &VideoMetadata) -> CalibrationSlot {
        match self {
            Self::Auto => metadata.recommended_calibration_slot(),
            Self::Default => CalibrationSlot::NativeRefine,
            Self::Far => CalibrationSlot::NativeRefineFar,
            Self::LensProtector => CalibrationSlot::LensGuards,
            Self::Underwater => CalibrationSlot::WaterProofUnderWater,
            Self::AboveWater => CalibrationSlot::WaterProofAboveWater,
            Self::Distance0_7m => CalibrationSlot::Distance0_7m,
            Self::Distance0_9m => CalibrationSlot::Distance0_9m,
            Self::Distance1_1m => CalibrationSlot::Distance1_1m,
            Self::Distance1_25m => CalibrationSlot::Distance1_25m,
            Self::Distance1_4m => CalibrationSlot::Distance1_4m,
            Self::Distance1_6m => CalibrationSlot::Distance1_6m,
        }
    }

    /// 将 `Auto` 解析为具体的配件遮罩模式（供遮罩加载与缓存键使用）。
    #[must_use]
    pub fn effective_mask_mode(self, metadata: &VideoMetadata) -> Self {
        match self.resolve_calibration_slot(metadata) {
            CalibrationSlot::LensGuards => Self::LensProtector,
            CalibrationSlot::WaterProofUnderWater => Self::Underwater,
            CalibrationSlot::WaterProofAboveWater => Self::AboveWater,
            _ => Self::Default,
        }
    }
}

use crate::machine::Machine;
use crate::studio::K_STUDIO_HOST_AI;

fn mask_descriptor(mask: &PanoRectSrgbMask) -> ImageDescriptor {
    let width = mask.width as u32;
    let height = mask.height as u32;
    ImageDescriptor {
        width,
        height,
        sample: SampleType::Unorm8,
        channels: ChannelOrder::Rgba,
        bits_per_sample: 8,
        has_alpha: true,
        valid_region: Rect {
            x: 0,
            y: 0,
            width,
            height,
        },
        color: ColorSpec {
            transfer: if mask.srgb_sampling {
                TransferFunction::SRgb
            } else {
                TransferFunction::Linear
            },
            ..ColorSpec::default()
        },
    }
}

fn upload_mask(uploader: &DomainUploader, mask: &PanoRectSrgbMask) -> Result<ImageSurface> {
    let descriptor = mask_descriptor(mask);
    let pixels = mask.width * mask.height;
    if mask.encoded_red.len() != pixels {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "遮罩的码值数量与尺寸不符",
        )
        .with("expected", pixels.to_string())
        .with("actual", mask.encoded_red.len().to_string()));
    }

    let mut rgba = vec![0u8; pixels * 4];
    for (index, &code) in mask.encoded_red.iter().enumerate() {
        rgba[index * 4] = code;
        rgba[index * 4 + 1] = code;
        rgba[index * 4 + 2] = code;
        rgba[index * 4 + 3] = 255;
    }

    uploader.image(&descriptor, &rgba, (descriptor.width as usize) * 4)
}

/// 用 `libavcodec` 解码一张 PNG/JPEG 遮罩文件并提取单通道（R 或 Y）8-bit 码值。
fn decode_mask_image(path: &Path) -> Result<PanoRectSrgbMask> {
    let bytes = std::fs::read(path).map_err(|e| {
        Error::new(
            domain::RUNTIME,
            ErrorCode::IoError,
            format!("无法读取配件遮罩文件：{e}"),
        )
        .with("path", path.display().to_string())
    })?;
    let codec_id = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        ff::AV_CODEC_ID_PNG
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        ff::AV_CODEC_ID_MJPEG
    } else {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidFormat,
            "配件遮罩文件不是有效的 PNG 或 JPEG",
        )
        .with("path", path.display().to_string()));
    };

    struct CodecGuard(*mut ff::AVCodecContext);
    impl Drop for CodecGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` 由 `avcodec_alloc_context3` 分配，仅释放一次。
                unsafe { ff::avcodec_free_context(&mut self.0) };
            }
        }
    }
    struct PacketGuard(*mut ff::AVPacket);
    impl Drop for PacketGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` 由 `av_packet_alloc` 分配，仅释放一次。
                unsafe { ff::av_packet_free(&mut self.0) };
            }
        }
    }
    struct FrameGuard(*mut ff::AVFrame);
    impl Drop for FrameGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` 由 `av_frame_alloc` 分配，仅释放一次。
                unsafe { ff::av_frame_free(&mut self.0) };
            }
        }
    }

    // SAFETY: `codec_id` 是有效常量枚举值；返回只读静态解码器描述指针或空。
    let codec = unsafe { ff::avcodec_find_decoder(codec_id) };
    if codec.is_null() {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::Unsupported,
            "FFmpeg 缺少 PNG/MJPEG 解码器，无法加载配件遮罩",
        ));
    }
    // SAFETY: `codec` 非空，由 FFmpeg 管理；返回值受 `CodecGuard` 托管。
    let ctx = CodecGuard(unsafe { ff::avcodec_alloc_context3(codec) });
    if ctx.0.is_null() {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InsufficientMemory,
            "无法分配遮罩解码上下文",
        ));
    }
    // SAFETY: `ctx.0` 与 `codec` 均非空且有效。
    let open_rc = unsafe { ff::avcodec_open2(ctx.0, codec, core::ptr::null_mut()) };
    if open_rc < 0 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InternalError,
            format!("打开遮罩解码器失败（rc={open_rc}）"),
        ));
    }
    // SAFETY: 无前置条件，返回值受 `PacketGuard` 托管。
    let pkt = PacketGuard(unsafe { ff::av_packet_alloc() });
    // SAFETY: 无前置条件，返回值受 `FrameGuard` 托管。
    let frame = FrameGuard(unsafe { ff::av_frame_alloc() });
    if pkt.0.is_null() || frame.0.is_null() {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InsufficientMemory,
            "无法分配遮罩解码包或帧缓冲",
        ));
    }
    let size = i32::try_from(bytes.len()).map_err(|_| {
        Error::new(
            domain::RUNTIME,
            ErrorCode::OutOfBounds,
            "配件遮罩文件体积超出 int32 上限",
        )
    })?;
    // SAFETY: `pkt.0` 非空，`size >= 0`。
    if unsafe { ff::av_new_packet(pkt.0, size) } < 0 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InsufficientMemory,
            "无法为遮罩数据分配 AVPacket 缓冲",
        ));
    }
    // SAFETY: `av_new_packet` 成功保证了 `pkt.0` 指向有效 `AVPacket`。
    let pkt_data = unsafe { (*pkt.0).data };
    // SAFETY: `av_new_packet` 成功保证了 `pkt_data` 至少有 `bytes.len()` 字节可写。
    let dst = unsafe { core::slice::from_raw_parts_mut(pkt_data, bytes.len()) };
    dst.copy_from_slice(&bytes);

    // SAFETY: `ctx.0` 已打开，`pkt.0` 包含完整已填充图像负载。
    let send_rc = unsafe { ff::avcodec_send_packet(ctx.0, pkt.0) };
    if send_rc < 0 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidFormat,
            format!("送入遮罩解码器失败（rc={send_rc}）"),
        ));
    }
    // SAFETY: `ctx.0` 与 `frame.0` 有效；接收单帧静态图像解码结果。
    let recv_rc = unsafe { ff::avcodec_receive_frame(ctx.0, frame.0) };
    if recv_rc < 0 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidFormat,
            format!("解码配件遮罩帧失败（rc={recv_rc}）"),
        ));
    }

    // SAFETY: `avcodec_receive_frame` 成功后 `frame.0` 的宽高、格式、data 与 linesize 有效。
    let (width, height, format, plane0, stride) = unsafe {
        let f = &*frame.0;
        (f.width, f.height, f.format, f.data[0], f.linesize[0])
    };
    if width <= 0 || height <= 0 || plane0.is_null() || stride <= 0 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidFormat,
            "解码后的配件遮罩尺寸或平面无效",
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let step: usize = match format {
        f if f == ff::AV_PIX_FMT_RGBA
            || f == ff::AV_PIX_FMT_BGRA
            || f == ff::AV_PIX_FMT_RGB0
            || f == ff::AV_PIX_FMT_BGR0 =>
        {
            4
        }
        f if f == ff::AV_PIX_FMT_RGB24 || f == ff::AV_PIX_FMT_BGR24 => 3,
        f if f == ff::AV_PIX_FMT_GRAY8
            || f == ff::AV_PIX_FMT_YUV420P
            || f == ff::AV_PIX_FMT_YUVJ420P
            || f == ff::AV_PIX_FMT_YUV422P
            || f == ff::AV_PIX_FMT_YUVJ422P
            || f == ff::AV_PIX_FMT_YUV444P
            || f == ff::AV_PIX_FMT_YUVJ444P =>
        {
            1
        }
        other => {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::Unsupported,
                format!("暂不支持该配件遮罩像素格式（pix_fmt={other}）"),
            ));
        }
    };
    let row_bytes = w.saturating_mul(step);
    let stride_usize = stride as usize;
    if stride_usize < row_bytes {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidFormat,
            "配件遮罩解码平面的行跨度不足",
        ));
    }
    let mut encoded_red = vec![0_u8; w * h];
    let total_bytes = stride_usize * (h - 1) + row_bytes;
    // SAFETY: `plane0` 指向 `frame.0` 持有的有效像素内存，范围至少 `total_bytes` 字节。
    let src = unsafe { core::slice::from_raw_parts(plane0, total_bytes) };
    for row in 0..h {
        let src_row = &src[row * stride_usize..row * stride_usize + row_bytes];
        let dst_row = &mut encoded_red[row * w..(row + 1) * w];
        if step == 1 {
            dst_row.copy_from_slice(src_row);
        } else {
            for (dst_px, chunk) in dst_row.iter_mut().zip(src_row.chunks_exact(step)) {
                *dst_px = chunk[0];
            }
        }
    }
    Ok(PanoRectSrgbMask {
        width: w,
        height: h,
        encoded_red,
        srgb_sampling: false,
    })
}

fn load_oq101_accessory_masks(resource_root: &str, mode: LensMode) -> Result<PanoRectMaskPair> {
    let paths = resolve_studio_resources(resource_root)?;
    let dir = Path::new(&paths.stitcher_case_root)
        .join("masks")
        .join(mode.mask_subdir());
    // 与 DJI Studio 默认遮罩一一核对：mask_01.png 对应 camera 0 / master，
    // mask_00.png 对应 camera 1 / slave。
    let master = decode_mask_image(&dir.join("mask_01.png"))?;
    let slave = decode_mask_image(&dir.join("mask_00.png"))?;
    Ok(PanoRectMaskPair {
        camera_0_master: master,
        camera_1_slave: slave,
    })
}

fn load_wab530_masks(resource_root: &str, mode: LensMode) -> Result<PanoRectMaskPair> {
    let paths = resolve_studio_resources(resource_root)?;
    let case_dir = Path::new(&paths.stitcher_case_root);
    if mode == LensMode::LensProtector {
        let lp_dir = case_dir.join("masks/lens_protector/00.1.0");
        let lp_master = lp_dir.join("master.png");
        let lp_slave = lp_dir.join("slave.png");
        if lp_master.is_file() && lp_slave.is_file() {
            let master = decode_mask_image(&lp_master)?;
            let slave = decode_mask_image(&lp_slave)?;
            return Ok(PanoRectMaskPair {
                camera_0_master: master,
                camera_1_slave: slave,
            });
        }
    }
    let master_path = case_dir.join("default-mask-master.png");
    let slave_path = case_dir.join("default-mask-slave.png");
    if master_path.is_file() && slave_path.is_file() {
        let master = decode_mask_image(&master_path)?;
        let slave = decode_mask_image(&slave_path)?;
        return Ok(PanoRectMaskPair {
            camera_0_master: master,
            camera_1_slave: slave,
        });
    }
    load_oq101_pano_rect_masks(resource_root)
}

/// 按产品 Schema 与镜头配件模式从资源根加载双目遮罩（供生产管线与工作台预览共用）。
///
/// # Errors
///
/// 当产品 Schema 不受支持、资源目录缺失或遮罩文件损坏时返回错误。
pub fn load_pano_rect_masks_for_schema_and_mode(
    resource_root: &str,
    product_schema: &str,
    lens_mode: LensMode,
) -> Result<PanoRectMaskPair> {
    match product_schema {
        "oq101" | "oqb101" | "assemble" => match lens_mode.mask_subdir() {
            "default" => load_oq101_pano_rect_masks(resource_root),
            _ => load_oq101_accessory_masks(resource_root, lens_mode),
        },
        "oq102" => load_oq102_pano_rect_masks(resource_root),
        "wab530" => load_wab530_masks(resource_root, lens_mode),
        _ => Err(Error::new(
            domain::RUNTIME,
            ErrorCode::Unsupported,
            "这条配方只认 oq101、oqb101、assemble、oq102 与 wab530 几种 schema",
        )
        .with("schema", product_schema)),
    }
}

/// 片段级：从资源根加载两张遮罩并上传到目标设备域（默认裸机遮罩）。
///
/// # Errors
///
/// 当相机号冲突、不支持的产品 Schema、遮罩文件读取损坏或上传失败时返回错误。
pub fn upload_oq101_clip_resources(
    machine: &Machine,
    device: BackendDeviceId,
    resource_root: &str,
    product_schema: &str,
    master_camera: CameraId,
    slave_camera: CameraId,
) -> Result<Oq101BindingResources> {
    upload_oq101_clip_resources_with_lens_mode(
        machine,
        device,
        resource_root,
        product_schema,
        LensMode::Default,
        master_camera,
        slave_camera,
    )
}

/// 片段级：按镜头配件模式从资源根加载两张遮罩并上传到目标设备域。
///
/// # Errors
///
/// 当相机号冲突、不支持的产品 Schema、遮罩文件读取损坏或上传失败时返回错误。
pub fn upload_oq101_clip_resources_with_lens_mode(
    machine: &Machine,
    device: BackendDeviceId,
    resource_root: &str,
    product_schema: &str,
    lens_mode: LensMode,
    master_camera: CameraId,
    slave_camera: CameraId,
) -> Result<Oq101BindingResources> {
    if master_camera == slave_camera {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "两只眼不能用同一个相机号",
        ));
    }

    let masks = load_pano_rect_masks_for_schema_and_mode(resource_root, product_schema, lens_mode)?;

    let uploader = machine.uploader_for(device)?;
    let master = upload_mask(&uploader, &masks.camera_0_master)?;
    let slave = upload_mask(&uploader, &masks.camera_1_slave)?;

    let resources = Oq101BindingResources {
        master_camera,
        slave_camera,
        master_mask: master,
        slave_mask: slave,
        ..Default::default()
    };
    Ok(resources)
}

/// 逐帧：将 CPU 生成的每帧网格与（可选的）七张补偿表填进绑定资源。
///
/// # Errors
///
/// 当网格数据为空、长度不符合宽高声明或上传失败时返回错误。
pub fn upload_oq101_frame_resources(
    machine: &Machine,
    device: BackendDeviceId,
    mesh: &EisDualCameraCpuMesh,
    compensation: Option<&ColumnCompensationView<'_>>,
    resources: &mut Oq101BindingResources,
) -> Result<()> {
    if mesh.master.is_empty() || mesh.master.len() != mesh.slave.len() {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "两路网格为空或长度不等",
        ));
    }
    if mesh.master.len() != (mesh.width * mesh.height) {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "网格点数与声明的宽高不符",
        )
        .with("expected", (mesh.width * mesh.height).to_string())
        .with("actual", mesh.master.len().to_string()));
    }

    let uploader = machine.uploader_for(device)?;
    let master = upload_pano_mesh_side(&uploader, &mesh.master)?;
    let slave = upload_pano_mesh_side(&uploader, &mesh.slave)?;

    let mut tables = Vec::new();
    if let Some(comp) = compensation {
        let packed = pack_compensation_tables(comp)?;
        tables.reserve(COMPENSATION_TABLE_COUNT);
        for slot in 0..COMPENSATION_TABLE_COUNT {
            let values = &packed.values[slot];
            let raw_bytes: &[u8] = bytemuck_slice(values);
            let surface = uploader
                .image(&packed.descriptors[slot], raw_bytes, 0)
                .map_err(|e| e.with("table", packed.specs[slot].name))?;
            tables.push(surface);
        }
    }

    resources.master_mesh = master.clone();
    resources.slave_mesh = slave.clone();
    resources.master_texcoord = master;
    resources.slave_texcoord = slave;
    resources.compensation_tables = tables;
    Ok(())
}

fn bytemuck_slice(floats: &[f32]) -> &[u8] {
    // SAFETY: f32 满足 POD 内存布局，切片大小精确等于 core::mem::size_of_val(floats)。
    unsafe {
        core::slice::from_raw_parts(floats.as_ptr().cast::<u8>(), core::mem::size_of_val(floats))
    }
}

/// 将会话内部的 AI 光度补偿表交接口挂接到绑定资源中。
///
/// # Errors
///
/// 当会话中找不到 AI 计算提供者或其具体实现类型不匹配时返回错误。
pub fn attach_oq101_compensation(
    machine: &Machine,
    device: BackendDeviceId,
    session: &PanoramaSession,
    resources: &mut Oq101BindingResources,
) -> Result<()> {
    let mut provider_name = K_STUDIO_HOST_AI.to_string();
    for stage in session.plan().stages() {
        if let Some(probe) = &stage.compute_probe {
            if probe.kernel == AI_COMPOSE_KERNEL
                || probe.kernel == pano_recipe_studio::ai_compute::AI_TEXTURE_COMPOSE_KERNEL
            {
                provider_name.clone_from(&stage.provider);
            }
        }
    }

    let provider = session
        .providers()
        .acquire_named::<dyn ComputeProviding>(&provider_name)?;

    let any_ref = provider.as_any().ok_or_else(|| {
        Error::new(
            domain::RUNTIME,
            ErrorCode::Unsupported,
            "提供者未实现 Any 反射",
        )
    })?;
    let ai = any_ref
        .downcast_ref::<StudioAiCompute>()
        .ok_or_else(|| {
            Error::new(
                domain::RUNTIME,
                ErrorCode::Unsupported,
                "会话里的 AI provider 不是 studio 的实现",
            )
            .with("provider", &provider_name)
        })?;

    let uploader = machine.uploader_for(device)?;

    resources.compensation_exchange = Some(ai.compensation_tables().clone());
    resources.compensation_uploader = Some(Arc::new(uploader));
    resources.compensation_tables.clear();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accessory_masks_decode_jpeg_and_png_from_studio_resources() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../resources/studio");
        if !root.is_dir() {
            return Ok(());
        }
        let root_str = root.to_string_lossy();
        for mode in [
            LensMode::LensProtector,
            LensMode::Underwater,
            LensMode::AboveWater,
        ] {
            let pair = load_oq101_accessory_masks(&root_str, mode)?;
            assert_eq!(pair.camera_0_master.width, 3840);
            assert_eq!(pair.camera_0_master.height, 3840);
            assert_eq!(pair.camera_1_slave.width, 3840);
            assert_eq!(pair.camera_1_slave.height, 3840);
            assert!(pair.camera_0_master.encoded_red.iter().any(|&v| v > 200));
            assert!(pair.camera_1_slave.encoded_red.iter().any(|&v| v > 200));
        }
        let wab_lp = load_wab530_masks(&root_str, LensMode::LensProtector)?;
        assert_eq!(wab_lp.camera_0_master.width, 3840);
        assert_eq!(wab_lp.camera_1_slave.width, 3840);
        Ok(())
    }
}
