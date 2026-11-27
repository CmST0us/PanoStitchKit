// SPDX-License-Identifier: LicenseRef-Proprietary

//! 单轨 2:1 等距柱状全景 `.MP4`/`.MOV` 与独立单轨 `.LRF`（`lrf_self`）的取景直出与重编码管线。

use core::f32::consts::{PI, TAU};
use std::io::{self, Write};
use std::sync::Arc;

use pano_assembly::{DenoiseFrameSchedule, HostVideoDenoiser, Machine};
use pano_camera_dji::{CubeLut3D, DenoiseLevel, VideoMetadata};
use pano_container_mp4::{
    HevcMuxer, MuxerConfig, PixelRange, Rational, StreamFormat, VideoSample as HevcSample,
    is_supported_audio_stream,
};
use pano_container_osv::{SingleStreamEvent, SingleVideoStreamReader, p010_to_rgba8_scaled};
use pano_contracts::{
    Access, ColorMatrix, ColorPrimaries, ColorRange, ColorSpec, EncodedSample, GlobalRotation3,
    ImageDescriptor, ImageSurface, P010Buffer, ReceiveOutcome, ReframeCamera, ReframeTrack,
    ResourceAccess, ResourceAllocator, SubmitOutcome, TimedPicture, TransferFunction,
    VideoEncoderFactory, VideoEncoderRequest, VideoEncoding, capabilities, domains,
    immediate_completion,
};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::{
    HostAllocator, parallel_for::parallel_for_rows, resource_access::HostResourceAccess,
    resource_pool::HostResourcePool,
};

use crate::{Options, parse_reframe_keyframes, semi_planar};

pub(crate) fn run_single_stream_export(
    options: &Options,
    machine: &mut Machine,
    metadata: Option<&VideoMetadata>,
    color_lut: Option<&CubeLut3D>,
) -> Result<()> {
    macro_rules! report {
        ($($arg:tt)*) => { if options.viewport { eprintln!($($arg)*); } else { println!($($arg)*); } }
    }

    let mut reader = SingleVideoStreamReader::open(&options.input)?;
    let info = reader.info().clone();
    let is_standalone_lrf = std::path::Path::new(&options.input)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("lrf"));

    if !info.is_equirectangular_2_to_1 && info.spherical.is_none() && !is_standalone_lrf {
        return Err(Error::new(
            domain::CONTRACTS,
            ErrorCode::InvalidFormat,
            format!(
                "单轨输入视频 ({}x{}) 既不是 2:1 等距柱状全景，也不含 sv3d/GPano 球面元数据",
                info.width, info.height
            ),
        ));
    }

    let (out_w, out_h) = if options.viewport {
        (960usize, 480usize)
    } else if options.reframe {
        let w = if options.output_width != 0 {
            options.output_width
        } else {
            1920
        };
        let h = if options.output_height != 0 {
            options.output_height
        } else {
            1080
        };
        (w, h)
    } else {
        let w = if options.output_width != 0 {
            options.output_width
        } else {
            info.width as usize
        };
        let h = if options.output_height != 0 {
            options.output_height
        } else {
            info.height as usize
        };
        (w, h)
    };

    if out_w == 0 || out_h == 0 || out_w % 2 != 0 || out_h % 2 != 0 {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::InvalidArgument,
            "单轨全景导出宽高必须为正偶数",
        ));
    }

    report!(
        "启用单轨 2:1 全景直通管线：源={}x{} ({}, {}-bit) → 输出={}x{}{}",
        info.width,
        info.height,
        info.codec_name,
        info.bit_depth,
        out_w,
        out_h,
        if options.reframe {
            "（Reframe 球面重投影）"
        } else {
            ""
        }
    );

    let reframe_track = if options.reframe && !options.viewport {
        let track = if options.reframe_keyframes.is_empty() {
            ReframeTrack::constant(ReframeCamera {
                yaw_deg: options.reframe_yaw_deg,
                pitch_deg: options.reframe_pitch_deg,
                roll_deg: options.reframe_roll_deg,
                fov_deg: options.reframe_fov_deg,
                projection: options.reframe_projection,
                eyez: 0.0,
            })?
        } else {
            parse_reframe_keyframes(&options.reframe_keyframes, options.reframe_projection)?
        };
        Some(track)
    } else {
        None
    };

    if options.viewport {
        reader.retain_video_only();
        let mut stdout = io::stdout().lock();
        let mut rgba = Vec::with_capacity(out_w * out_h * 4);
        let mut count = 0usize;
        while let Some(frame) = reader.read_next_video_frame()? {
            if options.frame_pairs > 0 && count >= options.frame_pairs {
                break;
            }
            p010_to_rgba8_scaled(
                &frame.p010,
                frame.color,
                out_w as u32,
                out_h as u32,
                &mut rgba,
            );
            if let Some(lut) = color_lut {
                lut.apply_rgba8_in_place(&mut rgba);
            }
            stdout.write_all(&rgba).map_err(|e| {
                Error::new(
                    domain::RUNTIME,
                    ErrorCode::IoError,
                    format!("预览输出中断：{e}"),
                )
            })?;
            count += 1;
        }
        return Ok(());
    }

    // HevcMuxer 要求标准 BT.709 Limited 封装规范；若叠加了 Rec.709 LUT 或输入为 Full/BT.2020，
    // 统一在重采样打包阶段准确转换至 BT.709 Limited 输出。
    let out_color = ColorSpec {
        primaries: ColorPrimaries::Bt709,
        transfer: TransferFunction::Bt709,
        matrix: ColorMatrix::Bt709,
        range: ColorRange::Limited,
    };

    let fps_reduced = if info.average_frame_rate.valid() {
        info.average_frame_rate.reduced()
    } else if info.r_frame_rate.valid() {
        info.r_frame_rate.reduced()
    } else {
        Rational::new(30, 1)
    };
    let (fps_num, fps_den) = (fps_reduced.numerator as u32, fps_reduced.denominator as u32);

    let p010_desc = semi_planar(out_w, out_h, 10, out_color);
    let nv12_desc = semi_planar(out_w, out_h, 8, out_color);

    let open_encoder =
        |machine: &mut Machine, desc: ImageDescriptor| -> Option<Box<dyn VideoEncoding>> {
            let req = VideoEncoderRequest {
                codec: "hevc".to_string(),
                input: desc,
                input_domain: domains::HOST,
                average_bitrate: options.bitrate,
                frame_rate_numerator: fps_num,
                frame_rate_denominator: fps_den,
                require_hardware: options.require_hardware_encoder,
                ..Default::default()
            };
            let candidates = machine.registry().candidates(capabilities::VIDEO_ENCODING);
            for reg in candidates {
                if let Ok(factory) = machine
                    .registry()
                    .acquire_named::<dyn VideoEncoderFactory>(&reg.id)
                    && factory.supports(&req)
                    && let Ok(enc) = factory.open(&req)
                {
                    return Some(enc);
                }
            }
            None
        };

    let prefer_10bit = options.force_10bit || (!options.force_nv12 && info.bit_depth >= 10);
    let (mut encoder, out_desc, ten_bit) = if prefer_10bit {
        if let Some(enc) = open_encoder(machine, p010_desc) {
            (enc, p010_desc, true)
        } else if let Some(enc) = open_encoder(machine, nv12_desc) {
            (enc, nv12_desc, false)
        } else {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::Unsupported,
                "当前机器没有硬件/软件编码器接受 P010 或 NV12 输入",
            ));
        }
    } else if let Some(enc) = open_encoder(machine, nv12_desc) {
        (enc, nv12_desc, false)
    } else if let Some(enc) = open_encoder(machine, p010_desc) {
        (enc, p010_desc, true)
    } else {
        return Err(Error::new(
            domain::RUNTIME,
            ErrorCode::Unsupported,
            "当前机器没有硬件/软件编码器接受 NV12 或 P010 输入",
        ));
    };

    let mut audio_streams = Vec::new();
    for s in &info.audio_streams {
        if is_supported_audio_stream(s) {
            audio_streams.push(s.clone());
        }
    }
    if audio_streams.is_empty() {
        reader.retain_video_only();
    }

    let muxer_config = MuxerConfig {
        output_path: options.output.clone(),
        overwrite_existing: options.overwrite,
        width: out_w as u32,
        height: out_h as u32,
        time_base: info.time_base.reduced(),
        frame_rate: fps_reduced,
        pixel_range: PixelRange::VideoRange,
        color: out_color,
        stream_format: if ten_bit {
            StreamFormat::Main10Yuv420
        } else {
            StreamFormat::Main8Yuv420
        },
    };
    let mut muxer = HevcMuxer::create_with_audio(&muxer_config, &audio_streams)?;

    let total_est = if options.frame_pairs > 0 {
        options.frame_pairs
    } else {
        info.duration_microseconds
            .filter(|&us| us > 0)
            .map_or(0, |us| {
                ((us as f64 / 1_000_000.0) * (f64::from(fps_num) / f64::from(fps_den))).round()
                    as usize
            })
    };

    let mut host_denoiser = if options.denoise != DenoiseLevel::Off && !options.viewport {
        let fps_f32 = (fps_num as f32) / (fps_den.max(1) as f32);
        let schema = metadata.map_or("oq101", |m| m.product_schema.as_str());
        let iso_adrc = if let Some(m) = metadata {
            let count = total_est.max(m.camera_exposure_frames.len()).max(1);
            (0..count).map(|i| m.frame_iso_and_adrc(i)).collect()
        } else {
            Vec::new()
        };
        let ext_ft = DenoiseFrameSchedule::discover_external_dir(&options.resource_root);
        let sched = Arc::new(
            DenoiseFrameSchedule::new(
                options.denoise,
                schema,
                fps_f32,
                out_w as u32,
                iso_adrc,
                Vec::new(),
                (60.0, 1.0),
                ext_ft.as_deref(),
            )
            .with_source_width(info.width),
        );
        report!(
            "单轨全景启用空时域降噪：{}（{}）",
            options.denoise.display_zh(),
            options.denoise.as_cli_str()
        );
        Some(HostVideoDenoiser::new(sched))
    } else {
        None
    };

    let host_pool = machine
        .host_pool()
        .cloned()
        .unwrap_or_else(HostResourcePool::create);
    let allocator = HostAllocator::new(Arc::clone(&host_pool), 0);
    let access = HostResourceAccess::new(host_pool);

    let mut video_in = 0usize;
    let mut audio_in = 0usize;
    let mut samples_out = 0usize;
    let mut encoded = EncodedSample::default();

    let drain_ready = |encoder: &mut Box<dyn VideoEncoding>,
                       muxer: &mut HevcMuxer,
                       encoded: &mut EncodedSample,
                       samples_out: &mut usize,
                       progress_every: usize,
                       total_est: usize|
     -> Result<bool> {
        loop {
            match encoder.receive(encoded)? {
                ReceiveOutcome::Produced => {
                    let sample = HevcSample {
                        data: core::mem::take(&mut encoded.data),
                        presentation_time: encoded.presentation_time,
                        decode_time: encoded.decode_time,
                        duration: encoded.duration,
                        keyframe: encoded.keyframe,
                        parameter_sets: None,
                        decoder_configuration_record: encoded.decoder_configuration.take(),
                    };
                    muxer.write_sample(&sample)?;
                    *samples_out += 1;
                    if progress_every > 0 && (*samples_out % progress_every == 0) {
                        eprintln!("frame={}/{total_est}", *samples_out);
                        let _ = io::stderr().flush();
                    }
                }
                ReceiveOutcome::NotReady | ReceiveOutcome::FormatChanged => return Ok(false),
                ReceiveOutcome::EndOfStream => return Ok(true),
            }
        }
    };

    while let Some(event) = reader.read_next_event()? {
        match event {
            SingleStreamEvent::Audio(pkt) => {
                if options.frame_pairs == 0 || video_in < options.frame_pairs {
                    muxer.write_audio_packet(&pkt)?;
                    audio_in += 1;
                }
            }
            SingleStreamEvent::Video(frame) => {
                if options.frame_pairs > 0 && video_in >= options.frame_pairs {
                    break;
                }
                let camera = reframe_track
                    .as_ref()
                    .map(|t| t.camera_at(video_in as u64));
                let surface = render_erp_frame_to_semi_planar(
                    &allocator,
                    &access,
                    &out_desc,
                    ten_bit,
                    &frame.p010,
                    frame.color,
                    camera,
                    video_in as u32,
                    host_denoiser.as_mut(),
                    color_lut,
                )?;
                let mut pic = Some(TimedPicture {
                    image: surface,
                    presentation_time: frame.presentation_time,
                    duration: frame.duration,
                });
                while let Some(item) = pic.take() {
                    match encoder.submit(item.clone())? {
                        SubmitOutcome::Accepted => {
                            let _ = drain_ready(
                                &mut encoder,
                                &mut muxer,
                                &mut encoded,
                                &mut samples_out,
                                options.progress_every,
                                total_est,
                            )?;
                        }
                        SubmitOutcome::WouldBlock => {
                            pic = Some(item);
                            let _ = drain_ready(
                                &mut encoder,
                                &mut muxer,
                                &mut encoded,
                                &mut samples_out,
                                options.progress_every,
                                total_est,
                            )?;
                            std::thread::sleep(std::time::Duration::from_micros(500));
                        }
                    }
                }
                video_in += 1;
            }
        }
    }

    encoder.drain()?;
    loop {
        if drain_ready(
            &mut encoder,
            &mut muxer,
            &mut encoded,
            &mut samples_out,
            options.progress_every,
            total_est,
        )? {
            break;
        }
        std::thread::sleep(std::time::Duration::from_micros(500));
    }

    muxer.finish()?;
    if options.progress_every > 0 && samples_out > 0 {
        eprintln!("frame={samples_out}/{samples_out}");
        let _ = io::stderr().flush();
    }
    report!(
        "单轨全景导出完成：输入帧 {video_in}、音频包 {audio_in}、输出样本 {samples_out}"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_erp_frame_to_semi_planar(
    allocator: &HostAllocator,
    access: &HostResourceAccess,
    out_desc: &ImageDescriptor,
    ten_bit: bool,
    src_p010: &P010Buffer,
    src_color: ColorSpec,
    reframe: Option<ReframeCamera>,
    frame_index: u32,
    denoiser: Option<&mut HostVideoDenoiser>,
    lut: Option<&CubeLut3D>,
) -> Result<ImageSurface> {
    let out_w = out_desc.width as usize;
    let out_h = out_desc.height as usize;
    let mut rgb_planar = vec![[0.0_f32; 3]; out_w * out_h];

    let reframe_mat = if let Some(cam) = &reframe {
        Some(cam.compose_reframe_matrix(&GlobalRotation3::default())?)
    } else {
        None
    };
    let aspect = (out_w as f32) / (out_h.max(1) as f32);

    // 1. 行并行球面重投影/双线性采样。
    let rgb_ptr = rgb_planar.as_mut_ptr() as usize;
    parallel_for_rows(out_h, |row_begin, row_end| {
        for dy in row_begin..row_end {
            // SAFETY: 每行 `[dy * out_w .. (dy + 1) * out_w]` 严格不重叠，由行区间独占写。
            let dst_row = unsafe {
                core::slice::from_raw_parts_mut(
                    (rgb_ptr as *mut [f32; 3]).wrapping_add(dy * out_w),
                    out_w,
                )
            };
            let ndc_y = ((dy as f32 + 0.5) / (out_h as f32)) * 2.0 - 1.0;
            let vv_direct = (dy as f32 + 0.5) / (out_h as f32);
            for (dx, dst_px) in dst_row.iter_mut().enumerate() {
                let (u_erp, v_erp) = if let (Some(cam), Some(m)) = (&reframe, &reframe_mat) {
                    let ndc_x = ((dx as f32 + 0.5) / (out_w as f32)) * 2.0 - 1.0;
                    let d_cam = cam.camera_ray(ndc_x, ndc_y, aspect);
                    let rx = m[0] * d_cam[0] + m[1] * d_cam[1] + m[2] * d_cam[2];
                    let ry = m[3] * d_cam[0] + m[4] * d_cam[1] + m[5] * d_cam[2];
                    let rz = m[6] * d_cam[0] + m[7] * d_cam[1] + m[8] * d_cam[2];
                    let inv_len = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-8).recip();
                    let (nx, ny, nz) = (rx * inv_len, ry * inv_len, rz * inv_len);
                    let lon = ny.atan2(-nx);
                    let lat = (-nz).clamp(-1.0, 1.0).asin();
                    let u = (lon / TAU + 0.5).rem_euclid(1.0);
                    let v = (0.5 - lat / PI).clamp(0.0, 1.0);
                    (u, v)
                } else {
                    ((dx as f32 + 0.5) / (out_w as f32), vv_direct)
                };
                *dst_px = sample_erp_p010_rgb(src_p010, src_color, u_erp, v_erp);
            }
        }
    });

    // 1.5 可选空时域视频降噪（严格在 3D LUT 色彩转换之前执行，对齐 DJI Studio 管线顺序）。
    if let Some(dn) = denoiser {
        dn.process_rgb_in_place(&mut rgb_planar, out_w, out_h, frame_index);
    }

    // 1.6 可选 3D LUT 色彩映射。
    if let Some(l) = lut {
        let lut_ptr = rgb_planar.as_mut_ptr() as usize;
        parallel_for_rows(out_h, |row_begin, row_end| {
            for dy in row_begin..row_end {
                // SAFETY: 行区间互不重叠。
                let dst_row = unsafe {
                    core::slice::from_raw_parts_mut(
                        (lut_ptr as *mut [f32; 3]).wrapping_add(dy * out_w),
                        out_w,
                    )
                };
                for px in dst_row {
                    *px = l.sample_trilinear(*px);
                }
            }
        });
    }

    // 2. 打包进主机域 P010 / NV12 双平面租约（BT.709 Limited）。
    let lease = allocator.allocate_image(out_desc, Access::HOST_MAPPABLE)?;
    {
        let view = access.map_output(&lease, out_desc)?;
        let y_plane = view.plane(0)?;
        let uv_plane = view.plane(1)?;
        let y_stride = y_plane.row_stride;
        let uv_stride = uv_plane.row_stride;
        let min_row = if ten_bit { out_w * 2 } else { out_w };
        if y_plane.data.is_null()
            || uv_plane.data.is_null()
            || y_stride < min_row
            || uv_stride < min_row
        {
            return Err(Error::new(
                domain::PLATFORM,
                ErrorCode::InvalidArgument,
                "主机 P010/NV12 输出平面行跨度无效",
            ));
        }
        let y_extent = y_stride * (out_h - 1) + min_row;
        let uv_extent = uv_stride * (out_h / 2 - 1) + min_row;
        // SAFETY: `view` 独占写映射期间两个平面互不重叠且覆盖各自跨度。
        let y_bytes = unsafe { core::slice::from_raw_parts_mut(y_plane.data, y_extent) };
        // SAFETY: 同上。
        let uv_bytes = unsafe { core::slice::from_raw_parts_mut(uv_plane.data, uv_extent) };

        for row in 0..out_h {
            let src_row = &rgb_planar[row * out_w..(row + 1) * out_w];
            if ten_bit {
                let dst_y = &mut y_bytes[row * y_stride..row * y_stride + out_w * 2];
                for (x, &[r, g, b]) in src_row.iter().enumerate() {
                    let y_val = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
                    let code10 = (64.0 + y_val * 876.0 + 0.5).clamp(64.0, 940.0) as u16;
                    let bytes = (code10 << 6).to_le_bytes();
                    dst_y[x * 2] = bytes[0];
                    dst_y[x * 2 + 1] = bytes[1];
                }
            } else {
                let dst_y = &mut y_bytes[row * y_stride..row * y_stride + out_w];
                for (x, &[r, g, b]) in src_row.iter().enumerate() {
                    let y_val = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
                    dst_y[x] = (16.0 + y_val * 219.0 + 0.5).clamp(16.0, 235.0) as u8;
                }
            }
        }

        let ch = out_h / 2;
        let cw = out_w / 2;
        for crow in 0..ch {
            let r0 = &rgb_planar[(crow * 2) * out_w..(crow * 2 + 1) * out_w];
            let r1 = &rgb_planar[(crow * 2 + 1) * out_w..(crow * 2 + 2) * out_w];
            if ten_bit {
                let dst_uv = &mut uv_bytes[crow * uv_stride..crow * uv_stride + out_w * 2];
                for cx in 0..cw {
                    let p00 = r0[cx * 2];
                    let p10 = r0[cx * 2 + 1];
                    let p01 = r1[cx * 2];
                    let p11 = r1[cx * 2 + 1];
                    let r = 0.25 * (p00[0] + p10[0] + p01[0] + p11[0]);
                    let g = 0.25 * (p00[1] + p10[1] + p01[1] + p11[1]);
                    let b = 0.25 * (p00[2] + p10[2] + p01[2] + p11[2]);
                    let y_val = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    let cb = ((b - y_val) / 1.8556).clamp(-0.5, 0.5);
                    let cr = ((r - y_val) / 1.5748).clamp(-0.5, 0.5);
                    let cb10 = (512.0 + cb * 896.0 + 0.5).clamp(64.0, 960.0) as u16;
                    let cr10 = (512.0 + cr * 896.0 + 0.5).clamp(64.0, 960.0) as u16;
                    let cb_b = (cb10 << 6).to_le_bytes();
                    let cr_b = (cr10 << 6).to_le_bytes();
                    dst_uv[cx * 4] = cb_b[0];
                    dst_uv[cx * 4 + 1] = cb_b[1];
                    dst_uv[cx * 4 + 2] = cr_b[0];
                    dst_uv[cx * 4 + 3] = cr_b[1];
                }
            } else {
                let dst_uv = &mut uv_bytes[crow * uv_stride..crow * uv_stride + out_w];
                for cx in 0..cw {
                    let p00 = r0[cx * 2];
                    let p10 = r0[cx * 2 + 1];
                    let p01 = r1[cx * 2];
                    let p11 = r1[cx * 2 + 1];
                    let r = 0.25 * (p00[0] + p10[0] + p01[0] + p11[0]);
                    let g = 0.25 * (p00[1] + p10[1] + p01[1] + p11[1]);
                    let b = 0.25 * (p00[2] + p10[2] + p01[2] + p11[2]);
                    let y_val = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    let cb = ((b - y_val) / 1.8556).clamp(-0.5, 0.5);
                    let cr = ((r - y_val) / 1.5748).clamp(-0.5, 0.5);
                    dst_uv[cx * 2] = (128.0 + cb * 224.0 + 0.5).clamp(16.0, 240.0) as u8;
                    dst_uv[cx * 2 + 1] = (128.0 + cr * 224.0 + 0.5).clamp(16.0, 240.0) as u8;
                }
            }
        }
    }
    let published = lease.publish(immediate_completion())?;
    Ok(ImageSurface::new(*out_desc, published))
}

#[inline]
fn sample_erp_p010_rgb(p010: &P010Buffer, color: ColorSpec, u: f32, v: f32) -> [f32; 3] {
    let sw = p010.width as usize;
    let sh = p010.height as usize;
    if sw < 2 || sh < 2 {
        return [0.0; 3];
    }
    let csw = sw / 2;
    let csh = sh / 2;

    // 经度 `u` 跨 `0/1` 环绕插值，纬度 `v` 极点钳制，彻底杜绝背面 `-180°/+180°` 经线接缝黑线。
    let fx = u.rem_euclid(1.0) * (sw as f32) - 0.5;
    let x0_i = fx.floor() as isize;
    let tx = fx - (x0_i as f32);
    let x0 = x0_i.rem_euclid(sw as isize) as usize;
    let x1 = (x0 + 1) % sw;

    let fy = (v.clamp(0.0, 1.0) * (sh as f32) - 0.5).clamp(0.0, (sh - 1) as f32);
    let y0 = fy.floor() as usize;
    let y1 = (y0 + 1).min(sh - 1);
    let ty = fy - (y0 as f32);

    let l00 = f32::from(p010.luma[y0 * sw + x0] >> 6);
    let l10 = f32::from(p010.luma[y0 * sw + x1] >> 6);
    let l01 = f32::from(p010.luma[y1 * sw + x0] >> 6);
    let l11 = f32::from(p010.luma[y1 * sw + x1] >> 6);
    let y_10 = (l00 + (l10 - l00) * tx) * (1.0 - ty) + (l01 + (l11 - l01) * tx) * ty;

    let cfx = u.rem_euclid(1.0) * (csw as f32) - 0.5;
    let cx0_i = cfx.floor() as isize;
    let ctx = cfx - (cx0_i as f32);
    let cx0 = cx0_i.rem_euclid(csw as isize) as usize;
    let cx1 = (cx0 + 1) % csw;

    let cfy = (v.clamp(0.0, 1.0) * (csh as f32) - 0.5).clamp(0.0, (csh - 1) as f32);
    let cy0 = cfy.floor() as usize;
    let cy1 = (cy0 + 1).min(csh - 1);
    let cty = cfy - (cy0 as f32);

    let cb00 = f32::from(p010.chroma[cy0 * sw + cx0 * 2] >> 6);
    let cb10 = f32::from(p010.chroma[cy0 * sw + cx1 * 2] >> 6);
    let cb01 = f32::from(p010.chroma[cy1 * sw + cx0 * 2] >> 6);
    let cb11 = f32::from(p010.chroma[cy1 * sw + cx1 * 2] >> 6);
    let cb_10 = (cb00 + (cb10 - cb00) * ctx) * (1.0 - cty) + (cb01 + (cb11 - cb01) * ctx) * cty;

    let cr00 = f32::from(p010.chroma[cy0 * sw + cx0 * 2 + 1] >> 6);
    let cr10 = f32::from(p010.chroma[cy0 * sw + cx1 * 2 + 1] >> 6);
    let cr01 = f32::from(p010.chroma[cy1 * sw + cx0 * 2 + 1] >> 6);
    let cr11 = f32::from(p010.chroma[cy1 * sw + cx1 * 2 + 1] >> 6);
    let cr_10 = (cr00 + (cr10 - cr00) * ctx) * (1.0 - cty) + (cr01 + (cr11 - cr01) * ctx) * cty;

    let (y_norm, cb_norm, cr_norm) = if color.range == ColorRange::Full {
        (
            y_10 / 1023.0,
            (cb_10 - 512.0) / 1023.0,
            (cr_10 - 512.0) / 1023.0,
        )
    } else {
        (
            (y_10 - 64.0) / 876.0,
            (cb_10 - 512.0) / 896.0,
            (cr_10 - 512.0) / 896.0,
        )
    };

    let (kr, kb) = if color.matrix == ColorMatrix::Bt2020Ncl {
        (0.2627_f32, 0.0593_f32)
    } else {
        (0.2126_f32, 0.0722_f32)
    };
    let kg = 1.0 - kr - kb;
    let r = (y_norm + 2.0 * (1.0 - kr) * cr_norm).clamp(0.0, 1.0);
    let g = (y_norm
        - (2.0 * kb * (1.0 - kb) / kg) * cb_norm
        - (2.0 * kr * (1.0 - kr) / kg) * cr_norm)
        .clamp(0.0, 1.0);
    let b = (y_norm + 2.0 * (1.0 - kb) * cb_norm).clamp(0.0, 1.0);
    [r, g, b]
}
