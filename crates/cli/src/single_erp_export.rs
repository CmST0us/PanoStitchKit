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
    Access, ColorRange, ColorSpec, EncodedSample, GlobalRotation3, ImageDescriptor, ImageSurface,
    P010Buffer, ReceiveOutcome, ReframeCamera, ReframeTrack, ResourceAccess, ResourceAllocator,
    SubmitOutcome, TimedPicture, VideoEncoderFactory, VideoEncoderRequest, VideoEncoding,
    capabilities, domains, immediate_completion,
};
use pano_core::{Error, ErrorCode, Result, domain};
use pano_provider_host::{
    HostAllocator, parallel_for::parallel_for_rows, resource_access::HostResourceAccess,
    resource_pool::HostResourcePool,
};

#[cfg(target_os = "macos")]
use pano_provider_apple_video::pixel_transfer::PixelTransfer;

use crate::{Options, parse_reframe_keyframes, semi_planar};

pub(crate) fn run_single_stream_export(
    options: &mut Options,
    metadata: Option<&VideoMetadata>,
) -> Result<()> {
    macro_rules! report {
        ($($arg:tt)*) => { if options.viewport { eprintln!($($arg)*); } else { println!($($arg)*); } }
    }

    let mut reader = SingleVideoStreamReader::open(&options.input)?;
    let info = reader.info().clone();
    let mut machine = Machine::probe(crate::export_machine_options(options))?;
    let color = crate::resolve_color(options, metadata, info.color, &info.codec_tag_fourcc)?;
    let out_color = crate::encoded_color(options, color.output)?;
    let color_lut = color.lut.as_ref();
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
        let mut preview = crate::preview_color(options, color_lut, color.output)?;
        reader.retain_video_only();
        let mut stdout = io::stdout().lock();
        let mut rgba = Vec::with_capacity(out_w * out_h * 4);
        #[cfg(target_os = "macos")]
        let mut transfer = options
            .decoder_output
            .map(|target| {
                PixelTransfer::through_rgb_half(info.width, info.height, info.color, target)
            })
            .transpose()?;
        let mut count = 0usize;
        while let Some(frame) = reader.read_next_video_frame()? {
            if options.frame_pairs > 0 && count >= options.frame_pairs {
                break;
            }
            #[cfg(target_os = "macos")]
            let frame =
                if let (Some(transfer), Some(target)) = (&mut transfer, options.decoder_output) {
                    pano_container_osv::DecodedSingleFrame {
                        p010: transfer.convert_host(&frame.p010, frame.chroma_location)?,
                        color: target,
                        ..frame
                    }
                } else {
                    frame
                };
            p010_to_rgba8_scaled(
                &frame.p010,
                frame.color,
                out_w as u32,
                out_h as u32,
                &mut rgba,
            );
            preview.render(out_w, out_h, count as u64, &mut rgba)?;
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

    let prefer_10bit = crate::is_hdr(out_color)
        || options.force_10bit
        || (!options.force_nv12 && info.bit_depth >= 10);
    let (mut encoder, out_desc, ten_bit) = if prefer_10bit {
        if let Some(enc) = open_encoder(&mut machine, p010_desc) {
            (enc, p010_desc, true)
        } else if !crate::is_hdr(out_color)
            && let Some(enc) = open_encoder(&mut machine, nv12_desc)
        {
            (enc, nv12_desc, false)
        } else {
            return Err(Error::new(
                domain::RUNTIME,
                ErrorCode::Unsupported,
                "当前机器没有硬件/软件编码器接受 P010 或 NV12 输入",
            ));
        }
    } else if let Some(enc) = open_encoder(&mut machine, nv12_desc) {
        (enc, nv12_desc, false)
    } else if let Some(enc) = open_encoder(&mut machine, p010_desc) {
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
        studio_hdr_metadata: options.hdr_enhance || options.output_display.is_some(),
        output_path: options.output.clone(),
        overwrite_existing: options.overwrite,
        width: out_w as u32,
        height: out_h as u32,
        time_base: info.time_base.reduced(),
        frame_rate: fps_reduced,
        pixel_range: if out_color.range == ColorRange::Full {
            PixelRange::FullRange
        } else {
            PixelRange::VideoRange
        },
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

    let mut hdr = if options.hdr_enhance {
        let mut mapper =
            pano_recipe_studio::hdr::HdrMapper::open(std::path::Path::new(&options.resource_root))?;
        mapper.set_output_view(options.output_display)?;
        Some(mapper)
    } else {
        None
    };
    #[cfg(target_os = "macos")]
    let mut direct_transfer = options
        .decoder_output
        .filter(|&target| {
            ten_bit
                && target == out_color
                && (info.width, info.height) == (out_desc.width, out_desc.height)
                && reframe_track.is_none()
                && options.denoise == DenoiseLevel::Off
                && hdr.is_none()
                && color_lut.is_none()
        })
        .map(|target| PixelTransfer::through_rgb_half(info.width, info.height, info.color, target))
        .transpose()?;
    #[cfg(target_os = "macos")]
    let working_signal = options
        .decoder_output
        .or(options.studio_log_rgb.then_some(info.color))
        .filter(|_| direct_transfer.is_none());
    #[cfg(target_os = "macos")]
    let mut rgb_input = working_signal
        .map(|target| PixelTransfer::to_rgb_half(info.width, info.height, info.color, target))
        .transpose()?;
    #[cfg(target_os = "macos")]
    let mut rgb_output = (working_signal.is_some()
        && ten_bit
        && out_color == pano_camera_dji::DisplayTarget::Rec709.color())
    .then(|| PixelTransfer::new(out_desc.width, out_desc.height, out_color, out_color))
    .transpose()?;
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
                        dolby_vision_configuration: encoded.dolby_vision_configuration.take(),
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
                let camera = reframe_track.as_ref().map(|t| t.camera_at(video_in as u64));
                // 原尺寸、无滤镜的 PQ → SDR10 可把两次 VT 转换之间的 RGBA-half 留在原生表面。
                #[cfg(target_os = "macos")]
                let frame = if let Some(transfer) = &mut direct_transfer {
                    pano_container_osv::DecodedSingleFrame {
                        p010: transfer.convert_host(&frame.p010, frame.chroma_location)?,
                        color: out_color,
                        ..frame
                    }
                } else {
                    frame
                };
                #[cfg(target_os = "macos")]
                let working_rgb = rgb_input
                    .as_mut()
                    .map(|t| t.decode_rgb(&frame.p010, frame.chroma_location))
                    .transpose()?;
                #[cfg(not(target_os = "macos"))]
                let working_rgb: Option<Vec<[f32; 3]>> = None;
                let surface = render_erp_frame_to_semi_planar(
                    &allocator,
                    &access,
                    &out_desc,
                    ten_bit,
                    &frame.p010,
                    working_rgb,
                    #[cfg(target_os = "macos")]
                    rgb_output.as_mut(),
                    frame.color,
                    camera,
                    video_in as u32,
                    host_denoiser.as_mut(),
                    hdr.as_mut(),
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
    working_rgb: Option<Vec<[f32; 3]>>,
    #[cfg(target_os = "macos")] rgb_output: Option<&mut PixelTransfer>,
    src_color: ColorSpec,
    reframe: Option<ReframeCamera>,
    frame_index: u32,
    denoiser: Option<&mut HostVideoDenoiser>,
    hdr: Option<&mut pano_recipe_studio::hdr::HdrMapper>,
    lut: Option<&CubeLut3D>,
) -> Result<ImageSurface> {
    let out_w = out_desc.width as usize;
    let out_h = out_desc.height as usize;
    if ten_bit
        && working_rgb.is_none()
        && src_color == out_desc.color
        && reframe.is_none()
        && denoiser.is_none()
        && hdr.is_none()
        && lut.is_none()
        && (src_p010.width, src_p010.height) == (out_desc.width, out_desc.height)
    {
        let lease = allocator.allocate_image(out_desc, Access::HOST_MAPPABLE)?;
        return pano_provider_host::image_view::publish_p010(src_p010, out_desc, access, lease);
    }

    let reframe_mat = if let Some(cam) = &reframe {
        Some(cam.compose_reframe_matrix(&GlobalRotation3::default())?)
    } else {
        None
    };
    let aspect = (out_w as f32) / (out_h.max(1) as f32);

    // 1. 行并行球面重投影/双线性采样。
    let decode = pano_contracts::ycbcr_parameters(src_color, 10);
    let direct_rgb =
        reframe.is_none() && (out_desc.width, out_desc.height) == (src_p010.width, src_p010.height);
    let mut working_rgb = working_rgb;
    let mut rgb_planar = if let Some(rgb) = working_rgb.take_if(|_| direct_rgb) {
        rgb
    } else {
        let mut rgb_planar = vec![[0.0_f32; 3]; out_w * out_h];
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
                    *dst_px = if let Some(rgb) = &working_rgb {
                        sample_erp_rgb(
                            rgb,
                            src_p010.width as usize,
                            src_p010.height as usize,
                            u_erp,
                            v_erp,
                        )
                    } else {
                        sample_erp_p010_rgb(src_p010, &decode, u_erp, v_erp)
                    };
                }
            }
        });

        rgb_planar
    };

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
                    *px = l.sample(*px);
                }
            }
        });
    }

    if let Some(hdr) = hdr {
        hdr.render_rgb(out_w, out_h, &mut rgb_planar)?;
    }

    #[cfg(target_os = "macos")]
    if let Some(transfer) = rgb_output {
        let frame = transfer.encode_rgb(&rgb_planar)?;
        let lease = allocator.allocate_image(out_desc, Access::HOST_MAPPABLE)?;
        return pano_provider_host::image_view::publish_p010(&frame, out_desc, access, lease);
    }

    // 2. 打包进主机域 P010 / NV12 双平面租约，使用目标矩阵与范围。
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

        let p = pano_contracts::ycbcr_parameters(out_desc.color, out_desc.bits_per_sample);
        let quantize = |rgb: [f32; 3], weights: [f32; 4], chroma: bool| {
            let k = usize::from(chroma) * 2;
            let value = rgb[0] * weights[0] + rgb[1] * weights[1] + rgb[2] * weights[2];
            (value * p.encode_code[k + 1] + p.encode_code[k])
                .round()
                .clamp(p.code_limits[k], p.code_limits[k + 1]) as u16
        };
        let store = |row: &mut [u8], x: usize, code: u16| {
            if ten_bit {
                row[2 * x..2 * x + 2].copy_from_slice(&(code << 6).to_le_bytes());
            } else {
                row[x] = code as u8;
            }
        };
        for (row, source) in rgb_planar.chunks_exact(out_w).enumerate() {
            let dst = &mut y_bytes[row * y_stride..row * y_stride + min_row];
            for (x, &rgb) in source.iter().enumerate() {
                store(dst, x, quantize(rgb, p.rgb_to_y, false));
            }
        }
        for row in 0..out_h / 2 {
            let dst = &mut uv_bytes[row * uv_stride..row * uv_stride + min_row];
            for x in (0..out_w).step_by(2) {
                let i = 2 * row * out_w + x;
                let rgb = [0, 1, 2].map(|c| {
                    (rgb_planar[i][c]
                        + rgb_planar[i + 1][c]
                        + rgb_planar[i + out_w][c]
                        + rgb_planar[i + out_w + 1][c])
                        * 0.25
                });
                store(dst, x, quantize(rgb, p.rgb_to_cb, true));
                store(dst, x + 1, quantize(rgb, p.rgb_to_cr, true));
            }
        }
    }
    let published = lease.publish(immediate_completion())?;
    Ok(ImageSurface::new(*out_desc, published))
}

fn sample_erp_rgb(pixels: &[[f32; 3]], width: usize, height: usize, u: f32, v: f32) -> [f32; 3] {
    let x = u.rem_euclid(1.) * width as f32 - 0.5;
    let y = (v * height as f32 - 0.5).clamp(0., (height - 1) as f32);
    let x0 = (x.floor() as isize).rem_euclid(width as isize) as usize;
    let x1 = (x0 + 1) % width;
    let y0 = y as usize;
    let y1 = (y0 + 1).min(height - 1);
    let mix = |a, b, t| a + (b - a) * t;
    std::array::from_fn(|i| {
        let top = mix(
            pixels[y0 * width + x0][i],
            pixels[y0 * width + x1][i],
            x - x.floor(),
        );
        let bottom = mix(
            pixels[y1 * width + x0][i],
            pixels[y1 * width + x1][i],
            x - x.floor(),
        );
        mix(top, bottom, y - y.floor())
    })
}

#[inline]
fn sample_erp_p010_rgb(
    p010: &P010Buffer,
    decode: &pano_contracts::Bt709LimitedParameters,
    u: f32,
    v: f32,
) -> [f32; 3] {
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

    decode.decode_rgb(y_10, cb_10, cr_10)
}

#[cfg(all(test, target_os = "macos"))]
mod color_tests {
    use super::*;
    use pano_camera_dji::DisplayTarget;

    // Centers of uniform BT.709 patches in DJI Studio 1.2.41 (34717) full-strength
    // mika.lut2 exports. Includes the saturated Mavic 3 patch sensitive to LUT interpolation.
    const SDR: [[u16; 3]; 4] = [
        [398, 512, 512],
        [552, 324, 518],
        [478, 563, 782],
        [784, 552, 483],
    ];
    fn chart(codes: &[[u16; 3]]) -> Result<P010Buffer> {
        // VideoToolbox can choose a different precision path for thumbnail-sized buffers.
        // Recreate the export chart's 1024×512 working surface.
        let width = 1024;
        let stripe = width / codes.len();
        let mut frame = P010Buffer::allocate(width as u32, 512)?;
        for (i, y) in frame.luma.iter_mut().enumerate() {
            *y = codes[(i % width / stripe).min(codes.len() - 1)][0] << 6;
        }
        for (i, uv) in frame.chroma.chunks_exact_mut(2).enumerate() {
            let code = codes[((2 * i) % width / stripe).min(codes.len() - 1)];
            uv.copy_from_slice(&[code[1] << 6, code[2] << 6]);
        }
        Ok(frame)
    }

    fn check_centers(frame: &P010Buffer, expected: &[[u16; 3]], tolerance: u16) {
        let width = frame.width as usize;
        for (n, &reference) in expected.iter().enumerate() {
            let x = ((2 * n + 1) * width / (2 * expected.len())) & !1;
            let actual = [
                frame.luma[32 * width + x],
                frame.chroma[16 * width + x],
                frame.chroma[16 * width + x + 1],
            ]
            .map(|v| v >> 6);
            assert!(
                actual
                    .into_iter()
                    .zip(reference)
                    .all(|(a, b)| a.abs_diff(b) <= tolerance),
                "patch {n}: {actual:?} vs {reference:?}"
            );
        }
    }

    #[test]
    fn standard_log_matches_studio_sdr10_exports() -> Result<()> {
        let signal = DisplayTarget::Rec709.color();
        let source = chart(&SDR)?;
        let mut read = PixelTransfer::to_rgb_half(source.width, source.height, signal, signal)?;
        let mut write = PixelTransfer::new(source.width, source.height, signal, signal)?;
        let input = read.decode_rgb(&source, pano_contracts::ChromaLocation::Left)?;
        for (spec, reference) in [
            (
                "dlog",
                [
                    [387, 512, 512],
                    [684, 190, 498],
                    [443, 675, 834],
                    [916, 524, 495],
                ],
            ),
            (
                "dlog-mavic3",
                [
                    [385, 512, 510],
                    [699, 162, 526],
                    [258, 467, 954],
                    [910, 522, 484],
                ],
            ),
            (
                "dlog2",
                [
                    [571, 512, 512],
                    [874, 267, 485],
                    [936, 511, 514],
                    [937, 513, 511],
                ],
            ),
        ] {
            let mut options = Options {
                color_lut: spec.to_owned(),
                output_display: Some(DisplayTarget::Rec709),
                ..Options::default()
            };
            let pipeline = crate::resolve_color(&mut options, None, signal, "hvc1")?;
            assert!(options.studio_log_rgb);
            let lut = pipeline.lut.ok_or_else(|| {
                Error::new(domain::RUNTIME, ErrorCode::InternalError, "missing Log LUT")
            })?;
            let rgb: Vec<_> = input.iter().map(|v| lut.sample(*v)).collect();
            check_centers(&write.encode_rgb(&rgb)?, &reference, 1);
        }
        Ok(())
    }

    #[test]
    fn offline_hardware_export_selects_studio_sdr10_policy() {
        use crate::{EncoderPolicy, export_machine_options};
        let studio = |options: &Options| {
            export_machine_options(options)
                .apple_encoder_policy
                .studio_sdr10
        };
        let mut options = Options::default();
        for policy in [EncoderPolicy::Default, EncoderPolicy::Speed] {
            options.encoder_policy = policy;
            assert!(studio(&options));
        }
        for policy in [EncoderPolicy::Realtime, EncoderPolicy::SpeedRealtime] {
            options.encoder_policy = policy;
            assert!(!studio(&options));
        }
        options.encoder_policy = EncoderPolicy::Default;
        options.viewport = true;
        assert!(!studio(&options));
        options.viewport = false;
        options.require_hardware_encoder = false;
        assert!(!studio(&options));
    }

    #[test]
    fn pq_decoder_selects_studio_hvc1_transfer() -> Result<()> {
        let signal = DisplayTarget::Pq1000.color();
        let mut options = Options {
            output_display: Some(DisplayTarget::Rec709),
            ..Options::default()
        };
        let color = crate::resolve_color(&mut options, None, signal, "hvc1")?;
        assert_eq!(options.decoder_output, Some(DisplayTarget::Rec709.color()));
        assert!(color.lut.is_none());
        let input = chart(&[[328, 678, 657], [322, 474, 892], [781, 553, 483]])?;
        let mut transfer =
            PixelTransfer::through_rgb_half(input.width, input.height, signal, color.output)?;
        check_centers(
            &transfer.convert_host(&input, pano_contracts::ChromaLocation::Left)?,
            &[[312, 858, 915], [250, 410, 960], [858, 557, 317]],
            0,
        );
        // Adjacent PQ patches from the Studio export expose a half-pixel chroma shift.
        let edge = chart(&[[295, 554, 860], [568, 457, 400]])?;
        let edge = transfer.convert_host(&edge, pano_contracts::ChromaLocation::Left)?;
        let boundary = 144 * edge.width as usize + 512;
        for (&value, reference) in edge.luma[boundary - 2..boundary + 2]
            .iter()
            .zip([250, 215, 712, 712]) {
            assert!((value >> 6).abs_diff(reference) <= 2);
        }
        let software = crate::resolve_color(&mut options, None, signal, "hev1")?;
        assert!(options.decoder_output.is_none() && software.lut.is_some());
        Ok(())
    }

    #[test]
    fn direct_pq_transfer_matches_rgb_roundtrip_across_frames() -> Result<()> {
        use pano_contracts::ChromaLocation;
        let pq = DisplayTarget::Pq4000.color();
        let sdr = DisplayTarget::Rec709.color();
        let mut frame = chart(&[[295, 554, 860], [568, 457, 400]])?;
        let (w, h) = (frame.width, frame.height);
        let mut direct = PixelTransfer::through_rgb_half(w, h, pq, sdr)?;
        let mut read = PixelTransfer::to_rgb_half(w, h, pq, sdr)?;
        let mut write = PixelTransfer::new(w, h, sdr, sdr)?;
        for location in [
            ChromaLocation::Left,
            ChromaLocation::Center,
            ChromaLocation::Unspecified,
        ] {
            frame.chroma.rotate_left(w as usize + 2);
            let reference = write.encode_rgb(&read.decode_rgb(&frame, location)?)?;
            let actual = direct.convert_host(&frame, location)?;
            assert!(actual.luma == reference.luma, "luma at {location:?}");
            assert!(actual.chroma == reference.chroma, "chroma at {location:?}");
        }
        Ok(())
    }
}
