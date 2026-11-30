// SPDX-License-Identifier: LicenseRef-Proprietary

//! 用 pkg-config 定位 FFmpeg，再用 bindgen 从其头文件生成绑定。
//!
//! 直接调用 `pkg-config` 可执行文件而不是引入 pkg-config crate：只需要
//! `--cflags` 与 `--libs` 两次查询，输出格式稳定。关闭 `ffmpeg` feature 时
//! 什么也不做，crate 编译为空。

use std::env;
use std::path::PathBuf;
use std::process::Command;

/// 需要的三个库，顺序与链接顺序一致（被依赖的在后）。
const PACKAGES: [&str; 3] = ["libavformat", "libavcodec", "libavutil"];

/// 调用 pkg-config 并返回按空白切分的参数。
fn pkg_config(program: &str, query: &str) -> Result<Vec<String>, String> {
    let output = Command::new(program)
        .arg(query)
        .args(PACKAGES)
        .output()
        .map_err(|error| format!("无法运行 {program}：{error}"))?;
    if !output.status.success() {
        return Err(format!(
            "{program} {query} 失败：{}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let text = String::from_utf8(output.stdout)
        .map_err(|_| format!("{program} {query} 的输出不是 UTF-8"))?;
    Ok(text.split_whitespace().map(str::to_owned).collect())
}

fn generate() -> Result<(), String> {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_LIBDIR");
    if env::var_os("CARGO_FEATURE_FFMPEG").is_none() {
        return Ok(());
    }

    let program = env::var("PKG_CONFIG").unwrap_or_else(|_| "pkg-config".to_owned());
    let cflags = pkg_config(&program, "--cflags")?;
    let libs = pkg_config(&program, "--libs")?;

    for flag in &libs {
        if let Some(path) = flag.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={path}");
        } else if let Some(name) = flag.strip_prefix("-l") {
            println!("cargo:rustc-link-lib={name}");
        }
    }

    // 只把头文件搜索路径与宏定义交给 clang，其余编译选项与绑定生成无关。
    let clang_args = cflags
        .iter()
        .filter(|flag| flag.starts_with("-I") || flag.starts_with("-D"))
        .cloned();

    let bindings = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_args(clang_args)
        .use_core()
        .layout_tests(false)
        .generate_comments(false)
        .default_enum_style(bindgen::EnumVariation::Consts)
        .prepend_enum_name(false)
        // 解复用。
        .allowlist_function("avformat_open_input|avformat_close_input|avformat_find_stream_info|av_read_frame|av_seek_frame")
        // 封装。
        .allowlist_function("avformat_alloc_output_context2|avformat_free_context")
        .allowlist_function("avformat_new_stream|avformat_write_header|av_write_trailer")
        .allowlist_function("av_write_frame|av_interleaved_write_frame")
        .allowlist_function("avio_open|avio_closep|avio_alloc_context|avio_context_free|avio_flush")
        // AVPacket 与图像/单轨视频解码（PNG/MJPEG 配件遮罩、2:1 ERP 直通及单轨 LRF）。
        .allowlist_function("av_packet_alloc|av_packet_free|av_packet_unref")
        .allowlist_function("av_new_packet|av_packet_new_side_data|av_packet_side_data_add")
        .allowlist_function("av_dovi_alloc|av_content_light_metadata_alloc|av_ambient_viewing_environment_alloc")
        .allowlist_function("avcodec_find_decoder|avcodec_alloc_context3|avcodec_parameters_to_context|avcodec_open2|avcodec_flush_buffers")
        .allowlist_function("avcodec_send_packet|avcodec_receive_frame|avcodec_free_context")
        .allowlist_function("av_frame_alloc|av_frame_free")
        // libavutil。
        .allowlist_function("av_strerror|av_mallocz|av_free|av_channel_layout_default")
        .allowlist_type("AVFormatContext|AVStream|AVCodecParameters|AVPacket")
        .allowlist_type("AVCodec|AVCodecContext|AVFrame")
        .allowlist_type("AVPacketSideData|AVPacketSideDataType|AVRational|AVChannelLayout")
        .allowlist_type("AVCodecID|AVMediaType|AVPixelFormat|AVFieldOrder|AVChromaLocation")
        .allowlist_type("AVColorPrimaries|AVColorTransferCharacteristic|AVColorSpace|AVColorRange")
        .allowlist_var("AV_ERROR_MAX_STRING_SIZE|AV_INPUT_BUFFER_PADDING_SIZE|AV_TIME_BASE")
        .allowlist_var("AVFMT_NOFILE|AVFMT_AVOID_NEG_TS_DISABLED|AVIO_FLAG_WRITE")
        .allowlist_var("AV_PKT_FLAG_KEY|AV_PKT_FLAG_CORRUPT|AV_PKT_FLAG_DISCARD")
        .allowlist_var("AV_PROFILE_HEVC_MAIN|AV_PROFILE_HEVC_MAIN_10|AV_PROFILE_AAC_LOW")
        .allowlist_var("LIBAVFORMAT_VERSION_MAJOR|LIBAVCODEC_VERSION_MAJOR|LIBAVUTIL_VERSION_MAJOR")
        .allowlist_var("AVSEEK_SIZE|AVSEEK_FORCE|AVSEEK_FLAG_BACKWARD|AVFMT_FLAG_CUSTOM_IO")
        .allowlist_var("PANO_AVERROR_EOF|PANO_AV_NOPTS_VALUE|PANO_AMBIENT_SIDE_DATA|FF_COMPLIANCE_UNOFFICIAL")
        .generate()
        .map_err(|error| format!("bindgen 无法解析 wrapper.h：{error}"))?;

    let out = env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| "缺少 OUT_DIR".to_owned())?;
    bindings
        .write_to_file(out.join("bindings.rs"))
        .map_err(|error| format!("无法写出绑定：{error}"))
}

fn main() {
    if let Err(message) = generate() {
        println!("cargo:warning=pano-sys-ffmpeg: {message}");
        println!(
            "cargo:warning=需要 FFmpeg（libavformat/libavcodec/libavutil）的开发文件与 pkg-config；\
             或以 --no-default-features 关闭 ffmpeg feature"
        );
        std::process::exit(1);
    }
}
