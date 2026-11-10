// SPDX-License-Identifier: LicenseRef-Proprietary

//! 用 bindgen 从 `third_party/rockchip/include` 下随仓库提供的头文件生成绑定。
//!
//! 绑定在所有平台上生成，依赖它的 provider crate 因此在任何机器上都能编译；
//! 链接指令只在 Linux aarch64 上输出，指向 `third_party/rockchip/linux-aarch64`
//! 中随仓库提供的运行库，与 `cmake/Rockchip.cmake` 的直接链接方式一致。

use std::env;
use std::path::{Path, PathBuf};

/// 一个库的绑定配置。
struct Library {
    /// 头文件子目录名，也是输出文件名。
    name: &'static str,
    /// 运行库文件名（按原文件名链接，不依赖无版本号的符号链接）。
    runtime: &'static str,
    /// 允许生成的函数。
    functions: &'static [&'static str],
    /// 允许生成的类型（枚举常量随类型生成）。
    types: &'static [&'static str],
    /// 允许生成的宏常量。
    vars: &'static [&'static str],
}

const MPP: Library = Library {
    name: "mpp",
    runtime: "librockchip_mpp.so.1",
    functions: &[
        "mpp_create",
        "mpp_init",
        "mpp_destroy",
        // `mpp_buffer.h` 中的同名宏展开到的实际符号。
        "mpp_buffer_get_with_tag",
        "mpp_buffer_put_with_caller",
        "mpp_buffer_inc_ref_with_caller",
        "mpp_buffer_import_with_tag",
        "mpp_buffer_get_ptr_with_caller",
        "mpp_buffer_get_fd_with_caller",
        "mpp_buffer_get_size_with_caller",
        "mpp_buffer_sync_begin_f",
        "mpp_buffer_sync_end_f",
        "mpp_buffer_group_get",
        "mpp_buffer_group_put",
        "mpp_buffer_group_limit_config",
        "mpp_frame_init",
        "mpp_frame_deinit",
        "mpp_frame_get_width",
        "mpp_frame_set_width",
        "mpp_frame_get_height",
        "mpp_frame_set_height",
        "mpp_frame_get_hor_stride",
        "mpp_frame_set_hor_stride",
        "mpp_frame_get_hor_stride_pixel",
        "mpp_frame_get_ver_stride",
        "mpp_frame_set_ver_stride",
        "mpp_frame_get_offset_x",
        "mpp_frame_get_offset_y",
        "mpp_frame_get_fbc_hdr_stride",
        "mpp_frame_get_fmt",
        "mpp_frame_set_fmt",
        "mpp_frame_get_pts",
        "mpp_frame_set_pts",
        "mpp_frame_get_eos",
        "mpp_frame_set_eos",
        "mpp_frame_get_buffer",
        "mpp_frame_set_buffer",
        "mpp_frame_get_buf_size",
        "mpp_frame_get_info_change",
        "mpp_frame_get_discard",
        "mpp_frame_get_errinfo",
        "mpp_frame_get_meta",
        "mpp_packet_init",
        "mpp_packet_init_with_buffer",
        "mpp_packet_deinit",
        "mpp_packet_get_pos",
        "mpp_packet_get_length",
        "mpp_packet_set_length",
        "mpp_packet_get_pts",
        "mpp_packet_set_pts",
        "mpp_packet_get_eos",
        "mpp_packet_set_eos",
        "mpp_packet_is_partition",
        "mpp_packet_is_eoi",
        "mpp_meta_set_packet",
        "mpp_enc_cfg_init",
        "mpp_enc_cfg_deinit",
        "mpp_enc_cfg_set_s32",
    ],
    types: &[
        "MPP_RET",
        "MppApi",
        "MpiCmd",
        "MppCtxType",
        "MppCodingType",
        "MppBufferInfo",
        "MppBufferType",
        "MppBufferMode",
        "MppFrameFormat",
        "MppFrameColorRange",
        "MppFrameColorPrimaries",
        "MppFrameColorTransferCharacteristic",
        "MppFrameColorSpace",
        "MppPollType",
        "MppMetaKey",
        "MppEncRcMode",
    ],
    vars: &["MPP_BUFFER_FLAGS_.*", "MPP_FRAME_FBC_.*"],
};

const RGA: Library = Library {
    name: "rga",
    runtime: "librga.so.2",
    functions: &[
        // `wrapbuffer_fd` 与 `imStrError` 是宏，展开到带 `_t` 后缀的 C 符号；
        // C++ 调用的 7 参数 `improcess` 是 `extern "C"` 版本。
        "wrapbuffer_fd_t",
        "querystring",
        "improcess",
        "imStrError_t",
    ],
    types: &[
        "rga_buffer_t",
        "im_rect",
        "IM_STATUS",
        "IM_USAGE",
        "IM_COLOR_SPACE_MODE",
        "IM_INFORMATION",
        "_Rga_SURF_FORMAT",
    ],
    vars: &[],
};

const RKNN: Library = Library {
    name: "rknn",
    runtime: "librknnrt.so",
    functions: &[
        "rknn_init",
        "rknn_destroy",
        "rknn_query",
        "rknn_set_core_mask",
        "rknn_inputs_set",
        "rknn_run",
        "rknn_outputs_get",
        "rknn_outputs_release",
        "rknn_register_custom_ops",
        "rknn_custom_op_get_op_attr",
    ],
    types: &[
        "rknn_context",
        "rknn_input_output_num",
        "rknn_tensor_attr",
        "rknn_tensor_type",
        "rknn_tensor_format",
        "rknn_tensor_qnt_type",
        "rknn_query_cmd",
        "rknn_core_mask",
        "rknn_input",
        "rknn_output",
        "rknn_custom_op",
        "rknn_custom_op_tensor",
        "rknn_custom_op_context",
        "rknn_custom_op_attr",
        "rknn_target_type",
    ],
    vars: &["RKNN_SUCC", "RKNN_ERR_.*"],
};

fn generate(root: &Path, out: &Path, library: &Library) -> bool {
    let include = root.join("include").join(library.name);
    let wrapper = format!("wrapper_{}.h", library.name);
    println!("cargo:rerun-if-changed={wrapper}");
    println!("cargo:rerun-if-changed={}", include.display());
    let mut builder = bindgen::Builder::default()
        .header(wrapper)
        .clang_arg(format!("-I{}", include.display()))
        .use_core()
        .layout_tests(false)
        .generate_comments(false)
        .derive_default(true)
        .default_enum_style(bindgen::EnumVariation::ModuleConsts);
    for function in library.functions {
        builder = builder.allowlist_function(function);
    }
    for ty in library.types {
        builder = builder.allowlist_type(ty);
    }
    for var in library.vars {
        builder = builder.allowlist_var(var);
    }
    let Ok(bindings) = builder.generate() else {
        println!("cargo:warning=bindgen 无法解析 {} 头文件", library.name);
        return false;
    };
    bindings
        .write_to_file(out.join(format!("{}.rs", library.name)))
        .is_ok()
}

fn main() {
    let Some(manifest) = env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from) else {
        std::process::exit(1);
    };
    let Some(out) = env::var_os("OUT_DIR").map(PathBuf::from) else {
        std::process::exit(1);
    };
    let mut root = manifest.join("../../third_party/rockchip");
    if !root.is_dir() {
        root = manifest.join("../../../third_party/rockchip");
    }
    for library in [&MPP, &RGA, &RKNN] {
        if !generate(&root, &out, library) {
            std::process::exit(1);
        }
    }

    // 与 cmake/Rockchip.cmake 一致：随仓库提供的运行库只适用于 Linux ARM64。
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_os == "linux" && target_arch == "aarch64" {
        let libs = root.join("linux-aarch64");
        println!("cargo:rerun-if-changed={}", libs.display());
        println!("cargo:rustc-link-search=native={}", libs.display());
        for library in [&MPP, &RGA, &RKNN] {
            println!("cargo:rustc-link-lib=dylib:+verbatim={}", library.runtime);
        }
    }
}
