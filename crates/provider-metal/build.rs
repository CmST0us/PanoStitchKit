// SPDX-License-Identifier: LicenseRef-Proprietary

//! 把全局旋转的两份 `.air.ll` 汇成 metallib，供 `include_bytes!` 嵌入。
//!
//! 与 C++ 的 `cmake/MetalTools.cmake` 加 `scripts/build_global_rotation_air.py` 逐步对应：
//!
//! 1. 只在 Apple 目标上尝试；用 `xcrun --sdk macosx --find` 探测 `air-as` 与 `metallib`，
//!    任一找不到时**不失败**，只是不嵌入——那时 `prepare_global_rotation` 如实返回
//!    unsupported，而"调用方自己给 AIR"那条仍然可用。
//! 2. 工具都在时，`air-as` 把 vertex、fragment 两份 `.air.ll` 各汇成 `.air`，`metallib`
//!    把它们链成一份 metallib，写进 `OUT_DIR`。工具找到了却执行失败是构建错误，与
//!    `CMake` 的 custom command 失败一致。
//! 3. 成功时打开 `pano_metal_embedded_global_rotation_air` 这个 cfg，对应 C++ 的
//!    `PANO_METAL_EMBEDDED_GLOBAL_ROTATION_AIR=1`。

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const STAGES: [&str; 2] = ["vertex", "fragment"];

fn main() -> Result<(), String> {
    println!("cargo::rustc-check-cfg=cfg(pano_metal_embedded_global_rotation_air)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    for stage in STAGES {
        println!("cargo:rerun-if-changed=shaders/global_rotation_{stage}.air.ll");
    }
    println!("cargo:rerun-if-changed=shaders/psk_global_rotation.metallib");

    if env::var("CARGO_CFG_TARGET_VENDOR").as_deref() != Ok("apple") {
        return Ok(());
    }
    let out = PathBuf::from(env::var("OUT_DIR").map_err(|error| error.to_string())?);
    let sources = PathBuf::from(env::var("CARGO_MANIFEST_DIR").map_err(|error| error.to_string())?)
        .join("shaders");
    let out_metallib = out.join("psk_global_rotation.metallib");

    let developers = candidate_developer_dirs();
    let (Some(assembler), Some(linker)) = (
        find_tool("air-as", &developers),
        find_tool("metallib", &developers),
    ) else {
        let prebuilt = sources.join("psk_global_rotation.metallib");
        if prebuilt.is_file() {
            std::fs::copy(&prebuilt, &out_metallib)
                .map_err(|error| format!("无法复制预构建 metallib：{error}"))?;
            println!("cargo:rustc-cfg=pano_metal_embedded_global_rotation_air");
        }
        return Ok(());
    };

    let mut objects = Vec::new();
    for stage in STAGES {
        let object = out.join(format!("{stage}.air"));
        run(Command::new(&assembler)
            .arg(sources.join(format!("global_rotation_{stage}.air.ll")))
            .arg("-o")
            .arg(&object))?;
        objects.push(object);
    }
    run(Command::new(&linker)
        .args(&objects)
        .arg("-o")
        .arg(&out_metallib))?;
    println!("cargo:rustc-cfg=pano_metal_embedded_global_rotation_air");
    Ok(())
}

/// 候选 Developer 目录，按优先级排列。
///
/// `None` 表示用继承环境（含调用方设的 `DEVELOPER_DIR`）直接跑 `xcrun`。随后补上
/// `DEVELOPER_DIR`、`xcode-select -p` 的指向，以及 `/Applications` 下所有 `Xcode*.app`。
/// 关键场景：`xcode-select` 指向 Command Line Tools 时，CLT **没有** Metal 离线工具
/// （`air-as` / `metallib`），但同机安装的 Xcode.app 有——逐个探测，找到为止，于是无需
/// 调用方手动设 `DEVELOPER_DIR` 也能嵌入全局旋转 AIR。
fn candidate_developer_dirs() -> Vec<Option<String>> {
    let mut dirs: Vec<Option<String>> = vec![None];
    if let Ok(dir) = env::var("DEVELOPER_DIR") {
        if !dir.is_empty() {
            dirs.push(Some(dir));
        }
    }
    if let Ok(output) = Command::new("xcode-select").arg("-p").output() {
        if output.status.success() {
            if let Ok(text) = String::from_utf8(output.stdout) {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    dirs.push(Some(trimmed.to_string()));
                }
            }
        }
    }
    if let Ok(entries) = std::fs::read_dir("/Applications") {
        let mut apps: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                let named_xcode = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("Xcode"));
                let is_app = path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("app"));
                named_xcode && is_app
            })
            .collect();
        apps.sort();
        for app in apps {
            dirs.push(Some(
                app.join("Contents/Developer")
                    .to_string_lossy()
                    .into_owned(),
            ));
        }
    }
    dirs
}

/// 在候选 Developer 目录里逐个跑 `xcrun --sdk macosx --find <tool>`，返回第一个存在的文件。
fn find_tool(tool: &str, developers: &[Option<String>]) -> Option<PathBuf> {
    for developer in developers {
        let mut command = Command::new("xcrun");
        command.args(["--sdk", "macosx", "--find", tool]);
        if let Some(dir) = developer {
            command.env("DEVELOPER_DIR", dir);
        }
        let Ok(output) = command.output() else {
            continue;
        };
        if !output.status.success() {
            continue;
        }
        let Ok(text) = String::from_utf8(output.stdout) else {
            continue;
        };
        let path = PathBuf::from(text.trim());
        if Path::exists(&path) {
            return Some(path);
        }
    }
    None
}

fn run(command: &mut Command) -> Result<(), String> {
    let status = command
        .status()
        .map_err(|error| format!("无法执行 {command:?}：{error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{command:?} 失败：{status}"))
    }
}
