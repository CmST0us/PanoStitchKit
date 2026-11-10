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
    for stage in STAGES {
        println!("cargo:rerun-if-changed=shaders/global_rotation_{stage}.air.ll");
    }

    if env::var("CARGO_CFG_TARGET_VENDOR").as_deref() != Ok("apple") {
        return Ok(());
    }
    let (Some(assembler), Some(linker)) = (find_tool("air-as"), find_tool("metallib")) else {
        // 与 CMake 的 `message(STATUS ...)` 一样只是一条信息，不是警告。
        return Ok(());
    };

    let out = PathBuf::from(env::var("OUT_DIR").map_err(|error| error.to_string())?);
    let sources = PathBuf::from(env::var("CARGO_MANIFEST_DIR").map_err(|error| error.to_string())?)
        .join("shaders");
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
        .arg(out.join("psk_global_rotation.metallib")))?;
    println!("cargo:rustc-cfg=pano_metal_embedded_global_rotation_air");
    Ok(())
}

/// `xcrun --sdk macosx --find <tool>`。返回值必须是一个存在的文件。
fn find_tool(tool: &str) -> Option<PathBuf> {
    let output = Command::new("xcrun")
        .args(["--sdk", "macosx", "--find", tool])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let path = PathBuf::from(text.trim());
    Path::exists(&path).then_some(path)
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
