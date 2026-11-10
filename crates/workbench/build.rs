// SPDX-License-Identifier: LicenseRef-Proprietary

//! `PanoStitchKit` 全景工作台构建脚本。
//!
//! 编译 Slint UI 模板 `ui/appwindow.slint`。

fn main() {
    if let Err(e) = slint_build::compile("ui/appwindow.slint") {
        eprintln!("编译 Slint UI 模板失败: {e}");
        std::process::exit(1);
    }
}
