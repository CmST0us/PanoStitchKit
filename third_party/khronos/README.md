# Khronos EGL/GLES 头文件

GLES provider 的 Rust 绑定由 bindgen 从这些头文件生成（`rust/crates/sys-gles`）。运行时 EGL 与 GLES 通过 `dlopen` 加载，这里的头文件只用于生成绑定，不参与链接。

| 路径 | 来源 |
| --- | --- |
| `include/EGL/`、`include/KHR/` | KhronosGroup/EGL-Registry `main` 分支 `api/` 目录 |
| `include/GLES2/`、`include/GLES3/` | KhronosGroup/OpenGL-Registry `main` 分支 `api/` 目录 |

许可证见各头文件开头的声明。
