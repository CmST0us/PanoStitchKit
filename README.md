# PanoStitchKit

PanoStitchKit 是一个高性能双鱼眼全景视频拼接 SDK，使用 Rust 实现，按 Cargo workspace 组织。输入为 DJI OQ101/OQ102 录制的 OSV 文件，输出为等距柱状投影的 HEVC MP4。处理链包括 OSV 解复用、硬件解码、光流拼接、逐列颜色补偿、增稳旋转、硬件编码和 MP4 封装。

算法资源取自 macOS DJI Studio 1.2.41（34717）。Apple Silicon 可在工作台选择“智能增强”，或用 CLI 的 `--smart-stitch` 启用双层光流和接缝色彩补偿。模型随仓库提供，运行时无需安装 DJI Studio。拼接模式与验证范围见 [CLI 文档](docs/cli.md#11-拼接模式)。

工作台与 CLI 支持机型专用 D-Log M 还原、Rec.709/HLG/PQ 显示变换，以及 Apple Silicon 的智能 HDR 增强。参数与 PQ 参考亮度见[色彩管理](docs/cli.md#色彩管理)。

## 1. Crate 架构对照

| C++ target | crate | 目录 |
| --- | --- | --- |
| `pano_core` | `pano-core` | `crates/core` |
| `pano_contracts` | `pano-contracts` | `crates/contracts` |
| `pano_platform` | `pano-platform` | `crates/platform` |
| `pano_runtime` | `pano-runtime` | `crates/runtime` |
| `pano_kit` | `pano-kit` | `crates/kit` |
| `pano_video_protocol` | `pano-video` | `crates/video` |
| `pano_interop_dmabuf` | `pano-interop-dmabuf` | `crates/interop-dmabuf` |
| `pano_interop_negotiator` | `pano-interop-negotiator` | `crates/interop-negotiator` |
| `pano_host_provider` | `pano-provider-host` | `crates/provider-host` |
| `pano_provider_metal` | `pano-provider-metal` | `crates/provider-metal` |
| `pano_provider_gles` | `pano-provider-gles` | `crates/provider-gles` |
| `pano_provider_apple_video` | `pano-provider-apple-video` | `crates/provider-apple-video` |
| `pano_provider_apple_coreml` | `pano-provider-apple-coreml` | `crates/provider-apple-coreml` |
| `pano_provider_rockchip_{mpp,rga,rknn}` | `pano-provider-rockchip-{mpp,rga,rknn}` | `crates/provider-rockchip-*` |
| `pano_provider_nvidia` | `pano-provider-nvidia` | `crates/provider-nvidia` |
| （NVIDIA 原生绑定） | `pano-sys-nvidia` | `crates/sys-nvidia` |
| `pano_container_*` | `pano-container-*` | `crates/container-*` |
| `pano_camera_dji` | `pano-camera-dji` | `crates/camera-dji` |
| `pano_recipe_studio`（含 `_gles`、`_metal`） | `pano-recipe-studio` | `crates/recipe-studio` |
| `pano_recipe_traditional`（含 `_gles`、`_metal`） | `pano-recipe-traditional` | `crates/recipe-traditional` |
| `pano_recipe_highprecision` | `pano-recipe-highprecision` | `crates/recipe-highprecision` |
| `pano_assembly` | `pano-assembly` | `crates/assembly` |
| `apps/cli` | `pano-cli`（二进制 `pano-export`、`pano-inspect`） | `crates/cli` |
| 工作台核心库 / FFI | `pano-workbench`（静态库 + C ABI，驱动 Qt 6 工作台） | `crates/workbench` |
| 工作台 GUI | `pano-workbench-qt`（基于 Qt 6 QML + QRhi 的 16:9 全景视频编辑器） | `apps/workbench-qt` |
| 原生库绑定 | `pano-sys-*` | `crates/sys-*` |

C++ 中按平台分开的 `_gles`、`_metal` target 合并为同一 crate 的 cargo feature（`gles`、`metal`）。

## 2. 编码规范

规范以 Linux 内核 `Documentation/rust/coding-guidelines.rst` 为基础，运行时使用 `std`。

### 2.1 格式与 lint

- 代码必须通过 `cargo fmt --check`（配置见 `rustfmt.toml`）。
- 代码必须通过 `cargo clippy --all-targets`，零警告。lint 级别统一在根 `Cargo.toml` 的 `[workspace.lints]` 中配置，每个 crate 只写 `[lints] workspace = true`，不在 crate 内放宽。
- 确有理由需要局部放宽某条 lint 时，用 `#[expect(clippy::xxx, reason = "...")]` 并写明原因，不使用 `#[allow]`。
- 每个源文件第一行是 `// SPDX-License-Identifier: LicenseRef-Proprietary`。

### 2.2 unsafe

- 每个 `unsafe` 块前一行写 `// SAFETY:` 注释，说明为什么这里的前置条件成立。
- 每个 `unsafe fn` 和 `unsafe trait` 的文档里有 `# Safety` 一节，说明调用方必须满足的条件。
- 一个 `unsafe` 块只包含一个不安全操作（`clippy::multiple_unsafe_ops_per_block`）。
- 结构体的不变量写在类型文档的 `# Invariants` 一节；维护不变量的语句前写 `// INVARIANT:` 注释。
- 原生库的原始绑定只出现在 `pano-sys-*` crate 中；其余 crate 通过安全封装使用它们。

### 2.3 错误与 panic

- 所有可失败的操作返回 `pano_core::Result<T>`，错误用 `pano_core::Error` 描述，保留 domain、code、message 与上下文。
- 禁止 `unwrap`、`expect`、`panic!`、`todo!`、`unimplemented!`、`unreachable!`（由 clippy 强制）。
- 数组索引只用于已在入口处校验过尺寸的缓冲；来自外部数据（文件、元数据、设备返回值）的偏移和长度一律用 `get`、`checked_*` 访问。
- 整数运算在可能溢出的位置使用 `checked_*` 或 `try_from`，不依赖 release 模式下的环绕。

### 2.4 文档

- 每个公开项都有 `///` 文档注释（`missing_docs` 为 deny）。
- 可失败的公开函数在文档中写 `# Errors` 一节。
- 模块开头用 `//!` 说明模块的职责与约定。
- 注释用中文，说明"为什么"，不复述代码。

### 2.5 命名

- 遵循 Rust API Guidelines：类型 `UpperCamelCase`，函数与变量 `snake_case`，常量 `SCREAMING_SNAKE_CASE`。
- C++ 中的 `xxxID` 改为 `XxxId`，`camelCase` 函数名改为 `snake_case`，枚举值改为 `UpperCamelCase`。
- 有副作用的构造函数命名为 `new`、`open`、`create`；`make` 前缀不保留。

## 3. 数值等价

- 浮点运算的求值顺序、中间类型（`f32` / `f64`）和整数舍入方式必须与 C++ 源码逐字一致。
- C++ 显式调用的 `fma`、`std::fma`、Metal `fma` 在 Rust 中写成 `mul_add`。
- 不在 Rust 中模拟 C++ 编译器的隐式浮点收缩。C++ 中关闭了收缩（`-ffp-contract=off` 或 `#pragma clang fp contract(off)`）的代码，Rust 版本应逐位一致；其余代码允许最低有效位级别的差异，由成片对比判定。
- MSL 和 GLSL 着色器源码原样保留为 `.metal`、`.glsl` 文件，用 `include_str!` 引入。
- C++ 中以 `.inc` 形式嵌入的大型数据表转换为二进制文件，用 `include_bytes!` 引入，并在加载时校验长度。

## 4. 原生库绑定

- 所有原生库绑定都由 bindgen 从 C 头文件生成，位于 `pano-sys-*` crate 的 `build.rs`。
- Metal 与 Core ML 通过 Objective-C 运行时调用（`objc_msgSend`、`sel_registerName`），绑定由 bindgen 从 `objc/runtime.h` 与 `objc/message.h` 生成。
- 运行时加载的库用 bindgen 的 `dynamic_library_name` 生成 `libloading` 风格的加载器结构体；平台库通过 `dlopen` 在运行时加载，与 C++ 实现一致：所有 crate 在所有平台上都能编译，缺少硬件或库时在运行时报告不可用。

## 5. 构建

```sh
# 编译并构建整个 Rust 工作区（含 libpano_workbench.a 静态库）
cargo build --release

# 构建并运行 Qt 6 QML 全景视频工作台
cmake -S apps/workbench-qt -B apps/workbench-qt/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build apps/workbench-qt/build
./apps/workbench-qt/build/bin/pano-workbench-qt

# 代码静态分析与格式检查
cargo clippy --all-targets
cargo fmt --check
```
