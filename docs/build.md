# 构建与安装

## 1. 依赖

| 依赖 | macOS arm64 | Linux RK3588 | Linux x86_64 + NVIDIA | 其他平台（`sdk-only`） |
| --- | --- | --- | --- | --- |
| CMake 3.20+、C++20 编译器、Zlib | 需要 | 需要 | 需要 | 需要 |
| Ninja | 预设使用 | 预设使用 | 预设使用 | 预设使用 |
| pkg-config、FFmpeg（libavformat、libavcodec、libavutil） | 需要 | 需要 | 需要 | 不需要 |
| Xcode 与 Metal Toolchain（`air-as`、`metallib`） | 需要 | — | — | — |
| Python 3 | 构建时生成 Metal 库 | — | — | — |
| EGL/GLES 开发头 | — | 需要 | 可选（GLES 探测） | — |
| MPP、RGA、RKNN 用户态库 | — | 随仓库提供 | — | — |
| NVIDIA 驱动（libcuda / libnvcuvid / libnvidia-encode） | — | — | 运行时加载，不链接 | — |
| 内核驱动与设备访问权限 | — | 系统提供 | 系统提供 | — |

如果缺少导出命令所需的依赖，CMake 会在配置阶段报错。

### macOS

```sh
brew install cmake ninja pkg-config ffmpeg python
xcrun --find air-as && xcrun --find metallib
```

如果 `air-as` 或 `metallib` 不存在，执行 `xcodebuild -downloadComponent MetalToolchain` 安装。目前只支持 Apple Silicon（arm64），不支持 Intel 和 Universal 构建。

### Linux RK3588

```sh
sudo apt-get install --no-install-recommends build-essential cmake ninja-build pkg-config \
  zlib1g-dev libavformat-dev libavcodec-dev libavutil-dev libegl-dev libgles-dev
```

随仓库提供的 MPP、RGA 用户态库要求 glibc 2.38 或更高版本（Ubuntu 24.04），RKNN runtime 版本为 2.3.2。内核驱动和 GPU/NPU 设备的访问权限由系统提供。

### Linux x86_64 + NVIDIA

```sh
sudo apt-get install --no-install-recommends build-essential pkg-config \
  zlib1g-dev libavformat-dev libavcodec-dev libavutil-dev
```

NVIDIA 的三个用户态库（`libcuda.so.1`、`libnvcuvid.so.1`、`libnvidia-encode.so.1`）由
驱动安装器提供，运行时 `dlopen`，构建期不需要 CUDA Toolkit。NVENC/NVDEC 头文件随仓库
提供在 `third_party/nvidia/include`（FFmpeg nv-codec-headers，MIT）。bindgen 需要
libclang；发行版的 `libclang-dev` 即可。

工作台 GUI（`apps/workbench-qt`）基于 Qt 6 QML + QRhi 构建，静态链接 `crates/workbench` 产出的 `libpano_workbench.a`。可直接通过一键脚本完成构建与清理：

```sh
# 一键校验资源并构建 CLI（pano-export / pano-inspect）与 Qt 6 工作台 GUI
./scripts/build.sh

# 一键清理编译缓存（支持 --dry-run 预览、--qt-only 或 --rust-only）
./scripts/clean.sh
```

也可以分步手动执行：

```sh
# 1. 构建 Rust 核心与导出工具
cargo build --release -p pano-cli -p pano-workbench

# 2. 构建并运行 Qt 6 QML 工作台（macOS 需安装 qtbase/qtdeclarative/qtshadertools；Linux 需 Qt 6 Quick + ShaderTools）
cmake -S apps/workbench-qt -B apps/workbench-qt/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build apps/workbench-qt/build
./apps/workbench-qt/build/bin/pano-workbench-qt
```

GUI 的导出按钮在探测到 NVENC 时走 `pano-export --ai-flow --seam-width 960` 硬件路径
（NVDEC 解码 + NVENC Main10 编码）；预览/播放器的双目解码在 NVIDIA 上走 NVDEC。

在 NVIDIA 上导出普通和 AI Main10 视频时，执行计划中的 `nvidia.nvdec.decode` 可直接交出 CUDA P010 面，`studio.cuda_p010_to_gles` 将双眼转换为 RGBA16F 纹理。输出端由 `studio.gles_cuda_p010` 将全景转为 NVENC 所需的 CUDA P010。普通模式在 GPU 上准备光流小图、变形并校正曝光，再把纹理交给多频段融合。AI 模式在 GPU 上复用变形纹理做统计和补偿融合。普通光流求解、AI 动态接缝和时序处理仍能从本机 CPU 指令集优化中受益。

```sh
RUSTFLAGS='-C target-cpu=native' cargo build --release -p pano-cli -p pano-workbench
cmake --build apps/workbench-qt/build
./apps/workbench-qt/build/bin/pano-workbench-qt
```

该产物面向构建机器的 CPU；分发到其他 CPU 时使用普通 release 构建。
后续通过 Cargo 重建时需保留同样的 `RUSTFLAGS`，否则会恢复通用指令集构建。
性能测量应使用 release，并通过 `PANO_PROFILE=1` 查看各 stage 的实际耗时。
CUDA MIL 的逐算子计时会同步 GPU，因此最终吞吐量需在关闭该环境变量后测量。

P010 → RGBA16Float 的主机转换会在运行时检测 AVX2、FMA、F16C，满足条件时一次处理
8 个像素；其他 CPU 与行尾不足 8 像素的部分继续使用标量实现。此优化在通用 release
构建中也生效，保持原来的 BT.709 矩阵、clamp 和 binary16 舍入规则。

离屏预览基准（固定一帧素材、1280×640、预热后改变视角重绘 12 次，包含像素 hash）：

```sh
RUSTFLAGS='-C target-cpu=native' cargo run --release -p pano-workbench \
  --example preview_bench -- /path/to/input.OSV
```

该基准单独输出预览准备时间与各模式的平均重绘时间，不包含视频解码和 GUI 呈现时间，
不能直接当作播放帧率。

NVIDIA GPU 回归测试（需要实际驱动与 GPU，默认测试会跳过）：

```sh
cargo test -p pano-provider-nvidia --test mil_graph -- --ignored
```

## 2. 预设

| 预设 | 平台 | 产物 |
| --- | --- | --- |
| `macos` | macOS arm64 | SDK、`pano-export`、`pano-inspect`，输出到 `build/macos/` |
| `macos-xcode` | macOS arm64 | Xcode 工程，输出到 `build/macos-xcode/` |
| `linux-rk3588` | Linux ARM64 | SDK 与 CLI，使用随仓库提供的 Rockchip 运行库 |
| `sdk-only` | 任意 | 可移植 SDK 库，不含 CLI |
| `modules` | 任意 | 仅构建平台中立模块 |
| `release` | 自动检测 | 按当前平台构建 |

```sh
cmake --preset <name>
cmake --build --preset <name> --parallel 4
```

不使用预设时：

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel 4
```

### Xcode

```sh
cmake --preset macos-xcode
open build/macos-xcode/PanoStitchKit.xcodeproj
```

生成的工程包含 `panostitchkit`、`pano-export`、`pano-inspect` 三个 scheme。运行 `pano-export` 时，要在 scheme 的 Arguments 中填入输入、输出和 `--resources`。Debug 与 Release 的产物分别输出到 `bin/<配置>/` 和 `lib/<配置>/`。

## 3. CMake 选项

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `PANOSTITCHKIT_PLATFORM` | 自动检测 | `macos`、`rk3588` 或 `portable` |
| `PANOSTITCHKIT_BUILD_CLI` | `portable` 时为 OFF，其余为 ON | 构建 `pano-export` 与 `pano-inspect` |
| `PANOSTITCHKIT_ENABLE_FFMPEG_OSV_DEMUX` | ON | OSV 解复用 |
| `PANOSTITCHKIT_ENABLE_FFMPEG_HEVC_MP4_MUX` | ON | MP4 封装 |
| `PANOSTITCHKIT_ENABLE_GLES_GPU` | ON | EGL/GLES 后端 |
| `PANOSTITCHKIT_USE_BUNDLED_ROCKCHIP` | `rk3588` 时为 ON | 使用 `third_party/rockchip` 中的运行库 |
| `PANOSTITCHKIT_{MPP,RGA,RKNN}_INCLUDE_DIR` / `_LIBRARY` | 随仓库提供的路径 | 手动指定 Rockchip 头文件与库 |
| `PANOSTITCHKIT_INSTALL_RESOURCES` | ON | 安装算法数据与模型 |
| `PANOSTITCHKIT_STUDIO_RESOURCE_ROOT` | `resources/studio` | 算法数据目录 |
| `PANOSTITCHKIT_MODEL_ROOT` | `resources/models` | Linux 转换模型目录 |
| `PANOSTITCHKIT_MODULES_ONLY` | OFF | 仅构建平台中立模块 |

如果要改用系统中的 Rockchip 运行库，需要在一个新的构建目录中配置：

```sh
cmake -S . -B build/system-runtime -DPANOSTITCHKIT_PLATFORM=rk3588 \
  -DPANOSTITCHKIT_USE_BUNDLED_ROCKCHIP=OFF \
  -DCMAKE_PREFIX_PATH=/path/to/rockchip/runtime
```

## 4. 资源校验

配置和编译阶段都会按 `SHA256SUMS` 校验运行资源，文件缺失或内容不符时构建中断。也可以单独执行校验：

```sh
cmake --build build/macos --target verify-resources
```

macOS 只校验和安装共用的算法数据，不需要 `resources/models/` 中的 Linux 模型。

## 5. 安装

```sh
cmake --install build/macos --prefix /path/to/PanoStitchKit
```

| 路径 | 内容 |
| --- | --- |
| `bin/` | `pano-export`、`pano-inspect`（启用 CLI 时） |
| `include/` | 公开头文件 |
| `lib/` | 静态库与 CMake 包配置 |
| `lib/PanoStitchKit/` | Rockchip 用户态库（仅 RK3588；CLI 通过相对 RPATH 加载） |
| `share/PanoStitchKit/studio/` | 算法数据 |
| `share/PanoStitchKit/models/` | RKNN 模型（仅 Linux） |

安装包可以整体移动到其他目录，资源路径由包配置根据安装位置计算。以下运行时依赖由目标系统提供：

- macOS：系统 framework，以及与构建时兼容的 FFmpeg 动态库。
- Linux：FFmpeg、Zlib、libc、libstdc++ 和内核驱动。
