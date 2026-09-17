# PanoStitchKit

C++20 双鱼眼视频拼接 SDK，提供 OSV 解码、传统光流/AI 拼接、颜色补偿、增稳和 MP4 导出。
算法资源以 DJI Studio 1.2.11 build 28782 为基准，运行无需安装 DJI Studio。

## 支持平台

| 平台 | 后端 | 拼接模式 | 默认输出 |
| --- | --- | --- | --- |
| macOS Apple Silicon | VideoToolbox / Core ML / Metal | 普通 PISFlowAB、可选 AI 光流、高精度 NN | 7680×3840，HEVC Main10，仅视频 |
| Linux RK3588 / ARM64 | MPP / RKNN FP16 / GLES / RGA | 普通 PISFlowAB、可选 AI 光流 | 3840×1920，HEVC 8-bit，支持的 AAC 音轨 |
| 其他 Linux | 可移植算法与 API | `sdk-only` 构建 | 不提供完整 NN 视频导出命令 |

输入为带标定和 IMU 元数据的 OQ101/OQ102 OSV，双路视频尺寸为 3840×3840。
高精度路径尚未覆盖所有机型和输入。当前不保证跨平台逐像素一致或实时导出，
详见 [支持范围](docs/platforms.md)。

## 构建与导出

需要 CMake 3.20+、Ninja、C++20 编译器、Zlib、pkg-config 和 FFmpeg 开发库。
模型、标定、遮罩和平台算法资源随仓库提供。

```sh
git clone https://github.com/CmST0us/PanoStitchKit.git
cd PanoStitchKit
```

### macOS Apple Silicon

需要 Xcode 及 Metal Toolchain。系统依赖安装见 [macOS 构建说明](docs/build.md#macos-arm64)。

```sh
cmake --preset macos
cmake --build --preset macos --parallel 4
build/macos/bin/pano-export input.OSV output.mp4 \
    --resources resources/dji-studio/1.2.11-build28782 \
    --output 3840x1920
```

不加模式参数时对齐 DJI Studio UI 的“普通拼接”，使用无模型的
`PISFlowAB`。添加 `--ai-flow` 使用内部 AI 光流，添加
`--high-precision` 使用高精度 NN。当前未验证 Intel Mac 和 Universal 构建。
部署时需要兼容的 FFmpeg 动态库；SDK 不包含 Homebrew 依赖。

### Linux RK3588

需要可用的 MPP、RGA、NPU 和硬件 GLES 驱动，以及设备访问权限。
随附用户态库要求 glibc 2.38+，RKNN runtime 为 2.3.2；已在 Ubuntu 24.04 上验证。
驱动与系统依赖安装见 [RK3588 构建说明](docs/build.md#linux-rk3588--arm64)。

```sh
cmake --preset linux-rk3588
cmake --build --preset linux-rk3588 --parallel 6
build/linux-rk3588/bin/pano-export input.OSV output.mp4 \
    --resources resources/dji-studio/1.2.11-build28782 \
    --ai-flow \
    --rknn-model resources/models/ordinary-fp16.rknn \
    --output 3840x1920
```

使用 NPU AI 光流时显式传入 `--ai-flow --rknn-model`，并检查启动时的后端报告。
默认接缝宽度为 960；`--seam-width` 与输出分辨率独立。
当前 CLI 不支持高精度 NN 或 Main10 编码；音频支持标准 2-byte AAC-LC 配置的单、双声道包复制。
安装包包含 Rockchip 用户态库，FFmpeg、系统运行库和内核驱动由目标系统提供。

### 其他 Linux

```sh
cmake --preset sdk-only
cmake --build --preset sdk-only --parallel 4
```

该配置用于接入可移植算法与 API，不要求 Rockchip 硬件，不构建视频导出 CLI。

### 导出参数

两端导出命令均需显式指定 `--resources`。`--frames 60` 仅导出前 60 帧，
`--output 3840x1920` 设置输出全景尺寸，不改变输入双鱼眼尺寸。

## SDK 接入

安装对应平台的构建产物，例如：

```sh
cmake --install build/macos --prefix "$PWD/dist/PanoStitchKit"
```

RK3588 使用 `build/linux-rk3588`，可移植构建使用 `build/sdk-only`。
安装目录包含库、公开头文件及对应平台资源；启用 CLI 的构建还包含导出和检查命令。

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyStitcher LANGUAGES CXX)
find_package(PanoStitchKit CONFIG REQUIRED)
add_executable(my_stitcher main.cpp)
target_compile_features(my_stitcher PRIVATE cxx_std_20)
target_link_libraries(my_stitcher PRIVATE PanoStitchKit::Assembly)
```

配置应用时，通过 `-DCMAKE_PREFIX_PATH=/path/to/PanoStitchKit` 指定安装目录。
`PanoStitchKit::Assembly` 提供平台和算法组合入口，`PanoStitchKit::Kit` 提供会话 API。
使用包导出的资源路径变量定位模型与算法数据。
调用流程见 [SDK 使用说明](docs/sdk.md)，可运行示例见 [sdk-consumer](examples/sdk-consumer/)。

## 开发

```sh
cmake --preset dev
cmake --build --preset dev --parallel 4
ctest --preset dev
```

| 目录 | 用途 |
| --- | --- |
| `modules/` | 平台中立的 Core、Contracts、Platform、Runtime、Kit |
| `platforms/` | 平台后端与资源互操作 |
| `plugins/` | 拼接配方、容器与相机适配 |
| `assembly/` | 平台与算法的组合入口 |
| `apps/cli/` | `pano-export`、`pano-inspect` |
| `resources/` | 模型、标定与遮罩 |
| `examples/` | SDK 接入示例 |
| `docs/` | 构建、API、平台限制与验证记录 |

更多说明：[构建与安装](docs/build.md) · [SDK 使用](docs/sdk.md) ·
[平台限制](docs/platforms.md) · [架构与 Roadmap](docs/ROADMAP.md)
