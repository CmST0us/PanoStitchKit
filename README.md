# PanoStitchKit

PanoStitchKit 是一个 C++20 双鱼眼全景视频拼接 SDK。输入为 DJI OQ101/OQ102 录制的 OSV 文件，输出为等距柱状投影的 HEVC MP4。处理链包括 OSV 解复用、硬件解码、光流拼接、逐列颜色补偿、增稳旋转、硬件编码和 MP4 封装。

算法与运行资源以 DJI Studio 1.2.11 build 28782 为基准，资源随仓库提供，运行时不需要安装 DJI Studio。

## 能力概览

| 平台 | 计算后端 | 拼接模式 | 默认输出 |
| --- | --- | --- | --- |
| macOS Apple Silicon | VideoToolbox、Metal、Core ML | 传统光流、AI 光流、高精度 | 7680×3840 HEVC Main10，仅视频轨 |
| Linux RK3588 | MPP、RGA、GLES、RKNN | 传统光流、AI 光流 | 3840×1920 HEVC 8-bit，AAC 音轨直通 |
| 其他平台 | 主机 CPU | 仅 SDK 库，不提供导出命令 | — |

输入要求：双路 3840×3840 HEVC 视频，并带相机标定与 IMU 元数据。完整的能力矩阵和限制见 [平台支持](docs/platforms.md)。

## 快速开始

macOS（需要 Xcode 与 Metal Toolchain）：

```sh
cmake --preset macos
cmake --build --preset macos --parallel 4
build/macos/bin/pano-export input.OSV output.mp4 \
    --resources resources/dji-studio/1.2.11-build28782
```

RK3588（需要 MPP、RGA、NPU 与 GLES 驱动，glibc 2.38 以上）：

```sh
cmake --preset linux-rk3588
cmake --build --preset linux-rk3588 --parallel 6
build/linux-rk3588/bin/pano-export input.OSV output.mp4 \
    --resources resources/dji-studio/1.2.11-build28782 \
    --ai-flow --rknn-model resources/models/ordinary-fp16.rknn
```

依赖的安装方法见 [构建与安装](docs/build.md)，全部命令参数见 [命令行工具](docs/cli.md)。

## 文档

| 文档 | 内容 |
| --- | --- |
| [架构](docs/architecture.md) | 分层、模块职责、执行模型和资源域 |
| [构建与安装](docs/build.md) | 依赖、预设、CMake 选项和安装包结构 |
| [命令行工具](docs/cli.md) | `pano-export` 与 `pano-inspect` |
| [SDK 集成](docs/sdk.md) | CMake 接入、会话调用流程、线程与生命周期约束 |
| [平台支持](docs/platforms.md) | 能力矩阵、数值一致性和已知限制 |
| [运行资源](resources/README.md) | 算法数据、模型及其校验 |

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `modules/` | 平台中立层：Core、Contracts、Platform、Runtime、Kit |
| `platforms/` | 平台后端（provider）与跨域资源互操作 |
| `plugins/` | 拼接配方、容器格式和相机适配 |
| `assembly/` | 组合根，把平台后端与配方装配成可执行的处理链 |
| `apps/cli/` | `pano-export`、`pano-inspect` |
| `resources/` | 算法数据与转换模型 |
| `third_party/rockchip/` | RK3588 用户态运行库 |
| `scripts/` | Metal 库构建脚本 |
| `examples/` | SDK 接入示例 |
