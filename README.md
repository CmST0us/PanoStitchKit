# PanoStitchKit

C++17 双鱼眼视频拼接 SDK：OSV 解码、普通 NN 接缝、补偿、增稳和 MP4 导出。
算法数据以 DJI Studio 1.2.11 build 28782 为基准，运行无需安装 DJI Studio。

| 平台 | 正式拼接路径 | 输出 |
| --- | --- | --- |
| macOS arm64 | VideoToolbox + Core ML + Metal；普通 / 高精度 | 7680×3840 HEVC Main10，视频轨 |
| Linux RK3588 / ARM64 | MPP + GLES + RKNN FP16 + RGA；普通 NN | 默认 3840×1920 HEVC 8-bit，保留支持的 AAC 音轨 |
| 其他 Linux | 可构建可移植 SDK；`sdk-only` 配置 | 未提供完整 NN 视频导出命令 |

## 从全新仓库构建

先安装对应平台的编译器、FFmpeg 等系统依赖，见 [构建说明](docs/build.md)。
模型、标定、遮罩、Metal 源文件，以及 RK3588 用户态运行文件已随仓库提供。
正常构建不下载模型，不依赖历史 `build/`，不运行模型转换脚本。

```sh
git clone <仓库地址> PanoStitchKit
cd PanoStitchKit
cmake --preset release
cmake --build --preset release --parallel 4
build/release/bin/pano-export input.OSV output.mp4 \
    --resources resources/dji-studio/1.2.11-build28782
```

`release` 在 macOS 选择 Apple 后端，在 Linux ARM64 选择 RK3588 后端。
也可显式使用 `macos`、`linux-rk3588`，输出位于 `build/<preset>/bin/`。
只导出开头若干帧时添加 `--frames 16`；macOS 高精度模式添加 `--high-precision`。
`--resources` 必须显式给出：算法资源根没有默认搜索路径，同一台机器可以跑不同版本
的资源，而把它藏成构建选项就等于把配置藏进编译。
`make` 使用同一套 CMake 构建定义。
macOS 也可直接 `make macos`、`make macos-install`；若使用 Xcode，执行
`cmake --preset macos-xcode` 后打开 `build/macos-xcode/PanoStitchKit.xcodeproj`，
详见 [macOS 构建与安装](docs/build.md#macos-arm64)。

## 安装与 SDK 集成

```sh
cmake --install build/release --prefix "$PWD/dist/PanoStitchKit"
dist/PanoStitchKit/bin/pano-export input.OSV output.mp4 \
    --resources dist/PanoStitchKit/share/PanoStitchKit/1.2.11-build28782
```

安装目录包含库、公开头文件、命令、模型和算法资源，可以整体移动。
外部工程使用 `find_package(PanoStitchKit CONFIG REQUIRED)` 与
`PanoStitchKit::Assembly`（组合根）或 `PanoStitchKit::Kit`（会话 API）；完整示例见
[SDK 使用说明](docs/sdk.md)。

## 目录

| 目录 | 用途 |
| --- | --- |
| `modules/` | 平台中立模块：Core / Contracts / Platform / Runtime / Kit |
| `platforms/` | 平台实现：provider（Metal / GLES / Rockchip / Apple）与 interop |
| `plugins/` | 配方（studio1211、高精度）、容器（OSV / MP4 / HEVC）、相机（DJI） |
| `assembly/` | 组合根：唯一允许同时依赖 platforms 与 plugins 的地方 |
| `apps/cli/` | `pano-export` 拼接命令、`pano-inspect` 元数据工具 |
| `cmake/` | 构建依赖、资源校验、安装与 CMake package |
| `resources/` | 随仓库提供的运行模型、标定与遮罩 |
| `third_party/rockchip/` | Linux ARM64 的 MPP/RGA/RKNN 头文件与用户态库 |
| `examples/` | CMake SDK 集成和可选终端界面示例 |
| `tests/` | 安装包验证与少数跨层集成用例，默认不编译 |
| `scripts/` | 构建所需 Metal 生成器和模型维护工具 |
| `tools/dev/` | 边界检查与资产清单等工程治理工具 |
| `docs/` | 构建、使用、资源、平台限制与[重构 Roadmap](docs/ROADMAP.md) |

研究探针、临时对照脚本、性能实验记录和独立播放器已移出交付树。
默认构建只生成 SDK 和两个正式命令。需要开发验证时使用：

```sh
cmake --preset dev
cmake --build --preset dev --parallel 4
ctest --preset dev
```

新架构的中立模块可以单独构建，用来证明它们不需要任何 GPU / codec / NPU SDK：

```sh
cmake --preset modules && cmake --build --preset modules && ctest --preset modules
```

目前尚未完成所有输入与平台的原版逐像素 1:1 验收，平台边界见
[支持范围](docs/platforms.md)。
