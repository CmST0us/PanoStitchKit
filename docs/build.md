# 构建与安装

## 系统前提

CMake 3.20+、C++17 编译器、Zlib 和线程库。正式视频命令还需要
pkg-config 能找到 `libavformat`、`libavcodec`、`libavutil`。
缺少正式入口所需依赖时，CMake 会在配置阶段报错。

### macOS arm64

安装 Xcode，并选择其开发工具目录。Metal 编译器需要包含 `air-as` 和
`metallib`；若 Xcode 尚未安装 Metal Toolchain，在 Xcode 中安装对应组件，
或执行 `xcodebuild -downloadComponent MetalToolchain`。

```sh
brew install cmake ninja pkg-config ffmpeg python
xcrun --find air-as
xcrun --find metallib
cmake --preset macos
cmake --build --preset macos --parallel 4
build/macos/bin/pano-stitch input.OSV output.mp4
```

Python 仅用于从已纳入 Git 的 AIR 源码生成 Metal 库，运行拼接不依赖 Python。

### Linux RK3588 / ARM64

目标是带有可用 MPP、RGA、NPU 和硬件 GLES 驱动的 RK3588 Linux 系统。
随仓库的 MPP/RGA 用户态库来自现用设备，要求 **glibc 2.38+**；本次部署验证
使用 Ubuntu 24.04。RKNN runtime 为 2.3.2。内核驱动及 GPU/NPU 的设备访问权限
由系统提供；这些文件无法代替支持 RK3588 的内核/BSP。

```sh
sudo apt-get update
sudo apt-get install --no-install-recommends build-essential cmake ninja-build pkg-config \
  zlib1g-dev libavformat-dev libavcodec-dev libavutil-dev libegl-dev libgles-dev
cmake --preset linux-rk3588
cmake --build --preset linux-rk3588 --parallel 6
build/linux-rk3588/bin/pano-stitch --check-resources
build/linux-rk3588/bin/pano-stitch input.OSV output.mp4
```

默认使用仓库里的普通 FP16 模型、MPP NV15 DMA 输入和 960 像素接缝区域。
保留每帧，输出尺寸默认 3840×1920。`--width` 调整输出宽度，`--seam-width`
调整内部接缝区域宽度；二者是不同参数。性能和数值范围见 [平台说明](platforms.md)。

更换系统版本或驱动栈时，可使用系统兼容的 MPP/RGA/RKNN 用户态开发库：

```sh
cmake -S . -B build/system-runtime -DPANOSTITCHKIT_PLATFORM=rk3588 \
  -DPANOSTITCHKIT_USE_BUNDLED_ROCKCHIP=OFF \
  -DCMAKE_PREFIX_PATH=/path/to/compatible/rockchip/runtime
```

也可逐一设置 `PANOSTITCHKIT_{MPP,RGA,RKNN}_INCLUDE_DIR` 和
`PANOSTITCHKIT_{MPP,RGA,RKNN}_LIBRARY`。必须在新的构建目录配置。
使用系统运行库时，由应用部署者提供并安装相应动态库。

## 无 Ninja / Make

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel 4
```

或 `make JOBS=4`。`make test` 启用回归测试，`make install PREFIX=/path/to/sdk`
安装；`make clean` 只清理当前构建目录中的编译产物。

## 仅构建 SDK

```sh
cmake --preset sdk-only
cmake --build --preset sdk-only --parallel 4
```

此配置不构建完整视频命令，不强制 Rockchip 硬件。通用 Linux 仍可使用
可移植算法/API，但不应据此推断具有完整 NN 视频导出能力。

## 安装包与迁移

```sh
cmake --install build/release --prefix /path/to/PanoStitchKit
/path/to/PanoStitchKit/bin/pano-stitch --check-resources
```

CLI 先读取环境覆盖，再查找可执行文件旁的安装资源，最后使用本次构建对应的
源码资源目录。`--resources` 显式覆盖算法目录；环境变量
`PANOSTITCHKIT_RESOURCE_ROOT` 和 `PANOSTITCHKIT_MODEL_ROOT` 分别覆盖算法数据
和转换模型目录。相对路径相对启动目录解析。

Linux 安装包的 `lib/PanoStitchKit/` 包含随仓库提供的三种 Rockchip 用户态库，
CLI 用相对 RPATH 加载。FFmpeg、Zlib、C/C++ 系统运行库和驱动仍由目标系统提供。
`PANOSTITCHKIT_INSTALL_RESOURCES=OFF` 仅供自行管理资源的调用方使用。

每次配置和编译都会按 SHA256SUMS 核对运行数据。也可单独执行
`cmake --build build/release --target verify-resources`。
