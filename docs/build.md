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
build/macos/bin/pano-export input.OSV output.mp4 \
    --resources resources/dji-studio/1.2.11-build28782
cmake --install build/macos --prefix "$PWD/dist/PanoStitchKit"
```

Python 仅用于从已纳入 Git 的 AIR 源码生成 Metal 库，运行拼接不依赖 Python。
`macos` 预设显式构建 arm64；Apple framework 和 Metal 工具由当前 Xcode 工具链
解析，产物统一位于 `build/macos/lib/` 和 `build/macos/bin/`。
`make macos`、`make macos-install` 使用同一预设；测试使用 `make macos-test`
或 `cmake --preset macos-dev`、`cmake --build --preset macos-dev`、`ctest --preset macos-dev`。

默认普通模式对齐 DJI Studio UI，使用不调用模型的 `PISFlowAB`。
显式 `--ai-flow` 模式使用仓库中 `Stitcher-Mac.bundle/case_00/ai_stitcher_model/` 下的
`abc023476389def0.mlmodelc`，高精度模型也位于同一算法资源树。
macOS 的 `pano-export --ai-flow` 会从显式 `--resources` 根解析该模型，加载失败会报错，
不会静默切换到 host 参考模型。`--coreml-model` 可覆盖模型路径（支持相对路径）；
`--host-only` 保留 CPU 诊断行为，`--cpu-ordinary-images` 仅切换普通图像处理。
普通颜色补偿模式默认使用 `studio1211.metal.ai`，prepare/warp/融合的大图保留在GPU。
`--host-ordinary-stages` 可切回原host阶段，同时保留Metal图像处理，供同二进制测速对照。
SDK直接注册时可设置 `Studio1211Assets::residentOrdinaryImages=true` 启用该provider；
它用于标准普通CPST图（不启用垂直alpha边缘过滤），要求可复用的页对齐共享Metal缓冲。
关闭颜色补偿或使用CPU诊断选项时，CLI沿用host阶段。
macOS 只校验、安装其共用算法资源，不要求 `resources/models/` 中的 Linux
RKNN/MNN 转换模型，也不安装 Rockchip 用户态库。`pano-export` 每次导出前会打印
整份后端报告：这台机器上装起来了什么、每一步落在哪个 provider 与哪个域上。

高精度拼接使用 `pano-export input.OSV output.mp4 --resources <DIR> --high-precision`。
它在光流变形（Core ML 的 PostProcesser warp）之后、模型融合（blend）之前对两路
接缝图像施加颜色补偿，并把同一次分析的七张逐列补偿表交给接缝外侧的柱面渲染，
保证接缝内外接到同一片颜色场上。这条链的组合在 `assembly/high_precision.hpp`：
它是唯一同时依赖两个配方的地方。

#### 使用 Xcode

```sh
cmake --preset macos-xcode
open build/macos-xcode/PanoStitchKit.xcodeproj
cmake --build --preset macos-xcode --parallel 4
cmake --install build/macos-xcode --config Release --prefix "$PWD/dist/PanoStitchKit"
```

生成的工程包含 `panostitchkit`、`pano-export`、`pano-inspect` scheme。
在 Xcode 中选择 `pano-export`，在 Run 的 Arguments 中传入输入 OSV、输出 MP4 与
`--resources <DIR>`。Debug/Release 的产物分开保存于
`bin/<配置>/` 和 `lib/<配置>/`；命令行切换使用 `--config Debug`。
需要在此工程运行 CTest 时，配置加 `-DPANOSTITCHKIT_BUILD_TESTS=ON`，构建后执行
`ctest --test-dir build/macos-xcode -C Release --output-on-failure`。
Xcode 工程由 CMake 生成并留在忽略的 `build/` 内，不手工维护第二份工程文件。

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
build/linux-rk3588/bin/pano-export input.OSV output.mp4 \
    --resources resources/dji-studio/1.2.11-build28782 \
    --ai-flow \
    --rknn-model resources/models/ordinary-fp16.rknn
```

`--ai-flow --rknn-model` 给了就是要用它：NPU 的推理 provider 登记在主机设备上，不给的话计划
会挑到 host 那份可移植模型而**不报错**。`--output WxH` 调整输出全景尺寸，
`--seam-width` 调整 AI 重叠带宽度；二者是不同参数，而后者只在 GLES 这条链上开放
（960/1920/3840/7680）。性能和数值范围见 [平台说明](platforms.md)。
缩小接缝区域时，颜色补偿的过渡范围会换算回原图比例；接缝区域的细节仍受
`--seam-width` 限制，可用 `--seam-width 7680` 与默认 960 做画质对照。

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
/path/to/PanoStitchKit/bin/pano-export --help
```

`pano-inspect` 先读取环境覆盖，再查找可执行文件旁的安装资源，最后使用本次构建对应
的源码资源目录；`pano-export` 的 `--resources` 必须显式给出。环境变量
`PANOSTITCHKIT_RESOURCE_ROOT` 和 `PANOSTITCHKIT_MODEL_ROOT` 分别覆盖算法数据
和 Linux 转换模型目录。相对路径相对启动目录解析。

Linux 安装包的 `lib/PanoStitchKit/` 包含随仓库提供的三种 Rockchip 用户态库，
CLI 用相对 RPATH 加载。FFmpeg、Zlib、C/C++ 系统运行库和驱动仍由目标系统提供。
macOS 安装包使用系统 Apple frameworks，并需要与构建时兼容的 FFmpeg 动态库；
不会把 Homebrew 或 Xcode SDK 打包到仓库。当前验证平台为 Apple Silicon，
未承诺 Intel、Universal 或低于依赖库要求的 macOS 部署版本。
`PANOSTITCHKIT_INSTALL_RESOURCES=OFF` 仅供自行管理资源的调用方使用。

每次配置和编译都会按 SHA256SUMS 核对运行数据。也可单独执行
`cmake --build build/release --target verify-resources`。
