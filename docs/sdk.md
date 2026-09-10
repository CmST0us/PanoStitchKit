# SDK 使用

安装后，通过 `CMAKE_PREFIX_PATH` 指定 SDK 的安装根目录：

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyStitcher LANGUAGES CXX)
find_package(PanoStitchKit CONFIG REQUIRED)
add_executable(my_stitcher main.cpp)
target_link_libraries(my_stitcher PRIVATE PanoStitchKit::panostitchkit)
```

`PanoStitchKit_RESOURCE_ROOT` 指向安装目录内的算法数据，
`PanoStitchKit_COREML_MODEL` 指向普通 Core ML 模型资源目录；其中的编码文件由
SDK 资源加载器处理，macOS 调用方仍将 `PanoStitchKit_RESOURCE_ROOT` 传给 SDK。
Linux 的 `PanoStitchKit_MODEL_ROOT` 指向转换模型目录，`PanoStitchKit_RKNN_MODEL`
指向普通 FP16 RKNN 文件；这两个 Linux 路径在 macOS 包中为空。
`PanoStitchKit_PLATFORM` 表示所构建的平台。把所需路径通过应用配置传给 SDK。
它们由当前安装位置计算，不引用原构建者的源码或 `build/`。

[最小 CMake 消费者](../examples/sdk-consumer/) 会链接 SDK 并检查资源配置。

## 一次拼接会话

1. `readDjiVideoMetadata()` 读取 OSV 的标定、IMU 与时序。
2. 设置 `DjiOq101Main10StitcherOptions` 的输入、输出尺寸及 `resource_root`。
   `resource_root` 必须显式指向 1.2.11 build 28782 的算法资源目录。
3. macOS 使用默认 Core ML / Metal；高精度设置 `high_precision=true`。
   Linux 选择 `compute_backend=opengl_es`、`ordinary_inference_backend=rknn_fp16`，
   将 `ordinary_rknn_model` 设为普通 FP16 模型路径。
4. 调用 `initialize()`，检查状态，然后按连续帧序调用 `processFrame()` 或
   对应的原生 GPU 帧接口。两眼参数顺序为 slave、master，增稳已包含在 SDK 中。
5. 编码并封装输出。完整解码、调度与编码示例见 `apps/cli/stitch_macos.mm`
   和 `apps/cli/stitch_linux.cpp`。

CPU 图像接口使用 RGBA16Float。各 GPU 接口的上下文、线程、缓冲所有权与
完成时机以 `include/panostitchkit/oq101_main10_stitcher.hpp` 的契约为准。

普通 AI 和高精度的支持范围见 [平台说明](platforms.md)。SDK 只提供本库自有的
算法实现，公共 API 不再暴露需要 DJI Studio 运行时的对照后端。
