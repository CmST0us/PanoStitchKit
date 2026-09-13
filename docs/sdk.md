# SDK 使用

安装后，通过 `CMAKE_PREFIX_PATH` 指定 SDK 的安装根目录：

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyStitcher LANGUAGES CXX)
find_package(PanoStitchKit CONFIG REQUIRED)
add_executable(my_stitcher main.cpp)
target_compile_features(my_stitcher PRIVATE cxx_std_20)
target_link_libraries(my_stitcher PRIVATE PanoStitchKit::Assembly)
```

**入口是两个 target**：`PanoStitchKit::Assembly`（组合根：探测机器、登记配方的
provider、把一条链装起来）与 `PanoStitchKit::Kit`（会话 API）。包里还有另外二十几个
target，它们是这两个的实现细节——静态库的传递依赖必须在同一个 export set 里，所以
它们装出去了，但不是公开接口。

`PanoStitchKit_RESOURCE_ROOT` 指向安装目录内的算法数据，
`PanoStitchKit_COREML_MODEL` 指向普通 Core ML 模型资源目录；其中的编码文件由
资源加载器处理。Linux 的 `PanoStitchKit_MODEL_ROOT` 指向转换模型目录，
`PanoStitchKit_RKNN_MODEL` 指向普通 FP16 RKNN 文件；这两个 Linux 路径在 macOS 包中
为空。`PanoStitchKit_PLATFORM` 表示所构建的平台。它们由当前安装位置计算，不引用原
构建者的源码或 `build/`。

[最小 CMake 消费者](../examples/sdk-consumer/) 会链接 SDK、解析资源并探测一台机器。

## 一次拼接会话

这条链的形状是**配方声明图、编译器选实现、执行器派发**，所以调用方写的是"要什么"，
不是"用哪个后端"。一次完整的导出见 [`apps/cli/export.cpp`](../apps/cli/export.cpp)：
它是产品命令，也是这份 API 最完整的示例。骨架是：

1. `pano::cameras::dji::readVideoMetadata()` 读 OSV 的标定、IMU 与时序。
2. `pano::assembly::Machine::probe()` 探这台机器。`report()` 逐条说明装起来了什么、
   缺什么以及为什么——**导出之前先看它**：给了 `--rknn-model` 而 NPU 没装起来时，
   计划会静静落到 host 那份可移植模型上。
3. `pano::recipes::studio1211::resolveOq101Configuration()` 把需求解成配置（它会
   校验互相咬合的尺寸），然后 `registerStudio1211()` 登记这条配方的 provider。
4. `buildOq101StageGraph()` 出 stage 图；高精度那条用
   `pano::assembly::buildHighPrecisionChainGraph()`（它把两个配方拼起来）。
5. `Machine::makeContext()` → `Context::prepare()` 编出 `ExecutionPlan`：每一步落在
   哪个 provider、哪台设备、哪个资源域，以及哪几条边要经过主机内存。
6. `Oq101Bindings::create()` 交出每一步的绑定（"这一步的输入是哪几张面"），
   `PanoramaSession` 收它们。
7. `pano::assembly::transportClip()` 把一条片段搬过会话并封成 MP4，或者调用方自己
   逐帧 `submit()` / `tryReceiveSample()`。

两眼的 `CameraID` 由调用方分派：OSV 的固定顺序是"第一路 Camera01/slave、第二路
Camera00/master"，而 oq102 的几何角色是交换的——用
`pano::assembly::studio1211EyeRolesSwapped()` 判断，不要在每个调用点各写一遍。

普通 AI 和高精度的支持范围见 [平台说明](platforms.md)。SDK 只提供本库自有的算法
实现，公共 API 不暴露任何需要 DJI Studio 运行时的对照后端。
