> 维护说明：1.1.45 资源已从仓库移除。以下旧版命令仅适用于另行提供的外部快照，构建默认不配置旧版路径。

# 历史实现与构建参考

本文保留整理前的完整 README，包含 1.1.45 与 1.2.11 不同阶段的记录。
其中“当前”“待实现”“验证中”等表述属于历史状态，不作为当前 SDK 的结论。
当前使用方式见 [独立 SDK](standalone-sdk.md)，验收结论见 [交付状态](delivery-status.md)。
本文命令均从仓库根目录执行。

---

# PanoStitchKit

当前入口、独立安装方法与验收范围见 [独立 SDK 使用说明](standalone-sdk.md)。

PanoStitchKit 当前以 DJI Studio **1.2.11（build 28782）** 为复刻目标，
实现 C++17 全景拼接与增稳。用户于 2026-09-06 将基准从 1.1.45 切换到新版本。
历史实现和记录保留原有版本边界，尚未逐项完成新版本验收。

本地 OQ101 默认增稳已对新版本复验，6,606 帧及变体的 146,912 个 double
逐位一致。普通 NN 模型执行已改为源码解包加系统 Core ML，与新版本原包装层的
460,800 个 half 输出逐位一致，独立测试不加载 DJI 私有库。证据和复现命令见
[NN 模型源码替换](research-coreml-source-replacement.md)。`predictImages` 已接入
本地输入转换，2,211,840 个打包 float 与原版逐位一致；调用方仍需提供已缩放图像。普通 NN 与高精度完整浮点链的当前验收范围见下文。普通 NN 的 motion + fused EMA 时序阶段现已提供本地 Metal 源码，
799,104 个时序输出 float、399,552 个融合 float 与 1.2.11 对照逐位一致，见
[时序滤波源码替换](research-ai-temporal-source.md)。5×5 等权卷积与环绕边缘
处理另有 399,552 个 float 与原版逐位一致，正式实现仅使用系统 MPS 和本地 C++。
模型输出布局转换已覆盖全部有限 half 位模式，位移缩放另有 1,225,536 个
float 与新版原始内核逐位一致，见[模型输出与缩放](research-ai-model-flow-layout.md)。
默认模型/运动图像预处理现已提供本地 render 实现，13,954,856 字节与原版
处理序列一致，见[图像预处理](research-ai-image-preparation.md)。
动态接缝求解的 25,920 个成本 float 与 720 个坐标也已和新版逐位对齐，见
[动态接缝对照](research-dynamic-seam-1211.md)。接缝放大到渲染缓冲区另有
155,928 个整数与原版宿主函数逐项一致，正式实现仅使用 C++。
普通 NN 的默认预处理、时序滤波、warp、补偿、Cylinder 与 EIS 已接入 OQ101
源码主链。真实 8K50 OSV 前 6 帧已完成 Main10 导出及解码验证；完整原版逐像素
对照、可选分支和 HighPrecision 仍待完成。

项目目标是将对应算法 1:1 实现于本库源码，正式 SDK 不依赖 DJI 私有二进制。
`DjiOq101Main10Stitcher` 现默认使用 `source`，须提供独立的
1.2.11 数据快照绝对路径 `resource_root`，无需安装 DJI Studio。显式选择旧版
`mnn`/`studio` 以及 HighPrecision Host 仍执行私有实现，因此整体迁移尚未完成。源码替换清单、验收条件及本轮 EIS 位级对照证据见
[私有运行时源码替换](private-runtime-replacement.md)。

1.2.11 source 普通 NN 和高精度 NN 浮点链路，均已与完整原版 renderer
连续 16 帧 8K 输出对照：每种模式 1,887,436,800 个 half 值逐位一致。
两种模式均开启增稳；CPU 图像入口和 GPU 入口均已通过上述对照。
GPU→P010 入口也与原版浮点结果经 SDK 转换的码值逐位一致。
SDK 测试拒绝读取 Studio 应用目录且未加载私有库。
另已修复输出尺寸与接缝尺寸耦合：普通 NN 与高精度 NN 的 4K/6K
各两帧与完整原版输出逐位一致。上述证据覆盖一个素材；整段序列仍在验证。见
[完整原版对照记录](research-high-precision-source-1211.md)。

可移植 CPU 算法不链接 DJI framework 或 MNN。HighPrecision、PISFlowAiAB、
并行 Sep、traditional 完整 selector 和 Raw 诊断 Host 与 CPU 实现明确隔离：
它们只在 macOS arm64 上加载且 SHA-256 与 DJI Studio 1.1.45 一致的私有运行
资源。framework、dylib 与 framework 实际使用的 metallib 仍须显式提供；模型、
配置、标定、蒙版和 remap 已按版本锁定在仓库资源包中，也可由调用方显式覆盖。

## 当前能力与边界

以下历史能力以 1.1.45 记录为准；只有明确标注复验的阶段已覆盖 1.2.11。

- 已提供 OQ101 ordinary Main10 的公开有状态入口
  `DjiOq101Main10Stitcher`，以及一条可直接处理 OSV 的 macOS
  原生链：FFmpeg/libavformat 只做容器 demux/mux，双路 HEVC Main10
  由 VideoToolbox 强制硬解，P010 通过 Metal 常驻纹理进入拼接/
  增稳，最终由 VideoToolbox 硬编并原子提交 video-only MP4。
  当前不处理音频，也不声称已达到 8K30 实时。
- OQ101 默认全局增稳已接入本地 `DjiOq101EisStabilizer`，无需 EIS 私有 bundle。
  真实素材 6,606 帧及标定、时序变体的 146,912 个 double 与原版逐位一致；
  该结论限于已验收模式和 macOS arm64，完整 NN/高精度拼接仍待源码替换。
- 已恢复 DNG/BigTIFF、DJI XMP、经典 ISO BMFF `djmd`/`xtmd` 和已观察到的
  ProductMeta 布局，并提供姿态、标定、曝光和滚动快门时序。
- 已恢复静态 f-theta 重映射、传统 `PISFlowAB`、普通 `PISFlowAi`、动态 seam、
  光流 warp、曝光补偿和产品融合内核。
- 新增独立 `RGBA16` 便携重映射/线性融合通路；10-bit/12-bit 解码码值从输入、
  双线性采样、增益、融合到输出均不经过 8-bit `Image`。
- 已恢复 EIS `getSliceRotations`、默认 `EisGetMatrixForDirection` 全局方向分支，
  以及显式 DirectionLock 的 `panoramic=0` 和 `hyperlapse=3` 两套有状态算法。
- 已恢复 Pano sphere/rect CPU 网格、`remap_0.bin`/`remap_1.bin` 的固定点解码与
  rect GridInt/CSV 构建、LensType 0/1/2/3 的双相机射线、CamLensType 5/8
  texture-coordinate mesh、温度状态、PanoRect 的 8 字节 padding 参数与产品
  mask00/mask01 文件名选择，以及 Pano rolling 的整数索引 1/3 轮迭代、level-2
  静态 cache 与 VideoMode 4 强制层级；OQ101 的条件 16UI 子链，以及 ordinary
  Main10 的 RGBA16Float PanoRect、BGRA8 AI seam、带 CPST 颜色校正的
  cylinder 和全局旋转消费链也已接入。`PISFlowAi_Sep` 每帧读取并严格校验
  `getCpstFactorsResult` 的 7 路纹理数据；factor/alpha/edge 的分支和 YCrCb
  公式已在直接 Metal 8×16 fixture 上实现 512/512 个 half 位型一致。
  独立连续相位 derolling 不是该 Pano rolling 正式入口；上述子阶段验收也不
  等同于整套 Studio 解码、色彩管理和编码结果逐像素 1:1。
- `SunGlarePass` 在三组固定 GPU oracle 上的上下图和 gamma 均逐字节一致；
  传统 simple/dynamic 的 `PISFlowAB::calcSunGlare` 宿主控制流也已接入，
  包括抗锯齿 low、simple 正常档、dynamic 低档以及“SG 前 low 估流、SG 后
  full image warp”的不可交换顺序。
- 普通 `PISFlowAi` 与 `product_version == "53.0.0"` 使用的独立
  `PISFlowAiAB` 不是同一个后端。后者已有版本锁定的 MNN runtime Host；
  分派器绝不会用普通 AI 静默替代，Host 或资源不可用时返回明确错误。
- HighPrecision 已提供版本锁定的两种 runtime Host，只支持产品发布的
  `3840×384`、`6000×600`、`7680×768` BGRA8 seam；完整 Host 会按产品执行
  `StepA → 可选 AI 补偿 → StepB`。Studio 应用层固定忽略 HighPrecision 的
  `use_lsc`，外部曝光增益不能插入该链。
- `00.1.0`/`10.1.0`/`10.2.0` 的并行 dynamic 与 ordinary AI 分别已有
  `PISFlowAB_Sep`、`PISFlowAi_Sep` 两阶段 Host。framework 虽保留
  `PISFlowAiAB_Sep`，但主程序并行白名单明确排除 `53.0.0`，所以正式分发继续走
  同步 `PISFlowAiAB`；不能把这个私有不可达类当成“漏接”后挂进 dispatcher。
- 非并行 dynamic 与 DEVICE_TYPE 2/4 ordinary AI 已有完整 traditional selector
  Host，能够把 `useLSC`、Compensator apply 和 NNColor 分支交给产品运行时执行。
- type 5 的四 seam Raw ABI、格式、几何、状态位及原包失败边界已锁定；随包
  Raw 模型与产品固定解包协议不兼容，因此正式 Host 会安全返回 `unsupported`，
  不能把研究派生模型描述成可发布的 Raw 拼接实现。

### 已提取 seam 的接口边界

DJI Studio 的正式图像路径可简化为：

```text
原始鱼眼 -> PanoRectPass（CSV/EIS mesh、mask、逐帧纹理坐标）
          -> 两张已提取 seam -> 拼接内核
          -> PanoSpherePass（原图、seam、EIS/matrix/gamma）-> 全景
```

本库的 `stitchDjiSimpleSeams`、`stitchDjiSeamsWithDjiPisFlow`、
`stitchDjiSeamsWithDjiPisFlowAi`、`stitchDjiHighPrecisionSeams`、
`stitchDjiHighPrecisionSeamsWithCompensation` 和
`stitchExtractedDjiSeamsWithDjiStudioDispatch` 均以“两张已经由产品提取的 seam”
为职责边界；每个后端是否达到逐字节或数值 oracle，以后文各自证据为准，不能
由这个接口边界自动推导。最后一个入口可通过版本锁定 Host 分派 53.0.0 的
PISFlowAiAB、HighPrecision、traditional selector 和已支持的并行 Sep 路径。
四 seam `DjiRawStitcherHost` 是独立直接 API，不适配两 seam dispatcher。

`stitchDualFisheyeWithDjiPisFlow`、`stitchDualFisheyeWithDjiPisFlowAi` 和
`stitchDualFisheyeWithDjiStudioDispatch` 是整图便捷组合。它们使用本库静态
f-theta 全景视图和中央裁剪，未复现产品 CSV mesh、mask、逐帧 EIS 纹理坐标及
球面回填，所以不能据此宣称整图逐像素 1:1。Studio dispatcher 默认因此返回
`unsupported`；只有显式设置 `allow_approximate_pano_passes=true` 才运行该便携
近似链。两个直接便捷函数的函数名和注释同样明确限定为近似用途。

## Web 经纬图全景播放器

仓库提供一个独立的 [Web 全景视频播放器](../examples/web-panorama-player/README.md)，
可直接选择 SDK 已拼接的 2:1 MP4，通过鼠标、触控或键盘拖动环视，并支持滚轮/
双指缩放、进度控制、经纬图平面预览和全屏。该示例位于 `examples/`，不会把
Node.js 或 Three.js 引入原生 SDK 构建。

## 安装独立 SDK（macOS arm64）

源码 NN、高精度与增稳运行使用系统 Core ML/Metal，加上独立的 1.2.11
模型、配置及标定数据，无需安装 DJI Studio。构建需要 Xcode Metal 工具链、
Python 3、Zlib；OSV 读取和视频导出还需要 pkg-config 可发现的 FFmpeg 开发库。

```sh
cmake -S . -B build/sdk -DPANOSTITCHKIT_BUILD_TESTS=OFF
cmake --build build/sdk --target verify-dji-resources
cmake --build build/sdk -j 4
cmake --install build/sdk --prefix /absolute/path/PanoStitchKit
```

安装包含静态库、头文件、CMake 导入配置、1.2.11 数据快照及已构建的
OSV Main10 导出工具。整个安装目录可移动；外部项目设置
`CMAKE_PREFIX_PATH` 指向新位置后使用：

```cmake
find_package(PanoStitchKit CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE PanoStitchKit::panostitchkit)
```

`PanoStitchKit_RESOURCE_ROOT` 是当前安装位置下的数据根。调用
`DjiOq101Main10Stitcher::initialize()` 时，将其作为 `options.resource_root`
传入；普通 NN 使用默认 source 后端，高精度再设置 `options.high_precision=true`。
资源路径是运行时配置，移动应用后须使用新路径。
`PANOSTITCHKIT_INSTALL_RESOURCES=OFF` 可省略安装数据，但调用方仍须提供
经校验的独立 1.2.11 资源根。显式旧版 Host 后端仍有私有依赖。

## 构建与测试

macOS 构建还需要 Python 3 和系统 Metal 工具链（`xcrun air-as`、
`xcrun metallib`）。构建时从 `src/metal/*.air.ll` 生成并内嵌全局旋转
shader；该步骤不读取 DJI Studio，也不分发其私有 metallib。

默认 Metal 桥接回归不调用 Studio 私有 Host。旧版 1.1.45 Host 的研究
集成测试需要显式配置 `-DPANOSTITCHKIT_TEST_PRIVATE_HOST_1145=ON`，
随后运行 `ctest -L studio-1.1.45 --output-on-failure`。该测试仍严格校验
旧版二进制指纹，不能使用 1.2.11 安装替代，也不计入新版源码等价性证明。

macOS 与 Linux 都可直接使用 Makefile：

```sh
make test
make all
make verify-dji-resources
./build/pano_inspect /path/to/frame.dng
./build/pano_inspect /path/to/clip.mp4
```

Makefile 与 CMake 都按 `uname -s`/`APPLE` 选择同一组目标：`make all` 在
Linux 上不会构建需要 dlopen DJI 私有 arm64 Host 的
`pano_stitch_dji_mnn_stream`、`pano_stitch_dji_eis_mnn_10bit_stream`，也不会
构建 VideoToolbox/Metal 探针。`make verify-dji-resources` 在 macOS 上用
`shasum -a 256 -c`，在 Linux 上用 coreutils 的 `sha256sum -c`，两者校验的是
1.2.11 快照的 `SHA256SUMS`；旧版研究资源改用 `verify-dji-resources-1145`。

OSV demux 和 HEVC MP4 mux 分别受
`PANOSTITCHKIT_ENABLE_FFMPEG_OSV_DEMUX` 与
`PANOSTITCHKIT_ENABLE_FFMPEG_HEVC_MP4_MUX` 控制；两者默认打开，并可独立
关闭以验证无 FFmpeg 容器能力时的库构建。Apple 原生视频链还依赖
Metal、CoreVideo、CoreMedia 和 VideoToolbox；不会在硬件不可用时静默
退回软件编解码。

CMake 使用方式：

```cmake
add_subdirectory(PanoStitchKit)
target_link_libraries(your_target PRIVATE PanoStitchKit::panostitchkit)
```

### 平台支持矩阵

下表的 Linux 一列在 Ubuntu 24.04 / x86_64 上用 GCC 13 与 Clang 18 实测；
其他 Linux 架构走的是同一套可移植代码路径（`__aarch64__` 相关分支都与
`__APPLE__` 合取，因此 Linux arm64 同样落在可移植实现上），但尚未逐一验证。

| 子系统 | macOS arm64 | Linux |
| --- | --- | --- |
| 可移植 CPU 算法：投影、PanoRect、seam、多带融合、曝光、光流、EIS 网格与全局旋转、RGBA16 通路、UNORM16/half、P010 BT.709 | 是 | 是 |
| 元数据：DNG/BigTIFF、DJI XMP、`djmd`/`xtmd`、ProductMeta、HEVC 配置 | 是 | 是 |
| 资源解析与 `SHA256SUMS` 验签 | 是 | 是 |
| FFmpeg OSV demux / HEVC MP4 mux | 是 | 是 |
| GPU 计算后端（`GpuComputeSession`：全局旋转、CPST Cylinder、PanoRect 行 MRT） | Metal（`MetalGpuSession`，零拷贝） | OpenGL ES 3.1 / CUDA（CPU 边界） |
| HEVC Main10 硬件编解码 | VideoToolbox | FFmpeg VAAPI / CUDA（NVENC/NVDEC） |
| Metal P010 零拷贝纹理链 | 是 | 否（stub 返回 `unsupported`） |
| DJI 私有 Host：HighPrecision、PISFlowAiAB、并行 Sep、traditional 完整 selector、Raw、EIS Runtime | 是 | 否（返回 `unsupported`） |

Linux 上构建的是同一个 `libpanostitchkit.a`，只是把 Apple 专有后端换成
stub。这些 Host 的**参数与状态契约在所有平台上一致**：非法 backend、seam
尺寸、crop ratio、几何越界仍然返回与 macOS 相同的
`invalid_argument`/`unsupported`/`out_of_bounds`，未初始化的 Host 调用
`stitch()` 也照样返回 `invalid_argument`；只有真正需要 dlopen DJI dylib、
Objective-C runtime 或 Metal 的执行步骤才在非 macOS arm64 上退化为
`unsupported`。因此可以在 Linux CI 上跑完整的契约测试，而不必接触私有资源。

### CPU 侧 SIMD 与并行

UNORM16↔binary16 批量转换按平台选择 SIMD 后端：arm64 走 NEON FP16（编译期
启用，Apple Silicon / Linux arm64 / Android arm64 共用，因为 `vcvt_f16_f32`
与 FPCR 的 `mrs`/`msr` 都是通用 AArch64 指令），x86-64 经 CPUID 运行期探测
启用 F16C/AVX2（基线构建仍是可移植 SSE2，老 CPU 自动回退 scalar）。三个后端
在全部 65536 个输入位型上逐位相同，由 `test_unorm16_half` 穷举验证；x86 实测
每样本吞吐为 scalar 的 9–11 倍。

行并行统一走 `src/parallel_for_rows.hpp` 的**动态分块**：行切成远多于 worker
的小块，worker 用原子游标抢下一块。静态等分要求所有核速度相同，这个前提在
Apple Silicon 的 P/E 异构核、ARM big.LITTLE 以及被抢占或降频的共享机器上都
不成立。Apple 平台上 worker 还会声明 `QOS_CLASS_USER_INITIATED`——`std::thread`
默认的 `QOS_CLASS_DEFAULT` 可能让整批 worker 被调度到 E-core。

P010↔RGBA16Float 转换此前完全串行，现已按 2x2 块行并行（4 核实测 3.6–3.7×）。
注意浮点舍入模式是线程局部的，因此每个 worker 内部各自建立
`ScopedNearestRounding`，不依赖"新线程必为默认模式"的隐含前提。

产品锁定的 golden 位型中，凡是经过 `sinf`/`cosf`/`atan2f`/`tan` 的数值只在
Apple arm64 上要求逐位相等——不同 libm 的最后一位差异会被 `findThetaOut`
的相减放大到个位数 ULP。测试在其他平台改用相对容差比较（见
`tests/test_main.cpp` 的 `matchesArm64GoldenFloat`），仍能捕获结构性错误。

### 跨平台 GPU 计算后端

`include/panostitchkit/gpu_compute.hpp` 的 `GpuComputeSession` 把三个数值
stage 在 CPU 边界上开放给非 Apple 平台，后端可选 OpenGL ES 3.1 或 CUDA：

```cpp
panostitchkit::GpuComputeSession session;
session.initialize();  // 或 initialize(GpuComputeBackend::opengl_es)
auto rotated = session.renderGlobalRotationRgba16Float(input.view(), rotation);
```

`queryGpuComputeBackends()` 枚举可用后端，并用 `software_rasterizer` 标注
llvmpipe/SwiftShader 这类 CPU 光栅化实现，调用方可据此拒绝把它当作硬件加速。

三个 stage 的数值契约与 CPU 参考实现一一对应，错误契约（未初始化会话、
残缺 CPST payload、越界行区间）在所有后端上一致。EGL/GLES 与 CUDA 驱动都在
运行期 `dlopen`，因此 `libpanostitchkit` 不会对 `libEGL`/`libGLESv2`/`libcuda`
产生链接期依赖；缺少对应运行时只会让该后端返回 `unsupported`。

Apple 上的正式链路仍然是 `MetalGpuSession`：它保留 GPU-native 纹理租约、
双 MRT 与 fused Cylinder→Global 的零拷贝语义，本接口不替代它。

`MetalGpuSession` 按网格尺寸缓存 `buildDjiPanoRectCpuGrid` 的顶点、
triangle-strip 索引与 Cylinder 的 model texcoord，并用 generation 让对应的
静态 MTLBuffer 槽位跳过重复 `memcpy`；两眼 UV 随 EIS 每帧变化，仍逐帧上传。
**该改动只做过编译验证**：`metal_gpu.cpp` 的 Apple 分支不依赖 Apple SDK
（Metal/ObjC 全部经 `dlsym` 访问），因此可以在非 Apple 机器上用
`-D__APPLE__ -D__aarch64__` 做 x86-64/aarch64、GCC/Clang 的语法与类型检查，
但**尚未在 Apple Silicon 上跑过 `test_metal_gpu` 与 `test_cylinder_cpst` 的
位精确 oracle**，合入前需在 Mac 上复测。

**验证状态**：OpenGL ES 后端已用 Mesa llvmpipe 在无头 EGL 下逐 stage 对齐
CPU 参考——全局旋转与 CPST Cylinder 的 `max|diff|` 为 0.000488（1 个 half
ULP），PanoRect 两张 MRT 的最大通道差为 1 个码值；差异只来自 GPU 用 float32
过滤而 CPU 参考锁定 Metal 的 half 采样。CUDA 后端的三个 kernel 已通过 NVRTC
实际编译并生成含预期入口的 PTX，dlopen 与无设备降级路径也已验证，但**尚未在
真实 NVIDIA 硬件上比对过数值**。

CUDA 与图形后端有两点结构性差异，记录在 `src/gpu_compute_cuda_kernels.hpp`：
CUDA 没有光栅化器，PanoRect/Cylinder 改为按规则网格逐像素做重心插值；
CUDA 纹理单元的双线性只有 8 位定点权重，因此改用 kernel 内 float 双线性。

### Linux 硬件编解码（VAAPI / CUDA）

`include/panostitchkit/hw_video_codec.hpp` 经由 libavcodec 的 hwaccel 通道
提供 HEVC Main10 硬件编解码，后端可选 VAAPI（Intel/AMD）或 CUDA
（NVENC/NVDEC）：

```cpp
panostitchkit::HwHevcEncoderConfig config;
config.backend = panostitchkit::HwVideoCodecBackend::automatic;
config.width = 7680; config.height = 3840;
auto encoder = panostitchkit::HwHevcEncoder::create(config);
```

它与 VideoToolbox 模块共用同一组数据契约：输入输出是 P010，压缩样本是 4 字节
length-prefixed（hvcC 风格）access unit，同步帧携带 VPS/SPS/PPS 与完整
`HEVCDecoderConfigurationRecord`。因此可以直接接到既有的 `OsvDemuxer` 与
`HevcMp4Muxer` 两端，不需要额外的比特流转换。libavcodec 的 HEVC 编码器输出
Annex-B，`src/hevc_annexb.cpp` 负责切分 NAL、转成长度前缀，并从 SPS 的
`profile_tier_level` 生成 hvcC。

`software` 后端（libx265 / 内建 hevc 解码器）不是硬件加速路径，只用于没有 GPU
的构建机上验证比特流契约；`require_hardware=true` 时绝不会被自动选中。

**验证状态**：完整的 encode → 样本契约 → decode 回环已用 software 后端跑通
（见 `tests/test_hw_video_codec.cpp`）：生成的 hvcC 能被 SDK 自己的严格解析器
接受并确认为 Main10 4:2:0 10-bit，每个样本都通过
`validateLengthPrefixedHevcAccessUnit`，解回的 P010 与编码输入的亮度平均偏差
为 0.34/1024。硬件路径只是换了 codec 名与帧上传路径，比特流契约完全相同，
但**尚未在真实 VAAPI/NVENC 设备上跑过**。

当前实现在 CPU 边界交换 P010 帧；VAAPI/CUDA 表面与 GPU 计算后端之间的零拷贝
互操作（DMA-BUF / `cuGraphicsGLRegisterImage`）尚未实现。

旧版资源根默认不配置；外部路径示例为
`/absolute/path/to/external-dji-1145`。Make 可通过
`PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT=/absolute/path` 覆盖，CMake 使用同名
cache path。Host 的 `model_root`（以及 HighPrecision 的 `model_root/config_root`）
非空时显式路径优先；为空时才使用这个构建期根。解析器不会搜索
`/Applications`、当前工作目录或环境变量。解析器只确认固定布局和对象类型；
旧版 Host 部署前仍须运行 `make verify-dji-resources-1145` 完成 162 项内容验签，并保证从验签到
Host/loader 使用结束期间资源树不被并发替换。

资源包完整保留 `case_00` 与 `ml_fis.framework/Resources/{model,cfg}` 的原始
相对结构，共 162 个资源文件；旧版资源说明（随外部快照提供）
和 `SHA256SUMS` 一并版本锁定。模型副本可重定位，是因为产品从 setup 中的
`resource_directory` 读取它们；`default.metallib` 不可用同样方式重定位，产品
实际从所加载 DualStitcher framework 的相邻 `Resources` 目录读取，Host 因而
继续强制校验其 framework 归属。

总头文件：

```cpp
#include <panostitchkit/panostitchkit.hpp>
```

### 推荐：原生 OQ101 Main10 硬件链

`pano_stitch_dji_osv_main10` 是当前用于真实 OQ101 视频的参考集成入口：

```sh
./build/pano_stitch_dji_osv_main10 \
  /absolute/path/input.OSV \
  /absolute/path/output.mp4 \
  --frames 300 \
  --backend mnn \
  --compute-backend metal \
  --bitrate 170000000 \
  --encoder-quality 0.45
```

该入口固定接受 Camera01/slave 与 Camera00/master 两路
3840×3840、30000/1001、BT.709 limited P010，并要求两路 PTS 严格配对。
当前 CLI 只接受 `PTS == DTS` 的无 B-frame 重排输入。输出为
7680×3840 HEVC Main10 / `hvc1` / BT.709 limited 的单视频轨 MP4；
不带音频。默认拒绝覆盖已有路径；`--overwrite` 也只在全部成功后
原子替换目标，失败时不破坏原文件。

默认 GPU 链不把双眼完整 RGBA16Float 上传到另一个会话，不把
PanoRect BGRA8 中央带读回 CPU，不重新上传 AI seam，也不把最终
8K RGBA16Float 读回 CPU。`MetalRgba16FloatFrame` 和
`MetalBgra8UnormFrame` 是 move-only lease：双眼 RGBA 池固定四槽，供当前帧
和下一帧预取同时存活；BGRA seam 池固定三槽（upper/lower/output），Cylinder
RGBA 中间池固定两槽。Global 旋转直接写入编码器 P010 pool，不再物化旋转后的
8K RGBA 纹理。池满会失败闭合，不覆盖在用纹理，也不逐帧扩容。每帧还审计四类
大图边界计数：原图 RGBA16F 上传、最终 RGBA16F 读回、PanoRect
BGRA8 读回、Cylinder seam BGRA8 上传；GPU 常驻入口中任一计数
非零都会直接失败。

2026-08-07 在 Apple M4 上用上述参数对指定 OQ101 真实素材跑完前 1800 帧：
成片 60.060 秒，端到端耗时 58.467430 秒（30.786 fps），即导出耗时/成片
时长为 0.973:1、速度为 1.027× realtime；峰值 RSS 381,157,376 bytes。
输出已经 `ffprobe` 确认为 1800 帧、7680×3840、HEVC Main10/`hvc1`、
30000/1001；一分钟素材按该实测约需 58.4 秒。该结果包含 metadata、初始化、
双路硬解、MNN/Metal 拼接增稳、硬编和 MP4 封装，但只输出视频轨；它是特定机器、
素材和 `--encoder-quality 0.45` 的实测，不是跨设备 8K30 SLA。CLI 默认不指定
encoder quality；默认档的当前 900 帧短测为 34.228931 秒/30.030 秒成片，约
1.140:1，不能套用 0.45 档的数据。

### 兼容/诊断：静态 OSV 试跑工具

`pano_stitch_dji_remap_stream` 用版本锁定的 `remap_0.bin`、`remap_1.bin`
调用 SDK 的重映射接口，便于把双路 3840×3840 鱼眼视频试拼成 3840×1920
等距柱状全景。工具从标准输入读取“相机 0、相机 1 横向排列”的紧密原始帧；
默认输入/输出是 BGRA8，增加 `--rgba16le` 后输入/输出均为 RGBA16LE：

```sh
./build/pano_stitch_dji_remap_stream 3840 3840 --rgba16le < dual.rgba64le \
    > panorama.rgba64le
```

Main 10/P010 视频的旧裸帧诊断顺序为“解码器直接把 P010 转为 RGBA64LE → 本工具
`--rgba16le` → 编码器直接写回 10-bit YUV/P010”；中间不能出现 BGRA8、
`yuv420p` 或其他 8 位像素格式。它不再是 OQ101 Main10 的推荐集成方式；
视频解码、色彩矩阵/范围选择、编码和封装在该兼容工具外由调用方负责。

该入口是使用 DJI 静态 rect remap 与 NovelLinear 融合的诊断工具，不读取逐帧
`oq101` EIS，也不运行 MNN seam 模型；即使使用 RGBA16，它也不能被描述成
DJI Studio 完整视频导出的逐像素 1:1 替代。

### RGBA16 SDK 通路与 Host 边界

`ConstRgba16ImageView`/`Rgba16Image` 使用四个原生 `uint16_t` 通道，行跨度以
字节计。以下 API 构成不降位的输入→remap/融合→输出链：

- `renderPanoramaRemapViewsRgba16`：输出尚未融合的 imageL/imageR；
- `applyPanoramaRemapRgba16`：双线性采样后直接融合，只在最终 uint16 写回时
  舍入一次；
- `blendDjiWarpedPanoramaRgba16`：融合调用方已有的 RGBA16 warp 图；
- `stitchDualFisheyeRgba16`：建立静态 f-theta remap 后执行上述高位深链。

需要 PIS/MNN seam 时采用“8 位代理、16 位主链”：从同帧 RGBA16 另行生成
BGRA8 proxy，只把 proxy 送入现有 PIS/MNN Host；模型输出的 flow/threshold 是
几何控制数据，再交给 `warpDjiFlowAlignedPairRgba16` 或
`warpDjiPisFlowAiAlignedPairRgba16` 采样原始 RGBA16。随后用
`updateDjiWarpedMaskBoundariesRgba16` 扫描 16 位 alpha，并由
`blendDjiWarpedPanoramaRgba16` 完成最终融合。8 位 proxy 的 warp/blend 像素绝不
进入输出，因此这不是把 AI seam 的 8 位结果简单升位。

当前完整支持 NovelLinear、NovelLinearShrink、SeamLinear、EqualWeights 和
EqualWeightsWithMask。现有 multiband、NNColor、PISFlow/MNN 与私有 Metal Host
均按 DJI 1.1.45 的 BGRA8/RGBA8 ABI 实现，不能通过把枚举改成 16 位来获得真实
高位深；RGBA16 API 对这些模式明确返回 `unsupported`。`DjiRawStitcherHost`
虽有独立 RGBA16Uint seam ABI，但原包 Raw 模型已证实不兼容，且它不是这条便携
整图通路的隐式后端。

### 真实 MNN AI 拼缝试跑工具

`pano_stitch_dji_mnn_stream` 在上述静态 rect remap 基础上，不再使用 simple
融合冒充 AI：它先分别渲染 `imageL/upper` 与 `imageR/lower`，按 1.1.45 的
4K AI 几何裁出中央 `3840×384` seam（全景行 `y=768..1151`），再通过严格
Studio dispatcher 调用 `product=53.0.0` 的 `DjiPisFlowAiAbHost`。该 Host
实际加载 `abc323446689def0.bin`，执行 PISFlowAiAB、时域状态与
NovelLinearBlendShrink；成功帧必须返回包含 `0x40` 且不包含 `0x80` 的产品
状态。本机素材连续三帧的状态均为 `0x1050`，Host 帧计数依次为 1、2、3。

工具默认依赖 `/Applications/DJI Studio.app` 中同版本的
`DualStitcher.framework`、`openmcv2.framework`、`ml_fis.framework`、
`libMNN.3.1.2.dylib`、`libdInfer.dylib` 与 framework 自带
`default.metallib`；`--dji-studio-app` 可显式指定另一绝对 app 路径。Host 会在
运行前逐项校验 1.1.45 build 26798 的 SHA-256，未知或混装版本直接失败，不会
回退到 portable PISFlowAi 或 simple blend。

输入契约仍是“stream 0、stream 1 横向排列”的 BGRA8：stream 0 对应
`remap_0`/slave/`imageL`，stream 1 对应 `remap_1`/master/`imageR`。同一视频的
帧必须连续送入同一进程，才能延续产品的 MNN 时域状态。工具会隔离 DJI/MNN
直接写到 stdout 的后端日志，保证标准输出只含完整 BGRA 帧。例如处理前三帧：

```sh
ffmpeg -hwaccel videotoolbox -i input.OSV \
  -filter_complex \
  '[0:v:0]format=bgra[c0];[0:v:1]format=bgra[c1];[c0][c1]hstack=inputs=2[stack]' \
  -map '[stack]' -frames:v 3 -f rawvideo -pix_fmt bgra pipe:1 | \
  ./build/pano_stitch_dji_mnn_stream 3840 3840 | \
  ffmpeg -f rawvideo -pix_fmt bgra -video_size 3840x1920 \
  -framerate 30000/1001 -i pipe:0 -c:v ffv1 output.mkv
```

该工具证明真实 MNN seam 已经执行，但它的上游仍是静态 remap，而不是产品的
逐帧 CSV/EIS PanoRectPass；输出也仍为 BGRA8，并保持 remap 原始球面方向。
因此它不能单独证明 EIS 或 10-bit 已跑通，也不能把整条视频链宣称为 Studio
逐像素 1:1。

### 兼容/诊断：10.1 EIS + 普通并行 AI 裸帧链

`pano_stitch_dji_eis_mnn_10bit_stream` 是保留的 CPU-visible 裸帧 oracle/
兼容工具，使用 Osmo 360 对应的 `10.1.0`、
parallel mask `0xff` 和 PISFlowAi_Sep。产品静态证据表明，profile bitdepth
为 10 时 PanoContext 的像素格式是 `MTLPixelFormatRGBA16Float`，普通
PanoRect 用 half shader 写出 BGRA8 seam，再交给固定 BGRA8 的
DualStitcher。本工具现按该格式链执行：输入适配器把
`rgba64le` UNORM16 收窄为 half，PanoRect 直接产生 BGRA8 MRT，
MNN Host 返回 BGRA8 产品 seam，基础 cylinder 与全局旋转都保持
RGBA16Float，最后再转成 `rgba64le` 交给编码器。这两个
`rgba64le` 转换是 SDK 流式 I/O 适配器，不是 Studio 解码/上传
与导出色彩链的黄金对照。

默认 `--backend mnn` 强制同一 Host 加载版本锁定的
`abc023446689def0.bin`；`--backend studio` 复制 dInfer 优先路由。标准
输入固定为“camera 0/slave、camera 1/master”横向排列的
`rgba64le`，第三个位置参数必须是同一素材的 `.OSV` 元数据；
工具不提供会改变正式相机顺序的 swap 开关：

```sh
./build/pano_stitch_dji_eis_mnn_10bit_stream \
  3840 3840 /absolute/path/input.OSV --backend mnn \
  < dual.rgba64le > panorama.rgba64le
```

工具中可分别审计的构件包括：OQ101 元数据采样、2400-slice
rolling mesh 三轮更新、240×120 half→BGRA8 PanoRect/mask 渲染、
PISFlowAi_Sep/MNN 返回的 flow、threshold、boundary、BGRA8 seam 与 7 路
CPST，RGBA16Float color-adjust cylinder，以及默认 Direction/EIS D·E 与固定
`Ry(-pi/2)` cylinder 坐标基的全局旋转。

它仍不是 DJI Studio Main10 端到端逐像素 1:1 声明，边界如下：

- 该 OQ101 项目的 `panorama.stitcher.color_adjust=1` 已按每帧
  `getCpstFactorsResult` 接入；直接 Metal fixture 已覆盖两侧 factor/alpha、
  edge 和直通区，但尚无 Studio 同源 8K 最终帧作为全图黄金图。
- `rgba64le` UNORM16↔RGBA16Float 和 ffmpeg BT.709/P010 转换是工具
  的导入/导出适配器，尚未证明与 Studio 解码器、Metal 纹理上传
  及编码色彩管理逐像素相同。
- CPU 基础 renderer 保留了已有 Metal oracle 锁定的采样与 half 收窄
  语义；global shader 的 `fast_*`/fast-math 与完整 8K off-center 采样
  仍缺目标 GPU 黄金图，不把格式/拓扑对齐外推为数值 1:1。

`--backend mnn` 是为验收 MNN 分支而显式关闭 dInfer；它不表示 DJI Studio
对同一素材的默认 dInfer 优先路由已在运行时自动选中 MNN。要复制应用路由时
应使用 `--backend studio`，要单独验收随包 `.bin` 则使用 `--backend mnn`。

AI seam 仍按产品默认 `low_level_color_adjust=true`、`compensate=true`、
`use_lsc=false` 执行；这些开关与上述最终 cylinder color-adjust 不是同一层。
私有资源任一格式、尺寸、长度或数值校验失败都会终止，已知 ABI
不命中也不回退到近似拼接。这个失败闭合边界只覆盖资源和已知 ABI；
工具与 Studio 端到端像素差异仍只能作为诊断，不能由子阶段测试推导为零。

从双路 HEVC Main10 OSV 取前 150 帧并编码为 8K Main10 的旧裸帧
诊断示例如下。生产参考应优先使用上文的原生 P010/GPU 常驻工具。
裸 `rgba64le` 管道不携带色彩元数据，因此编码端必须明确把 RGB full-range
转换回 BT.709 limited-range P010；只写 `format=p010le` 会丢失矩阵语义。

```sh
set -o pipefail
input=/absolute/path/input.OSV
output=/absolute/path/output_main10.mp4

ffmpeg -v error -i "$input" \
  -filter_complex \
    '[0:v:0]format=rgba64le[c0];[0:v:1]format=rgba64le[c1];[c0][c1]hstack=inputs=2[stack]' \
  -map '[stack]' -frames:v 150 -f rawvideo -pix_fmt rgba64le pipe:1 | \
./build/pano_stitch_dji_eis_mnn_10bit_stream \
  3840 3840 "$input" --backend mnn | \
ffmpeg -v warning -f rawvideo -pixel_format rgba64le \
  -video_size 7680x3840 -framerate 30000/1001 -i pipe:0 \
  -frames:v 150 -an \
  -vf 'setparams=field_mode=prog:range=full:color_primaries=bt709:color_trc=bt709:colorspace=gbr,scale=out_color_matrix=bt709:out_range=limited,format=p010le,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709:chroma_location=left,setsar=1' \
  -c:v hevc_videotoolbox -profile:v main10 -tag:v hvc1 -b:v 170M \
  -color_range tv -colorspace bt709 -color_primaries bt709 \
  -color_trc bt709 -chroma_sample_location left -y "$output"
```

`30000/1001` 下 150 帧的自然 CFR 时长是 `5.005000` 秒：最后一帧 PTS
为 `4.971633`，下一帧边界为 `5.005000`。验收时应使用
`ffprobe -count_frames` 确认 `nb_read_frames=150`，而不是再用 `-t 5`
产生帧数歧义。

## 产品分派

`DjiStudioStitchOptions` 复现应用层的两个独立选择维度。

同步“已提取两 seam”入口的 `stitch_type` 映射：

| 数值 | 路径 |
| --- | --- |
| `0` | dynamic flow |
| `1` | simple |
| `2` | equal weights |
| `3` | AI flow |
| `4` | equal weights with mask |
| 其他（含 `5`） | 回退到 simple |

正式整图 plane/cylinder render 的 default 分支不同：`5` 选择九参数、四 seam
RawStitcher，其他未知值回退 dynamic。当前双鱼眼便捷 API 没有四 seam raw
输入槽位，因此只在整图 `type=5` 时明确返回 `unsupported`。seam 几何又是第三
套规则：`3` 与 `5` 都使用 wide 高度，其他未知值使用普通高度。

产品字符串到 `DEVICE_TYPE` 的映射：

| `product_version` | `DEVICE_TYPE` |
| --- | --- |
| `10.1.0` | `2` |
| `10.2.0` | `4` |
| `53.0.0` | `3` |
| 其他 | `2` |

`high_precision=true` 的优先级高于 `stitch_type`。dynamic 路径的
`low_level_color_blend=false` 选择 `MultiBandLowHigh`；设为 `true` 时选择
`NovelLinear`。`use_lsc`、`low_level_color_adjust` 和
`low_level_color_blend` 是彼此独立的产品运行时开关。DEVICE_TYPE 4 且
`compensate=true` 时，`low_level_color_adjust` 启用 `NNColorSeamProcessor`：
普通 Compensator 被旁路，并根据 blend 低档选择 AI 颜色 MultiBand 或
NovelLinear。传统 dynamic 在 DEVICE_TYPE 2/3 还会读取同一 setter，改变普通
Compensator 的 apply/edge 阶段；ordinary AI 的 DEVICE_TYPE 2 则不读取它。
严格 seam 分派中，非并行 ordinary AI 无条件由
`DjiTraditionalCompensationHost` 执行，因为 portable MNN 只有数值误差级
oracle；dynamic 则在
`compensate=true` 时要求该 Host。即使 `use_lsc=false`，也不会用 portable
增益或 NNColor 冒充完整产品 selector。

严格 dispatcher 对产品 Host 采用配置代际“夹心”检查：先读取
`configurationGeneration()`，核对全部初始化配置 getter，再读取一次代际；两次
结果不同就拒绝分派。通过后以第二次读到的 token 调用
`stitchAtConfigurationGeneration()`，Host 会在与执行共用的互斥锁内再次校验，
因此并发 `reset()` 或重新 `initialize()` 即使发生在 getter 核对之后也会安全
失败，不会让新配置消费旧分派结果。直接 `stitch()` 的行为保持不变，适用于由
调用方自行同步配置生命周期的场景；`initialize()`/`reset()` 推进代际，
`resetTemporalState()` 只清理跨帧状态，不推进代际。

并行拼接还有两个独立的 AB 配置：配置读取失败时的代码 fallback 是
`enable_parallel_stitch="0"`、`parallel_stitch_mask=0xff`；本次审查机器的
1.1.45 `setting.ini/PerformanceSettings` 显式配置了总开关 `"1"`，且未覆盖
mask，所以有效值为 `true/0xff`。只有总开关最终为 `"1"`、HighPrecision
关闭、产品属于 `10.1.0`/`10.2.0`/`00.1.0`，且
dynamic 命中 bit 0 或 AI 命中 bit 1 时，应用才选择两阶段 Sep 后端。SDK 用
`enable_parallel_stitching` 和 `parallel_stitching_mask` 原样表达这两个输入；
`DjiStudioStitchOptions` 默认采用本次已审计环境的有效 `true/0xff`，显式传 false
可复现配置缺失时的二进制 fallback。
绝不能只看到 mask 为 `0xff` 就推断并行默认开启，也不能把 Sep 静默降级为
non-Sep。尤其 `53.0.0` 在 dynamic 和 AI 两种 stitch type 下都不会进入 Sep；
framework 内可手工构造的 `PISFlowAiAB_Sep` 不属于应用正式可达路径。

dynamic 的 PIS 尺度也由产品类型固定：`10.1.0`/`10.2.0` 使用
`coarsest_scale=1`，`53.0.0` 使用 `2`，未知产品按 DEVICE_TYPE 2 使用 `1`。
正式 dispatcher 会覆盖底层 flow 选项；直接 flow API 才采用调用方显式值。

传统 simple/dynamic 的 gamma 是 RGBA8/BGRA8；只有 SG 开关和 gamma 同时存在
才 render，非活跃的非空 gamma 原样返回。simple 固定正常档，顶层
`sun_glare_low_level` 只影响 dynamic。普通 DEVICE_TYPE 2/4 AI 不接收 SG；
DEVICE_TYPE 3 则使用 Host 自己的 RGBA16Float gamma 与初始化档位。

严格 seam 分派示例：

```cpp
DjiStudioStitchOptions options;
options.stitch_type = 3;
options.product_version = "10.1.0";  // 普通 PISFlowAi，DEVICE_TYPE 2

auto result = stitchExtractedDjiSeamsWithDjiStudioDispatch(
    upper_seam, lower_seam, options);
if (!result) {
    // 错误会指出缺少的产品后端或输入契约。
}
```

## 产品 seam 尺寸

使用 `calculateDjiStudioSeamGeometry` 可以按产品的 double/float 收窄和舍入顺序
计算尺寸。设 `S` 为 `PanoContext+0x98` 的半幅尺寸，宽度为
`trunc(2*S)`：

- 普通路径默认 `seam_overlap_ratio=0.038`，先计算
  `float(S * float(2*ratio))`，再舍入到产品要求的偶数高度。
- 普通 AI 默认 `inner=0.1`、`top=bottom=1`。它先对 `S*inner` 做
  `fcvtas`，再对 `(top+bottom)*B` 做 `fcvtms`，经 float 比例回算并做偶数
  舍入得到 `Hwide`；随后才按截断后的 top/bottom 比例计算内部 `H`，必要时
  强制为偶数。不能把该过程简化成固定“10:1 中央条带”。
- HighPrecision 默认 `high_precision_ratio=0.2`，按
  `float(S*ratio)` 和产品偶数舍入得到 seam 高度。

默认 `S=3840` 时，输出宽为 `7680`，普通、AI `Hwide`、HighPrecision
高度分别为 `292`、`768`、`768`。

## 普通 MNN AI 路径

普通 `PISFlowAi` 的固定网络为两张 `960×96` RGB 输入、两路
`480×48×2` 双向流输出；79 个卷积包含 716,076 个浮点参数。权重已作为 C++
常量嵌入，不需要 MNN。固定非平凡输入上，两路输出对 MNN CPU 后端的最大绝对
误差约为 `4.9e-5` 和 `8.7e-5`。

宿主链包括产品的多级缩放、alpha 129 有效性规则、`FusionMaxFlow(maxclip=7)`、
可选时域滤波、完整二维 5×5 box、环形边缘处理、动态 seam、AI warp 和
`seam_linear` 融合。可直接检查固定模型输出：

```cpp
auto model_flow = runDjiPisFlowAiModel(first_960x96, second_960x96);
```

普通同步 `aiStitchSeams` 对非对称 top/bottom 还有独立的 runtime crop：用未截断
的原始 float 比例计算 `coreH`，固定取 upper 尾部与 lower 头部进行 AI 拼接，
再按 `upper 头部 + blended core + lower 尾部` 重建高度
`2*Hwide-coreH` 的 seam。ratio 大小交换不会交换裁剪方向。严格 seam API 已
实现这一布局；严格 Studio dispatcher 的 ordinary AI 则要求产品 Host，不会
把该 portable 数值近似标成产品 runtime。整图便捷入口缺少产品
PanoRectPass/PanoSpherePass 的扩展 seam 坐标映射，所以会拒绝非对称比例，
而不是错误地贴回中央行带。

这套普通 AI 链不等同于 `PISFlowAiAB`。后者有独立模型、输入翻转/交换、
SunGlare 和 `NovelLinearBlendShrink` 行为，不能互换。

## DEVICE_TYPE 3 的 MNN PISFlowAiAB

`DjiPisFlowAiAbHost` 只接受 DJI Studio 1.1.45 arm64 的指纹资源，固定使用
`product=53.0.0`、`stitchMethod=1`、物理 BGRA8、MNN 和专用模型
`abc323446689def0.bin`。产品内部执行双输入 180° 翻转、上下换序、
`PISFlowAiAB`、`NovelLinearBlendShrink`，最后把结果翻回；`isCompensate`
在应用层对该设备固定为 false。

960×96 固定输入的产品直连与 Host 输出哈希均为 `0x8216304a224858f5`。
3840×384 的产品直连自身在独立进程中出现过 `0x9473b8648ab1f1bf` 与
`0x7c9781f30249ee07` 两个结果，Host 命中同一已观察集合；现有证据不能解释
DJI 内部为何选择不同结果，因此不能把该尺寸描述成跨进程单一确定哈希。

SunGlare gamma 为 RGBA16Float。四种 bool/pointer 组合均按 selector 支持；只有
`enable=true` 且 gamma 非空时真正运行，并要求 789×394，其余组合跳过，非空
gamma 原样返回。一个视频流应顺序复用同一 Host，seek 或换流时调用
`resetTemporalState()`。完整资源表与 oracle 见
[PISFlowAiAB 对齐记录](../tools/research_pis_flow_ai_ab_notes.md)。

## 并行 PISFlowAB_Sep 后端

`DjiPisFlowAbSepHost` 覆盖 `00.1.0`/`10.1.0`/`10.2.0` 的 parallel dynamic 路径。
它按产品先写入 usage=7 的无边框 RGBA32Float flow，再通过同一 fence 执行
WarpFusion；外部流尺寸为 `floor(W*30/H) × 30`，不能把内部左右边框的 10 列
暴露出来。RGBA8/BGRA8、首帧/次帧、temporal reset、active/nil/disabled SG
均已通过产品逐字节 oracle。反汇编和 runtime ivar 探针都确认 `00.1.0` 也构造
PISFlowAB_Sep；二进制中的 PISFlow_Sep 不是该白名单产品的实际分支。并行 AI
使用不同的 `PISFlowAi_Sep`。完整哈希与 ABI 见
[PISFlowAB_Sep 对齐记录](../tools/research_pis_flow_ab_sep_notes.md)；`00.1.0` 的
纠错证据另见[并行 dynamic 后端核验](research-pis-flow-ab-sep-001.md)。

## 并行 PISFlowAi_Sep 后端

`DjiPisFlowAiSepHost` 覆盖同一三个白名单产品的 parallel ordinary AI。产品先
按原始 float ratio 得到 `coreH`，用固定方向裁出 upper 尾部/lower 头部，再把
usage=7 的外部 RGBA32Float flow 和同一 fence 依次交给 CalcFlow、WarpFusion。
该外部 `flowLr` 在 build 26798 中只是全零 ABI 占位纹理；真正用于 warp 的
RGBA32Float 对齐场位于 `PISFlowAi_Sep` 私有 CVMetalTexture。Host 只在锁定
framework 指纹后读取它，并同时读取 threshold、左右边界与逐列 seam。输出只包含
`W×coreH`；它与同步 selector 的 cap 重建不是同一职责。

`coreH` 只决定 AI seam 纹理高度。CPST 的 `ext_alpha_h` 与
`edge_ext_alpha_h` 是两段彼此独立的一维 alpha 范围；Host 通过必填的
`cpst_source_height` 接收后续 Cylinder 双目原图高度，在 selector 前按该上限
预分配，并只校验两个高度不超过源图。不得把它们绑定到 `coreH` 或
`seam_height_wide`；OQ101 主链传入固定输入高度 3840。

Host 默认锁定正式 `use_dinfer=true`、加密 ordinary `model_a` 与 MNN fallback、
RGBA/BGRA、crop ratio、low-level 属性和 789×394 RGBA16Float gamma ABI。
显式 `use_dinfer=false` 仅作为研究入口，已验证会直接加载
`abc023446689def0.bin`；流式工具对应 `--backend studio|mnn`，为了显式验收
随包 `.bin`，CLI 默认 `mnn`；使用 `studio` 才复制正式 dInfer 优先路由。
10.2.0 开启 NNColor 时还同时校验 `abc223406389def0.mlmodelc` 首选模型和
`abc223406689def0.bin` fallback，避免只锁普通 AI 模型而漏掉可达分支。
普通 `PISFlowAi_Sep` 实测不读取 SG/gamma，但 compensate/useLSC/DEVICE_TYPE 4
NNColor 仍进入第二阶段产品逻辑。10.1.0 BGRA 与 10.2.0 RGBA 首帧固定哈希分别
为 `8a4c62eeeefa2294`、`40bfe3b478ac3166`。完整裁剪、模型、状态和 oracle 见
[PISFlowAi_Sep 对齐记录](../tools/research_pis_flow_ai_sep_notes.md)。

10.1.0 默认 `compensate=true` 的 DEVICE_TYPE 2 分支还会消费两组垂直 alpha、
两组每列 HOR_FACTORS 和两组每列 EdgeGains。Host 对六个 MTLBuffer 的精确长度
与有限值逐项校验，再由 `blendDjiPisFlowAiSepCompensatedRgba16` 按
`AiCompensateAndSeamBlendShader` 的 YCrCb、边缘增益和 SeamBlend 顺序重放。
合成 BGRA8 代理的 dInfer/MNN 两条 compensated oracle 降位后最大误差均为
1 个 8 位码值；真实 10-bit 输入保留代理没有的低位，因此只把产品 BGRA8
输出当诊断对照，不强制二者逐字节相同。

正式 Host 还会拒绝超过 16384 的 Metal 2D 纹理、已知会产生零尺寸/越界的
小 width/core/flow，以及小于 960×96 core 的 10.2.0 NNColor。普通 AI Sep
两阶段成功后状态可保持 `0x10`；Host 以 Metal FIFO 完成、`0x10` 存在且
`0x20/0x80` 均不存在为成功边界，不再误套同步 selector 的 `0x40`。两种 Sep
CPU 诊断 API 在 selector 前分配所有 CPU 读回缓冲，避免 OOM 发生在
产品时序已经推进之后。生产用 `stitchMetal()` 则直接借用同一
Metal device 上的 upper/lower/output BGRA8Unorm texture，跨帧复用内部
RGBA32Float flow texture 与 fence，同步返回同帧 CPST、状态、flow 范围和
几何摘要。融合 seam 仍由调用方的 GPU lease 持有，不把 PanoRect 或 seam
图像像素读回 CPU。为执行 fail-closed 有限值和越界校验，Host 会把私有
480×48 flow 读入可复用 CPU scratch，并在 CPU 检查共享存储中的逐列
threshold/boundary/seam 控制数据；这些控制面读取不计入四项大图传输计数，
也不会作为完整 replay 公开返回。

`PISFlowAi_Sep` 的 `need_crop=true` 样本在 build 26798 当前 Apple GPU 上出现过
flow 越界诊断，尚无覆盖 ratio/方向/backend 的稳定矩阵，因此版本锁定 Host 暂时
只开放产品阈值判定下的 non-crop；这不是把该异常输出升级成 1:1 golden。
`PISFlowAB_Sep` 则按正式 method 0 setup 把 crop 固定为 `1.0/1.0`。

## Traditional 完整 selector Host

`DjiTraditionalCompensationHost` 直接调用产品
`FlowStitchSeams` 或 `aiStitchSeams`，覆盖非并行 dynamic 的
`00.1.0/10.1.0/10.2.0/53.0.0`，以及 ordinary AI 的前三个产品。它锁定
128 字节 setup、正式应用保持为零的四个中间字段、crop/core/output 几何、
setup `+0x7b` 与公开 color-adjust setter 的双重状态，并把 Compensator、
EdgeCompensator、NNColor、SunGlare 和融合留在原产品 selector 内执行。

在严格 seam dispatcher 中，非并行 ordinary AI 无条件要求该 Host；dynamic 在
`compensate=true` 时同样必须提供。不再把非并行 ordinary AI、普通补偿、LSC
或 DEVICE_TYPE 4 NNColor 静默改走 portable 实现。外部 exposure gain 和
portable static boundary 不能插入产品 selector。Host 的固定输入/输出哈希、
首帧/次帧/reset 与开关矩阵记录在
[traditional selector 对齐记录](../tools/research_traditional_compensation_notes.md)。

## Raw 四 seam 边界

`DjiRawStitcherHost` 的直接 ABI 固定接收两张 BGRA8 sRGB seam 和两张
RGBA16Uint RAW seam，输出跟随 RAW 几何；`useLSC` 在 build 26798 中不读取。
然而原包 `abc023446689def0.bin` 与 Raw 路径固定 XOR 解包协议不兼容，产品构造器
会打印 `Invalid model` 并终止宿主进程。正式 Host 因而只校验原包模型精确
指纹和失败边界后安全返回 `unsupported`，不接收研究重封装模型；将同一原包
模型复制到仓库不会改变这项协议冲突。完整证据见
[RawStitcher 审计](research-raw-stitcher.md)。

## HighPrecision 可选后端

`DjiHighPrecisionHost` 与 `DjiHighPrecisionCompensationHost` 的 framework、
动态库和可写日志根仍要求调用方显式提供绝对路径；模型与配置根可显式覆盖，
留空则解析到版本锁定资源包。加载前仍逐文件校验完整清单。
其中两个关键二进制的 SHA-256 为：

- `ml_fis`：`308f663fa8e971e5134e73ddcba0f1faccffd830d250b99c744b962a8ad60278`
- `libdInfer`：`ddcce3bb7a5e1a69cbc30d1961afc6586c9a93eaabdc3e26544026c7e0fd30d9`

旧 Host 复现 `StepA → StepB`、首帧标志和失败状态；完整 Host 通过
DualStitcher 执行 `StepA → ai_compensateWarpedSeams → StepB`。两者只接受
物理 BGRA8，RGBA8 不会被自动解释成 BGRA8。DJIStudio 主程序调用的三参数
HighPrecision selector 固定 `useLSC=false`，所以 dispatcher 会忽略顶层
`use_lsc`；四参数底层 selector 只保留给直接研究调用。当前已完成 ABI、
资源、状态位与 Metal 实机初始化验证，但尚不能把补偿控制流证据外推为
所有真实素材的逐字节数值证明。初始化或运行失败时不得退回普通 CPU 算法。

## 增稳与 DirectionLock

元数据和公开 API 四元数使用 `x,y,z,w`。滚动快门路径组合前一、当前、后一姿态
组，并保留 ITD、LRO、vsync、曝光、float 舍入及 `53.0.0` 专属时序分支。

DirectionLock 使用 `DjiDirectionLockVideoMode`，不是 VideoResource：

- `panoramic=0`：以 `1.5×fps` 间隔维护四个锚点，在 `2×fps` 半径窗口执行
  产品排除中心滤波并用 SQUAD 插值。
- `hyperlapse=3`：使用前后各 25% 窗口构造 FTR，窗口最多 24 个样本，再按
  实际帧号间隔执行 `0.95` 时序低通。

`product_name == "53.0.0"` 的第二水平参考轴为 `+Y`，其他产品为 `-Y`；
panoramic 首帧还会强制选择第二轴。元数据入口会自动传播该产品分支。

跨帧调用必须复用 `DjiDirectionLockState`；几何或视频流变化时显式重置。
但 DJI Studio 本素材项目的 `panorama.direction_lock=0`；正式默认分支不是
有状态 DirectionLock，而是每帧用 frame 0 的整套元数据调用
`EisGetMatrixForDirection` 得到固定 D，再把当前帧 E 组合为
`(C^T*(D*E)*C)^T`。末尾转置来自 Studio 将 wrapper 的
row-major 连续值原样解释为 GLK/Metal 列，是反向采样所需的
逆旋转，不能省略。只有显式打开方向锁时才调用
`EisGetMatrixForDirectionLock`。最终 cylinder 投影还会在右侧无条件乘固定
`Ry(-pi/2)` 坐标基，完整顺序为
`user_rotation * studio_view * Ry(-pi/2)`。

当前 `DjiEisDualCameraSliceRotations` 已有 OQ101 rolling PanoRect ordinary
half、带 7 路 CPST 的 color-adjust cylinder 与全局旋转消费者；但老的便捷
重映射仍只持有一组 view-hold 姿态，不能替代双相机各自的 CSV/EIS mesh。
端到端解码/编码色彩管理、global fast-math 全尺寸黄金图和 Studio 同源最终
视频对照尚未闭合，因此现有子阶段证据不能外推成逐像素 1:1 声明。

本库同时提供产品 sphere/rect CPU 网格、rect 的静态 remap GridInt/CSV、
sphere 的活动 CSV1 与遗留 CSV2 静态构建，
LensType 0 标准射线及 LensType 1/2/3 版本锁定角度表、CamLensType 5/8 投影、
双相机温度状态，以及 Pano rolling 的 2400 张矩阵整数索引、1/3 轮迭代、
level-2 静态 cache 与 VideoMode 4 强制分派。请求 level 只有 1/2 是独立分支，
其他值都归一为三轮；level-2 没有逐帧 key，按 EIS 实例生命周期分别缓存两颗
相机的首次静态 mesh。它们的精确 ABI、FMA 顺序，以及仍缺失的连续相位
`derollingMapHex` 和 renderer 消费链见
[PanoRect/PanoSphere 与 EIS 对齐审查](research-pano-eis-renderer.md)。

## RGBA/BGRA 契约

`PixelFormat::bgra8` 表示内存字节顺序为 B、G、R、A；CPU 内核通过逻辑通道
映射模拟 Metal 采样得到的 RGBA。RGBA8/BGRA8 均支持非紧密 `row_stride`，并
检查紧密行宽和末行地址溢出。同一双图调用必须使用相同像素格式，混合 RGBA/BGRA
会被拒绝。AI 诊断输入统一输出为物理 RGBA8。HighPrecision 则始终严格要求物理
BGRA8。

## 证据等级与兼容限制

子阶段 oracle、固定哈希和反汇编控制流只能证明相应版本、路径和输入范围。
仓库不分发 DJI 或用户源媒体。它已包含当前 OQ101 所需的 OSV 容器
demux、HEVC Main10/P010 VideoToolbox 硬编解码、Metal BT.709 limited 转换
与 video-only MP4 mux，但不包含音频处理/AV 复用、DNG 去马赛克、通用
播放/转码、加密/压缩 ProductMeta 或所有未观察产品 schema。没有以同一真实素材、
同一解码像素、标定、元数据、运行时开关和产品 extractor/composer 完成的黄金图
比较，就不能把子阶段结果外推为整条拼接与增稳链逐像素 1:1。

旧 `DjiHighPrecisionHost` 与完整补偿 Host 已按产品证据在同一份
PanoStitchKit 链接镜像内共用 `ml_fis` 租约，二者不能同时初始化。由于本项目
产出静态库，若多个 dylib 分别静态链接它们，各镜像会各有一份守卫，应用仍须在
模块边界统一串行化。其他 MNN/dInfer/Metal Host 的跨类型全局状态尚无产品
oracle，因此代码不猜测性扩大互斥范围；混用时应逐个初始化并在切换前销毁旧 Host。

详细证据、算法顺序和负向行为见[逆向工程说明](reverse-engineering.md)。

普通 AI 的模型后处理模块已通过 `DjiAiFlowPostprocessor` 按新版顺序连接；
组合后处理现有 2,420,160 个最终光流 float 与原版序列逐位一致，尚不包含视频模型输入及 warp，详见 [本地后处理连接](research-ai-flow-pipeline.md)。

`DjiAiFlowEstimator` 已提供两路重叠图像到光流/接缝的本地入口，内部连接预处理、
实际 Core ML 推理和后处理；实际模型集成测试不加载 DJI 私有库。该入口尚不输出最终全景。

普通 NN 双图变形已提供本地 Metal 内核，48 张图像、6,122,752 字节与新版原版一致，
见[变形源码替换](research-ai-warp-source.md)。逐帧阈值生成也已连接到变形入口，10,640 个 float 与原版一致；
几何路由、补偿与最终全景合成仍待接入。

`DjiAiFlowEstimator::processAndWarp` 已连接图像估计、阈值与双图变形，
实际模型集成测试通过；输出仍为两张对齐图像，补偿及最终合成尚未完成。

带接缝线性混合分支已完成本地 Metal 翻译，24,318,400 字节与原版一致；
默认开启补偿的 OQ101 路径仍未完成，不能用该分支替代其补偿算法。

新版带颜色补偿的接缝混合内核已由 `blendDjiAiCompensatedImages` 本地实现，
64 张图像、50,733,952 个输出字节与 1.2.11 原版逐字节一致。该接口显式接收
补偿参数；参数生成、NNColor、HighPrecision 和完整无私有 Host 全景链仍未完成。

补偿器的垂直权重曲线生成已本地恢复：72 条曲线、107,074 个 float 与新版
原始函数逐位一致，独立测试仅链接系统库。权重缓冲区布局、图像统计和完整
增益求解尚待迁移；详见[补偿参数源码恢复](research-compensation-source.md)。

渲染尺寸分支的补偿权重布局已由 `createDjiCompensationAlphaLayout` 恢复，
36 组原版 initMask 的六个输出缓冲区、219,918 个 float 逐位一致。
图像统计、逐帧增益、DSP 分支和完整全景链仍待恢复。

补偿直方图预处理已由 `collectDjiCompensationHistogram` 本地恢复，36 组输入的
36,477,600 个比较掩码字节及 877,800 个统计值与新版原始内核完全一致。
完整统计、增益求解、高精度及无私有 Host 全景链仍未完成。

补偿统计的 GPU 预处理与 CPU 归约已连接，并与新版原始 `statHistInfo` 对照：
54 组输入的 43,056 个灰度 float、165,888 个直方图 int 完全一致。
边缘补偿回调、其余统计、增益求解和完整全景链仍待恢复。

补偿边界搜索之前的双向灰度平滑已本地恢复，48 组输入、229,056 个 float
与新版原始函数逐位一致；峰值筛选、有效区域判断及完整全景链仍待恢复。

峰值驱动的补偿分块调整已本地恢复：48 组配置、66,450 个整数与新版
`updateIdxEndBuf` 完全一致。峰值提取、有效区域判断和完整全景链仍待恢复。

有效区域判断已由 `evaluateDjiCompensationAreas` 本地恢复，48 组配置、
13,440 个标记及统计值与新版 `searchValidArea` 完全一致。
峰值提取、增益求解与完整全景链仍待恢复。

完整补偿边界搜索已由 `searchDjiCompensationBoundary` 连接，80 组原始
`searchBoundary` 对照、424,399 个中间结果及输出值一致；离线和独立测试通过。
其余灰度/颜色统计、增益求解与完整全景链仍待恢复。

完整灰度统计已由 `calculateDjiCompensationGrayStatistics` 本地恢复，640 组原始
`statGrayInfo` 对照、2,004,352 个输出值逐位一致，覆盖历史均值和全部五种分类。
颜色统计、增益求解、HighPrecision 与完整无私有 Host 全景链仍待恢复。

颜色统计已由 `collectDjiCompensationColorStatistics` 本地恢复：192 组独立输入
和 24 组图像派生统计输入，共 698,624 个输出值与新版 `statColorInfo` 逐位一致。
增益求解、边缘补偿、HighPrecision 与完整无私有 Host 全景链仍待恢复。

增益求解前的参数调整已由 `adjustDjiCompensationGainFactors` 本地恢复，
512 组配置、83,776 个输出值与新版原函数逐位一致，默认配置也已核对数据段。
实际增益求解、后处理、HighPrecision 和完整无私有 Host 全景链仍待恢复。

完整分块增益求解已由 `calculateDjiCompensationGains` 本地恢复：768 组输入，
125,664 个增益和分类值与新版完整 `calcGains` 逐位一致，保留历史增益和块间范围状态。
增益后处理、边缘补偿及完整无私有 Host 全景与增稳连接仍待完成。

增益后处理的无效分块插值与异常增益处理已本地恢复。两个原函数独立对照
211,712 个值，按原顺序串联对照另 104,832 个值，均逐位一致。
后续时间/空间平滑、列增益生成及完整全景与增稳连接仍待完成。

时间增益平滑已由 `smoothDjiCompensationTemporalGains` 本地恢复：768 组输入、
126,336 个输出值与新版原函数逐位一致，保留历史匹配、弱匹配回退与峰值边界行为。
历史刷新、空间平滑、列增益生成及完整全景与增稳连接仍待完成。

补偿历史刷新已由 `refreshDjiCompensationHistory` 本地恢复，保留每块均值连续
24 次更新、直方图历史混合及清零范围。768 组独立输入与 128 条六帧的时间平滑/刷新序列，
共 8,544,768 个输出值与新版原函数逐位一致。空间平滑、列增益生成及完整全景连接仍待完成。

分块空间平滑已由 `smoothDjiCompensationSpatialGains` 本地恢复：768 组输入、
165,024 个输出值与新版原函数逐位一致，保留非对称双向遍历和首尾增益/均值修复。
列增益生成、列级平滑及完整全景拼接与增稳连接仍待完成。

列增益生成已由 `extendDjiCompensationGains` 本地恢复：512 组输入、48,108,864 个
输出值与新版原函数逐位一致，包含渲染和 DSP 两条路径及不同边界权重。
列级平滑、完整补偿串联及全景拼接与增稳连接仍待完成。

列级平滑已由 `smoothDjiCompensationColumnGains` 本地恢复：512 组输入、64,419,840 个
输出值与新版原函数逐位一致，包含双向缓冲状态、DSP 路径和平面参数导出条件。
完整后处理串联、边缘补偿及全景拼接与增稳连接仍待完成。

完整六步增益后处理已由 `postprocessDjiCompensationGains` 本地连接：直接对照新版
完整 `postProcessGains`，320 组输入、23,524,912 个输出值逐位一致。
串联验证修正了负中间均值与 0..4 历史分类标记的接口校验。统计/求解/历史刷新整链、
边缘补偿及完整全景拼接与增稳连接仍待完成。

补偿器的参数调整、求解、完整后处理和历史刷新已由 `solveDjiCompensationFrame` 连接。
320 组独立输入及 80 条四帧序列，共 24,530,608 个输出值与新版连续 CPU 阶段逐位一致。
完整图像统计连接、边缘补偿及全景拼接与增稳整链仍待完成。

已增加 `analyzeDjiCompensationImages`，连接准备好的 DSP 图像统计、求解与历史更新。
四条四帧序列的 797,184 个图像派生统计 CPU 输出与原版一致，源码测试未加载私有库。
此对照前半段使用源码统计，尚不能证明完整原版 calc 整链一致；DSP 准备、完整原版
图像路径对照、边缘补偿及全景拼接与增稳仍待完成。

图像统计参考已升级为全原版 GPU/CPU 路径：六条四帧序列、1,867,264 个准备好的
DSP 图像到补偿参数/历史输出值逐位一致，包含默认 1920 列、64 块几何。
DSP 裁剪缩放、边缘补偿、最终全景图像与增稳整链仍待完成。

DSP 图像准备已增加 `prepareDjiCompensationImages`：源码裁剪缩放及同参数的 Apple
系统高斯滤波。48 组新版原裁剪函数对照，68,411,264 个图像字节完全一致；回归测试
无需加载 DJI 库。边缘补偿、最终全景渲染和高精度/NN/增稳整链的去私有库验收仍未完成。

边缘补偿的分块到逐列展开、双向平滑已移植为 C++：512 组新版原函数序列、
28,281,600 个浮点值逐位一致，独立测试仅链接系统 C++ 库。边缘统计、增益求解与
历史更新仍需恢复，尚未完成整个 SDK 的无 DJI Studio 全景拼接验收。

边缘补偿离群值处理与基于直方图的分块平滑也已移植：768 组原函数对照，
294,912 个浮点值逐位一致。边缘插值、时域历史和上游统计/求解仍需完成。

边缘历史保存与每帧统计重置已恢复：384 次独立调用及 64 条六帧序列，共
8,094,252 个输出值与新版原函数逐位一致。时域增益混合本身、边缘插值、统计和
求解仍需恢复；高精度／NN／增稳整链尚未完成。

边缘时域增益混合及其与历史更新的连接已取得 8,094,252 个逐位一致输出。
原版首块存在数组前一位置读取，源码将其显式建模为边界参数；实际构造器对应值
仍需确认。边缘插值、统计求解和完整高精度／NN／增稳链仍未完成。

边缘无效分块插值与完整后处理已连接：512 组插值对照、128 组完整原版后处理对照，
分别有 196,608 和 4,785,280 个浮点值逐位一致。边缘图像统计、增益求解和构造器
集成仍待完成；完整高精度／NN／增稳目标尚未完成。

边缘有效区域分类与灰度统计已恢复：分别有 131,072 个输出值和 1,146,880 个浮点值
与新版原函数逐位一致。图像统计内核、分块边界、增益求解及完整高精度／NN／增稳
集成仍待完成。

边缘分块端点更新与完整边界搜索已恢复：512 组端点对照、128 组完整搜索对照通过。
后续仍需完成图像统计内核、边缘增益求解和完整高精度／NN／增稳集成。

边缘有效区 GPU 掩码与列统计已恢复：60 组完整原函数对照，42,617,808 个图像字节和
117,576 个列统计值完全一致。亮度统计内核、边缘增益求解及高精度／NN／增稳整链
仍需完成。

边缘亮度统计已恢复：144 组、9,149,328 个输出值与新版原始内核逐位一致。
该对照使用单 SIMD 线程组，排除了原版默认调度中会偶发丢计数的初始化竞态；
源码补上同步屏障，不能据此宣称原版默认调度的无条件逐位复刻。
边缘增益求解及完整高精度／NN／增稳集成仍未完成。

边缘求解器的分块统计归并已恢复：512 组完整原版 calcGains 调用中提取的
2,097,152 个中间输出值逐位一致。这里仅完成求解输入归并；增益选择、限制及
完整高精度／NN／增稳链仍需继续实现。

完整边缘增益求解器 calcGains 已恢复：1,536 组完整原函数对照，最终六路增益、
类别变化及中间统计共 6,979,584 个值逐位一致。源码独立回归与内存检查通过。
后续仍需连接边缘图像准备、历史状态和渲染，完成整个高精度／NN／增稳 SDK。

边缘 CPU 每帧处理链已连接：边界搜索、统计、求解、后处理和历史刷新在 64 段
四帧序列中对照通过，13,527,098 个值逐位一致。该验证仍显式提供原版越界读取的
前置值，且输入为预先生成的 GPU 统计；真实图像整链和完整 SDK 独立运行尚待验证。

双目 DSP 图像到边缘补偿参数及历史状态的链路已接通：8 段四帧图像序列中，
1,690,690 个输出值与原版各阶段逐位一致。验证仍排除原版 GPU 竞态并显式提供
历史越界前置值；原始相机图像准备、最终渲染及整个 SDK 独立运行尚未完成。

接缝混合前的双输出补偿渲染已恢复：96 组图像、104,087,296 个字节与新版原始
渲染内核完全一致，含奇数高度取整与透明像素边界。现有回归及主机内存检查通过。
该结果覆盖 RGBA/BGRA8 校正阶段，完整高精度／NN／增稳 SDK 集成仍未完成。

现已提供 `DjiAiCompensationAnalyzer`：以完整投影重叠区尺寸初始化后，逐帧传入
两张已形变图像及 `use_lsc` 标志，即可按新版 AI 路径完成居中 ROI、缩放、模糊、
普通补偿和边缘补偿分析，并统一管理两套历史。支持保留配置的历史重置；失败不会
推进历史。12 段四帧序列中，10,701,593 个值与原版 ROI 指令、构造器及分析阶段
逐位一致。该入口尚不包含原始鱼眼投影、最终渲染及整个高精度／NN／增稳主入口；
原版边缘直方图竞态及时间滤波越界前置值的验证限定仍然适用。

`DjiAiCompensationAnalyzer::processForRender` 现可生成与原版绑定一致的完整渲染
参数；`processAndCorrect` 则继续输出校正后的左右重叠区图像。纵向权重已对照
原版构造器实际缓冲区，12 段四帧序列的 2,614,928 个参数值与
1,050,822,720 个校正图像字节逐位一致。两条入口均在全部成功后才推进历史。
这里输出仍在最终接缝混合之前，尚不代表完整 SDK 已脱离 DJI Studio。

The 1.2.11 source AI compensation analyzer also exposes `processAndBlend`:
warped overlaps → stateful compensation analysis → fused compensated seam
blend, with explicit boundaries and seam. Original-reference comparisons cover
48 frames and 525,411,360 output bytes without differences. This stage does
not establish complete HighPrecision/NN/EIS SDK independence from DJI Studio;
main-entry integration remains in progress.

`DjiAiOverlapStitcher` now joins real bundled-model NN estimation, warp, mask
boundaries, compensation and fused blend for projected RGBA/BGRA8 overlaps.
It supports continuous frames and coordinated clip reset. This ordinary AI
route is a source integration step; raw fisheye/EIS projection, HighPrecision
and the complete SDK main entry remain unfinished.

The ordinary AI source path can now accept full projected eye images through
`DjiAiOverlapStitcher::processProjected`, crop their overlaps, run NN/compensation,
and assemble the projected panorama. Original 1.2.11 copy calls match all
218,836,856 tested assembly bytes. Raw camera projection/EIS and HighPrecision
remain outside this completed stage.

Source AI frame results now also carry `cylinder_cpst`, the ordinary planar
compensation and outer alpha buffers needed by the final Cylinder renderer.
The 1.2.11 ordinary AI getter intentionally omits peripheral edge compensation;
48-frame original-reference checks match 1,485,152 exported parameter words.
The final high-bit-depth Cylinder/main-SDK connection remains in progress.

The Main10 `processFrame` entry now accepts
`DjiOq101Main10AiBackend::source` with an explicit absolute 1.2.11 resource root.
This connects raw half-float eyes, rolling mesh, NN, Cylinder compensation and
EIS without initializing the private Host. The source GPU-frame/P010 entries
are connected through an explicit two-read/one-upload seam bridge. Legacy
defaults, whole-SDK independence and 1:1 real-video output remain unfinished.
