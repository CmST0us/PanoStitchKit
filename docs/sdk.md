# SDK 集成

## 1. CMake 接入

```cmake
cmake_minimum_required(VERSION 3.20)
project(MyStitcher LANGUAGES CXX)
find_package(PanoStitchKit CONFIG REQUIRED)
add_executable(my_stitcher main.cpp)
target_compile_features(my_stitcher PRIVATE cxx_std_20)
target_link_libraries(my_stitcher PRIVATE PanoStitchKit::Assembly)
```

配置时用 `-DCMAKE_PREFIX_PATH=/path/to/PanoStitchKit` 指定安装目录。最小可运行示例见 [`examples/sdk-consumer`](../examples/sdk-consumer/)。

### 1.1 公开 target

| target | 用途 |
| --- | --- |
| `PanoStitchKit::Assembly` | 组合根：探测本机设备、登记 provider、装配处理链 |
| `PanoStitchKit::Kit` | 会话 API |

包里的其他 target 是这两个入口的实现细节，不属于公开接口。

### 1.2 包变量

| 变量 | 内容 |
| --- | --- |
| `PanoStitchKit_PLATFORM` | 构建时的平台：`macos`、`rk3588` 或 `portable` |
| `PanoStitchKit_RESOURCE_ROOT` | 安装目录中的算法数据根目录 |
| `PanoStitchKit_COREML_MODEL` | 普通 AI 光流的 Core ML 模型目录 |
| `PanoStitchKit_MODEL_ROOT` | Linux 转换模型目录，macOS 包中为空 |
| `PanoStitchKit_RKNN_MODEL` | 普通 FP16 RKNN 模型，macOS 包中为空 |

这些路径都根据当前安装位置计算，不会引用构建机上的源码目录或 `build/` 目录。

## 2. 调用流程

[`apps/cli/export.cpp`](../apps/cli/export.cpp) 是完整的参考实现。一次导出分为以下七步：

| 步骤 | 接口 | 结果 |
| --- | --- | --- |
| 1. 读取元数据 | `pano::cameras::dji::readVideoMetadata()` | 标定、IMU、时序 |
| 2. 探测本机 | `pano::assembly::Machine::probe()` | 可用 provider 与后端报告 `report()` |
| 3. 解析配置 | `pano::recipes::studio1211::resolveOq101Configuration()`，然后调用 `registerStudio1211()` | 已校验的尺寸配置，并登记配方的 provider |
| 4. 构建 stage 图 | `buildOq101StageGraph()`；高精度链用 `pano::assembly::buildHighPrecisionChainGraph()` | 线性 stage 链 |
| 5. 编译计划 | `Machine::makeContext()`，然后调用 `Context::prepare()` | `ExecutionPlan`：每个 stage 的 provider、设备和资源域 |
| 6. 绑定输入 | `Oq101Bindings::create()`，然后交给 `PanoramaSession` | 会话 |
| 7. 处理 | `pano::assembly::transportClip()`，或逐帧调用 `submit()` / `tryReceiveSample()` | MP4 或编码样本 |

### 2.1 双眼角色

OSV 中两路视频的顺序固定为：第一路是 Camera01（slave），第二路是 Camera00（master）。OQ102 的几何角色与此相反。应调用 `pano::assembly::studio1211EyeRolesSwapped()` 来判断，不要在调用处自己写分支。

### 2.2 资源域的传递

编码器的输入域要从准备好的计划中读取（编码 stage 的域），再传给 `VideoEncoderRequest::inputDomain`，不要写死为 `host`。同样，解码请求的 `outputDomain` 要与图的 `decodeDomain` 保持一致。

在 macOS 上，Metal 与 VideoToolbox 都可用时，组合根会登记 `apple.videotoolbox.metal.decode` 和 `apple.videotoolbox.metal.encode`，解码帧会直接以 P010 格式落在 `metal` 域。入口形态名称 `hostP010` 也允许 P010 位于 Metal 域，所以不能根据名称判断数据存放在哪里。

## 3. 有界解码流水线

在开好两路解码器和编码器、完成 stage 绑定之后、第一次提交之前，调用 `PanoramaSession::enableDecodePipeline()` 即可启用流水线。

### 3.1 线程结构

| 线程 | 工作 |
| --- | --- |
| 输入线程 | 读取压缩包 |
| 解码线程 | 解码与双眼配对（独占） |
| 调用线程 | 执行完整的 stage 图并提交编码 |
| 编码回调 | VideoToolbox 异步完成 |

光流历史、warp → 补偿 → blend 的顺序以及时间戳语义，都与串行执行时一致。

### 3.2 队列容量

| 队列 | 上限 |
| --- | --- |
| 待解码包 | 4 个，数据与配置字节合计不超过 32 MiB |
| 已配对帧 | 2 对 |
| 编码端未取出的输入 | 16 帧 |
| 配对器每路未配对观测 | 8 个 |

这些上限不代表进程总内存。8K 租约仍受各自资源池的预算约束。队列满时返回 `wouldBlock`；单个包过大时返回 `insufficientMemory`。

### 3.3 并发约束

- 启用流水线后，允许一个线程调用 `submit`，同时另一个线程读取输出；其余配置都会冻结。
- 调用 `finish`、`cancel` 或销毁会话之前，必须先结束输入线程。
- `transportClip` 会自动遵守上述顺序，并串行访问 muxer 的音视频写口。
- 自定义的 `ClipSessionPort` 默认不并发，只有实现了 `supportsConcurrentInput()` 时才并行搬运。
- 取消或析构会唤醒所有阻塞等待者，并回收工作线程。

非 Apple 后端如果要启用流水线，需要先确认 provider 能在专属工作线程上被调用。

## 4. macOS 加速选项

以下选项通过 `Studio1211Assets` 和 `HighPrecisionAssets` 设置，CLI 中有对应的参数（见 [命令行工具](cli.md)）。

### 4.1 普通链

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `Studio1211Assets::gpuCompensation` | true | 颜色补偿的裁剪、缩放、σ=1.5 模糊和逐像素校正由 Metal 执行；统计归约、增益求解和跨帧历史仍在主机上完成 |
| `Studio1211Assets::residentOrdinaryImages` | false | 普通 AI 链的 prepare、warp、融合大图保留在 GPU 上。适用于标准普通 CPST 图，要求页对齐的共享 Metal 缓冲 |

Metal 补偿编译时禁用快速数学，用显式 fma、half 量化和整数舍入来复现主机的数值路径。

### 4.2 高精度链

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `metalPreparation` | true | 金字塔、面积缩放和小张量打包由 Metal 执行 |
| `metalTensorIO` | true | 高分辨率输入写入共享 Metal 张量，Core ML 的输出直接转换 |
| `overlapModelPreparation` | true | NNFlow 与高分辨率打包重叠执行，最多同时有一个 Metal 任务 |
| `flowUnits` | `all` | NNFlow 的计算单元 |
| `nativeMetalPost` | false | 原生 Metal Warp/Blend，结果与 Core ML 路径不同 |
| `fuseMetalPost` | false | 把颜色校正与 Blend 合并提交 |
| `gatherFlowResamples` | false | NNFlow 大批量相关采样改写为有界 gather，结果与默认路径不同 |

所选的 Metal 路径初始化失败时直接报错，不会回退。

### 4.3 高精度链的约束

- **时序历史**：`FlowHistory` 用三个槽位维护时序，只有 Blend 成功后才提交特征与流场。
- **共享内存**：大尺寸 host 图像租约按 64 KiB 对齐。在统一内存的 Mac 上，完整的页对齐范围可以直接借给 Metal 使用；不满足条件时走复制路径。
- **打包任务**：任务必须在输入映射释放前等待完成或析构排空；任务未完成时，同一槽位不能复用。
- **Core ML 输出**：`CoreMlOutputView` 只能在同步回调期间借用。调用方必须完成有限值校验并保留 stride 语义，不能把原始指针带出回调。
- **融合提交**：启用 `fuseMetalPost` 时，要把同一个值传给 `buildHighPrecisionChainGraph`、`attachHighPrecisionCompensation` 和 `highPrecisionAttachments`，并登记 `nativeMetalPost=true`。图中的 `highprecision.compensated_blend` 与普通 Blend 是不同的 stage；如果漏接补偿回调，会直接失败。
- **跨帧预取**：在绑定并打开解码器之后、启用解码流水线之前调用 `PanoramaSession::enableInferencePrefetch()`。排队上限为 1 帧，另有 1 帧在准备、1 帧在消费，内存预算要能容纳这些租约。

### 4.4 Metal provider 生命周期

Metal 配方的 provider 按会话创建，默认把全局旋转与紧随其后的 P010 转换合并为一次提交。旋转的输出可能带有待完成的 Completion，下游必须等待或轮询它。provider 持有在途租约，析构前会排空，所以它必须在所依赖的 `MetalContext` 之前销毁。

## 5. 范围

SDK 只包含本库自己实现的算法，公共 API 不暴露任何依赖 DJI Studio 运行时的后端。各平台的能力边界见 [平台支持](platforms.md)。
