# 架构

本文说明 PanoStitchKit 的分层结构、各模块的职责，以及一帧画面从输入到输出经过的执行模型。

## 1. 分层

代码分为四层，依赖只能自上而下：

```
apps/cli                   产品命令（pano-export、pano-inspect）
   │
assembly                   组合根：唯一同时依赖 platforms 与 plugins 的层
   │
   ├── plugins             配方、容器、相机：描述"做什么"
   ├── platforms           provider 与互操作：描述"在哪里、用什么硬件做"
   │
modules                    平台中立层：类型、契约、计划与执行
```

`plugins` 与 `platforms` 互不依赖，都只依赖 `modules`。把两者连成一条可执行处理链的工作只在 `assembly` 中进行。

### 1.1 平台中立层（`modules/`）

| 模块 | 职责 | 不包含 |
| --- | --- | --- |
| Core | 有理数时间、标识符、错误与 `Result`、摘要、半精度数 | 文件系统、媒体库、GPU |
| Contracts | 图像、缓冲、资源域、完成信号、几何、相机与媒体描述 | 线程池、驱动对象、原生类型 |
| Platform | 设备目录、能力注册表、设备会话、上传服务 | 供应商头文件、画质与回退策略 |
| Runtime | 计划编译、stage 执行、解码调度、帧配对、会话 | 机型参数、算法数学 |
| Kit | 面向用户的会话 API 与需求描述（`Composition`） | 着色器、码流解析、模型选择 |

依赖方向为 Core → Contracts → Platform → Runtime → Kit。`PANOSTITCHKIT_MODULES_ONLY=ON`（预设 `modules`）只构建这一层，不需要任何 GPU、编解码或 NPU SDK。

### 1.2 平台层（`platforms/`）

| 目录 | 内容 | 资源域 |
| --- | --- | --- |
| `providers/host` | 全部算法的可移植 CPU 实现，是每个配方的功能基线 | `host` |
| `providers/metal` | Metal 计算与渲染 | `metal` |
| `providers/gles` | EGL/OpenGL ES 计算、DMA-BUF 导入 | `gles` |
| `providers/apple-video` | VideoToolbox HEVC 解码与编码 | `host`、`metal` |
| `providers/apple-coreml` | Core ML 模型执行 | `host` |
| `providers/rockchip-mpp` | MPP HEVC 解码与编码 | `dmabuf` |
| `providers/rockchip-rga` | RGA 格式转换与缩放 | `dmabuf` |
| `providers/rockchip-rknn` | RKNN NPU 推理 | `host` |
| `interop/dmabuf-egl` | DMA-BUF 的布局、所有权与 DMA heap 分配 | `dmabuf` |
| `interop/negotiator` | 跨资源域连接的协商 | — |
| `video` | 与硬件无关的解码帧队列语义（背压、格式变更、flush） | — |

Metal、GLES 和 Rockchip 的 provider 在任何平台上都能编译：原生库通过 `dlopen` 加载，库缺失时编译出"报告不可用"的实现。因此"本机没有该硬件"是运行时可查询的结果，不会表现为链接失败。

### 1.3 插件层（`plugins/`）

| 目录 | 内容 |
| --- | --- |
| `recipes/studio1211` | 普通 AI 光流配方：PanoRect、光流、动态接缝、颜色补偿、增稳、柱面渲染 |
| `recipes/studio1211-traditional` | 传统光流（PISFlowAB）配方，复用 studio1211 的数值实现 |
| `recipes/studio1211-highprecision` | 高精度配方：Core ML 的 Backbone、NNFlow、Warp/Blend |
| `containers/osv` | OSV 解复用（基于 FFmpeg） |
| `containers/mp4` | HEVC 视频与 AAC 直通的 MP4 封装（基于 FFmpeg） |
| `containers/hevc` | hvcC 记录、Annex-B 与长度前缀格式转换、SPS 解析 |
| `containers/isobmff` | ISO BMFF 盒子遍历与样本定位 |
| `containers/dng` | DNG/TIFF 中的 DJI 私有元数据 |
| `cameras/dji` | OQ 系列相机 profile、djmd 元数据 schema、出厂标定与 IMU 时间线 |

机型差异只在 `cameras/dji` 中处理一次。下游只接收语义化字段，不再按机型分支。

### 1.4 组合根（`assembly/`）

| 头文件 | 作用 |
| --- | --- |
| `machine.hpp` | 探测本机设备、登记 provider，并生成后端报告 |
| `studio1211.hpp` | 普通与传统配方的装配入口 |
| `studio1211_bindings.hpp` | 每个 stage 的输入面绑定 |
| `studio1211_geometry.hpp` | 输出尺寸、接缝宽度等互相关联的几何量 |
| `high_precision.hpp` | 高精度链：唯一同时连接两个配方的位置 |
| `traditional.hpp` | 传统光流链 |
| `clip_transport.hpp` | 把一段视频送入会话并封装为 MP4 |

## 2. 执行模型

处理链按"配方声明需求，编译器选择实现，执行器按计划派发"的方式运行。

### 2.1 stage 图

配方把一帧的处理描述为一条线性 stage 链。每个 stage 声明以下内容：

- 所需能力（计算、推理、固定功能 2D、编解码）及 kernel 名称；
- 输入与输出的图像描述（尺寸、格式、色彩）；
- 必须排在哪些 stage 之后（不体现在数据流上的顺序约束）。

stage 不指定由哪个 provider 执行。

### 2.2 计划编译

`PlanCompiler` 把 stage 图和本机能力编译为冻结的 `ExecutionPlan`，共六步：

1. 解析输入事实与用户意图；
2. 对每个 stage 筛选合法实现，并逐个询问候选 provider 是否认识该 kernel；
3. 求解相邻 stage 之间的资源域连接；
4. 优化物理图；
5. 计算并预留内存预算；
6. 准备 provider 并冻结计划。

`ExecutionPolicy` 中的偏好（首选设备）只影响合法候选之间的排序；硬约束（禁用的 provider、是否允许软件替代、是否允许经主机内存中转）不满足时，编译直接失败，并返回完整诊断。

自动选择只在编译阶段发生。运行中不会因为驱动错误把 Metal 换成 CPU，也不会把 Main10 降为 8-bit，因此每段输出都能追溯到确定的执行计划。

### 2.3 资源域与跨域连接

资源域描述"哪个执行者能直接访问这块内存"。当前定义了四个域：

| 域 | 含义 |
| --- | --- |
| `host` | CPU 可直接寻址的内存，是唯一保证可映射的域 |
| `metal` | Metal 纹理与缓冲 |
| `gles` | GLES 纹理与缓冲 |
| `dmabuf` | Linux DMA-BUF，MPP、RGA 与 GLES 之间零拷贝共享 |

域用可扩展的标识表示，不使用封闭枚举，核心代码也不按域名做分支判断。两个 stage 处于不同域时，由 `interop/negotiator` 询问两端 adapter 能否直接导入。不能直接导入时，只有策略允许，才通过主机内存中转（CLI 参数 `--deny-host-transfer` 可禁止中转）。

### 2.4 后端报告

`Machine::report()` 逐项列出本机装载了哪些 provider；未装载的会说明缺少什么、原因是什么。`pano-export` 在每次导出前打印这份报告，以及计划中每个 stage 落在哪个 provider、哪个域。

该报告用于发现一类不会报错的情况：例如指定了 `--rknn-model`，但 NPU 没有装载成功时，计划会合法地选用 host 上的可移植模型，导出照常完成，但接缝区域的结果与 NPU 路径不同。

### 2.5 跨帧状态

光流历史、曝光增益等跨帧状态由配方持有，并且只在整帧成功后才提交。某一帧在中途失败时，不会污染下一帧的输入。

## 3. 构建组织

- CMake 是唯一的构建定义。每个模块、provider 和插件都是独立的静态库 target，名称为 `pano_<name>`，别名为 `Pano::<Name>`。
- 原生依赖只链接到对应 provider 的 target，不会传递到中立模块。
- 安装导出的公开入口只有两个：`PanoStitchKit::Assembly` 和 `PanoStitchKit::Kit`。其余 target 也会一并安装，原因是静态库的传递依赖必须位于同一个 export set 中；它们不属于公开接口。
