# PanoStitchKit 重构 Roadmap

> 配套文档：[正向架构设计](panostitchkit-forward-architecture.html) 定义**目标态**（分层、契约、插件协议、执行计划）。
> 本文定义**执行顺序、每阶段边界与可执行的验收门**，并按 2026-09-10 工作区（`b31bddd`）重新核对了架构文档 §02 / §14 的仓库事实。
>
> 制定日期：2026-09-10 · 基线提交：`b31bddd` · 阶段顺序表示依赖关系，不是工期承诺。

---

## 1. 现状复核：架构文档记录 vs 当前工作区

架构文档的仓库事实停留在 2026-09-09 审阅时点。此后 `88a4816` / `a612b40` 两次提交已经完成了相当一部分 §14「中间态治理」和 §13「工程组织」的工作。重新核对结果：

| 架构文档记录（2026-09-09） | 当前实际（2026-09-10） | 状态 |
| --- | --- | --- |
| `tools/` 376 个文件，其中 174 个 `research_*` | `tools/` 已不存在，研究探针与原版对照工具已移出交付树 | ✅ 已完成 |
| `tests/` 200 个文件直接平铺 | `tests/` 60 个测试源 + `fixtures/`，已有 `apple-reference` CTest 标签 | 🟡 已收敛，但仍按文件名而非契约层组织 |
| 根 CMake 约 1,236 行 | 根 `CMakeLists.txt` 59 行 + `cmake/` 7 个模块 | ✅ 已完成 |
| 单个静态库汇入算法、媒体、平台 | 仍是单个 `panostitchkit` STATIC；`cmake/Library.cmake` 259 行列出全部源码 | ❌ 未开始 |
| 62 个公共头文件 | 64 个公共头 + `panostitchkit.hpp` 全量 umbrella | ❌ 未开始（产品 API / SPI / 内部实现仍同级导出） |
| `DjiOq101Main10Stitcher` 约 1,841 行 | `src/oq101_main10_stitcher.cpp` 2,059 行 | ❌ 未拆分，且已增大 |
| 安装闭包、preset、外部 `find_package` 消费者 | `release`/`macos`/`macos-xcode`/`linux-rk3588`/`sdk-only`/`dev` 全部可用，两端安装与迁移验证通过 | ✅ 已完成 |

**当前规模**：`src/` 顶层 121 个文件 + `src/internal/` 69 + `src/metal/` 2；公共头 64；`apps/cli/` 2,593 行；合计约 183k 行。
最大单文件：`metal_gpu.cpp` 4,498 · `stitcher.cpp` 4,414 · `gpu_compute_gles.cpp` 3,342 · `pis_flow_ai_sep.cpp` 3,282 · `exposure.cpp` 3,091 · `oq101_main10_stitcher.cpp` 2,059。

### 1.1 架构文档未记录、但必须进 roadmap 的三项债务

**债务 A — 产品库仍编译并公开导出 DJI Host 对照路径。** 这与项目「运行时不依赖 DJI 真实二进制」的根本约束直接冲突，也是架构文档 R8 / ADR-002 的直接对应项：

| 文件 | Host | 运行期依赖 |
| --- | --- | --- |
| `src/pis_flow_ai_ab.cpp` | `DjiPisFlowAiAbHost` | DJI Studio 1.1.45 二进制，macOS arm64 锁定 |
| `src/pis_flow_ab_sep.cpp` | `DjiPisFlowAbSepHost` | 同上 |
| `src/pis_flow_ai_sep.cpp` | `DjiPisFlowAiSepHost` | 同上（**混合文件**：另含自有的 CPST 校验与 Metal 帧类型） |
| `src/traditional_compensation.cpp` | `DjiTraditionalCompensationHost` | 同上（整文件都是 Host，文件名有误导性） |
| `src/raw_stitcher.cpp` | `DjiRawStitcherHost` | 同上 |
| `src/high_precision.cpp` | `DjiHighPrecisionHost` | `dlopen` ml_fis + inference dependency |
| `src/high_precision_compensation.cpp` | `DjiHighPrecisionCompensationHost` | `dlopen` libdInfer / libMNN / openmcv2 / ml_fis / DualStitcher |
| `src/dji_eis_runtime.cpp` | `DjiEisRuntimeHost` | `dlopen` `runtime/PanoPreview.full.bundle`（由 DJI 真实可执行文件转换而来） |
| `src/stitcher.cpp` | `DjiStudioStitchOptions` 携带 6 个 Host 指针，dispatcher 按 DJI selector 分发 | 「源码管线与旧 Host 必须唯一选择」 |

这些 Host 全部经 `include/panostitchkit/panostitchkit.hpp` 导出为公共 API；`DjiOq101Main10StitcherOptions` 里仍保留 `dji_studio_application` 路径与 `DjiOq101Main10AiBackend::{mnn, studio}`。它们的价值是**数值对照 oracle**，不是产品能力，必须迁出产品闭包。

**债务 B — 后端选择是编译期整链开关。** 正是架构文档 §09 反对的「按全局 backend 枚举选择整条流水线」。当前用 `*_stub.cpp` 做编译期替换（`video_toolbox_codec_stub` / `metal_p010_stub` / `gpu_compute_gles_stub` / `gpu_compute_cuda_stub` / `high_precision_coreml_stub` / `osv_demuxer_stub` / `hevc_mp4_muxer_stub` / `hw_video_codec_stub` / `pis_flow_ai_warp_stub`），加 `PANOSTITCHKIT_PLATFORM ∈ {macos, rk3588, portable}` 决定 CLI 源文件。缺能力表现为**配置失败或空实现**，不是 prepare 阶段可解释的 `MissingCapabilityReport`。

**债务 C — 两套产品命令。** `apps/cli/stitch_macos.mm`（1,713 行）与 `apps/cli/stitch_linux.cpp`（521 行）各自实现解码、配对、调度、编码、封装。架构文档 §14 要求收敛为单一 `ExportSession` 用例。

---

## 2. 三条不可违反的执行规则

**R-A · 行为冻结先于结构变更。**
任何模块拆分之前，被移动代码的数值行为必须已被固定证据锁住（golden 摘要 + 复现命令）。当前唯一完整的对照来源是旧库本身和 DJI Host oracle；先把它们变成可重复调用的 harness，再动代码。

**R-B · 旧库是「内部对照实现」，不是兼容层。**
架构文档 ADR-002 要求破坏性发布、不建兼容桥。执行上的准确含义是：迁移期内 `panostitchkit` 旧 target 保持可构建、保持绿，**只作为测试 oracle**；新产品路径不调用它完成任何工作，它不进入安装闭包，不出现在新公共头里，P5 删除。

**R-C · 每次合并保持两平台绿。**
`ctest --preset macos-dev` 与 RK3588 上的 `ctest --preset linux-rk3588-dev` 在每个可合并单元后都必须通过。板子上的复核由 `tools/dev/verify-rk3588.sh` 一条命令完成（本机推代码过去，板子不需要任何远端凭据）。已知的 7 组 Linux 数值差异（compensation_alpha / curve / frame / gains / postprocess、dynamic_seam_1211、edge_compensation）保持为**已记录的既有差异**，重构不得让它扩大，也不得在重构中"顺手"修改而与结构变更混在一起。

---

## 3. 阶段计划

### P0 · 资产清单与行为基线　`规模 S–M`

**目标**：在动任何代码前，把「哪些行为已被证明、证据在哪里、谁能重建」这三件事固定下来；把 DJI Host oracle 移出产品闭包。

工作项：
1. 建立 [`docs/validation/asset-inventory.md`](validation/asset-inventory.md) ✅ —— 由 `tools/dev/asset_inventory.py` 生成而非手写，逐项记录 path、行数、是否进产品库、测试引用、DJI 二进制依赖与迁移去向；`--check` 可作为 CI 门。
2. 固定行为基线 ✅ —— [`docs/validation/behavior-baseline.md`](validation/behavior-baseline.md)：三层证据（139 个 golden fixture、7 组 `apple-reference` 逐位用例、端到端导出 SHA-256）、已继承结论的确切范围、三项冻结的已知差异，以及五类无法重建的资产。
3. **DJI Host 退出产品闭包** ✅（提前执行，见第 6 节 D-2；实际发现是 8 个 Host 而不是 6 个）：
   - 新增 `research/harness/dji-hosts/`，独立 target `psk_dji_host_harness`，由 `PANOSTITCHKIT_BUILD_DJI_HOST_HARNESS` 控制，默认 `OFF`、不安装；
   - `panostitchkit.hpp` 移除 7 个 Host 头（安装的公共头 64 → 57）；`DjiOq101Main10AiBackend` 枚举与 `dji_studio_application` 从正式 options 中整体删除；
   - `DjiStudioStitchOptions` 的 6 个 Host 指针字段与 dispatcher 中对应分支删除，改为明确的 `unsupported`；
   - `pis_flow_ai_sep.cpp` 与 `traditional_compensation.cpp` 是混合/误名文件，按内容拆分而非按文件名迁移。
4. 建立 `tools/dev/check-boundaries.sh` ✅，实现 `no-dji-runtime`、`no-vendor-headers`（P1 起生效）与 `install-closure` 三条规则。

**出口门**：
```sh
cmake --preset macos && cmake --build --preset macos          # 无 research target
nm -u build/macos/lib/libpanostitchkit.a | grep -c 'ML_ImageStitcher\|EisInit'   # 期望 0
tools/dev/check-boundaries.sh --rule no-dji-runtime            # 通过
ctest --preset macos-dev                                       # 60 项基线不变
```
产品安装闭包中不出现 `PanoPreview.full.bundle` 解析、`ml_fis`、`DualStitcher`；每项关键证据有可定位出处；无法重建的资产（模型图 `.inc`、`remap_*.bin`）已被单独标注。

**风险**：移除旧 Host 后失去一部分 oracle 能力。实际结果：直接调用 Host 的对照完整保留（harness 已构建并通过契约测试）；**经由 `stitchExtractedDjiSeamsWithDjiStudioDispatch` 传入 Host 的 selector 级对照不再可用**，需要时应在 harness 内实现 harness 侧 dispatcher，而不是把 Host 指针放回产品契约。见 `research/harness/dji-hosts/README.md`。

---

### P1 · 平台中立核心、资源契约与 Session 状态机　`规模 L`

**目标**：让 `Core / Contracts / PluginSDK / Platform / Runtime` 五个模块在**没有任何 GPU、DMA、codec、NPU SDK** 的环境下独立编译并通过契约测试。此阶段不迁移任何拼接算法。

工作项：
1. 拆 `cmake/Library.cmake`：`modules/{Core,Contracts,PluginSDK,Platform,Runtime,Kit}/` 各自 `CMakeLists.txt`，导出 `Pano::*` target；明确源文件清单，不用递归 GLOB。旧 `panostitchkit` target 原样保留（R-B）。
2. `PanoCore` ✅：`MediaTime{value,timescale,clock}` 有理数时间（跨时钟运算一律拒绝、转换必须显式指定取整）、`Identifier<Tag>` 强类型身份与 `FrameID{clip,epoch,sequence}` 连续性判定、`Error`（domain/code/stage/frame/context/cause 链）与 `Result<T>`。接口重新设计，不搬旧签名；数学基元按需再迁。
3. `PanoContracts` 🟡：资源模型已完成 —— `ResourceDomainID`（可扩展标识，非封闭枚举）、`Access`（映射/复制/导出/渲染目标分别声明）、`NativeLayoutToken`（不透明，adapter 独有）、`ResourceDescriptor` + `generation`、`ResourceLease` / `WritableLease`、`Completion`、`ImageDescriptor` / `ImageSurface` / `MappedImageView`、`InteropEdge` 与 `ResourceInterop` / `ResourceAccess` 协议。待补：`Buffer`，以及 `VideoDecoding`、`VideoEncoding`、`ImageProcessing`、`ComputeProviding`、`InferenceProviding`、`DeviceResourceServices` 六个能力协议。
4. `PanoPlatform` ✅：`DeviceCatalog`（三层身份互不蕴含：同一 `PhysicalDeviceID` 的两个 `BackendDeviceID` 拥有各自独立的 `ResourceDomainID`）、局部 `ProviderRegistry`（按协议类型定能力，非全局服务定位器）、`CapabilityGraph` 与 `MissingCapabilityReport`（区分"能力不存在"与"存在但被设备约束排除"）、`DeviceSession`（绑定后的最小服务句柄集合，设备丢失后拒绝再绑定）与 `DeviceResourceServices` / `ResourceAllocator` / `Executor` 契约。
5. `PanoRuntime` ✅：`FrameSet`（按 `CameraID` 标记观测，顺序不再承载 master/slave 语义）、`FrameJoiner`（按归一化 PTS 配对而非到达顺序；缺眼、重复时间戳、积压超限、EOS 残留都是显式错误；容差必须由 policy 显式声明）、`SessionCoordinator` 状态机与四步状态提交、`PlanCompiler` 六步（解析→硬过滤→逐边协商→稳定排序→预算→冻结指纹）与 `ExecutionPlan`（分别报告 hostTransfer / deviceCopy / 预留字节，不合并成一个 zero-copy 布尔值）。旧 `osv_frame_scheduler.cpp` 的隐式约定在此提升为一等契约。
6. **Fake provider 套件** ✅ `modules/Testing`：会复用 allocation 并推进 generation 的池、不可映射的设备私有纹理、按登记边协商且区分原生布局的 interop、可由测试推进的延迟 `Completion`、可模拟设备丢失的池。它们的价值在于**故意不具备**某些能力——在一个什么都支持的假 provider 上跑通说明不了任何问题。待补：软件 codec 替身与 CPU 合成图输入源。
7. `modules/conformance/` ✅：10 组一致性用例，CTest label `conformance`。覆盖不可映射资源拒绝映射（而非偷偷 readback）、显式传输可计量、未登记域对无合法路径、原生布局不同即不可导入、池复用使旧租约失效、持有句柄 ≠ 像素可读、设备丢失后隔离不回池。

**出口门**：
```sh
# 中立性证明：不探测 FFmpeg / Metal / Rockchip，也不需要运行资源
cmake --preset modules && cmake --build --preset modules && ctest --preset modules
ctest --preset modules -L conformance          # 契约一致性套件
tools/dev/check-boundaries.sh --rule no-vendor-headers
```
**当前状态**：`modules` preset 配置时不做任何 FFmpeg / Metal / Rockchip 探测，
12 项测试全绿（Core 3 + Contracts 3 + Platform 1 + Runtime 3 + conformance 2）。
三条边界规则全部 PASS。契约用例覆盖：有序配对、解码乱序、缺眼、重复 PTS、
队列满背压、N 失败时 N+1 在途、EOS 双路 drain、尾帧 drain、取消唤醒所有等待者、
`deviceLost` 资源隔离、共享拒绝、池复用 generation 失效。

**剩余项**：软件 codec 替身（等 P2 接入真实 codec 时一并补），以及
`ImageProcessing` / `ComputeProviding` / `InferenceProviding` 的 conformance
——它们要等 P2 有真实 provider 才有对照对象，现在写等于凭空规定实现细节。
必须通过的契约用例：有序配对、解码乱序、缺眼、重复 PTS、队列满、N 失败时 N+1 在途、EOS 双路 drain、尾帧处理、取消唤醒所有等待者、`deviceLost` 资源隔离、共享拒绝、池复用要求（无借用者 + 读写完成 + codec 已释放）。
生成文件只出现在 `.work/`；`research` 默认不构建。

**风险**：契约设计过度。缓解：只为已存在的六类真实变化（机型、配方、推理引擎、compute 后端、codec、资源域）建协议；架构文档 §15 的「扩展验收标准」作为检验——连续新增实现若都要求改 Runtime 的 `switch`，说明抽象划错。

---

### P2 · Ordinary 功能基线 + Apple 加速路径　`规模 XL（本 roadmap 的主体）`

**目标**：新 `ExportSession` 在 macOS 上完成实际导出，行为落在 P0 冻结的基线内；同时 portable CPU 具备**完整 Ordinary 功能路径**（不承诺实时）。

**已建立最小闭环** ✅ `modules/Kit`：`Context` → `Asset` + `Composition` →
`PreparedComposition` → `PanoramaSession`。端到端测试全程只用替身 provider：
计划编译 → 按 `CameraID` 提交观测 → 解码乱序配对 → 帧序校验 → 从设备预算取
输出面 → 按帧序提交 → drain 到 `completed`。同时钉住缺能力诊断、EOS 缺眼、
预算耗尽、设备丢失与取消五条失败路径。**这是新架构第一次把各层串起来跑通。**

建议按两条可并行的轨道推进：

**轨道 P2-a · Portable 功能基线**（无硬件依赖，可与 P2-b 并行）

已迁移（每项都通过 CTest label `migration` 的逐位等价对照）：

| 旧实现 | 新位置 | 等价性验证方式 |
| --- | --- | --- |
| `src/unorm16_half.cpp` | `pano::core` binary16 转换 | 全部 65536 位型穷举，对照旧库实际启用的 `arm64_neon_fp16` 后端 ✅ |
| `src/p010_bt709.cpp` | `pano::platforms::host` P010 ↔ RGBA16Float | 固定种子伪随机 8 轮 + legal range 边界 + 非有限值极值图案，双向及往返 ✅ |
| `src/multiband.cpp` 的权重构造 | `pano::recipes::studio1211` | 四维参数空间密集扫描（正常/退化/极窄重叠 × 6 种高度 × 3 种 bandStep × seam 落在区间内外），逐位比较 ✅ |
| `src/internal/eis_half_angle_math.hpp` `eis_heading_atan2.hpp` | `pano::recipes::studio1211` heading math | 半角正弦 40 万点扫描 + 域边界；atan2 覆盖四象限、等幅、零轴、指数缩放分支与 gap 分支，比较 double 位型（含 NaN payload）✅ |
| `src/internal/nn_sha256.hpp` | `pano::Sha256` / `sha256` / `toHex` | 契约测试用 NIST 标准向量（正确性不靠"和旧实现一样"定义）；等价对照覆盖 0–200 字节全部长度 + 固定种子随机 + 百万字节 ✅ |
| `src/internal/bounded_channel.hpp` | `pano::BoundedChannel` | 行为契约：FIFO、close 排空 vs cancel 丢弃、容量阻塞生产者、取消唤醒两侧、多生产者多消费者不丢项；重复运行 8 次确认稳定 ✅ |
| `src/edge_compensation.cpp` 的块级链路 | `pano::recipes::studio1211` 边缘补偿 | 随机 texel 覆盖小坐标与 uint32 回绕边界；3 种宽度 × 重叠有效性 × 首帧 × 3 种 extent × 哨兵取值；退化列计数产生 NaN 的位型一致。**这是七组冻结差异之一** ✅ |
| `src/compensation_frame.cpp` | `pano::recipes::studio1211` 整帧求解 | 6 种块数 × 首帧与否；验证历史**只在前三步全部成功后**才刷新。**这是七组冻结差异之一** ✅ |
| `src/compensation_postprocess.cpp` | `pano::recipes::studio1211` 后处理链 | 6 种块数 × 3 种宽度 × 重叠有效性 × 首帧 × DSP × extent 的组合，**逐步对照六个阶段**而非只比最终结果（只比结果会放过两步之间互相抵消的错误）；块数不足的边界单列。**这是七组冻结差异之一** ✅ |
| `src/compensation_histogram.cpp` | `pano::recipes::studio1211` 直方图/块划分 | 4 种宽度 × 3 种块宽 × 4 种 alpha，含带初始化中心的分支；**密集等强度候选**（峰值排序没有坐标平局关键字）；平坦曲线的无峰分支。**这是七组冻结差异之一**（`compensation_curve`）✅ |
| `src/compensation_gains.cpp` + 8 个补偿类型 | `pano::recipes::studio1211` 增益求解 | 随机扫描 400 轮 × 4 种块数，外加**显式构造的 11 条分支触发条件**（高峰值、窄分散、class 4、色度精修、均值比降权与改判、重叠无效的衰减与归一、弱有效约束、均值修正、class 0）——随机输入很难同时满足多个阈值。**这是七组冻结差异之一** ✅ |
| `src/compensation_alpha.cpp` | `pano::recipes::studio1211` alpha 曲线 | 11 种高度 × 7 种 extent × 两组曲线参数 + shape 与指数端点的退化取值 + 六类非法参数。**这是七组冻结差异之一**，源文件内的 `#pragma clang fp contract(off)` 一并迁移 ✅ |
| `src/eis_rotation.cpp` 的七个纯矩阵函数 | `pano::recipes::studio1211` EIS | 4000 组随机矩阵乘法与求逆 + 奇异/非有限矩阵；4000 组四元数；三轴旋转覆盖零角/直角/随机；缺省方向 2000 组（含双轴长度接近的选择分支）；微调与合成各 1000 组。比较 double 位型，**-0.0 与 +0.0 视为不同** ✅ |
| `src/pis_flow_ai_fixed16.cpp` + `internal/nn_fixed16.hpp` + `parallel_for_rows.hpp` | `pano::platforms::host` 可移植定点核 | 两个内联算术函数逐位核对 4096 组随机 half 与定点边界；插值轴 11 种尺寸；elementwise 6 种操作 + 标量右操作数 + 非法形状；上采样 4 种几何；卷积 5 种几何（含 depthwise）✅ |
| `src/seam.cpp` 的 DP 核心与两个放大函数 | `pano::recipes::studio1211` seam | 随机代价场 6 种形状 × 4 种步进惩罚；**全平局**与单行低谷图案（平局规则只有在平局时才显现）；放大覆盖放大/缩小/等尺寸/极端比例与越界行 ✅ |
| `src/projection.cpp` | `pano::recipes::studio1211` 投影 | 径向系数 0–10 项 × 3 组切向 × 3 种 scale × 每组 200 条随机射线，含光轴退化分支两侧与后半球拒绝；反投影 4000 点；等距柱状三种尺寸密集扫描 + 越界。比较 double 位型 ✅ |
| `src/seam_blend_portable.cpp` + `compensated_blend_portable.cpp` + `internal/metal_reciprocal.hpp` | `pano::platforms::host` 接缝混合 | 4 种宽高比（跨过 `width*0.038 < height` 这条判据的两侧）× rgba/bgra × 两种补偿采样策略，逐字节比较整幅输出；列缓冲刻意混入**跨度退化为零**的列，alpha 在 0.99 抑制阈值两侧密集取样。`-ffp-contract=off` 随文件迁移 ✅ |
| `src/compensation_correct_portable.cpp` | `pano::platforms::host` 逐路补偿 | 同上 4 种宽高比 × rgba/bgra × 两种采样策略，两路输出各自逐字节比较；另外把新实现与**着色器源码**逐行核对了一次——逐位对照只能证明新旧两份 CPU 代码一致，证明不了 CPU 与 GPU 一致。核对结果见 `docs/validation/behavior-baseline.md` §4.1 ✅ |
| `src/mps_gaussian_portable.cpp` + `compensation_prepare_portable.cpp` + `internal/metal_float_sampler.hpp` | `pano::platforms::host` 高斯与补偿前置 | 4 种尺寸 × rgba/bgra × 三类内容（随机、常量、硬边缘——硬边缘让抽头跨过不连续处）；前置另覆盖 5 组几何，含放大/缩小/等尺寸与贴顶、贴底、单行 ROI ✅ |
| `src/edge_light_portable.cpp` 的两个收集器 + `internal/edge_mask_byte_tables.hpp` | `pano::platforms::host` 边缘光度统计 | 4 种宽度（跨过直方图的 64 块边界与 tile 的 8 列边界）× rgba/bgra × 两个视角 × 4 个差异阈值；输入构造出完全重叠、几乎不重叠（触发窗口外扩）与完全不重叠（触发退化分支）三类列。**用例另外断言统计量非空**——逐位相等在两侧都空时也成立 ✅ |
| `src/edge_mask_portable.cpp` | `pano::platforms::host` 掩码统计 | 与上一行同一组输入；掩码逐字节比较，三条列计数各自比较。用例断言有效性通道非空——一致性通道在阈值 0 时本就稀疏，不能拿它当非空证据 ✅ |
| `src/compensation_color_portable.cpp` | `pano::platforms::host` 颜色统计 + `pano::recipes::studio1211::trustedColorBlocks` | 4 种尺寸 × rgba/bgra × 5 组 metadata（分别跨过相似度 0.99、峰值质量 0.75、均值差 0.3 与块分类 4 这四条判据）；alpha 压在 0.99 的 half 阈值两侧。**拆分处一并对照**：可信块的推导迁到配方，用例把两侧接起来比，保证拆分没有改变行为 ✅ |
| `src/compensation_histogram_portable.cpp` | `pano::platforms::host` 直方图统计 | 4 种尺寸 × rgba/bgra × 4 组阈值对（相等、反序与两端——逐列阈值在两个端点之间插值，反序时方向相反）；第二路是第一路的**扰动副本**而不是另一张噪声图，否则没有任何像素会被判为一致，用例就只在验证“两边都判不一致” ✅ |
| `src/pis_flow_ai_portable.cpp` + `pis_flow_ai_threshold_portable.cpp` + `internal/metal_integer_reciprocals.inc` | `pano::platforms::host` 光流重采样 | 5 组几何（放大、缩小、等尺寸、非整数比例、极小）× 3 组缩放（含负值）；打包覆盖 rgba/bgra 与 alpha 在 127 判据两侧；阈值覆盖高度足够与**不足 45 行**两种，后者必须整幅为零——那条分支同样要钉住，不能只断言“非空” ✅ |
| `src/pis_flow_ai_temporal_portable.cpp` 的 CPU 路径 + `pis_flow_ai.cpp` 的边界接合 | `pano::platforms::host` 光流后处理与时域滤波 | 4 种尺寸（含宽度恰好等于边界宽度 10 与高度下限 3）；时域滤波**逐帧推进 5 帧**并每帧比较——只比第一帧等于什么都没测，第一帧是透传；相邻帧只在部分区域变化，否则只会测到 alpha 的一个端点。另有换片段必须显式 reset 的用例 ✅ |
| `src/video_metadata.cpp` 的 ISO BMFF 容器层 | `pano::containers::isobmff` | **契约测试，不是逐位对照**——容器解析没有“差一个 ulp”这回事，只有对或不对。用例按构造验证：样本内容是自己的序号，偏移算错就会读到相邻样本；覆盖 stsz/stz2（4/8/16 位）、stco/co64、多 chunk、多轨道与轨道数上限；拒绝路径覆盖截断、零长盒子与越界样本表 ✅ |
| `src/video_metadata.cpp` 的 protobuf 线格式解码 | `pano::wire` | 同样是**契约测试**。覆盖四种线类型的往返、重复字段保序、以及全部拒绝路径（字段号 0、截断的 varint/fixed32/fixed64、越界长度、超 64 位的 varint、group）；另有 proto3 隐式 presence 读成 0 与显式 presence 说“没有”在同一个输入上的对照——这两者在标定数据上的区别是“这项参数是 0”与“这份标定不完整” ✅ |
| `src/video_metadata.cpp` 的机型 schema 表与识别 | `pano::cameras::dji` | 契约测试逐条钉住字段布局（OQ101 与 OQ102 的 clip 计时字段整体错位，认错机型不会让解析失败，会让时间轴、快门角与传感器分辨率一起读到别的字段上）；**外加一条端到端差分**：容器层 + 线格式 + schema 三层接起来，与旧的 `parseDjiVideoMetadata` 在同一批合成 MP4 上比 product_schema、样本数与轨道数——包括双方都必须**拒绝**的输入（截断的文件、损坏的样本、冲突的机型声明）。只比成功路径会放过一个把损坏数据当合法数据吃下去的实现 ✅ |
| `src/video_metadata.cpp` 的出厂标定解析 | `pano::cameras::dji` PanoDewarpParams | 端到端差分：合成 ProductMeta 走两种 `pano_dewarp_params` 字段位置 × 四种写法变体（旧 packed `q` / 新嵌套 `cam_extri_q`、旧 `p` / 新 `tangent_coeff`、径向系数中间留空、缺 `xi`），与旧的 `parseDjiVideoMetadata` **逐字段**比对两路标定与镜头模型编号。用例另外数了真正解出标定的次数——两侧同为“没有标定”时比较是恒真的 ✅ |
| `src/video_metadata.cpp` 的片段常量与逐帧记录 | `pano::cameras::dji` 帧解析 | 端到端差分：合成 ProductMeta 覆盖三种机型布局、空 wrapper（外层 message 在、内层标量缺，必须读成 0 而不是“缺项”）、packed 与逐个的曝光、单姿态与三组姿态、无 vsync/无温度/无姿态的帧，以及**认不出机型时的结构推断**；逐字段比对 IMU 帧、曝光帧、温度帧与全部片段常量。用例另外数了真正比过的帧数 ✅ |
| `src/video_metadata.cpp` 的温度时间轴 | `pano::cameras::dji::TemperatureTimeline` | 端到端差分：数量相等、温度少于曝光、曝光少于温度、以及都没有四种情形；索引查询覆盖越界两侧，时间查询以 5 ms 步长扫过起点之前、区间内（含正中点，规则是取后一条）与末尾之后。数量不符时整条作废而不是截断——这是最容易被“修好”成截断的一处，错位的温度会让温度补偿往错误方向修 ✅ |
| `src/video_metadata.cpp` 的切片姿态采样 + `eis.cpp` 的四元数插值 | `pano::recipes::studio1211` 切片采样 | 插值本身 400 组随机四元数 × 6 个插值系数，外加近似平行（走线性分支）与反向（走取短弧分支）两组；采样覆盖基准、居中读出、居中减曝光、vsync 相位 0 与 7、两种采样率、上一帧姿态不足前缀、完全没有上一帧、不保留后续姿态、产品 53.0.0 的两种参数，以及完整的 2400 张旋转表。比较 double 位型，不设容差 ✅ |
| `src/video_metadata.cpp` 的组装入口（**该文件至此全部迁完**） | `pano::cameras::dji::parseVideoMetadata` | 整份文件走一遍与旧的 `parseDjiVideoMetadata` 比**全部字段**：机型、轨道数与序号、样本数、片段常量、两路标定、镜头模型、EIS 修正后的 ITD，以及逐帧的 IMU/曝光/温度记录。覆盖单样本、双样本、带标定、结构推断与非元数据轨道五种；卷帘切片的两个工厂在 2×4 种模式组合上与旧的逐字段比对 ✅ |
| `src/sun_glare.cpp`（1,758 行，整文件） | `pano::platforms::host` 眩光通道 | 三张输出图像逐字节比较，不设容差。覆盖 AI / 非 AI / low-level 三条路径 × rgba/bgra × 有无高光；另有双方都必须拒绝的几何，以及几何锁定与 reset 的行为。用例断言输出**不等于**输入——求解器不动时比较是恒真的 ✅ |
| `src/eis_mesh.cpp`（1,944 行，整文件） | `pano::recipes::studio1211` 全景网格 | 59 组对照，覆盖全部公开入口：remap 解码、四种静态网格（两种采样步长 × 经度偏移 × CSV/CSV2）、两种 CPU 网格、padding 表与遮罩文件名、相机参数转换、三张角度表逐位、温度滤波 8 步（含首帧、DirectionLock 窗口内外、补偿关闭、无效温度）、两种相机模型 × 四种 pano lens type 的射线与网格，以及 rolling 三档分派**连续跑三帧**——level 2 的缓存行为只比一次调用发现不了 ✅ |
| `src/exposure.cpp` 的块级增益场（**该文件至此全部迁完**，3,092 行） | `pano::recipes::studio1211` exposure_field | 这条链跨帧有状态——时域平滑要读上一帧的直方图与块状态，只比单帧会放过所有与历史有关的错误。对照**连续跑 9 帧**，每帧比较全部中间产物：直方图前置、块分析、逐列统计、块聚合、初始增益、后处理链输出的增益场、以及补偿后的两张图像。曝光比刻意拉到 1.25~1.4——差得太小时求解器解出单位增益，整条链的比较会退化成恒真，用例另外断言至少一帧真的改动了像素 ✅ |
| `src/flow.cpp`（2,116 行，整文件） | `pano::recipes::studio1211` 传统光流 | 两档金字塔 × 开关产品滤波 × rgba/bgra，**连续跑 9 帧**（时域滤波跨帧有状态）；每帧比较六张光流场、计算几何、两个 scale、warp 后的两张图像，以及两个阈值下的遮罩边界。输入是棋盘加斜条纹并逐帧平移——两个方向都有梯度 patch 匹配才不退化，而全零光流下逐位比较是恒真的，用例另外断言至少解出过一次非零位移 ✅ |
| `src/pis_flow_ai.cpp`（1,919 行，整文件） | `pano::recipes::studio1211` AI 光流 | 先单独比较固定 960×96 的模型推理输出（整条链最上游的一步），再按开关产品滤波 × 开关边界接合 × rgba/bgra **连续跑 9 帧**；每帧比较模型输出、四张产品网格、计算几何、逐列阈值与 warp 后的两张图像。9.7 MB 的模型权重作为提取资产随迁，旧实现引用同一份而不是复制 ✅ |
| `src/eis.cpp` 的四元数与方向锁定 + `eis_rotation.cpp` 的工厂标定入口 | `pano::recipes::studio1211` EIS | 18 组对照：200 组随机四元数的乘/逆/相机-云台换算与矩阵化；工厂标定的 **2 机型 × 布尔 × 温度共 8 种组合**——10.1.0 与 10.2.0 的判据读的是**不同字段**（温度 vs 布尔位），不分开测就发现不了；三种参考项的逐切片旋转表；方向锁定的三种视频模式各**连续跑 6 帧**并比较跨帧状态 ✅ |
| `src/dng_metadata.cpp`（851 行，整文件） | **新** `plugins/containers/dng/` | 14 组对照。DNG 是外部数据，损坏的 IFD 可以指向文件之外，所以比较的不只是字段值，还有**两侧是否同样拒绝**：空文件、单字节、错魔数、越界的 IFD 偏移、截断的条目数、截断的标定段。另有带完整私有标定的合成 DNG（两种字节序），并断言至少解出过一次标定——大部分用例走的是拒绝路径，不数就等于逐字段比较从没跑过 ✅ |
| `src/multiband.cpp` + `nn_color.cpp`（1,550 行，两个整文件） | `pano::recipes::studio1211` 融合与 NN 颜色 | 400 组随机行的线性权重（两种构造）；多频段融合与 NN 颜色的三条路径（multiband / novel linear / seam linear）× rgba/bgra，整幅输出逐字节比较。两路输入刻意给 45 级的色差——差得太小时融合出来和输入一样，比较会退化成恒真，用例另外断言至少一次融合真的改动了图像 ✅ |
| `src/seam.cpp` 的掩码缩放与动态接缝（**该文件至此全部迁完**，832 行） | `pano::recipes::studio1211` 动态接缝 | 5 组几何的 openmcv2 掩码缩放（放大、缩小、非整数比、等尺寸、极端比例）；求解器**连续跑 7 帧**——它是有状态的，上一帧的接缝是代价项之一，只比一帧测不到时域项。每帧比较接缝行、完整代价场与跨帧状态，并断言接缝在帧间真的移动过 ✅ |
| `src/pano_rect.cpp` 的光栅化与渲染 + `image16.hpp` | `pano::recipes::studio1211` 全景矩形 / `pano::platforms::host` 16 bit 视图 | 3 组几何的光栅化逐点比较；三条渲染入口（remap / mesh 融合 / 只渲染中央若干行）整幅逐字节比较，并额外断言**局部渲染与全幅的对应区间一致**——那正是这个入口存在的前提。用例另断言渲染结果非空。按版本从资源目录找遮罩的四个便捷入口留给组合层 ✅ |
| `src/pis_flow_ab_sun_glare.cpp`（483 行，整文件） | `pano::recipes::studio1211` AB 去眩光 | 11 帧对照，覆盖 rgba/bgra、开关、有无高光，以及**几何低于 AI 分支下限**的情形——那时通道只刷新两张私有 low 纹理、rendered 为假，是一条真实分支。用例断言去眩光分支至少真正跑过一次，并比较那两张 low 纹理（它们即使在禁用时也会刷新，不比就漏掉了这条） ✅ |

`pis_flow_ai_portable.cpp` / `pis_flow_ai_temporal_portable.cpp` / `compensation_*_portable.cpp` / `edge_*_portable.cpp` / `mps_gaussian_portable.cpp` 仍待迁；补齐当前只有 GPU 实现的阶段的 CPU 版本；软件 codec 路径接通。
数值约束原样保留：`-ffp-contract=off` 的五个源文件属性必须随文件迁移（现在挂在 `cmake/Library.cmake`，迁移后属于对应算法 target）。五个全部迁入 `platforms/providers/host`（`edge_light_portable.cpp` 迁的是两个收集器，编排入口 `analyzeEdgeImagesPortable` 留在原处——它的两条路由由环境变量选择，属于诊断编排而不是数值核）。`edge_mask_portable.cpp` 一并迁入。

迁移中改掉的一处设计：原实现用线程局部变量 `useFastGpuImageProcessing` 表达“这次渲染允许走原生 `__fp16`”。同一个函数在不同调用方下给出不同的数值结果，而结果是契约的一部分；新接口把它变成显式的 `HalfRounding` 参数。FPCR 的检查仍留在 worker 里做——复用的 worker 线程不一定继承调用方的 FPCR。`mps_gaussian_portable.cpp` 一并迁入，但它**不在**关闭列表里，因此新 target 也不给它关——关掉会让逐位对照失败。

落点的判断依据：**这两个核是 GPU 着色器的 CPU 对照**（Metal 与 GLES 各有同名着色器），因此属于 host provider 的功能基线，而不是配方——配方给的是过渡带几何这类常量，它们作为 `SeamBlendProfile` 显式传入。纯混合与补偿混合的余量比例相差 3 个 ulp，两个默认配置分开给出，没有归并。

**轨道 P2-b · Apple provider**

已建立 provider 骨架 `platforms/providers/metal/` ✅：Objective-C 运行期垫片
（`objc_runtime`）、设备上下文（`MetalContext`：设备、队列、着色器库、管线
缓存）与按槽位复用的资源缓存（`MetalResourceCache`：纹理与缓冲）。契约测试
`provider.metal.context` 在本机真实创建设备、编译着色器、分配纹理与缓冲，
并覆盖全部失败路径。

资源缓存里有一条容易写反的规则，用例专门钉住：**纹理必须描述符完全一致才
复用**——更大的纹理不能当小纹理用，采样坐标会错；只有格式变了同样要重建。
**缓冲则只看容量够不够**，够大就复用、不缩小。两者的复用规则不同不是疏忽。

两条设计决定写在头文件里：

- **不用 Objective-C 语法，走 dlopen + objc_msgSend。** 这样 provider 的头
  文件能被普通 C++ 翻译单元包含，非 Apple 平台上整个目录仍然可编译，不会
  出现 `.mm` 后缀的连锁传染；"系统上没有 Metal"因此是一个可以返回的结果，
  而不是链接期失败。代价是每次消息发送都要自己写返回类型。
- **设备上下文从操作里拆出来。** 每个 kernel 包都需要它，但没有一个 kernel
  包应该拥有它——原实现把设备、队列、缓存和十几个渲染操作放在同一个
  `Impl` 里，加一个 operation 就要动那个类。

剩余：`metal_gpu.cpp`（4,499 行）的十余个渲染操作要按 operation 拆成 kernel
包搬进来；`metal_p010.mm`（1,690）与 `video_toolbox_codec.mm`（1,401）依赖
它导出的帧类型，随后跟进。这一簇的困难**不是硬件**——Metal 用例在开发机上
可以运行——而是它们共享一份 lock 保护的资源缓存，拆分要一次设计对。


**领域模型（P2 前置）** ✅：`Radians` / `Vector3` / `Matrix3`（row-major）/
`Quaternion`（x,y,z,w，主动变换）进 Core；`Transform<From,To>` 带坐标系标签进
Contracts —— 接不上的复合**编译不过**，逆变换的方向写在类型里；rig（+Y 上 /
+Z 后）与相机光学系（+Y 下 / +Z 前）的固定翻转、像素中心 n+0.5 固定为约定；
`CameraIntrinsics` / `CameraDescriptor` / `CameraRig` / `CaptureDescriptor`，
相对外参由各路外参推导而不是另存一份。

**汇合项**：
- `plugins/cameras/dji/` ✅ 已建立：机型语义的唯一转换点。
  **一处契约修正**：最初把 OQ 的镜头定为 `fisheyeEquidistant`（≤4 径向系数），
  核对真实出厂标定后发现它是 **f-theta 多项式**——最多 10 个径向 + 2 个切向
  系数，外加统一模型的 `xi` 与传感器 `skew`。按原契约，真实标定会被全部拒绝。
  `CameraIntrinsics` 已改为径向与切向分开存放（拼进同一数组只能靠位置约定
  表达含义，而位置约定最容易在跨模块传递时错位），并规定 `xi`/`skew` 只属于
  f-theta 模型——带到别的模型上没有定义，静默忽略会让标定看起来被接受了。旧主链有 **24 处** `product_schema == "oq102" ? ... : ...`，散布在投影、rolling、遮罩与温度补偿；profile 把它收敛成一个 `projectionOrder` 数据字段（依据旧代码注释「公共输入槽位保持 OSV 流序，10.1.0 在原生渲染边界交换两路，10.2.0 不交换」）。`CameraID` 按 OSV 流序固定分配，与机型无关；IMU 采样间隔是有理数 `1/rate`；读出时长非零而方向编码未知时**构造失败**，不按"从上到下"兜底。待接：从 `video_metadata.cpp` 到 `RigInput` 的 importer 适配。
- `plugins/containers/osv/` + `plugins/sinks/mp4/`：`osv_demuxer_ffmpeg.cpp`、`hevc_mp4_muxer_ffmpeg.cpp`、`hevc_annexb.cpp`、`hevc_configuration.cpp`。
- `apps/pano-cli`：**一套** `export` 命令取代 `stitch_macos.mm` + `stitch_linux.cpp`（债务 C），平台差异全部进入 plan 与插件。

**出口门**：
```sh
build/macos/bin/pano-cli capabilities            # 输出完整 CapabilityGraph 与候选排除原因
build/macos/bin/pano-cli export in.OSV out.mp4   # 7680×3840 HEVC Main10
sha256sum out.mp4                                 # 对照 P0 基线
cmake --install build/macos --prefix /tmp/psk && /tmp/psk/bin/pano-cli export ...  # 仓库外可运行
```
- Ordinary 在 `portable` 与 `apple` 两套配置分别通过功能与数值范围验收；
- 原 OQ102 已测 455 帧范围**不回退**；OQ101 三帧未决差异保持独立记录，不因架构更换被宣称为已解决；
- `ExecutionPlan` 能打印：具体插件与版本、模型/shader/资源摘要、节点格式与资源域、共享/复制/融合边与字节估计、内存预留、未实测的性能项；
- CPU 路径性能单列，不承诺实时。

**风险（本阶段最高）**：数值回归。缓解：迁移粒度以「一个可独立验证的 stage」为单位，每步用 P0 harness 做 stage golden 对照；纯数学 fixture → stage golden → 真实多帧结果三层证据分开报告，不合并成一次"通过"。

#### 七组 Linux 差异：已归因（2026-09-11）

原先的猜测是「差异源于编译器的 fma 收缩选择」。拿到 RK3588 后跑了对照实验，
**假设证伪**，真正的来源已定位并定量：

* 七个实现文件里有**四个根本没有可收缩的表达式**（乘加全是源码里显式的
  `std::fma`），`-ffp-contract=off` 对它们是空操作——机器码里的 fma 指令数
  一条不变，产出的浮点位一位不变。
* 另外三个（`compensation_gains` / `compensation_postprocess` /
  `edge_compensation`）GCC 确实在收缩，关掉后机器码和数值都变了，但
  `compensation_gains` 与 Apple 金标的差异只从 171/1280 降到 164/1280——
  **收缩只解释了 4%**。
* 主因是 **libm `powf`/`expf` 的末位舍入差异**。在 `compensation_alpha` 上做过
  完整分段定量：107,074 次 `powf` 里 259 次不同（0.24%），**每一处恰好 1 ulp**，
  且没有任何差异绕过 `pow` 产生。`sqrt` 不在嫌疑之列——IEEE-754 要求它正确舍入。

结论见 [fp-contract 结论](validation/fp-contract-hypothesis.md)。这条因此从
「冻结待归因」改为**已归因的平台差异**，验收标准是「幅度不超过 1 ulp 且经由
`pow`/`exp` 产生」而不是「逐位相同」。七组里只剩 `compensation_frame` 未归因
——它既不收缩也不调用任何超越函数。

对照实验本身留在仓库里可重跑：预设 `linux-rk3588-apple-reference` 与
`linux-rk3588-apple-reference-nocontract`。

这条对迁移本身的约束**仍然成立**：**数值代码必须连同它的编译选项一起迁移**，
只搬源码会静默改变结果——上面那三个文件就是活证据。

#### 剩余工作量是可度量的

[`docs/validation/asset-inventory.md`](validation/asset-inventory.md) 的
「迁移燃尽」一节由脚本从代码生成，给出待迁移文件数、行数与按行完成度，
以及待迁移的前 20 大文件。部分迁移的文件**仍计入待迁移**——按整文件计会
高估进度。

#### 两类迁移的验证方式不同

- **有数值输出的**（转换、权重、三角函数、摘要）：逐位等价对照，见下方三步。
- **并发与资源基础设施**（队列、执行器、工作线程）：没有数值输出，
  "逐位相同"无从谈起。它们迁移时验证的是**行为契约**——FIFO 顺序、
  close 与 cancel 的语义差别、容量即背压、取消唤醒所有等待者——并重复运行
  多次确认不是偶然通过。这类迁移不进 `migration` label，因为它对照的不是
  旧实现的输出，而是契约本身。

#### 每次算法迁移的固定三步

已由 `binary16` 转换的迁移建立（见 `modules/Core/src/half.cpp`）：

1. **新实现 + 自身契约测试**（在模块内）。契约写进头文件而不是"以实现为准"；
   输入空间足够小的直接穷举，不抽样。
2. **迁移等价性对照**（在 `tests/`，CTest label `migration`）：同时链接旧库与新模块，
   逐位比较。`tests/test_migration_half.cpp` 对全部 65536 个位型验证，
   且对照的是旧库实际启用的后端（本机为 `arm64_neon_fp16`，不是标量兜底）。
3. **旧实现退出**：留到 P5。等价性对照文件本身就是"还没迁完"的标记，
   与旧实现一并删除。

**没有第 2 步就不算迁移完成**——那只是"新代码能编译"。

---

#### DMA-BUF 互操作独立成模块

`platforms/interop/dmabuf-egl/` 承接 `DmaBufImage`、`Completion`、身份判定，
以及**分配身份**（`allocation.hpp`）。它只描述布局与所有权，不导入、不映射、
不执行 GPU 操作——导入是各 provider 的 adapter 的事，而能不能导入必须由两端逐边
协商，不能凭"都是 GPU"推断。因此这个 target 不链接 EGL，在任何平台都能编译。

**两种"相同"必须分开**，这是这一层最容易出错的地方：

| 判据 | 回答的问题 | 比什么 |
| --- | --- | --- |
| `sameIdentity` | 这两个描述指的是同一次借用吗 | lease + fd + 全部描述字段 |
| `sameAllocation` | 这两个 fd 指向同一块内核分配吗 | `fstat` 的五项 |
| `sameLayout` | 布局是否相同 | 九个几何字段，**不看** fd 与 lease |

两者都需要，因为 fd 的**数值**会被回收：只比 fd 会把两块不同的缓冲认成同一块；
只比 lease 会把同一块分配经两次 dup 得到的两个 fd 认成两块。缓存想跨帧留住一张
导入好的纹理时，必须自己 `dup` 一份 fd 并按**分配身份**匹配——按 lease 匹配会让
缓存把分配器的缓冲一直钉住不放。`RetainedAllocation::retain()` 在 dup 之后会**再
取一次身份**并比对：fd 在这两步之间被换掉的话，缓存会记住一个与它实际持有的分配
不符的身份，此后每一次匹配都是错的，而且错得沉默。

这一层的两件事各自会以**静默**的方式出错：布局校验放松一点，导入时就会读到分配
之外的内存；身份判定少比一项，缓存就会交出一张装着别人内容的纹理。

对照（`tests/test_migration_dmabuf_image.cpp`，两平台都跑）：3000 组随机布局
（接受 342 / 拒绝 2658）与 1197 组身份判定（相同 399 / 不同 798）判断全部一致。
随机布局刻意在合法边界两侧密集取样——均匀乱撒几乎全是非法的，"两边都拒绝"会成为
平凡的一致。

反向验证抓到**两条覆盖缺口**，都补上了：

* 把 `cropTop` 从身份比较里去掉 → 一处不失败。两两比较的样本往往同时差很多
  字段，漏比一项不改变结论。补了**逐字段单点改动**：每次只改一个字段，要求两边
  都判成"两块"。
* 把 AFBC 的 16 对齐检查放松成 8 → 一处不失败。随机样本的存储尺寸永远是 16 的
  倍数，那条检查形同虚设。现在有四分之一的样本取 8 的倍数。

补完之后两条改动各失败 3 处。

---

#### GLES 的 AI 重采样：两条"看起来一样"的路径

`gpu_compute_gles.cpp` 的第五个 operation。这个 kernel 的每一步都在对齐一个
**定点约定**，不是"缩放一下"：非 native 路径用整数累加复刻 Apple GPU 的双线性
（权重量化到 1/256，`(sum + 2048) >> 12`），写回前显式解析 UNORM8 的中点，
`imageStore` 还按 `size.y-1-y` 上下翻转（模型输入的行序与光栅方向相反）。

**行序踩了一次。** 着色器已经翻了一次，GL 的 framebuffer 首行又在底部——读回
时还要再翻一次才回到自上而下。第一版只翻了一次，6 条用例里 3 条大面积不同。
这种错在棋盘图案上"看着差不多"，只能靠逐位对照钉住。

**还有一条断言本身是错的。** 我原本写"native 与定点路径必须给出不同结果"，
在这块 GPU 上它不成立：定点实现复刻的正是这类硬件的双线性舍入，Panfrost 实现
了同一套，两条路径**逐位相同**。那不是开关失效。改成硬件无关的检查——暴露
`resampleShaderSource()`，直接验证两份源码不同、native 那份带上了 `#define`、
且 `#version` 仍在首行。这条在任何 GPU 上都成立，也照样能抓住"`#define` 没插
进去"。

对照（`tests/test_migration_gles_ai_resample.cpp`）：6 组用例逐位相同，覆盖缩小
与放大（定点双线性在两个方向上取整行为不同）、两种滤波、非 16 倍数尺寸、以及
模型的 960×96。反向验证三次：读回不翻转 → 6 处失败；`+2048` 改成 `+2047` →
1 处失败；把 `#define` 插到第 0 位（`#version` 不再在首行）→ 3 处失败。

---

#### 补完 `edge_light_portable.cpp`：编排入口进配方，环境变量不跟着走

清单说它卡在「依赖尚未迁移的 `collectEdgeMaskPortable`」——那条也是陈旧的，
`collectEdgeMask` 早就在 host provider 里了。剩下的只有编排入口
`analyzeEdgeImagesPortable`。

它跨两层：统计收集在 provider，求解在配方。按架构归**配方**——配方编排 stage
并使用 provider，provider 不反过来认识配方。

**环境变量没有跟着迁。** 旧实现用 `PSK_FUSED_EDGE_STATISTICS` 在两条路由之间
切换；配方读环境变量会让同一份输入在不同 shell 下算出不同东西，而调用方无从
知道。迁移后改成显式的 `EdgeAnalysisRoute` 参数，两条路由都由对照覆盖——只对
默认那条的话，分步路由等于没迁。

写这条对照又踩了**三次**，每次都是非平凡性计数先报警：

1. 手填 `blockWidth`：默认 30，而边界搜索要求 `blockWidth <= width/63`，
   小宽度直接不成立 → 4 组两边都失败。
2. 把全景尺寸当成 DSP 图尺寸：初始化入口收的是**全景**尺寸，DSP 几何由它给出。
3. 忘了置 `hasAlpha`：旧的 `PixelFormat` 把通道序与"有没有 alpha"打包成一个值，
   新的 `ImageDescriptor` 拆成两项，要各填一次 → 迁移侧被拒绝而旧侧成功。

三次都是"用例绿灯但比较的是失败"，靠「成功组数为零直接算失败」这条守卫抓住。
反向验证：分步路由里交换两条曲线、fused 路由里漏掉 histogram 字段，各失败 2/4 组
——正好各命中一条路由。

---

#### `eis_rotation.cpp`：代码早就迁完了，缺的是对照

清单写着「缺省方向与微调入口待迁」。核对之后发现**代码早就迁完了**——
`buildEisDefaultDirection`、`makeOq101EisFineTuning`、`makeOq102EisFineTuning`、
`makePanoEisFineTuning`、`fineTuneEisRotation` 全都在配方里。真正缺的是三个工厂
微调入口**没有等价性对照**：清单把它们记成"待迁"，于是没人去补用例。

按本文的规则「没有第 2 步就不算迁移完成」，这种状态应当算**未完成**——补上对照
才算。补的过程里连着踩到两件事：

1. **第一版的 16 组对照全部两边失败。** 随机标定只填了 yaw/pitch/roll 与温度，
   没填 fx/fy，于是两边都停在"需要有效工厂内外参"这一步。`ok()` 一致、比较通过、
   用例绿灯——而实际比较的是**两个错误**。加了"OQ101 成功组数为零直接算失败"的
   计数之后立刻暴露。填上正的焦距后 16 组全部成功。
2. **两个机型的判据读的是不同字段**（10.2.0 读相机-IMU 的布尔位，10.1.0 读两颗
   镜头的标定温度是否 >=1），所以随机标定必须让这两个条件各自取到两种取值。
   用例现在还断言"两个机型不能在所有输入上都给出相同结果"——若全相同，说明那条
   差别没被触发。

反向验证：把 10.1.0 的温度阈值从 `>=1` 改成 `>=0`，4 处失败；把一个常量旋转矩阵
改掉一位，10 处失败。

---

#### 补完 `edge_compensation.cpp`，以及一条写错的清单

第二批迁入 `plugins/recipes/studio1211`：边界更新与搜索、灰度直方图统计、区域
归约、增益求解，以及把它们串起来的整帧编排与初始化。这一份至此**整份迁完**。

清单里原先写着「需要图像视图的逐像素入口待迁」——**那条是错的**。剩下的 7 个入口
全是纯向量运算；真正需要图像视图的 `analyzeDjiEdgeCompensationImages` 在
`compensation_images.cpp`，是另一个文件。`EdgeMaskStatistics` / `EdgeLightStatistics`
两个结构体也没有跟进配方：产生它们的逐像素入口属于 host provider
（`collectEdgeMask` / `collectEdgeLight`），配方这一侧只消费它们的**列统计**，
所以入口直接收 `std::array<std::vector<...>,N>`——否则配方就会为了一个纯数据形状
去依赖 provider。

反向验证里有一条一度被误判成覆盖漏洞：把边界搜索的候选阈值从 `0.7` 改成 `0.69`，
**一处都不失败**。加了计数才看清候选路径其实跑满了（6 次搜索共找到 165 个 peak），
多出来的那几个候选是最弱的，会被更强的邻居遮掉——这是**真实的不敏感**，不是没走到。
把阈值改成 `2.0`、或把候选排序反过来，18 处立刻失败。计数留在用例里了，并且
"一个 peak 都没找到"现在直接算失败。

同时改了测试的输入：边界搜索原本喂均匀随机曲线，相邻差值几乎都远大于阈值，
阈值动一点都不改变候选集。改成低频正弦加小噪声之后，差值才落在阈值附近。

---

#### RGBA16 warp 迁入 host provider —— 以及一个被逐位对照抓到的编译选项

`rgba16_flow.cpp`（403 行）整份迁入 `platforms/providers/host/src/rgba16_warp.cpp`：
三个入口分别是传统 PISFlowAB 的 warp、AI 代理路径的 warp、以及 warp 之后的 alpha
覆盖边界扫描。这是 8 位代理光流之后的**高位深**路径——光流在 8 位图上算，warp 却
直接作用在 16 位原图上，所以不经过 8 位中间图，10/12/16 位的低位都保留。

接口上改了一处：AI 路径的 alpha 边缘过滤原本是内部枚举，公开入口收的是**一个
bool**。保留这个形状而不是"每路各传一个过滤枚举"，因为上下两路取的过滤是固定
搭配的（上图清底 19 行、下图清顶 20 行），任意组合没有对应的产品语义。

**逐位对照抓到一个真实缺陷。** 第一次跑出来 46/8976 个像素差 1，而抽取出来的
代码与原文逐行相同。查下去是**编译选项**：往 CMake 源码列表里插一行时连带插进了
`-ffp-contract=off` 那张表——两处都出现 `src/seam_blend.cpp`，一次替换命中了两处。
旧的 `rgba16_flow.cpp` 不在关闭收缩的名单里，新文件也不该在。

这是 `FP_CONTRACT_TARGETS` 检查的**反面**：那张表查的是"旧文件关了收缩、迁移目标
却漏了 pragma"，查不出"迁移目标多带了一个编译选项"。现在补上了另一半——
`FP_CONTRACT_COMPILE_OPTIONS` 记录每个 CMakeLists 里允许出现在收缩列表中的源文件，
**多一个少一个都报错**。反向验证过：把 `rgba16_warp.cpp` 加回那张表，
`asset_inventory.py --check` 立刻指出来。

对照（`tests/test_migration_rgba16_warp.cpp`，两平台都跑）：5 条用例 × 三个入口
逐位相同，外加三条拒绝路径。用例带非平凡性检查——位移不能全零（否则 warp 是恒等），
边界必须逐列有变化（否则边界比较是平凡的）。

---

#### 后端发现：`gpu_compute.cpp` 只迁探测，不迁转发

`gpu_compute.cpp` 是一个会话外观，往后端实现转发二十余个渲染入口。那些 kernel
现在已经分别住在 `providers/{gles,metal}` 里，**整份搬过去等于重建那个单体**。
所以这次只迁真正属于平台层的那部分：**后端发现**。

`platforms/providers/{gles,metal}/discovery.{hpp,cpp}` 各提供一个 `probeDevice()`，
探测一次就释放——发现阶段建出上下文并留着，会让"看看有什么"变成"占住一块 GPU"，
而调用方此时还没决定用不用。**没有可用设备返回空 optional 而不是错误**：把
"这台机器没有 GPU"报成错误，会让每一条正常的纯 CPU 链路都先处理一次假错误。

探测结果产出 `modules/Platform` 的 `DeviceDescriptor`，于是三层身份第一次被真正
填上：

| | GLES | Metal |
| --- | --- | --- |
| `PhysicalDeviceID` | renderer 字符串的令牌 | 设备名的令牌 |
| `BackendDeviceID` | `"gles"` 的令牌 | `"metal"` 的令牌 |
| `ResourceDomainID` | 只声明 host | 只声明 host |

两点写进了注释：令牌**不是硬件指纹**（两套 API 看同一块卡给出的名字通常不同，
所以 `sameHardware()` 对 GLES↔CUDA 只会答"不同"，那是保守的正确答案）；只声明
host 域是因为 DMA-BUF / IOSurface 的可达性必须由两端 adapter 逐边协商，凭
"都是 GPU"推断出来的共享会在跨厂商时静默产生错图。

对照（`tests/test_migration_gpu_discovery.cpp`，两平台都跑）：设备名、API 版本、
最大纹理尺寸、软件光栅化判断与旧的 `queryGpuComputeBackends()` 一致。板子上
`Mali-G610 (Panfrost) / OpenGL ES 3.1 Mesa 25.2.8`，Mac 上 `Apple M1 Max`。

反向验证时发现一条检查**哪台机器都跑不到**：「GLES 与 Metal 是两个不同的
backend device」原本写成"两边都探到时才比"，而板子有 GLES 没 Metal、Mac 有 Metal
没 GLES。改成**不经过探测**——直接构造两个 probe 比较描述符，身份只由名字决定，
不需要真有硬件。改完之后把身份令牌改成常量，两个平台都会失败。

---

#### MP4 封装迁入容器插件

`hevc_mp4_muxer_ffmpeg.cpp`（741 行）与它的 stub 迁入 `plugins/containers/mp4/`，
与刚迁好的 `containers/hevc` 和 `containers/osv` 对接：hvcC 用前者的解析，音轨
直通用后者的 `OpaqueStreamInfo` / `OpaquePacket`。时间同样换成带 `ClockID` 的
`MediaTime`，颜色换成 `ColorSpec`。

`decoderConfigurationRecord` 保留为 `std::optional` 而不是空 vector：非同步帧是
**根本没有** hvcC，与"有一个长度为零的 hvcC"不是一回事，后者是坏数据。最初写成
普通 vector，编译器立刻在几处 `has_value()` 上报错——旧实现确实依赖这个区分。

**对照方式是端到端的**（`tests/test_migration_mp4_muxer.cpp`）：用同一份解复用
输出分别喂新旧两个封装器，要求产出的 MP4 **逐字节相同**。这比逐字段比较有力得多
——封装器的输出是一个完整容器，box 顺序、时间表、chunk 偏移、trailer 里的每一项
都在结果里，有一处不同 SHA 就不同。

板子实测：455 个视频样本 + 427 个音频包，产出的 **114,803,405 字节 MP4 逐字节
相同**。

反向验证里有一半的改动**不失败**，值得记下来分清原因：

| 改动 | 结果 | 原因 |
| --- | --- | --- |
| 视频同步帧标记取反 | 失败 | 在执行路径上，改变 `stss` |
| 视频 duration +1 | 失败 | 在执行路径上 |
| 音频 duration +1 | 失败 | 覆盖到了前缀缓存刷出这条路径 |
| 去掉时间戳的精确换算检查 | 不失败 | 这份素材的时间戳本来就能整除，那条检查从不触发——它是拒绝路径，合法素材走不到 |
| 音频包在 `writeAudio` 直写分支里的标记取反 | 不失败 | 这份素材的音频全部先于首个视频样本到达，走的是前缀缓存分支，直写分支没被执行 |

前两条"不失败"不是测试缺陷，但也不该被读成"已验证"——它们各自需要另一种素材
（时间戳不整除的、音频后到的）才能走到。

---

#### OSV 解复用迁入容器插件

`osv_demuxer_ffmpeg.cpp`（676 行）与它的 stub 一起迁入 `plugins/containers/osv/`。
两份源码按 FFmpeg 是否可用二选一编译成同一个 target，所以上层不必按构建配置改
代码；没有 FFmpeg 那份不是空壳——`available()` 诚实返回 false，`open()` 返回明确
的 unsupported。

迁移时换掉了一处词汇：旧实现用无标签的 `VideoCodecTime{value, timescale}` 同时
表示 PTS、DTS 与 duration，新实现用带 `ClockID` 的 `pano::MediaTime`。**把 PTS 和
DTS 放进同一个类型再相减，正是 `MediaTime` 的时钟标签要防的那类静默错误。**
容器里的原始 tick 仍然原样保留在 `PacketTiming` 里。颜色也从
`VideoColorInfo` 换成契约层的 `ColorSpec`（四个分量分开声明，range 不再藏在
pixel format 里）。

**FFmpeg 的探测被提前到 `cmake/Ffmpeg.cmake`**，在 `add_subdirectory(plugins)`
之前 include。原先它在 `cmake/Library.cmake` 里，而那个文件在插件之后才处理——
插件只会看到未定义的变量，于是永远选中"不可用"那一份，**而且不报错**。

对照（`tests/test_migration_osv_demuxer.cpp`，需要真实素材）：在板子上的 455 帧
`test.OSV` 上，容器信息、**910 个视频 packet（含 36 个同步帧）与 2250 个 opaque
packet** 全部逐字节一致，包括原始 tick、payload、同步帧的参数集与 hvcC。

反向验证发现两件事：

* 把第一路的眼别改错 → 20 处失败（报告上限）；把时间值 +1 → 20 处失败。**时间与
  眼别都被真正覆盖。**
* 丢掉 side data 的拷贝 → **一处都不失败**。查下去是这份素材 3160 个 packet 里
  **一个 side data 都没有**，那条比较在本素材上是平凡的。这不是测试的缺陷，但把
  它说成"已验证"就是了——用例现在会显式报告哪几条路径真的走到了，包括
  "带 side data 的 packet 0 个（这条比较在本素材上是平凡的）"。

素材路径由 cache 变量 `PANOSTITCHKIT_OSV_TEST_MATERIAL` 给出，
`tools/dev/verify-rk3588.sh` 在板子上发现 `test.OSV` 时自动带上。

---

#### 一个文件拆到两个 target：`eis_global_render.cpp`

465 行里有两件不同的事，所以它按职责拆开而不是整体搬：

| 部分 | 去处 | 理由 |
| --- | --- | --- |
| 矩阵合成 `composeGlobalRotation` | `plugins/recipes/studio1211` | 矩阵链是**配方**知识：哪一代固件、哪个坐标基、B 矩阵在哪一侧 |
| 两个 CPU 渲染入口 | `platforms/providers/host` | 它是 Metal / GLES 两个 kernel 的**功能基线** |
| `makeDjiOsmo360GlobalRotation` | 留在原处 | 它桥接研究 Runtime Host 的矩阵，属于组合层 |

三条全局旋转路径（host CPU、Metal、GLES）的输出**不保证彼此逐位相同**：采样器
与光栅化规则各自不同。各自与自己那侧的旧实现对照，这条对照的是 CPU↔CPU。

对照（`tests/test_migration_global_rotation_cpu.cpp`，两平台都跑）：300 组随机
旋转的矩阵合成逐位相同，uint16 UNORM 与 RGBA16Float 各 5 条渲染用例逐位相同，
外加拒绝路径。随机矩阵用三个 Euler 角构造成真正的旋转——直接随机 16 个数几乎
必然退化，两边都走拒绝路径，比较就退化成"都失败"。

反向验证两次：把采样权重的量化从 256 改成 128 → 5 处失败；把 B 矩阵挪到 M 左侧
（头文件注释明确说不能这么做）→ 300 处失败。

---

#### 容器与 sink 插件：从 hvcC 开始

`hevc_configuration.cpp`（393 行）整份迁入 `plugins/containers/hevc/`，是第一个
**完整**迁移的容器件。

它原本从 `video_toolbox_codec.hpp` 里取 `HevcParameterSets`——那是一条错的依赖：
VPS/SPS/PPS 是 HEVC 的概念，与 VideoToolbox 无关。类型改为定义在容器插件里，
将来编解码 provider 引用它，而不是反过来让容器去依赖某个平台的编解码头。

**验证方式与算法迁移不同**，这是"按构造的格式"那一类（见本文前面「两类迁移的
验证方式不同」）：

* 模块内的契约测试对着 **ISO/IEC 14496-15 规范**验证，不参照旧实现——规范本身
  就是权威。往返一致、二次生成字节相同、参数集抽取、以及各条严格拒绝。
* `tests/` 里的等价性对照（label `migration`）比较两边的**字节输出与拒绝行为**。
  只比成功路径不够——严格解析的价值全在拒绝上。覆盖 400 组随机 hvcC 的生成 /
  解析 / 参数集抽取，**3000 次单字节破坏**，全长度截断，以及 600 个 AU 的边界
  判断。破坏样本里"两边都接受"与"两边都拒绝"都必须出现过，否则"判断一致"是平凡的。

反向验证两次：放宽一条 reserved bit 校验 → 15 处判断分叉；让 builder 写错一个
字段 → 800 处分叉。

---

### P3 · 用异构 Linux 组合检验平台隔离　`规模 L`

**目标**：证明 Kit / Runtime / Platform 里没有厂商特判。**这不是"再支持一个平台"，而是对 P1 抽象的证伪测试。**

工作项：
1. `platforms/providers/{rockchip-mpp, rockchip-rga, opengl, rknn}/` + `platforms/interop/dmabuf-egl/`：迁入 `mpp_video_decoder.cpp`、`mpp_video_encoder.cpp`、`rga_video.cpp`、`gpu_compute_gles.cpp`（3,342 行）、RKNN 推理；`src/internal/dma_buf_identity.hpp`、`egl_display_lease.hpp` 进 interop。
2. 保留已部署的显式画质选择：Linux 默认 seam 960 是**显式质量选项**，不能通过 "automatic" 偷偷启用；Main 8-bit 输出与 AAC 包透传保持现有能力（见 D-4）。
3. 负面路径验收：关闭 RGA、禁止 host transfer、无 DMA-BUF、跨 GPU 资源域四种情况各有明确结果（合法替代 / 准确拒绝），不是崩溃或静默降级。

#### P3-a · GLES provider 的共用底座（进行中）

`gpu_compute_gles.cpp` 是 3,342 行的单个 `GlesComputeBackend`，display、
上下文、十几个 program 和全部渲染操作都在里面——加一个 operation 就要动那个类。
拆法与 Metal provider 一致：**先把每个 kernel 包都需要、但没有一个 kernel 包
应该拥有的那部分抽出来**，operation 之后才能一个一个搬。

已完成（`platforms/providers/gles/`）：

| 件 | 内容 |
| --- | --- |
| `gl_types.hpp` | 手写的 EGL/GLES 类型与常量，**不包含任何 Khronos 头** |
| `gl_api.{hpp,cpp}` | dlopen + dlsym 解析的 60 个入口；任一缺失整体回滚 |
| `gl_conformance.cpp` | 在有真实头文件的平台上，用 static_assert 锁住全部类型、常量与**60 条函数签名** |
| `context.{hpp,cpp}` | display 三级回退、ES 3.1 上下文、设备信息、program 缓存 |
| `resource_cache.{hpp,cpp}` | 按槽名复用纹理 / 帧缓冲 / 缓冲，三类规则各不相同 |
| `transfer.{hpp,cpp}` | host↔纹理搬运：上传 RGBA16Float、按 framebuffer 读回 |
| `kernels/global_rotation.{hpp,cpp}` | 第一个 operation，逐位对照已通过 |
| `kernels/p010_convert.{hpp,cpp}` | P010→RGBA16Float，逐位对照已通过 |
| `mesh_slot.{hpp,cpp}` | 网格的 VAO 与五个缓冲；几何变才重建，只有 UV 变走 subdata |
| `kernels/pano_rect.{hpp,cpp}` | 双 MRT 光栅化，逐位对照已通过 |
| `kernels/cylinder.{hpp,cpp}` | CPST 柱面，六张逐列查表，逐位对照已通过 |

两个设计决定：

1. **公开头不引入 Khronos 头**。provider 因此能在 macOS 上编译，"这台机器上
   没有 GLES" 是一个可以返回的结果，而不是配置期找不到头文件。代价是类型要
   手写一遍，而手写错了是**静默的 ABI 错误**——参数宽度差一位，调用照样链接、
   照样运行、结果是垃圾。所以 `gl_conformance.cpp` 把每一条都对照真实原型锁死；
   这道锁已经反向验证过：故意改错一个常量、改错一个签名，两次都编译失败。
2. **同名不同源的 program 被拒绝**，而不是静默返回缓存里那个。名字撞了的时候，
   静默复用会让调用方拿到一个完全不相干的 program，错误出现在很远的地方。
3. **资源缓存改用世代号，不再认识自己的调用方**。GL 的名字删除后会被回收：
   重建一张纹理很可能拿回**同一个 `GLuint`**，于是任何"我上次上传过它，内容
   还在"的缓存都会失效却察觉不到。旧实现的办法是在缓存内部写死两个调用方的
   槽名（`strcmp(slot, "dma.global.trig")` 和
   `strcmp(slot, "ai.warp.threshold.coefficients")`），重建时顺手清掉它们的
   内容快照——每加一个需要内容快照的调用方就要回来改这个类。现在每个槽带一个
   世代号，重建时加一，调用方比较世代号即可；缓存不需要知道谁在缓存内容。

三类资源的复用规则**不同**，这是这一层唯一需要记住的事：纹理要求描述符完全
一致（`glTexStorage2D` 是不可变存储，且更大的纹理不能当小纹理用，采样坐标会
错）；帧缓冲只是挂载点，建一次就一直用；缓冲只看容量，够大就复用。

板子实测：`renderer=Mali-G610 (Panfrost)`、`OpenGL ES 3.1 Mesa 25.2.8`，
34 条契约检查全过；macOS 上正确返回 unsupported 并按跳过记录。

**搬运与 kernel 分开**：旧实现每个 operation 自带一条 upload→dispatch→readback
全链，于是十几个 operation 各写一遍上传代码，而且每个 operation 都被迫接受 CPU
图像参数——调用方手里已经是 GPU 纹理时也得先读回再传上去。现在 kernel 只认纹理，
搬运归 `transfer.hpp`；`globalRotation` 另留一个"上传+派发+读回"的便利入口，
供等价性对照与单步调试用。

`Rgba16FloatSpan` 等五个 host 内存布局类型顺带从 host provider 提升到
`modules/Contracts/image16.hpp`。它们整份都是中立的（只依赖 modules/Core），
留在 provider 里的唯一后果是第二个 provider 想用就得横向依赖第一个。host
provider 用别名再导出，既有调用方一行未改。

**等价性对照**（`tests/test_migration_gles_global_rotation.cpp`，label `migration`，
只在 `PANOSTITCHKIT_HAS_GLES_GPU` 的构建里加入）：8 组用例在 Mali-G610 上与旧
`GlesComputeBackend::globalRotation` **逐位相同**，另有四条拒绝路径。反向验证做了
两次——把着色器里的 π 位型改高一个 ULP，失败；把工作组派发数从向上取整改成向下
取整，**一开始一条都不失败**，因为最初六组用例的宽高全是 8 的倍数，边界取整从未
被走到。补上 130×66 与 99×51 两组之后两种改动都能被抓住。

第二个 operation 是 **P010→RGBA16Float**（`tests/test_migration_gles_p010.cpp`，
5 组 × 逐位相同 + 4 条拒绝路径）。它顺带把 `Bt709LimitedParameters` 与 P010 的
plane 视图一并提升到 Contracts——那个参数块的头文件自己就写着「CPU 与 shader 的
**唯一**来源」，正是契约层的定义；留在 host provider 里就会让 GLES / Metal 的
着色器路径横向依赖它。

这带来一个需要说清的问题：参数块现在两条路径共用，改动它**不会**让新旧对照
失败（两边一起变）。所以专门反向验证了一次——把矩阵系数 `1.5748F` 改成
`1.5749F`，失败的是 **`sdk.migration_p010` 与 `sdk.migration_gles_p010` 两条**：
旧实现各自还带着自己的一份表，所以共用表仍然被两侧守着。

第三个 operation 是 **PanoRect**（双 MRT 光栅化）。它是第一个**用网格**的
kernel，因此顺带定下了网格与遮罩的契约
（`modules/Contracts/warp_mesh.hpp`：`WarpMeshView`、`CoverageMaskView`、
`WarpMaskPair`）。判据与前几次一致：网格由**配方**产生、由**provider**消费，
两边都不该认识对方。视图做成**自描述**的——连网格拓扑（顶点位置与索引）都由
调用方给出。旧实现在 GLES 后端里直接调用配方的 `buildDjiPanoRectCpuGrid`，
等于让平台层知道了配方的网格约定；那条依赖被切断了。

这一批的逐位对照抓到两件事，都值得记下来：

1. **世代号不能替代内容比较。** 最初 `uploadCoverageMask` 在纹理没重建时跳过
   上传，理由是"世代号没变说明还是那张纹理"。错的：描述符相同则纹理复用、
   世代号不变，但**内容可能已经换了一份**。对照结果是恰好 1/4 的字节不同，
   而且全在 alpha 通道上——alpha 来自遮罩。修法不是退回旧实现那种在缓存里
   写死调用方槽名的做法，而是给缓存一个**有类型**的入口
   `maskTexture(slot, mask)`：缓存知道"这张纹理的内容是这份遮罩"，因此能自己
   保存上一份样本做精确比较。缓存里仍然没有任何调用方的名字。
2. **GLES 后端一直无视遮罩的 `srgb_sampling`。** `srgb_sampling` 在
   `src/gpu_compute_gles.cpp` 里一次都没出现；Metal 后端与 CPU 光栅器都遵守它。
   把它置 false 的恰恰是 1.2.11 的两个遮罩加载器，也就是主路径。这是既有差异，
   新 provider 刻意复现（`forceSrgb`），按 D-5 不在结构变更里顺手修。详见
   [行为基线第 4 节第 4 条](validation/behavior-baseline.md)。

第四个 operation 是 **CPST Cylinder**，三个网格 operation 里最复杂的一个：除了
网格与遮罩，还要传六张逐列补偿查表（因子 ×2、alpha、边缘因子 ×2、边缘 alpha）。
它们经 `modules/Contracts/column_compensation.hpp` 传递。

查表纹理是 width×1 的 RGBA32F，**着色器用 texelFetch 手工插值**：GL ES 3.1 不
保证 float32 纹理可线性过滤（`GL_OES_texture_float_linear` 是扩展），所以这里
复刻 Metal 线性采样器在 clamp_to_edge 下的行为。这个差别属于 provider，不属于
契约。

对照（`tests/test_migration_gles_cylinder.cpp`）：5 组用例逐位相同，覆盖三种
补偿参与组合——全开、无边缘、连主 alpha 都没有。这三种要分开测，因为占位纹理的
绑定编号错位**不会报错**，只会让某个 stage 采到别人的表。另有 8 条拒绝路径。

反向验证又抓到一个覆盖漏洞：把 seam 的线性过滤覆写整段删掉，五条用例**一条都
不失败**。原因是便利入口上传的纹理本来就是线性的，那条覆写在它身上是空操作；
它只在 seam 来自别处时才起作用——产品里 seam 可以是常驻的混合目标，那种纹理
初始是 nearest（为了 imageStore）。补了一条直接造 nearest 纹理喂给
`encodeCylinder` 的检查之后，删掉覆写会失败。

接下来是 Metal 侧的 CPST Cylinder，以及两侧的 DMA-BUF 路径与 AI 重采样。

#### P2-b 续 · Metal 的第一个 kernel 包

GLES 那边的拆法反过来用在 Metal 上，底座补齐了三件：`render_pass.{hpp,cpp}`
（渲染通道 + 提交等待）、`MetalContext::addLibraryFromData`、
`MetalContext::renderPipeline`。

两条路径**不是**同一个算法的两种写法，这一点要说清：GLES 用 compute +
`imageStore`，Metal 用渲染管线铺一张 240×120 网格再采样。它们不保证彼此逐位
相同，各自只与自己那侧的旧实现对照。240×120 也不是随手取的——1.2.11 的
valid-innate host 把 `getInnateMeta(240)` 的 240×120 字段经 `context+0x140`
交给 `initCylinderRotate`，网格密度由此固定。

**AIR 当作数据处理**：`addLibraryFromData` 只接受字节，不去依赖
`cmake/MacOS.cmake` 生成的那个头文件。这与 remap 表、模型权重的处理方式一致，
也让 provider 不必知道 AIR 是怎么产生的；生成的头由**测试**包含并把字节传进去。
同名注册不同 AIR 被拒绝，理由与 program 缓存那条相同。

**等价性对照**（`tests/test_migration_metal_global_rotation.cpp`，label
`migration`，仅 Apple）：7 组用例与旧
`MetalGpuSession::renderDjiOsmo360GlobalRotationRgba16Float` **逐位相同**，
另有 3 条拒绝路径与 AIR 注册表的契约检查。反向验证两次——去掉行主序→列主序的
转置，6 处失败；把网格宽从 240 改成 241，4 处失败。

Metal 的第二个 operation 是 **PanoRect**（`kernels/pano_rect.{hpp,cpp}`），
与 GLES 侧共用 `warp_mesh.hpp` 的契约。着色器源码逐字取自旧 MSL blob 的前 63 行
——那一整块 10,565 字符里装着 PanoRect 与 Cylinder 两组着色器，边界正好在
第 63 行，机械切出来不重打。

一处与 GLES 侧不同：**Metal 遵守遮罩的 `srgb_sampling`**（`.srgb` / `.linear`
两个槽、两种像素格式），所以这条不需要 GLES 侧那个复现旧行为的 `forceSrgb`。
非 sRGB 遮罩在 Metal 上两侧都按码值采样，逐位相同。

对照（`tests/test_migration_metal_pano_rect.cpp`）：6 组用例逐位相同，加上遮罩
两种采样方式各占一张纹理的检查与 7 条拒绝路径。反向验证两次——把 viewport 原点
的负号去掉，8 处失败；把 upper/lower 两个 attachment 交换，12 处失败。

Metal 的第三个 operation 是 **CPST Cylinder**（`kernels/cylinder.{hpp,cpp}`），
着色器同样从那个 MSL blob 里机械切出：公共前导 + `panostitchkit_valid_uv` +
第 64 行之后的柱面部分。与 GLES 侧的两处不同：Metal 用线性采样器直接采 float32
查表纹理（GLES 手工插值），而且要额外上传一张**着色器用不到**的 mean_gray
——`(void)mean_gray;` 写在着色器里，但它必须占住 texture 6，中间少一张会让后面
每一张都错位，而错位不报错。

对照（`tests/test_migration_metal_cylinder.cpp`）：5 组用例逐位相同（同样覆盖三种
补偿参与组合），8 条拒绝路径。反向验证三次：交换两眼绑定顺序 → 5 处失败；去掉
mean_gray 并把后续编号前移 → 3 处失败；**把 model UV 的 double 除法改成 float
除法 → 0 处失败**。

第三条不是覆盖漏洞。旧实现的注释说"换成 float 除法会差最后一位"，那句话对除法
是错的——除法的双舍入无害（double 的 53 位 ≥ 2×24+2 = 50），穷举 1,250 万组零
差异；两者真正分叉要到 2²⁴ 之外，而那时分叉的原因是 `size_t → float` 的转换本身
已经舍入，不是除法。两个新 provider 都保留了 double 写法，但把理由改成了正确的
那个：迁移期的规则是逐字搬运。详见
[fp-contract 结论](validation/fp-contract-hypothesis.md)的末节。

GLES 侧最后一族 operation 是 **DMA-BUF 导入**（`dmabuf_import.{hpp,cpp}`）。它的
价值是零拷贝：解码器或分配器的缓冲直接变成可采样纹理，不过 host 内存。代价是每
一项描述都要与内核里那块分配对上——对不上时 EGL **通常不报错**，只给出一张错位
或错色的图。

两件事写进了契约：

1. **支持查询分两级**。基础导入与 modifier 扩展是两张牌。AFBC 需要后者，而缺它
   时**不能退化成线性**——那会得到一张错位的图且不报错，所以 `queryDmaBufImport
   Support()` 分别报告两级，AFBC 缺 modifier 时直接拒绝。
2. **缓存的匹配方式有两种，不能混**。`retainAllocation` 时按**分配身份**匹配
   （自己 dup 一份 fd，放掉 lease），纹理可跨帧留住；否则按**借用身份**匹配，
   纹理只在同一次借用内有效。原生张量池必须用后者——让 EGL 缓存留住预留的所有者
   会把池耗干。

顺带把 dma_heap 分配器搬进了 `platforms/interop/dmabuf-egl`。legacy 把它门在
`PANOSTITCHKIT_HAS_RGA` 后面，那是个耦合错误：分配一块 DMA-BUF 只需要
`<linux/dma-heap.h>`，与 librga 无关。布局算术拆成不碰内核的
`describeHeapLayout()`，因此在没有 dma_heap 的机器上也能钉住——它算出的跨度与
存储高度正是导入属性表里那几个数的来源。RGBA8/NV12 与 legacy 的算术逐字一致
（1,000 余组尺寸），NV15 与 AFBC 是新增；四种格式算出的布局都要通过独立写就的
`Image::validate()`，两段规则漂开会立刻失败。

**验证方式**：板子上有 `/dev/dma_heap`，所以这一族不必只测拒绝路径——测试真分配
一块、填已知内容、导入、读回来比。

- RGBA8 挂到 FBO 直接回读，6,800 字节**逐字节相同**。宽度取 50 而非 64 的倍数，
  好让行长 200 与跨度 256 不等，pitch 属性才可区分。
- NV12 经 `samplerExternalOES` 采样，得到 (245.0, 110.0, 0.0)，与 BT.709 limited
  的预测一位不差——同时钉住了色度平面偏移、两个平面的 pitch，以及"EGL 的色彩
  空间提示确实被 Mali 采纳"。高度取 34（存储高度 48），偏移误用可见高度就会读进
  亮度的补齐行。

**反向验证**（五次，其中一次没失败）：

| 变异 | 结果 |
| --- | --- |
| RGBA8 的 pitch 用行长而非跨度 | EGL 拒绝导入 |
| fourcc `AB24` → `AR24` | EGL **接受**，逐字节比较 3400/6800 失败 |
| 色度偏移用 `height` 而非 `storageHeight` | EGL **接受**，采样落到 (16.1, 206.0, 0.0) |
| AFBC modifier 低位 `0x41` → `0x42` | EGL 拒绝导入 |
| AFBC 宽高改用可见尺寸 | **照样接受，没有失败** |

中间两条正是这族测试存在的理由：驱动收下了错误的描述，只有内容比较能抓住。

最后一条是**已知的覆盖缺口**，记在这里而不是留在注释里假装被验证过：Mali 不校验
AFBC 的宽高是否块对齐，而测试用的 AFBC 字节是随机的，错位与否看不出来。因此
"AFBC 必须用存储尺寸"目前是一条**未验证**的主张。要钉住它需要一块真正的 AFBC
缓冲（MPP 解码器或 RGA 产出），属于 P3 第 1 项 Rockchip provider 的范围。

另外，GLES 的一致性锁又抓到一次：`kEglItuRec709Ext` 我按 `0x327F` 手写，真实头
文件是 `0x3280`。这个常量填错不会让导入失败，只会让颜色悄悄偏掉——`gl_conformance.cpp`
里那条 `static_assert` 是唯一会喊的地方。

P3 第 1 项的第一个 provider 是 **RGA**（`platforms/providers/rockchip-rga`）。它不是
compute provider——没有 shader、没有 kernel；做的是 DMA-BUF 之间的格式转换、缩放与
色彩空间转换，CPU 不碰像素。

搬过来的同时修了一个构建顺序的坑：RGA / MPP / RKNN 的探测原本在
`cmake/Library.cmake`，而那是在 `add_subdirectory(platforms)` **之后**处理的，于是
provider 会永远选到"不可用"那份源码，**而且不报错**。这与之前 FFmpeg 容器插件那次
是同一个陷阱，所以探测整体提到了 `cmake/Rockchip.cmake` 并在 `platforms` 之前
include。

**三条实测结论**，每一条填错了 RGA 都不会报错：

1. **跨度的单位不统一。** RGBA8 传的是像素跨度（`strideBytes / 4`），YUV 传的是
   字节跨度。混用不报错，只是把图错位。
2. **色彩空间字段属于目的通道。** 用固定的 YUV(128, 64, 192) 与其等价 RGB 在
   RK3588 / librga 1.9.3 上量过，三种尺寸（250×130、1920×1080、3840×2160）结果一致：

   | 写法 | 结果 |
   | --- | --- |
   | YUV→RGB，值写在 src 上（legacy） | **被忽略**，输出 (232, 103, 1) 即 BT.601 |
   | YUV→RGB，值写在 dst 上 | 生效，输出 (245, 109, 0) 即 BT.709 |
   | RGB→YUV，值写在 dst 上（legacy） | 生效，Y=127 U=66 V=192 即 BT.709 |
   | RGB→YUV，值写在 src 上 | 被忽略，Y=133 即 BT.601 |
   | 任一方向用 full CSC（`IM_YUV_BT709_LIMIT_RANGE` 等） | 一律 `Unsupported full csc mode` |

   也就是说 legacy 的 RGB→YUV 放对了，YUV→RGB 放错了。**后者在 Linux 导出路径上
   作用于每一帧输入**。按 D-6 原样复现，不在这次改。
3. **尺寸会改变结果，不只是性能。** RGA 有多个核、能力不同，调度器按尺寸、格式与
   缓冲地址挑核。50×34 时 RGB→YUV BT.709 报 `no core match`，而同一段代码在
   250×130 及以上成功。最初还伴随一条 `RGA_MMU unsupported memory larger than 4G`
   ——换 CMA 堆能绕开，但换大尺寸同样能绕开，**三个堆在生产尺寸上都正常**，所以
   那条 MMU 报错是小图选核失败路径上的副作用，不是堆的问题。契约测试因此用接近
   生产的尺寸：玩具图测出来的是调度器的拒绝路径，不是这一层的。

**验证方式**：RGBA8 → RGBA8 同尺寸是纯拷贝，**逐字节**可比；两个跨色彩空间的方向
各自与 BT.709 / BT.601 的 CPU 参考比对，并要求两组系数的预测先可区分。

**反向验证**（四次）：

| 变异 | 结果 |
| --- | --- |
| 把 YUV→RGB 的色彩空间值挪到目的通道（即"修好"它） | 2 处失败 |
| 去掉 RGB→YUV 的色彩空间设置 | 2 处失败 |
| RGBA8 的跨度改按字节传 | 1 处失败 |
| 删掉 YUV→RGB 那一行 | **0 处失败** |

最后一条不是覆盖漏洞，**它就是结论本身**：那行代码是死的。这一点现在由变异证明，
不再是一句断言。

MPP provider 的前置是 **HEVC 比特流层**（`plugins/containers/hevc/bitstream.*`）：
Annex-B ↔ length-prefixed 的换装，以及从 SPS NAL 里读出 hvcC 需要的字段。它原先
在 `src/hevc_annexb.cpp`，被 MPP 的编解码器与 FFmpeg 的硬件 codec 三方共用。

放在容器插件而不是提升到 Contracts，是沿用 `configuration.hpp` 里已经写下的安排：
"编解码 provider 迁移时引用它，而不是反过来让容器去依赖某个平台的编解码头"。

对照（`tests/test_migration_hevc_bitstream.cpp`）比的是**三者**而不是两者：旧实现、
新实现，以及**构造时就知道的正确答案**。SPS 用一个位写入器按语法顺序造出来，所以
每个字段的期望值已知——只比新旧的话，两边共有的 bug 会一起通过。

位写入器同时负责插入 emulation prevention 的 `0x03`。这条路径必须真被走到：不去掉
那个字节的解析器前几个字段照样能读出看似合理的值，错误要到后面某个 Exp-Golomb 才
暴露，甚至只表现为位深读错。为此有一半用例把兼容性标志与约束字节全填零，好造出连续
零字节——4,000 份 SPS 里一共插入了 23,254 个 `0x03`，计数器把这件事钉住。

反向验证四次，全部失败，说明覆盖是实的：

| 变异 | 不一致处数 |
| --- | --- |
| 不去掉 emulation prevention 的 `0x03` | 2,458 |
| 去掉 `reserved_zero_2bits` 的 8 项补齐 | 4,471 |
| sub-layer 的 88 位改成 87 位 | 3,557 |
| 忽略 conformance window 的四个 Exp-Golomb | 2,225 |

**Rockchip MPP provider** 的第一块是 MPP 紧凑 10 bit 排布的解包
（`platforms/providers/rockchip-mpp/p010_unpack.*`）。MPP 的 Main10 输出是紧凑
排布——四个 10 bit 分量正好占五个字节；P010 则是每分量一个 `uint16_t`、有效位在
**高** 10 位。两者之间只是位重排，没有任何数值运算，所以"逐位相同"是唯一有意义
的标准。

它是**纯函数**，不需要 librockchip_mpp，因此在任何机器上都编译、都测试。
aarch64 上还同时覆盖 NEON 与标量两条路径——`__aarch64__` 在 Apple Silicon 上同样
成立，所以这一条在 Mac 与板子上都是有效验证。

两条实现**必须**逐位相同：它们不是快慢两档，而是同一个函数的两种写法，差一位就
是解码出来的像素差一位。因此测试直接比较两者，而不是各自比一个参考值。

对照（`tests/test_migration_mpp_p010_unpack.cpp`）比四种组合：新旧的标量、新旧的
最优路径，以及**新最优对旧标量**——最后一组才抓得住"两边的向量化路径以同一种方式
错"。3,072 组宽度×样本全部逐位相同。

**读取边界用守护页证明，不是用哨兵字节。** NEON 那条一次读 20 字节里的
`src+12..src+19`，正好压在 `ceil(width * 10 / 8)` 的边界上。原先写的"源缓冲之后
的字节没有被改写"**证明不了**这件事——越界读不会改动任何字节。改成把紧凑行贴着一
个 `PROT_NONE` 的页尾放：多读一个字节就是 SIGBUS。把第二次加载改成 `src+13` 之后，
用例以 138 退出，这条断言确实能失败。

反向验证三次：标量实现的移位改一位 → 7,656 处不一致；NEON 的 shifts 表改一位 →
5,808 处不一致（只有交叉比较那条抓得住）；NEON 加载越界 → 守护页触发 SIGBUS。

**这里还纠正了一次流程上的疏忽**：第一次做移位变异时用的 sed 表达式静默没匹配上，
于是"变异后测试仍然通过"——差点被记成覆盖漏洞。此后所有变异都先 `assert` 目标文本
存在再替换。**没能失败的变异，首先要怀疑的是变异本身没发生。**

**MPP HEVC 解码器**（`platforms/providers/rockchip-mpp/hevc_decoder.*`）。没有软件
回退，这是有意的：悄悄降级到软件解码会以"慢十倍"而不是以错误的形式表现出来，那种
问题要靠看时间才发现。

三种输出不是同一件事的三档质量——选了 native 之后，帧的所有权、生存期与可用的下游
都变了（AFBC **只能**由 GLES 直接导入，RGA 不接受压缩面）。所以它是配置项，不是
运行期的自动选择：自动选择会让调用方以为拿到的永远是同一种东西。

配置校验拆成不碰 MPP 的纯函数：一份参数集是不是 4:2:0 Main10，答案不该因为换了台
机器而不同。因此这一半在 macOS 上也跑。

迁移中**没有**顺手改的一处：同步帧由调用方告知，不从码流推导。推导出来的结果多半
一样，但"哪一帧需要重发参数集"是容器的语义，解码器改写它就等于悄悄换了一条策略。

对照（`tests/test_migration_mpp_decoder.cpp`）用真实素材，三种输出各比一遍：
host P010 **逐位**比两个平面，12 帧共 265,420,800 个分量全部相同；两种 native 比
描述（尺寸、跨度、存储高度、格式、AFBC 的存储宽度与裁剪原点），像素在 DMA-BUF 里，
两边拿到的是同一块 MPP 缓冲的两次借用，比内容没有意义。

### 一条此前记在案的覆盖缺口，现在补上了

`dmabuf_import` 说"AFBC 的宽高必须用存储尺寸而非可见尺寸"，而 GLES 那一层证明不了
它：那里用 dma_heap 分配的随机字节，Mali 不校验块对齐，错位与否看不出来。当时如实
记成了**未验证的主张**。

MPP 解码器一到位就能验：同一个 access unit 解两遍，一遍 host P010 作参考，一遍原生
AFBC 导入 GLES 采样，比同一位置的颜色。这份素材的实际布局是可见 3840×3840、存储
3840×**3856**、cropTop = **4**——高度差 16 行，取画面底部时纵向累积错位约 15 行。

结果：用对存储尺寸时平均误差 **0.51**（8 bit 刻度，最大 8.9）；把宽高改成可见尺寸
后变成 **38.10**（最大 222.9）。主张成立，且断言确实能失败。

两点仍要如实记下：

- **宽度那一半没被覆盖。** 这份素材的存储宽度恰好等于可见宽度（都是 3840），所以
  只有高度是可区分的。用例里有一行显式打印这件事，素材换了会提醒。
- **EGL 图像覆盖的是整块存储，`cropLeft`/`cropTop` 没有告诉驱动。** 采样方必须自己
  把可见矩形的原点加进 uv。忽略 cropTop = 4 就整体错 4 行——不报错。

还有一处方法上的更正：取样块最初写死在 (1024, 3560)，那正好是一片平坦区域，"错位
15 行"的可检测差异只有 0.6，判别力守卫当场失败。**这不是测试的 bug，是守卫在干它
该干的事**——写死坐标等于把判别力交给运气。改成扫一遍挑纵向纹理最强的一块，选中
(2816, 3072)，对比度 33.3，是实测误差的 65 倍。

**Metal 的原生 BGRA 帧桥接**（`platforms/providers/metal/native_frame.*`）：一个有界
的 BGRA8Unorm 纹理池，加上经共享 staging buffer 的 host ↔ 纹理搬运。这是
`metal_gpu.cpp` 里"原生帧桥接"那一族。

**池满时失败闭合**，既不覆盖也不扩容。两个替代做法都更糟：覆盖会让一张仍被采样的
纹理变成另一帧的内容——不报错，只是画面错；临时扩容会把"下游没有及时释放"从一个
可见的错误变成静默的内存增长，等发现时已经是几百 MB。槽的空闲判定是 **lease 的
引用计数为 1**，即只有池自己持有。

池按**像素格式参数化**，不是每种格式抄一份。旧实现有两个结构完全相同的池
（BGRA8Unorm 三槽、RGBA16Float 两槽），连空闲判定与失败闭合都逐字重复——那正是
GLES 侧 `transfer.hpp` 抬头说的老毛病。这里只有一份，默认容量随格式走。

对照（`tests/test_migration_metal_native_frame.cpp`）比的是**两边的读回结果**，不是
各自与源比——各自与源比只能证明两个恒等变换都是恒等的，证不了它们以同样的方式处理
跨度与对齐。七组尺寸、1,069,752 字节逐字节相同。反向验证两次：默认容量 3 改 4 →
3 处；读回行索引错位一行 → 6 处。契约测试另加三次：每像素字节数固定成 4 → 2 处；
计数一律记到 BGRA 栏 → 2 处；两种格式共用一个 staging 槽 → **先是 0 处**。

最后那条查下去发现是我的注释写错了，不是覆盖漏洞：共用一个 staging 槽**也是正确
的**——缓存的缓冲"够大就复用、不缩小"，两条路径都能用。分开只是内存占用的考虑
（共用时 4 bpp 那条会一直占着 8 bpp 撑出来的那块）。原注释说成"互相把对方的缓冲
缩放"是错的。改对注释之后，按**缓存里的槽数**加了一条能观测的断言，那次变异就能
失败了（1 处）。

顺带纠正台账里一条错的注记：`metal_gpu.cpp` 中**没有**"补偿与统计各 stage"，也没有
AI 重采样（后者在 `pis_flow_ai_resample.mm`）。它现在真正剩下的只有两项：融合的
CpstCylinder+GlobalRotation 操作（三个重载），以及会话外观本身。

### 一处有意的拓宽，和一条查清楚的"不承重"

**拓宽**：`MetalGpuSession::setNativeBgraPoolCapacity` 只接受 3 或 4，新的
`NativeBgraPool::setCapacity` 接受 1..64。那不是设备约束，是流水线策略——三槽够一条
MRT 加一个在途帧，四槽留给更深的重排。策略属于会话外观（尚未迁移），不属于 provider
原语。会话外观迁过来时要把 `{3, 4}` 的限制带上，对照用例里写着这一条。

**不承重**：staging buffer 的行跨度按
`max(256, minimumLinearTextureAlignmentForPixelFormat:)` 补齐，与旧实现逐字一致。
反向验证把它改成完全不对齐的行长（宽 50 时是 200 字节），**一条都没失败**——按规矩
查了下去：

- Apple M1 Max 对 BGRA8Unorm / RGBA16Float / R8Unorm **一律返回 16**，恒小于 256 的
  下限。也就是说在这台机器上那个设备查询是死代码。
- 256 这个下限本身也不承重：完全不对齐的跨度照样逐字节往返。

原因大概是这个查询描述的是 `newTextureWithDescriptor:offset:bytesPerRow:` 建**线性
纹理**的约束，而这里做的是 buffer ↔ 纹理的 blit，后者只要求是像素大小的整数倍。旧
实现把前者的约束套在了后者上。保留写法是因为迁移期逐字搬运，而且方向是安全的；但
**"对齐更严的设备上会错位"是一条未验证的推测**——手边只有 M1 Max，无从证伪。这一点
写在 `native_frame.hpp` 与对照用例里，而不是让注释含混过去。

**融合的 CpstCylinder→GlobalRotation 不需要迁**——这一条验的不是某个 kernel，而是
重构的中心主张：**组合已迁的 kernel 能取代那条融合路径，且逐位相同**。

旧实现为它专门写了第三条代码路径 `renderCpstCylinderGlobalRotation`，把两个 stage
编进同一个 command buffer 只提交一次。它存在的唯一理由是当时每个 kernel 的入口都
自带 `getBytes:` 读回——想把前一个的输出喂给后一个，就只能读回再传上去。

新架构里 `encodeCylinder` / `encodeGlobalRotation` 各返回一张**留在 GPU 上**的纹理。
补上 `platforms/providers/metal/transfer.hpp` 的读回入口之后，串接就是
`encodeA → encodeB → readBack`，中间纹理不落地。两者的差别只剩**两次提交而非一次**
——那是调度开销，不该改变一个 bit。

对照（`tests/test_migration_metal_fused.cpp`）：5 组用例，串接的结果与旧的融合路径
**逐位相同**。另有一条非空洞性守卫——把同一份输入只跑 Cylinder，要求它与带旋转的
结果**不同**，否则 Global 那一级退化成拷贝，这条对照就只在验证 Cylinder。反向验证
把新侧的旋转矩阵转置一下（交换两个非对角元），5 组全部失败。

结论写进台账：这条 operation **不作为独立路径迁移**。若某天出现差异，说明"提交边界
不影响数值"这个前提不成立，届时它才必须作为一条独立 operation 迁过来。

`metal_gpu.cpp` 至此真正剩下的只有**会话外观本身**——池容量 `{3,4}` 的策略、缓存
裁剪、传输计数与二十余个入口的转发，按既定决定属于组合层。

**外部纹理采样的改写**（`platforms/providers/gles/external_sampling.*`）。DMA-BUF 导入
进来的 YUV 与 AFBC 面必须绑到 `GL_TEXTURE_EXTERNAL_OES`，而 GLSL 里外部纹理是另一种
采样器类型——同一段着色器不能同时服务两者。

旧实现的做法是**改写基础着色器源码**而不是另写一份，这一点原样保留：两个变体必须
逐行对应，改了基础着色器而忘了改外部变体，结果是 DMA-BUF 路径与 host 路径给出不同
的画面，**而且不报错**。改写保证它们不会漂开。

裁剪换算是承重的：EGL 图像覆盖的是**整块存储**，`cropLeft`/`cropTop` 导入时没有告诉
驱动。AFBC 要先在**可见坐标系**里把 uv 钳到像素中心，再加裁剪原点、除以存储尺寸；
钳位必须在换算之前，否则 AFBC 的补齐区会进入线性滤波，边缘一圈被补齐内容污染。

**这条改写的验证方式换了个地方**：契约测试逐字验证改写结果（任何机器上都跑，不需要
GPU），而 `tests/test_afbc_import_alignment.cpp` 改成**用改写出来的着色器**渲染，于是
那条用例验的从"用例自己算的 uv"变成了产品代码。结果一致（平均误差 0.50，此前用例自算
是 0.51）。反向验证把 AFBC 也按线性分支绑定（storage 填 (0,0)），平均误差跳到 35.26。

### 又一条注释说反了，实测后改正

改写里先换采样调用、再换声明，注释写的是"反过来会让插进去的辅助函数体被当成待替换
的调用，造成自我递归"。**实测下来挡住递归的其实不是顺序，是空格**：锚点是
`texture(<name>, `（逗号后带空格），而辅助函数体发出的是 `texture(<name>,…)`（不带）。
顺序颠倒但保持无空格 → **0 处失败**；顺序颠倒**且**函数体带空格 → 3 处失败。

顺序仍然保持原样，因为它是**不依赖格式**的那道防线；注释改成了实测的说法。对照用例
钉的是**结果**——辅助函数体里必须仍是 `texture(` 而不是 `sample_`——这样无论隐患从哪
条路径出现都会被抓到。

**DMA-BUF 版 PanoRect 同样不需要独立路径。** 这是继 Metal 那条之后，第二次用同一种
方式验证"组合取代融合"：`renderPanoRectDmaBufRows` 把"导入 + 选外部着色器 + 绑裁剪 +
渲染"写在一个函数里；新实现拆成三步——`DmaBufImportCache::import` →
`externalSamplingSource` 改写 → `encodePanoRect(external)`。

kernel 侧加的是一个 `PanoRectInputs` 结构，而不是两个平行参数。理由写在头文件里：
`external` 与两个 DMA-BUF 描述**必须同时有或同时无**，拆成独立参数时"只给一半"会编译
通过，而后果是采样到错误的坐标系且不报错。

对照（`tests/test_migration_gles_dmabuf_pano_rect.cpp`）用 MPP 解出来的**真实原生帧**，
两种布局 × 四组几何共八次，upper/lower 全部与旧实现**逐字节相同**。两种布局都跑是必要
的：AFBC 走裁剪换算，NV15 走线性分支，只测一种时 `storage.x == 0` 的分支选择只被走到
一半。

反向验证两次，第二次的结果尤其说明问题：

| 变异 | 结果 |
| --- | --- |
| 两眼绑到 `GL_TEXTURE_2D` 而非 `EXTERNAL_OES` | AFBC 四组全失败，且非空洞性守卫也失败 |
| 不绑裁剪与存储尺寸 | **只有 AFBC 的八处失败，NV15 全过** |

第二条精确地划出了裁剪换算的承重范围：NV15 正确的绑定本来就是 `(0, 0)`，不绑与绑对
等价；只有 AFBC 需要那套换算。这不是覆盖漏洞，是这条规则的作用域——写在这里，免得
后来的人以为那段代码对两种布局都承重。

### P2 · Apple VideoToolbox 解码器与一次方法上的更正

**VideoToolbox 的 HEVC Main10 解码器**（`platforms/providers/apple-video`）迁了
**host P010 那一路**。原生 CVPixelBuffer 输出要跟 Metal 的 P010 互操作一起迁，是
切片边界不是遗漏——写在头文件里。

它刻意与 Rockchip MPP 那个解码器**同一形状**：同样的参数集来源
（`pano/containers/hevc`）、同样的时间类型（`MediaTime`）、同样的输出缓冲。后者为此
把自带存储的 P010 帧提升到了 `pano/contracts/p010.hpp` 的 `P010Buffer`——两个平台的
解码器输出是同一种东西，各写一份只会让它长出两个不兼容的类型。两个平台实现同一份
契约，这是架构要证明的事情之一。

**码流是现造的**：本机没有素材文件，于是用旧实现的 VideoToolbox **编码器**编八帧
合成画面当夹具。编码器不是被测对象，用它造数据比依赖外部文件更自足，也顺便保证参数集
与码流自洽。8 帧、737,280 个分量与旧实现逐位相同。

顺带又踩了一次构建顺序：`enable_language(OBJCXX)` 原本在 `cmake/Library.cmake`，
而那是 `add_subdirectory(platforms)` **之后**。新 provider 有 `.mm` 源码，于是配置
直接失败，报的是"CMAKE_OBJCXX_COMPILE_OBJECT 未设置"——与真正的原因毫无关联。已提到
顶层。这是这轮重构里同一个陷阱的**第三次**（前两次是 FFmpeg 与 Rockchip 的探测）。

契约测试里有一条断言刻意期待失败：合成的 SPS 够
`parseSpsConfigurationFields` 解析，但不是真参数集，VideoToolbox 会拒绝它。这恰好说清
一件事——`validateDecoderConfig` 是**必要条件不是充分条件**，它挡住"格式明显不对"，
挡不住"这份参数集不是真的"。

### 方法上的更正：数 `[FAIL]` 行不是有效的失败判据

反向验证时我一直用"打印了几行 `[FAIL]`"判断变异有没有被抓到。这轮发现它会漏掉两类：

- **崩溃**：把解码输出的两个平面对调，进程 SIGSEGV（退出码 139），stdout 被吞，
  行数是 0——看起来像"没抓到"，实际是抓得最狠的一种。
- **早退**：去掉 `CVPixelBufferLockBaseAddress`，平面地址变成空指针，整条路径在进入
  比较之前就失败了，行数同样是 0，退出码却是 1。

此后一律看**退出码**。这条连同"没能失败的变异首先要怀疑变异本身没发生"一起，是这轮
反向验证攒下的两条方法约束。

另有一条实测出来的**非承重**项：色度平面若误用亮度的行跨度，一处都不失败。查下来
两者按构造相等——P010 的亮度一行是 width 个 uint16，色度一行是 width/2 对交错 CbCr，
也是 width 个 uint16。代码仍各取各的（CVPixelBuffer 并不保证两平面同样对齐），但这
不是覆盖漏洞，是格式的性质，写在代码里。

**VideoToolbox 的 HEVC 编码器**也迁了（host P010 那一路）。它的输出直接是
`containers::hevc::Sample`——与解复用器产出、MP4 muxer 消费的是**同一个类型**。为此把
那个类型从 OSV 解复用器提升到了 HEVC 比特流层：解复用器产它、muxer 消费它、编码器产
它、解码器消费它，四个用户跨三层，不是容器概念。编解码器各自产一份样本类型再在某处
逐字段拷贝，是这条链上最容易出错的地方——拷漏一个 optional 不报错，只是某一帧的 hvcC
不见了。

CF/CoreMedia 的支撑（所有权包装、OSStatus 转错误、时间换算、颜色标签、P010 属性）抽成
两边共用的一份。各写一遍时**很容易只改一边**：比如颜色标签的映射在编码侧加了 BT.2020
而解码侧没加，同一条流编出去和解回来的标签就不一致，而那不报错。

### VideoToolbox 的第一个样本不可复现——这条排除是有证据的

对照一开始要求码流**逐字节相同**，结果八个样本全不同，连同步帧的位置都不一样。查下来
分两步：

1. **两个编码 session 不能交替提交。** 硬件编码的码率控制与资源是共享的，交替提交时
   两边看到的不是同一条件。改成完全串行之后，17 处失败降到 1 处。
2. 剩下的那一处是**第 0 个样本**。属性设置顺序改成与旧实现逐条一致也没用。决定性的
   实验是拿**旧实现自己跑两遍**——第 0 个样本的字节同样不同（大小相同，18401），
   第 1 个之后完全相同。

所以这是 VideoToolbox 的性质，与新旧实现无关。对照因此把第 0 个样本的原始字节排除在
逐字节比较之外，但**排除写成了断言**：用例自己跑两遍旧实现，断言那两遍的第 0 个样本
同样不同、第 1 个之后同样相同。排除的是一条被证明了的性质，不是一个掩盖差异的口子
——哪天第 0 个样本变得可复现，那条守卫会失败，提醒把排除去掉。第 0 个样本除字节之外
的一切仍然比：大小、时间、同步帧标志、参数集、hvcC。

结果：第 1 个之后共 114,001 字节逐字节相同。反向验证四次（按退出码判）：码率乘 2 →
12 处；不设 YCbCr 矩阵 → 4 处；DTS 缺失时不补齐 → 8 处；同步帧不带 hvcC → 2 处。

**Metal 的 P010 ↔ RGBA16Float**（`platforms/providers/metal/kernels/p010_convert`）。
MSL 逐字搬运，BT.709 参数直接用 `contracts/bt709.hpp` 里那一份——GLES 侧用的也是它，
这正是当初那次提升的目的。provider 也因此补上了 **compute dispatch**：此前迁过来的
三个 kernel 都是 render pipeline，这条路径一直没有。

对照（`tests/test_migration_metal_p010.mm`）两个方向都比，而且**输入是串起来的**：
host RGBA16F →（旧）编码 → CVPixelBuffer → `copyToP010` → host P010，这份 P010 同时
喂给旧的解码入口与新的 `decodeP010`。各造各的夹具时，差异可能来自夹具而不是实现。
结果：编码方向 262,144 + 131,072 个分量、解码方向 1,048,576 个 half，全部逐位相同。

### 两条注释被实测推翻，都改了

**其一：派发尺寸。** 我写"按亮度尺寸派发会让每个块被算四遍，结果相同但慢四倍"。
变异后零处失败——kernel 头上那句 `gid >= cbcr_plane.get_width()` 会让多出来的线程
立刻返回。差别只是白启动四倍线程、四分之三空转，是性能选择不是正确性选择。

**其二：2×2 平均的结合顺序。** 我写"换成别的结合方式，量化边界上的少数像素会差一个
码值"。变异后同样零处失败，于是去量了一遍：两种结合的 **float 结果有 16.04% 不同**，
但量化到 10 bit 码值之后只剩 **0.00015%**（四百万个块里 6 个）。对照用的 512×512
夹具有 131,072 个色度块，期望差异数是 **0.2 个**——零处失败是算术上就该如此。要稳定
观察到它需要约一千万个块，不是单元测试该扛的量。

两处都保留原写法（与 CPU oracle 和旧着色器逐字一致，且不花代价），但注释改成了实测
的说法。这与 fp-contract 那一节末尾"不是每条『这里必须用 double』的注释都承重"是同
一类事：**写下一条数值约束时，得知道它有多大概率被测到。**

### stitcher.cpp 的第一刀，以及一次重复劳动

`stitcher.cpp`（3,925 行）按族拆。第一族是 1.2.11 的三条**纵向混合权重曲线**——给定
全景某一行，master 眼占多少。

**先说做错的那一半。** 我三条一起搬进了一个新的 `blend_weights` 单元，链接时才发现
其中两条早就迁过了（`multiband_weights.{hpp,cpp}`），报的是重复符号。查下来它们还有
间接覆盖——`test_migration_multiband_blend.cpp` 在比整幅混合结果时就在用。真正没迁的
只有 `novelLinearShrinkMasterWeight` 一条。

新单元删掉了，shrink 加进已有的 `multiband_weights`。**动手前没有先在已迁的树里搜一下
目标符号**，这是流程上的疏忽；台账里那一栏也因此一度写成"三条都迁了"。

对照保留下来并指向 `multiband_weights`：那两条此前只有间接覆盖，这次补上**穷举**的直接
对照，13,824 组输入逐位相同（含 528 组负 delta）。

这一族里有三处"看起来像笔误"的写法。反向验证把它们分成了两类：

| 写法 | 变异后 |
| --- | --- |
| 窄化夹取的两行交换 | 2 处失败 |
| seam 的 `end` 夹回末行 | 20 处失败 |
| `int32_t(float(delta) * 0.5F)` 改成 `delta / 2` | **0 处失败** |
| shrink 的 0.35/0.65 改成 0.30/0.70 | 20 处失败 |

前两处是真承重的，注释说清了为什么（顺序交换后区间本就很窄时会得到 begin > end；
AIR 内核刻意不夹 end，于是 begin 落在末行时 end 会等于 height）。

**第三处是我又写错了一条注释。** 我原先写的是"AIR 按向零截断，delta 为负时与
`delta / 2` 差一"。量下来：C++ 的整数除法同样向零截断，两者在 |delta| ≤ 2×10⁶ 内
**一处都不差**；真正的分叉在 |delta| > 2²⁴，首个是 delta = 16,777,219 = 2²⁴ + 3，
那时 `float(delta)` 自己就已经舍入了。全景高度离那里差六个数量级。

### 这是本轮第三次同类更正，值得单列

三次都是同一个形状：**我在注释里断言某处写法承重，实测发现不承重。**

1. Metal 的 staging 行对齐——查询在 M1 Max 上恒返回 16，256 的下限本身也不承重；
2. Metal P010 的 2×2 平均结合顺序——float 结果 16.04% 不同，量化后只剩 0.00015%，
   测试用的夹具期望差异 0.2 个；
3. 这一条——两种截断写法的分叉点在 2²⁴ 之外。

加上更早 fp-contract 那节的"不是每条『这里必须用 double』的注释都承重"，一共四次。
规律很清楚：**写下一条数值约束时，得同时说出它在什么条件下会被违反、以及现有对照有
多大概率测到它。** 说不出来的，就该标成未验证，而不是写成肯定句——否则那条注释是在
给后来的人虚假的安全感，而这比没有注释更糟。

三处都保留原写法（逐字搬运是迁移期的规则），只是注释改成了实测的说法。

### stitcher.cpp 第二刀：ViewHold 采样表，以及一次"复现要复现到什么程度"的界定

经纬全景域的 **ViewHold**——把逐行（或逐切片）的姿态差折算成一张反向采样表。滚动快门
下每一行的姿态都不同，按整帧一个姿态处理会在快速转动时留下剪切形变，而那不报错。

前置是 **DJI 版的四元数 slerp**，此前也没迁。它与教科书的差别有三处：角度、正弦与两个
权重全在 **float** 上算（插值参数却是 double 传进来的）、阈值是 0.999999 而不是常见的
0.9995、两端各自归一化之后才判点积符号。

**归一化本身也得自带一份。** `Quaternion::normalized()`（Core）算的是 `x / magnitude`，
旧实现算的是 `x * (1.0 / length)`——两次舍入对一次，不逐位相同；退化阈值也不同
（1e-15 加非有限值检查，对只看是否恰为零）。第一版直接用了 Core 的，2,813 处不一致。
复现的职责是复现，不是"正确"：想要更好的那一版时应该调用 Core 的，而不是把这里改宽。

对照：slerp 6,000 组、坐标 50,466 个逐位相同。反向验证五次：

| 变异 | 结果 |
| --- | --- |
| 归一化改用 Core 的 `x / magnitude` | 20 处失败 |
| slerp 的中间量改成 double | 20 处失败 |
| 阈值 0.999999 → 0.9995 | 先 0 处，**补覆盖后 20 处** |
| 切片中心去掉"不再二次插值"的捷径 | **0 处** |
| `inverse` 改用 `conjugate` | **0 处** |

**阈值那条是我能补上的覆盖缺口**：原来的用例只有"极近"与"随机"两类，两个阈值之间那条
带子一次都走不到。加了一组让点积扫过 0.9995 与 0.999999 两侧的输入之后，变异就被抓住了。

### 捷径那条：冗余，但不能删——耦合是量出来的

"切片中心且样本数等于高度时不再二次插值"这条捷径，去掉之后零处失败。查下去发现三件事
串在一起：

1. `(row + 0.5) / n * n - 0.5` **并不**精确落回 `row`——n ≤ 4096 时正向有 7.6%、反向有
   40% 差那么一点（首个在 n = 3）。
2. 但差的那点被 slerp 里的 `float(t)` 吸收了：偏差在 1e-16 量级，转成 float 恰好是 0
   或 1，插值退化成取端点，与捷径同解。
3. 于是**单独**去掉捷径零处失败、**单独**把 t 改成 double 被抓、**两者同时改则失败**。

所以捷径是第二道保险，只在另一处复现细节也被"改好"时才显出来。删掉它等于把安全边界押
在 slerp 永远用 float 上。这条写进了代码注释——这是本轮第一次遇到**两处细节互相兜底**
的情形，单独变异任何一处都测不出来。

`inverse` 改 `conjugate` 那条则如实记成"这批输入上没有可观测差异"：照搬仍然对，因为
"这批输入上没差"证不了"所有输入上都没差"，而成本只有几行。

### 两条重采样入口，以及一条"对照永远测不出来"的守卫

8 位与 16 位两条 ViewHold 重采样入口逻辑逐字相同，只差元素类型与量化上限。采样在
**double** 上做、最后一步才量化——中途落回 8/16 位会在双线性权重上丢精度（变异验证：
改成 float 中间量，1 处失败；量化改成向零截断，2 处失败）。

对照换了一张**手工构造**的采样表：含负的 x（经度循环）、恰好落在末行的 y、带小数的
坐标。用前一步那张已经验过的表只会重复验证已验过的东西。4,488 个分量逐位相同。

两条边界处理的分量完全不同：

- **x 的两次取模承重**。C++ 的 `%` 对负数返回负值，一次取模会得到负下标，转成
  `size_t` 之后是天文数字。变异成裸取模：进程 **SIGBUS（退出码 138）**。
- **y 的 `min` 对照永远测不出来。** `sourceY` 已经夹到 `[0, height-1]`，所以 `y0`
  落在末行时 `ty` 恒为 0——第二行权重是零，读到什么都不影响结果。去掉 `min` 之后零处
  失败，但那时读的是 `row(height)`，越出缓冲；它没崩只是因为越读的那点落在分配的富余
  里。这是**内存安全**的守卫，不是数值上的，所以理由写在代码里而不是指望对照。

顺带记一次我自己的变异写错了：第一版把双取模换成了
`signedX < 0 ? signedX + width : signedX % width`——那是个**同样正确**的写法，不是
坏的。零处失败说明的是我的变异无效，不是覆盖不足。**变异本身也要先确认它真的破坏了
那条语义。**

### stitcher.cpp 第三刀：全景 remap 表

拼接几何的核心表：每个输出像素的两眼源坐标、有效位、融合权重，以及逐列的有效行边界。
连带迁了 DJI 的外参旋转（轴序与符号是它的约定，换一种同样"正确"的约定会让两眼整体
偏转）与鱼眼投影的坐标缩放。

配方不依赖 camera 插件——沿用 `pano_mesh.hpp` 已有的 `LensCalibration`，只给它补了
`imageWidth` / `imageHeight` 两项（网格用不到，remap 的坐标缩放要用）。再造第三种标定
形状会重蹈权重曲线那次的覆辙。

对照 44,544 个点逐位相同。反向验证四次，**其中两次一开始零处失败，都是我的夹具太温和**：

| 变异 | 初次 | 补覆盖后 |
| --- | --- | --- |
| 两个逐列搜索方向对调 | 16 处 | —— |
| 两轮权重合成一轮 | 6 处 | —— |
| 重叠区边界 `>=` 改 `>` | **0 处** | 2 处 |
| radial 全取十项而非前 count 项 | **0 处** | 3 处 |

第三条：`vertical = (y + 0.5) / height` 从来没有恰好等于 0.35，于是两种比较走同一支。
加了一组把边界定成 `31.5 / 64 = 0.4921875` 的用例才区分开。

第四条更绕：`projectFTheta` **自己**就把系数截到前五项，所以 `radialCount == 5` 时
"按 count 截断"与"全取十项"结果相同。加了一组 `radialCount == 3` 的用例才让那条截断
显出来。顺带把夹具里 radial 的尾部填成非零——原来填零时，"只取前五项"与"全取十项"
得到同样的多项式，那也是在靠夹具的巧合。

两条都印证了同一件事：**零处失败先查夹具，再查覆盖，最后才怀疑那行代码不承重。**

### 两条 warp 入口，以及"惰性变异"这个反复出现的坑

按 remap 表把两眼各自 warp 到全景域（不混合）。采样**两个方向都夹取**，与 ViewHold
那条不同——那条的经度方向是环形的；用错一条会让鱼眼图的左右边缘互相污染。

验证这段对照是否真的在跑时，头两条变异**都是零处失败**，我一度以为那段代码被某个
`if` 静默跳过了。查下来是**我的变异本身是惰性的**：

- 交换 `WarpedPair{upper, lower}` 的两个成员——两个缓冲刚分配、内容相同，之后又按
  名字写入，交换毫无可观测效果。
- 把 `x1` 从夹取改成循环——remap 表里的坐标已校验在界内，`x0` 落到末列时 `tx` 恒为
  0，与 ViewHold 里 `y1` 那条同构。

换成真正会改变内容的两条（master 的采样写进 upper；16 位量化改向零截断），各 1 处
失败——对照是活的。

**这是本轮第二次写出惰性变异并险些据此判错**（上一次是把双取模换成了另一个同样正确
的写法）。加进方法约束：

> 变异之后先问一句"这个改动**凭什么**会改变输出"。答不上来的，多半改的是一个对结果
> 无影响的等价写法，那时"零处失败"什么都不说明。

### RGBA16 的线性融合

五种线性模式（novelLinear / novelLinearShrink / seamLinear / equalWeights /
equalWeightsWithMask）各比一遍，逐位相同。三件事写进了契约：

- **multiband 与 AI-color 被明确拒绝，不退化成线性。** 它们依赖 8 位的产品 shader 与
  MNN 推理，这条路上没有等价实现；退化会让一次配置失误变成"画面看起来差不多但接缝
  不对"。
- **两眼都无效时什么都不写**，保持零。写一个"看起来合理"的值会让无效区与有效的黑色
  像素分不开。
- `equalWeightsWithMask` 的 alpha 是两路之**积**，其余四种是有效像素固定满值。前者
  来自 1.1.45 metallib 的数值探针，不是推导出来的。

夹具的增益取 1.15 / 0.85 而不是 1.0——恒等增益测不出它有没有被乘进去。反向验证按新
约定先问"凭什么会变"再动手：两路增益对调 4 处、alpha 改成和 1 处、novelLinear 不夹取
表里权重 1 处，全部失败。

### 8 位融合：线性的迁了，multiband 的不用迁——第三次"组合取代融合"

旧的 `applyPanoramaRemap` 有 324 行，把**编排**与**算法**缝在一个函数里。拆开之后看得
很清楚：multiband 与 AI-color 的算法**早就迁好了**（`multiband.hpp` 里十二个入口），
那三百行里属于它们的部分只是"把两眼 warp 出来，再挑一个入口调"。

于是这里只迁线性那半边（五种模式逐字节相同），multiband 那半边用对照证明**组合等价**：

```
renderRemapViews(master, slave, remap)  →  blendMultiBandLowHigh(upper, lower, …)
```

与旧的融合实现逐字节相同。这是本轮第三次同类验证（前两次：Metal 的
CpstCylinder→GlobalRotation、GLES 的 DMA-BUF PanoRect）。结论一样：**那条融合路径不作为
独立 operation 迁移**，头文件里写明了理由——在新代码里再包一层，就是把编排与算法重新
缝回一个函数，而那正是旧实现变成三百行的原因。

反向验证仍按"先问凭什么会变"：8 位两路增益对调 4 处失败；把组合路径的 upper/lower
传反 1 处失败（证明那条比较确实敏感，不是摆设）。

### warp 之后的融合是**另一条路**，不能与 remap 的那条合并

`blendDjiWarpedPanorama` 看起来和刚迁完的 `blendRemap` 几乎一样：同样的五种线性模式、
同样的权重曲线、同样的量化。差别只有一个，但它是本质的——**逐列边界的来源不同**：

* `blendRemap` 的边界来自建表几何，`buildPanoramaRemap` 扫一遍就定了；
* 这条路上的边界来自 `updateWarpedMaskBoundaries` 对**实际 alpha 覆盖**的扫描。

光流对齐、曝光补偿、AB 眩光都在 warp 之后改写 alpha，此后真实有效区与建表时算出的
不再一致。拿建表的边界去融合已经补偿过的图，过渡带会落在错误的行上——而那**不报错**，
只是接缝位置偏了。所以 `warped_blend.hpp` 是独立单元，头文件里把这条理由写在最前面。

`BlendMode` / `BlendOptions` 顺势从 `panorama_remap.hpp` 挪到了 `warped_blend.hpp`：
两条路共用同一套枚举序号，各写一份迟早会分叉。

multiband 第四次由组合覆盖：`applyScalarGain(upper, slaveGain)` +
`applyScalarGain(lower, masterGain)` + `blendMultiBandLowHigh(…)` 与旧的融合分支逐字节
相同。**两档增益都测**——1.0 那档走的是旧实现跳过 `applyScalarColorGain` 的分支，组合
路径却照调不误，那一档证明了这个调用在增益为 1 时是恒等。

#### 夹具连着改了两次才够强

第一版两个非空性守卫直接报警，按"先疑夹具"的次序查下去，两处都是夹具的问题：

1. **源图的 alpha 被花纹填成了随机值。** warp 之后 alpha 是覆盖掩码，扫描靠它定边界；
   随机 alpha 让每一列在第一行就撞上低值，两条边界一起退化。alpha 必须是满值。
   另外标定照抄了 1920 的工厂焦距却配 96 的源图，半视场角只剩 0.09 rad，两眼压根不重叠。
2. **`novelLinearShrink` 与 `novelLinear` 给出同一幅图。** shrink 的作用是把过渡带收进
   `[0.35H, 0.65H]`，而夹具用的正是产品默认的 0.35/0.65 重叠区——重叠区本来就在窗口内，
   收窄是个空操作。把重叠区放宽到 0.20/0.80 之后两条曲线才分开。

这一条值得记下来：**用产品默认参数搭夹具，恰好会让"窄化"这类修正型逻辑失效。**
默认值是被调过的，它往往正好落在分支的平凡侧。

反向验证四条，都先回答了"凭什么会变"：novelLinear 的两条边界对调 3 处失败；8 位两路
增益对调 8 处失败；`applyScalarGain` 改成截断取整 2 处失败（证明它承重，而不是只是个
恒等包装）；RGBA16 的 mask alpha 用 255 而非 65535 归一化 1 处失败。

### 拼接编排：对照钉的是**顺序**，不是算法

`stitchDjiSimpleSeams` 依赖的每一片——去眩光、曝光求解的十几个入口、曝光补偿、alpha
覆盖扫描——**早就迁好了**。第一次 grep 时我用 DJI 前缀的旧名字查，全报 MISSING，差点
又写一遍；换成迁移后的命名（`applyAbSunGlare` / `solveExposureBlockGains` /
`updateWarpedMaskBoundaries`）才看清真正缺的只有两样：warp 后的融合，和把这些串起来的
编排本身。**用旧名字 grep 等于没 grep**，这条加进迁移前的检查清单。

于是这一轮迁的是两个纯编排单元：

* `exposure_field::computeExposureGainField` —— 直方图前置 → 块分析 → 逐列统计 →
  块聚合 → 逐块求解 → postProcess；
* `stitch.hpp` —— 去眩光 → 增益场 → 补偿 → 覆盖扫描 → 融合，以及从鱼眼原图走全程的
  三个便捷入口。

顺序本身是契约：补偿必须在扫描之前（补偿会抬高接近 1 的 alpha，扫描阈值也随之从 0.5
变成 0.99），时域平滑必须在块平滑之前，刷新历史必须在最后。换一个次序不报错，只是接缝
挪位、跨帧增益慢慢漂移。

#### 反向验证：四条里三条先是惰性的，查下去全是夹具

这是"0 处失败先疑夹具"这条规矩最见效的一次。第一轮四条变异只有一条生效：

| 变异 | 第一轮 | 查因 | 修夹具后 |
| --- | --- | --- | --- |
| 补偿与扫描阈值对调 | 0 | 源图 alpha 全 255，warp 出来是**二值**的，0.5 与 0.99 落在同一行 | 圆边羽化后 **13** 处失败 |
| 求解后不回写块状态 | 0 | 两眼内容不相关，64 块全判无效，状态压根没变过 | 内容改成离轴角函数后 **9** 处失败 |
| 边界块标记恒为 false | 0 | 见下 | 仍为 0，但原因已查明 |
| 全程入口把两眼传反 | 3 | —— | —— |

内容那条值得单记：第一版两眼用的是同一个高频花纹 `(x*23 + y*41 + …) % 230`，但两个镜头
在同一全景方向上取的是各自图像里**不同的源坐标**，取值毫无关系——128 列一共只凑出 200
对可比较像素（阈值 0.22 把其余全筛掉了），增益场解出来全是 1，补偿开与不开给出同一幅图。
换成**离轴角的函数**（两眼光轴相差 180°，重叠带里的方向对两者都接近 90° 离轴，因此同一个
半径落在同一处景物上；方位角只用 `cos(2θ)`，它在 θ→−θ 与 θ→π−θ 下都不变）之后，可比较
像素涨到 1398 对，64 块里 39 块有效。

> **合成夹具要让两眼看到同一处景物，而不是各自看到"有纹理的东西"。** 曝光补偿解的是
> 两眼对同一景物的响应差；内容不相关时它正确地放弃求解，于是整条链静默退化成恒等。

#### 边界块标记：不可观测，但不是死代码

第三条变异修完夹具仍是 0 处失败。继续按次序查，结论是**两者都不是**：

* 把标记从"第 0 块与最后一块"挪到"第 1 块与倒数第 2 块"，立刻 **2 处失败**——通路是活的；
* 首尾两块在实测里**总是** state 0（合成夹具 8 块时 b0/b7 为 0、中间 6 块全为 1），求解
  结果随后被 `interpolateInvalidGains` 用邻块锚点整个覆盖掉。

也就是说这条流水线自己保证了首尾块的求解结果进不了最终增益场。旧实现如此，这里逐字
复现，并把"不可观测"同时写进代码注释与对照——免得下次有人看到 0 处失败就去删那一行。

### 产品配置解析与 seam 几何：这类纯函数就该穷举

两条 selector 的映射、设备类型、并行开关、seam 几何——全是确定性的配置数学，没有像素。
对照因此**穷举**：拼接类型扫越界值、版本字符串扫白名单内外、并行掩码扫全部 256 个取值，
几何扫半幅尺寸 × 五组比例的笛卡尔积，共 38880 组，逐位相同。

值得穷举是因为 seam 几何的每一步舍入方式都不一样，而且中间量在 float 与 double 之间
来回切：

* 高精度与普通高度用 `nearestEven` —— 乘 0.5、round、自加、截断。它是"最近偶数尺寸、
  半偶数点**远离零**"，**不是** ties-to-even；
* AI 的 inner 留在 double 上算，是这条链上唯一不先收窄到 float 的一处；
* Hwide 先除回比例再乘回去——看着是恒等，实测**不是**：中间量收窄到 float，最终
  `nearestEven` 的输入因此不同；
* 内部 H 只在裁切比例**不对称**时才清最低位。对称时 wide 本就是偶数，清不清一样。

这四条都由变异实测钉住（分别 20、20、20、20 处失败，失败行数被打印上限截断）。半幅尺寸
里特意放了 2.5 / 31.5 / 1920.5 这类能命中半偶数点的值——只扫整数尺寸的话，把 `nearestEven`
写成 `2*lround(v/2)` 是测不出来的。

两条 selector 的 fallback 方向**不同**（同步退 simple、整图退 dynamicFlow，5 在前者是未知
值、在后者是 raw），对照里单独钉了这一条：合并两个 default 分支等于替产品选了一条它不会
走的路。

分派函数本身（`stitchExtractedDjiSeamsWithDjiStudioDispatch` /
`stitchDualFisheyeWithDjiStudioDispatch`）还没迁——它要路由到尚未迁出的光流与 AI 两族。

### 光流拼接：一条**看不出来**的顺序，和一个被实测收紧的断言

光流那条链与 simple 只差一步：融合之前先估一次双向光流把两路对齐。但那一步牵出一条
隐含顺序——产品在去眩光**之前**只构建一次 low 纹理，估流复用那两张 low，warp 读的却是
可能已被去眩光改写的 full。

我最初把注释写成"从改写后的 full 重新下采样会得到不同的光流"，暗示只有去眩光真的改了
full 时才分叉。变异实测否掉了这个条件：把 `estimatePisFlowWithPreparedLow` 换成
`estimatePisFlow(full, full)`，对照里**五档全部**失败，包括去眩光关闭、full 根本没被
改写的四档。也就是说这两条下采样本身就不等价。注释已按实测收紧。

> 这是本轮第五次"写下一条带条件的数值断言，然后被测量改掉条件"。规矩仍然有效：
> **写下约束时就要说它在什么情况下会被违反，并且让对照真的去测那个情况。**

顺带把融合模式的路由显式化成 `blendWarpedByMode()`：线性走 `warped_blend`，multiband 与
AI-color 先施加标量增益再交给 `multiband.hpp`。增益那一步**只对后两类做**——线性模式在
融合内部乘增益，在外面先乘一遍会乘两次。这条不对称来自产品，不是简化。

反向验证五条全部生效：改用自行下采样 10 处、覆盖阈值两个分支对调 10 处、不把边界搬回
全景坐标系 1 处、回填时带上下来源对调 1 处、近似 seam 带不再按带高居中 3 处。

### AI 光流拼接：一条预告为惰性的变异，和它揭出的夹具缺口

AI 那条链比 flow 多两件事：**先往里裁一层 core**（推理与融合只在 core 上做，上下两块
cap 最后原样回填），以及**自己找接缝**（在光流网格上做动态规划，再精确放大回 core 尺寸）。
接缝坐标因此要搬两次：core 域 → seam 域 → 全景域。

反向验证五条，其中第三条（去掉 core 的取偶）我**在跑之前就预告它会是惰性的**，并说明了
理由：用例里唯一的不对称比例是 1:3，`round(64 × 0.5) = 32` 本来就是偶数。跑出来确实是
0 处失败。这不是"代码不承重"，是夹具够不到——于是补了一组 1:2、Hwide = 50 的比例：
`50 × 2/3 = 33.33` 舍入成 33（奇数），取偶后变 32。补完重跑，同一条变异 **3 处失败**。

> 预告一条变异会惰性、给出理由、然后去补夹具，比跑出 0 处失败再回头找原因省一轮。
> 这条加进反向验证的做法里：**下笔前先算一遍这个用例会不会碰到那个分支。**

另外四条：core 的两个裁剪偏移对调 3 处（upper 让出 cap、lower 从顶部起算，这两个偏移
**不对称**，交换后两路错开整整一个 cap 而尺寸仍然对得上）、cap 回填方向对调 1 处、接缝
不从 core 域平移回 seam 域 1 处、`blendUsesSeam` 漏掉 multibandSeam 1 处。

#### 夹具还撞上一条模型的硬约束

AI 模型对输入宽高比有范围限制。320×48 的 seam 按 1:3 裁掉一半只剩 24 行，320:24 超出
480×48 网格能接受的范围，**两侧都拒绝**——对照因此"成败判断一致"通过，但那一档根本没
跑到融合。改用 320×64（core 正好 32，10:1）才进得去。

> 这是"成败判断一致"这类断言的固有弱点：**两边同时失败也算一致。** 所以每组用例都要有
> 一个"它真的跑到了"的计数守卫，本文件用的是 `outputs.size() == 6`。

### 产品级分派：扫的是配置空间，钉的是**拒绝**

分派层不算像素，它决定走哪条链、用什么参数，以及——同样重要——哪些组合必须**明确拒绝**。
产品的若干条路由由版本锁定的 DJI Host 实现，那些 Host 已按 P0 迁出产品库；分派对它们返回
`unsupported`，而不是静默改走精度不同的实现。这是整层最重要的性质：**一次配置落到没有实现
的组合上必须报错，而不是给出一幅"看起来对"的图。**

对照因此扫配置空间：拼接类型（含越界值）× 五个产品版本 × 高精度 × 并行 × 补偿 × 三个
低级开关 = 1280 组，逐一比较接受/拒绝；走通的 508 组再逐字节比较输出、解析类型、设备类型
与 NNColor 标记。772 组被拒绝。

高精度那条链还没迁，分派按**接口**注入它（`HighPrecisionStitcher`），而不是反过来依赖它的
具体类型——那会把一条尚未迁移的链拖进这个文件的依赖里。

#### 又一个"0 处失败先疑覆盖"

反向验证五条，第三条（把 `nnColorSelected` 里的 DEVICE_TYPE 4 判据去掉）第一轮 0 处失败。
查因：NNColor 只在「dynamic + 补偿 + DEVICE_TYPE 4 + 低级颜色调整」同时成立时选中，而 seam
入口对 dynamic+补偿一律拒绝——**只有便捷入口能走到它**；而便捷入口那组当时只扫了 10.2.0
一个版本，三个条件里唯一能被证伪的那条（设备类型是 4）没有反例。

补上 53.0.0 与 10.1.0 两个版本之后，同一条变异 **8 处失败**：补偿 + 颜色调整在 type 2/3 上
必须拒绝（产品要走传统补偿器的 useLSC/color-adjust 路由，只有 Host 有），放宽判据会让它
错误地走通。

> 规律已经很清楚：**一个条件有 N 个子句，用例里就得有 N 组各自证伪一个子句的反例。**
> 只扫"全部成立"的那一组，等于只测了 `true && true && true`。

另外四条：seam 入口改用整图的类型映射 20 处、`coarsestScale` 不再按设备类型强制 9 处、
equalWeights 改成 novelLinear 20 处、simple 路径不转达补偿开关 20 处（失败行数受打印上限
截断）。

### `stitcher.cpp` 的进度

### ViewHold 的构造：五个入口里四个是转发壳

旧实现有五个 `makeViewHold` 系入口，分别吃 DNG 元数据、视频元数据、视频元数据 + 切片
时序……差别全在"从哪儿把这几个值取出来"，真正的计算只有两行：

```
panoramaToImu = normalize(cameraImuExtrinsic × extrinsicQuaternion(pitch, yaw, roll))
reverseScan   = sensorDirection < 0
```

迁过来的版本只收**已经取出来的**值：容器解析留在调用方，配方不认识 DNG 也不认识 MP4。
五个入口因此收成两对（逐行 / 切片中心，各有"从标定算"和"直接给 panoramaToImu"两种）。

顺带补上两个此前漏掉的数值件：`quaternionFromRotationMatrix`（四条分支按迹与对角元挑，
比较顺序逐字保留）与 `djiExtrinsicQuaternion`。两者的收尾都用 `normalizedForDjiViewHold`
而不是 Core 的 `normalized()`——这条在 ViewHold 迁移时就记过，这次是同一条的下游。

#### 对照抓到一个真 bug

第一版 `buildViewHold` 里，`panoramaToImuFromCalibration` 归一化了一次，`assemble` 又
归一化了一次。**归一化不是幂等的**：`x * (1/|q|)` 里的 `|q|` 第二次算出来未必恰好是 1.0。
120 组里有 3 组在末位上与旧实现分叉，逐位对照立刻报了出来。

修法是让 `assemble` 原样存，由"直接给 panoramaToImu"的那两个入口自己归一化一次——对应
旧实现的同一处。把这个 bug 重新塞回去当第五条变异，对照稳定报 3 处失败。

> 值得记的是：这个 bug 用"看起来对不对"是发现不了的——差异在双精度的最后一两位。
> 逐位对照的价值正在这里，而它要求新实现**不多做也不少做**一步归一化。

另外四条变异：乘法顺序反过来 20 处、扫描方向改用 `<= 0` 20 处、矩阵→四元数的第二条分支
判据改用 `>=` 20 处、收尾改用 Core 的 `normalized()` 20 处。欧拉角特意扫到 180° 附近，
让四条分支都命中（对照里有一条守卫直接统计命中了几条，结果是 4/4）。

### `stitcher.cpp` 迁移完成

3925 行里的每一族都已迁出并逐位对照：三条混合权重曲线、DJI slerp/归一化/求逆/矩阵转换、
ViewHold 采样表与两条重采样、ViewHold 的构造、全景 remap 表与两条 warp、8/16 位线性融合、
warp 后融合与标量增益、曝光增益场的整条链、simple/flow/AI 三条拼接编排、seam 带的截取与
回填、产品配置解析与 seam 几何、以及顶层的产品级分派。

唯一没有迁的是**高精度那条链**——它是独立子系统（`high_precision_pipeline.cpp`），分派按
接口注入它。按三步迁移规则，`stitcher.cpp` 的退休仍然留到 P5。

## 解码调度：这一层的价值几乎全在「拒绝」上

`osv_frame_scheduler.cpp` → `modules/Runtime/decode_scheduler`。它没有像素，只有决策：
哪些帧对应该出现、以什么顺序出现、哪些输入组合必须让实例永久失败。

与已有的 `frame_joiner.hpp` 是**两件事**，不要合并：`FrameJoiner` 只看解码输出，按时间
容差把各路凑成一帧；调度器先记录 demux 往每路送了哪些 PTS，再用那份登记决定应该出现
哪些帧对。差别不是「更严格一点」——只看输出的话，一路少解出一帧时另一路的后续帧会顺势
和更晚的帧配上，结果是整段视频从某一帧起两眼错开一帧，**画面仍然合理，接缝却全程偏**。

迁过来时顺手从双路推广到 N 路（`FrameJoiner` 的注释里已经定了这个方向：领域可表示 N 路，
具体配方限定 N）。对照用 N=2 与旧实现逐步比较同一串操作序列的成败与输出顺序。

### 两条惰性变异，两种不同的原因

**int128 的交叉相乘**：第一版加了「大时间戳」用例（微秒 timescale、1e7 秒量级），乘积确实
越过了 int64——但换成 int64 跑对照是 **0 处失败**。原因是两个值挨得近、**同向回绕**，相对
顺序反而保住了。真正会出错的是两个乘积分别落在回绕边界两侧，于是补了专门的一对
（9'223'372'036'000 与 9'223'372'037'000，微秒 timescale 下约 106.7 天，是设备 uptime
派生的 PTS 会走到的量级）。补完之后同一条变异 **14 处失败**。

> 「乘积越过 int64」不等于「顺序会错」。写溢出用例时要算的是**两个乘积是否落在回绕边界
> 两侧**，不是单个乘积是否越界。

**finish 里「还有没配上对的解码输出」那条检查**：删掉跑对照也是 0 处失败，但这次是
**不可达**，不是不承重。推一遍不变量就能确定：`decoded ⊆ submitted`，每个 submitted 都进
`unpairedSubmitted`，而前两条检查已经确认它和 `expectedPairs` 都空，于是每个 submitted 都
配成过对并被取走，取走会从每一路擦掉对应的 `decoded` 条目。两边都照样保留它，并把推导
写进代码——免得下次有人看到 0 处失败就去删。

另外三条变异都生效：`popReady` 改成扫描找第一个到齐的（跳过没到齐的最早一对）20 处、
登记时不查严格递增 4 处、不校验解码输出是否登记过 4 处。

对照里十一种失败模式逐一列举并统计触发数，另有「正常路径一共输出了十五对」的计数守卫——
**这个组件的对照最容易退化成「两边都拒绝所以一致」**，必须证明也有真的走通的路径。

## 一处已迁代码里的静默分叉：`rotate()`

查 `math.cpp` 还剩什么时发现的：旧实现的 `rotate(q, v)` 与 Core 的 `Quaternion::rotate()`
**不是一回事**，差两处——旧的**先归一化**，且对角线写作 `1 - 2yy - 2zz` 而 Core 写作
`1 - 2(yy + zz)`（非对角线的 `2a ± 2b` 与 `2(a ± b)` 逐位相同，乘 2 是精确的，只有对角线
这条不是）。

而 `view_hold.cpp` 与 `eis.cpp` 这两个**已经迁完并通过逐位对照**的文件，用的都是 Core 那条。

实测 20 万组随机四元数：先归一化之后仍有 **74%** 的旋转结果逐位不同；不归一化时最大绝对差
达到 4.9。

### 但对照测不出来——而这次不是夹具的问题

把两处换回 Core 的 `rotate()` 跑整套，**165/165 照样全过**。按"先疑夹具"的次序查下去，
这次结论是第三种：**差异在下游被量化吃掉了**。ViewHold 把旋转后的射线换成 float 源坐标，
12 万组随机姿态/射线在 1024×512、4096×2048、15360×7680 三档上一个 float 都不差。

处理方式沿用 `inverseForDjiViewHold` 那条先例：**照搬旧实现**，并把"不可观测"连同测量数据
一起写进注释。理由是同一条——差异是否浮出来取决于输入，而"这批输入上没差"证不了"所有输入
上都没差"；这里的成本与旧实现相同（它同样逐像素建一次矩阵）。

同时补上**直接**的逐位对照：`rotateDjiCompatible` 与 `rotationMatrixDjiCompatible` 各自与
旧实现对照，并加一条非空性守卫——**过半的组里 Core 的 `rotate()` 必须给出不同结果**，
否则这组对照证明不了"选对了实现"。三条变异都生效：不先归一化 20 处、对角线合成
`1 - 2(yy + zz)` 20 处、矩阵转置 20 处。

> 这条值得单记：**逐位对照通过，不等于新代码调用的是对的那个函数。** 当下游存在量化时，
> 两个不同的实现可以长期都"通过"。发现它靠的不是测试，是清点旧文件剩余符号时逐个问
> "新树里对应的是哪个"。

### 同一类问题的第二例：`normalized()`，而且这次不是末位差异

顺着上一条做符号对应审计，第一批就撞到第二例：`plugins/cameras/dji` 有 5 处用 Core 的
`Quaternion::normalized()`，而旧实现那里是 DJI 版。两者差**两处**：

* 算式：`x * (1.0 / length)`（两次舍入）对 `x / magnitude`（一次）。20 万组实测约 **62%**
  逐位不同。
* **退化时的结果完全不同**：长度落在 0 与 1e-15 之间时，旧实现返回单位四元数；Core 只在
  长度**恰为零**时回落，长度是 1e-16 时它照除不误，得到绕 X 轴 180° 的旋转。畸形元数据上
  这不是末位差异，是朝向反了。

#### 夹具用了"漂亮的值"，于是三年都测不出来

`migration_video_metadata` **确实**逐位比较了 `camera_extrinsic`，两条解析路径也**都被
覆盖**（把归一化整个去掉，测试立刻失败）。它测不出来的原因只有一个：夹具的四元数是
`(0.5, 0.5, 0.5, 0.5)`——平方和正好是 1，`x * (1/1.0)` 与 `x / 1.0` 得到同一个数。

把它换成 `(0.8, 0.5, 0.25, 0.125)` **也不行**——尾数都是 2 的幂，照样恒等。换成
`(0.1234, 0.5678, 0.9012, 0.3456)` 之后，分歧当场暴露：**4 处 mismatch**。

> **浮点对照的夹具不能用漂亮的值。** 0.5、0.25、单位长度、2 的幂——这些取值会让不同的
> 运算顺序算出同一个数，于是对照"通过"，而实现其实是两回事。挑值时要先算一遍：这组输入
> 能不能让两种写法分开。

修法是在 `plugins/cameras/dji` 里加一份 `normalizedDjiCompatible`。它与 studio1211 的
`normalizedForDjiViewHold` 是两份等价实现，**没有合并**——配方不依赖相机插件、相机插件也
不依赖配方，合并就得把这段厂商舍入习惯抬进 Core，而 Core 是中立的。两处注释互相指名，
写明改一份就要改另一份。

解析路径上扫不到退化分支（那组标定只有一个取值），所以另加了一遍**直接对照函数本身**的
扫描，含长度为零、1e-16、1e-20 与 Inf/NaN 的输入，并配非空性守卫：Core 那条必须在其中
至少三组上给出不同结果，退化输入至少要扫到五组。四条变异全部生效——退化阈值改成 `== 0`、
改成一次除法、退化时返回零四元数、去掉非有限值检查（**只有 Inf 能区分最后这条**：NaN 走
`!(NaN > 1e-15)`，没有 isfinite 也一样回落）。

### 第三例，以及把它交给门禁

把审计做完，第三例在 `panorama_remap.cpp:625`——`buildPanoramaRemap` 里应用 ViewHold 的那
一处，同样是 `.rotate()`。remap 的对照**同样抓不住**（`RemapPoint` 存 float，量化把差异吃
掉了），换回去跑 44544 个点照样"逐位相同"。

到这里可以下判断了：**这一类错误靠测试挡不住。** 两个函数同名、同签名、语义相近，换过去
不报错，而下游的量化让多数对照照样通过。已经出了三处 `.rotate()` 和五处 `.normalized()`，
不会是最后一次。

所以加了一条门禁 `no-core-quaternion`：复刻 DJI 数值行为的两棵树
（`plugins/recipes/studio1211`、`plugins/cameras/dji`）里不得直接调用 Core 的
`.normalized()` / `.rotate()` / `.toMatrix()`，必须走显式命名的入口
（`rotateDjiCompatible` / `normalizedDjiCompatible` / `normalizedForDjiViewHold`）。
`.norm()` 与 `.conjugate()` 不在禁用之列——实测它们与旧实现逐位相同。

规则本身也验过：把三处修复分别放回去，门禁都当场 FAIL 并指出行号。

> **测不出来的等价性，要用结构约束来保证。** 逐位对照能证明"这个函数算对了"，证明不了
> "调用方选对了函数"；后者是命名与可见性的问题，归门禁管。

## 传统补偿的一帧编排：夹具连改三处才把五条变异都逼活

`compensation_images.cpp` 的普通路径又是一个纯编排：直方图采集 → 归约 → 边界 → 灰度 →
块可信度 → 颜色统计 → 求解，每一步都已逐位对照过。迁过来时有两处**类型转接**，都不是
自由发挥，而是新旧分层不同的必然结果：

1. `collectHistogramStatistics()` 连比较图一起返回，归约只吃向量部分；比较图接着要给颜色
   统计当掩码，所以它单独留着。
2. 颜色统计的像素核不认识"块可信度"——那是分析，由 `trustedColorBlocks()` 从灰度统计的
   metadata 推出来再传进去。这条分层在 host provider 的头文件里早就写明了。

### 三处夹具缺陷，每一处都有明确的数值理由

反向验证第一轮五条里有两条惰性，查下来都是夹具，而且都能算出来：

| 夹具问题 | 数值理由 | 修法 |
| --- | --- | --- |
| 构造用例八组里七组被拒 | `extent = (W×0.038 / H) × 4 > 1` 要求 **H < W×0.152**——这些是又宽又扁的 DSP 统计条带，不是整幅全景 | 改用 1920×240 这类条带尺寸 |
| ceil 与 round 分不开 | 选的宽高比 `H×1920/W` **全是整数**（240 或 288） | 加 1100×160（→279.27）等除不尽的组 |
| 块可信度恒为真测不出 | 颜色统计里 `acceptWithoutMask = blockTrusted && overlap > 0.95`，而夹具上下各留 22% 无效带，重叠只有 0.56，后半个条件恒假 | 覆盖带放宽到 0.99/0.01，重叠 ≈0.98 |

第三条尤其值得记：**一个条件是 `A && B`，B 恒假时 A 怎么改都测不出来。** 查的时候要顺着
表达式往回找哪个子句把整条短路了，而不是盯着 A 反复加用例。

另外顺手撞到一处新旧分层差异：`ImageDescriptor::hasAlpha` 是**独立字段**，
`channels == rgba` 不蕴含它（rgba 加 hasAlpha=false 表示第四通道是填充）。直方图采集读的是
这个字段，而我此前写的融合代码判的是 `channels`。两种问法并存，夹具没设 `hasAlpha` 就被
拒了。暂按各自约定保留，记在这里备查。

五条变异最终全部生效：DSP 高度改四舍五入 2 处、extent 分母不看覆盖高度 3 处、块可信度恒为
真 20 处、灰度统计的上一帧均值传空 4 处、结果回填入参 state 6 处。

## 全局旋转的判据：四份定义、三份行列式、两种默认值

`gpu_stage_validation.cpp` 在旧实现里是三个后端**共享**的校验。迁过来时它被拆散了：
`GlobalRotation3` 在 contracts 之外还有 host / Metal / GLES / 配方**四份**定义，行列式检查
有三份实现，而默认值是两种——host 与配方默认单位阵，Metal 与 GLES 默认**全零**。

全零是退化的，校验会拒。也就是说：默认构造出来的东西在两个后端上合法、在另两个上非法，
而这个差异不会在编译期暴露。

收进 `modules/Contracts/global_rotation`：一份类型、一份判据、一个默认值（单位阵，与旧实现
一致）。判据单独导出为 `finiteNonDegenerateRotation()`，因为有的调用方自己管尺寸、只需要
这一半——让它们各写一遍行列式，正是三份拷贝的来路。

### 合并当场炸出一个依赖了错误默认值的测试

改完跑整套，1/167 失败，而且**两次批量跑都失败、单跑通过**。按"单跑通过就是偶发"处理的话
就漏了——实际是我改坏的：批量跑时测试序号因为新增了一个测试而移位，第一次重跑跑到了别的
测试上。

真正的失败是 `sdk.migration_metal_global_rotation` 的「全零矩阵（退化）被拒绝」。测试写的是
`GlobalRotation3{}`，**依赖的正是 Metal 那个全零默认值**；换成单位阵之后 `{}` 成了合法矩阵，
断言当然不成立。GLES 那份测试里有一模一样的写法，不修的话会在板子上失败。

修法是把零显式写出来——测试的意图是"退化矩阵被拒"，那就不该靠默认值来表达它：

```cpp
kernels::GlobalRotation3{{0, 0, 0, 0, 0, 0, 0, 0, 0}}
```

> 两条教训。一是**`--rerun-failed` 的序号在测试集变动后会指向别的用例**，重跑前要先确认
> 失败的是哪个名字。二是**断言不要依赖默认值**：默认值是可以改的，而"全零"是这条断言的
> 实质内容，写出来才不会随默认值漂走。

另外补了一条判据本身的迁移对照：11 种矩阵 × 7 组尺寸，逐一比较接受/拒绝**以及就地补全后的
输出尺寸**——旧实现在拒绝之前就把 0 填成了输入尺寸，新实现必须在同一时机做同样的事，否则
调用方在错误路径上拿到的尺寸不同。接受 12 组、拒绝 65 组，另有"补全后的宽度出现过不止一种"
的非空性守卫。

## P3 的负面路径门禁被会话编排挡着——所以先动 `oq101_main10_stitcher.cpp`

按门禁而不是按文件大小排优先级，才发现 P3 出口门那三条
（`--deny-host-transfer`、`--disable rga`、无 DMA-BUF）**根本还做不了**：
`apps/cli` 整个跑在旧库上（`#include "panostitchkit/oq101_main10_stitcher.hpp"`，
`target_link_libraries(... PanoStitchKit::panostitchkit)`）。新架构的策略层
（`ExecutionPolicy::allowHostTransfer` 已经在 `plan_compiler.hpp` 里）根本没接到导出路径上。

所以 `oq101_main10_stitcher.cpp` 不是"一个可以先跳过的大文件"，它在关键路径上。

### 落点定了：几何解析进配方，会话编排进应用层

Kit 的形状很清楚——`Context::prepare(asset, composition, graph)` → `PreparedComposition`
→ `PanoramaSession`，`ProviderRegistry` 从外部传入。所以：

* **几何解析**（选项 × 素材事实 → 十四个固定尺寸 + 一串咬合的拒绝条件）属于配方，这次迁了；
* **会话状态机**与三条 `processFrame` 属于应用层组合，它们要改写成 `Context` + `Session`，
  那是下一步。

元数据仍然由调用方先取出来（`Oq101MetadataFacts`），配方不认识 MP4——与 ViewHold 构造那次
立的规矩一致。

### oracle 够不到值，就把缺口写明

旧的 `resolveInitialization` 在匿名命名空间里。用公开的 `initialize()` 当 oracle 可行——它
**先**解析配置、**后**加载资源，给一个不存在的资源根时，配置被拒会直接返回配置的错误，配置
通过则消息带「解析 DJI 算法资源失败」前缀。

但这条判别只能比**接受/拒绝**，比不了解析出来的十四个尺寸：要走到 `configuration()` 得先备齐
完整的 IMU 与时序元数据（实测卡在「缺少有效 frame0 方向锚」），那是另一份夹具的工作量。

派生尺寸因此改用**咬合性质**钉：中间圆柱固定 3840×2160、网格固定 240×120、输出严格 2:1、
seam 带在半幅里居中、光流宽度由 seam 几何整除得到、seam 宽跟着单眼输入宽。底下的
`calculateSeamGeometry()` 已有 38880 组逐位对照，剩下的只是把它们粘起来的几条算术。
**这是一个已知的、写在测试头部的缺口，不是"测过了"。**

### 三条惰性变异，三种不同的缺口

| 变异 | 查因 | 修法 |
| --- | --- | --- |
| seam 宽跟着输出视口 | 丢掉数值 oracle 后，剩下的咬合性质在这条变异下**恒成立** | 加一条直接编码「seam 跟着单眼输入宽」的断言 |
| 只给一项输出尺寸不再拒绝 | 扫描里只有 `{宽, 0}`，会被后面的 2:1 检查兜住 | 补 `{0, 高}`——它会走进补默认值的分支，补完恰好 2:1 从而被错误接受 |
| 高精度宽度限制去掉 | hp=true 的组里能走到那一步的**全是**允许的宽度（3840/6000/7680） | 补 2000 的眼，默认出 4000 宽，正好不在白名单 |

> 第二条值得单记：**一个检查被后面的检查"顺带"覆盖，不等于它没用。** 要找的是那条只有它
> 能拦住的输入——这里是 `{0, 高}`，补默认值之后反而变得合法。

补完三处夹具，五条变异全部生效（20 / 20 / 6 / 20 / 20）。接受 134 组、拒绝 1846 组。

### 策略层先补上 `--disable`：门禁的实质在这里，不在 CLI 的参数解析

P3 出口门那条 `pano-cli export --disable rga ...`「走合法替代路径，输出语义不变」，实质是
**策略层能不能表达"禁用某个 provider"并说明被排除的候选为什么被排除**。CLI 的参数解析只是
把它接出来。

`ExecutionPolicy` 原来只有 `preferredDevice`（偏好，只排序）和 `allowHostTransfer`（已接到
interop 协商上，且会把协商方给的理由记进诊断）。补上 `disabledProviders`：

* 禁用是**硬过滤**，不是"不偏好"；
* 被禁的候选一律排除，并在 `ExcludedCandidate` 里写明"是被显式禁用的"——否则调用方只看到
  少了一条路，分不清是自己禁的还是本来就没有；
* 禁用**不放宽任何硬约束**：剩下的候选仍要各自合法，全被禁时编译失败。

顺手修掉一处**会给出错误诊断**的地方：候选全被禁用时，原来的消息是「所有候选都不满足加速
要求」。这两种失败对调用方是完全不同的下一步，所以分开记两种排除计数，给出三条不同的诊断：
全被禁、剩余的不满足加速（另有被禁的）、都不满足加速。

契约测试钉了四件事：禁用后**仍然编译得出计划**（换了一条合法的路，输出描述不变）、被排除的
候选带理由出现在诊断里、全禁时的诊断说对了是哪一种、以及严格加速 + 禁用加速实现时诊断
**不能**说成"都被禁用了"。三条变异全部生效。

### 配方产出 stage 图：策略要有作用对象，先得有"实现由编译器选"这件事

`--disable` 能表达之后，下一个缺口是**没有东西可以给它禁**：OQ101 这条链在旧实现里是写死
的三段 GPU 调用，编译器无从选择。所以补上 `buildOq101StageGraph()`——配方声明「我需要什么
能力、每一步产出什么图像」，**不声明用哪个 provider、哪块设备**。

这条分界是整套架构的支点：策略（偏好、禁用、拒绝主机搬运）只有在"实现由编译器选"的前提下
才谈得上。

一帧里有四个逻辑步骤，但**只有三个图像 stage**：rolling 网格与 EIS 矩阵那一步不产图像，
它算的是后面三步要用的参数，v1 的线性链里不出现它。

两处声明值得单说：

* **AI 那步要的是 `inferenceProviding`，不是 `imageProcessing`。** 写成后者会让只有 NPU 的
  设备被错误排除、也会让没有推理能力的 GPU 被错误选中——两种错法都不会在编译期暴露。
* **输出面必须显式标 `Transfer::linear`。** 混合与补偿是否在线性域进行不能靠约定俗成；
  `unspecified` 会让下游无从判断。

尺寸全部来自 `resolveOq101Configuration()` 的产物，**不在这里二次推导**——同一组咬合约束留
两个实现，迟早分叉。契约测试专门钉了这条：换一份配置，图里的尺寸必须跟着变。

五条变异全部生效（能力写错、输出尺寸用错、不标线性光、尺寸写死、零配置不拒）。

#### 写完 stage 图，立刻发现自己引了一个缺陷

图里给 AI 那步声明了 `capabilities::inferenceProviding`。接着去看注册表怎么填，才发现：
**这项能力在 Contracts 里有标识，却没有协议类、也没有 `ProtocolTraits` 特化**——也就是说
谁也注册不了它，那个 stage 会永久不可满足。

不能退回用 `imageProcessing`（上一段刚论证过那是错的，还配了变异）。正确做法是把协议补上：

```cpp
class InferenceProviding {
    virtual bool supports(const InferenceRequest&) const = 0;
    virtual Result<Completion> submit(const InferenceRequest&,
                                      const ImageSurface&, WritableLease) = 0;
};
```

两处设计约束写进了注释：

* **模型由标识指定，不由文件路径指定。** 同一个模型在不同后端上是不同的文件
  （.mlmodelc / .mnn / .rknn），让调用方传路径就等于让它替 provider 选后端。
* **`supports()` 要如实拒绝**，不要返回 true 然后在 `submit` 里退化成另一种精度——那正是
  「绝不降级后报告成功」这条在推理这一层的落法。

注册表的契约测试补了一条：同一台设备上注册图像处理与推理**不算重复**（能力不同），只有
NPU 的设备取不出图像处理，两个能力标识必须是分开的两个。把 `ProtocolTraits<InferenceProviding>`
映射回 `imageProcessing` 跑对照，当场失败。

> 这条值得记：**做下一步时才发现上一步引了缺陷，这是正常的，不是返工。** 如果停在"stage 图
> 写完了、测试通过了"，这个缺陷会一直到有人真去注册 NPU provider 时才暴露。

#### 同一类缺口，第二处：配方 kernel 不是"固定功能 2D"

补完推理协议，接着去看 `ImageProcessing` 该怎么适配，又撞上一处**我自己引的不匹配**：

`ImageProcessing` 的操作集只有 `resize / crop / copy / rotate`，而且它 `supports()` 的注释
就写着「全景投影、任意光流 warp 和融合不属于固定功能 2D 硬件，实现方应当如实拒绝」。
PanoRect 与 Cylinder 正是被那句话排除在外的那些——声明成 `imageProcessing`，**诚实的实现
会拒绝它，不诚实的实现会拿一个"差不多"的操作顶上**。

`computeProviding` 在 Contracts 里同样只有标识、没有协议。补上 `ComputeProviding`：

```cpp
struct ComputeRequest { std::string kernel; std::size_t inputCount; ImageDescriptor output; };
class ComputeProviding {
    virtual bool supports(const ComputeRequest&) const = 0;
    virtual Result<Completion> submit(const ComputeRequest&,
                                      std::span<const ImageSurface> inputs,
                                      WritableLease output) = 0;
};
```

一处设计取舍写进了注释：**输入面只声明数量，不逐个列出。** PanoRect 要两眼，Cylinder 还要
seam 与逐列补偿；逐个列进请求会让这个结构随 kernel 不断增长，所以由 provider 对着 kernel
名字校验。

于是 OQ101 的图是**三种能力**：投影与圆柱走 `computeProviding`，AI 重叠走
`inferenceProviding`，都不是 `imageProcessing`。注册表契约随之扩到三者两两不等，并验了
「一台只跑 kernel、不做推理的 GPU」能被表达出来。三条变异全部生效。

> 两次撞上同一类缺口，说明它不是偶然：**Contracts 里声明了八项能力，其中三项只有标识没有
> 协议。** 标识先行本身没问题——它记录了设计意图；但"有标识"会被误当成"能用"，直到有人真去
> 注册时才发现。剩下的 `deviceResourceServices` 下次接到时一并核对。

#### 停在这里：kernel 参数怎么传，是一个需要先定的设计

协议补齐之后，下一步是给 host 写第一个真实的 `ComputeProviding` 适配。写到 `submit()` 就卡住了：
`ComputeRequest` 只有 kernel 名、输入数量与输出描述，而配方 kernel 还需要**网格、遮罩、圆柱
选项、全局旋转矩阵**。这些怎么进来有三种互斥走法，各有代价：

| 走法 | 代价 |
| --- | --- |
| `ComputeRequest` 带一段不透明字节（uniform block 的做法） | 类型不安全；网格与遮罩是大对象，塞进 span 是错的 |
| 大资源当**输入面**传，小标量走字节 span | 需要 `ImageSurface` 之外的缓冲抽象——网格是顶点缓冲，不是图像 |
| provider 持有"已准备好的 pipeline 对象"，参数逐帧设进去 | 有状态、且 submit 与 set 之间有竞态窗口 |

第二种最接近 GPU API 的实际形状，但它要求 Contracts 先有一个**非图像的缓冲面**类型，那是
比"补一个协议"更大的一步：它会出现在 `ImageSurface` 旁边，影响资源域、租约与 interop 的
每一处。

**所以这里不拍板。** 继续往下写会得到一个为了跑通而临时选定的形状，而这个形状随后很难改——
`ComputeProviding` 一旦有实现者，请求结构就成了事实契约。

记为待确认事项（见 §7），需要的输入是：非图像缓冲面是否进 Contracts、以及它与现有租约模型
的关系。在那之前，P3 的三条负面路径验收保持阻塞状态——**阻塞点已经从"CLI 没接新架构"下沉
到"执行协议缺一块"，这比之前清楚，但仍然是阻塞。**

#### 定了：第二种走法，代价是 Contracts 多一个缓冲面

上面三种走法我选第二种——**大资源当输入面传，小标量走字节 span**。理由不是它最方便，而是
`image.hpp` 的头注释里早就写下了这个判断：

> Buffer 不必能作为 render target，因此两者是不同类型

也就是说，"图像面之外还要有缓冲面"这件事在设计图像面的时候就已经被预见到了，只是当时没有
使用者所以没有落地。现在有了使用者。这不是为了跑通而临时选形状，是把一处早已写下的设计意图
补齐。

于是 `modules/Contracts/buffer.{hpp,cpp}` 落地：`BufferDescriptor`（`byteSize`、
`elementStride`、`valid()`、`elementCount()`、`describe()`）、`BufferSurface`、
`MappedBufferView`。`ComputeRequest` 随之改成 kernel 名 + 图像输入数 + **缓冲输入数** +
输出描述 + **参数字节数**，`submit()` 收 `span<const ImageSurface>`、
`span<const BufferSurface>`、`span<const std::byte>` 三路。网格与遮罩走缓冲，圆柱选项与
全局旋转矩阵走参数 span。

#### 真正的地基不是协议，是资源域

接着给 host 写第一个 `ComputeProviding`，写到读输入面又卡住——适配器要能读 `ImageSurface`，
而 `ResourceAccess` 与 `ResourceLease` 到这时**还没有任何实现**。八个月的契约演进里，资源
模型一直只有类型没有实现者。所以先写 `platforms/providers/host/` 的资源域：

* `HostResourcePool : ResourceOwner` —— 复用的判据是 **byteSize 与 rowStride 双精确匹配**；
  复用时 `++block.generation`，旧租约的 `matches()` 随之为假；`bytesFor()` / `rowStrideFor()`
  在代次不符时直接拒绝。声明的访问位里**没有 `renderTarget`**——host 内存不是渲染目标，
  这条不声明比声明了再在别处判断更诚实。
* `HostResourceAccess : ResourceAccess` —— 真实映射（不复制），`requireMappable()` 先查
  `hostMappable` 声明再查 `ready()`，`copyToHost` 连同域内复制一起计数。

六条变异，四条立刻被抓。两条惰性的，各暴露一个问题：

1. **"取字节时不校验代次"** —— 0 处失败。查下去是我自己的老陷阱：那次 `replace` **没有
   `assert`，静默地没改上**。补上断言重做 → 退出码 1，抓住。这条规则我已经写过一次，还是
   又犯了；所以它现在不只是记在文档里，而是每条变异脚本的第一行。
2. **"设备丢失后仍然回池"** —— 改对了，仍然惰性。原因是 `ResourceLease::State::~State()`
   里已经有 `if (owner && owner->alive()) owner->onLeaseReleased(descriptor);`——池子里那条
   分支是**被契约层完全遮蔽的死分支**。按"先疑夹具、再疑覆盖、最后才疑代码"的顺序走完，
   这次结论确实落在最后一档：**它就是死代码**。删掉，留注释指向 `contracts/src/resource.cpp`，
   并把测试改成钉住**契约层**的行为——顺带断言设备丢失后 `liveAllocationCount() == 1U`：
   那块仍记为在用，**它是被隔离了，不是被释放了**。把契约层的守卫改成 `if (owner)` → 退出码 1，
   现在这条不变量有人看着了。

#### 第一个真实的 `ComputeProviding`，和它挖出来的四个洞

`Studio1211HostCompute` 实现 `studio1211.pano_rect`：两眼 RGBA16Float 走图像面，
逐像素 remap 表走缓冲面，输出尺寸与 eye 选择走参数 span，落到
`renderPanoRectCpuRemapBgra8`。它放在**配方里而不是 host provider 里**——kernel
的名字与参数布局是配方的契约，host provider 提供的只是可移植算法，它不该知道有人
把它当 kernel 派发。依赖方向也只允许这一种。

写这一个类的过程中，**执行协议连着露了四个洞**，全部是"类型齐了但从来没有实现者"
的同一类问题。八个月里这些接口只被拒绝型替身实现过，所以没有一处被真的走通。

**一、三个协议的 `submit()` 收走写租约却只还一个 `Completion`。**
写租约被移进实现方之后，只有它能调用 `publish()`，而 publish 是**唯一**会剥掉
`deviceWrite` 的地方。只还 Completion 的话那份被剥权的描述符就无人可达：调用方既
拿不回资源，也无从知道它已经变成只读。改成返回 `Result<ResourceLease>`——
`ResourceLease::ready()` 本身就是 Completion，所以新返回值严格覆盖旧的。

**二、从写租约到可写字节没有任何通路。**
`mapWrite` 要一个 `ImageSurface`，而 `ImageSurface` 持有的是**只读**租约。补上
`mapOutput(const WritableLease&, const ImageDescriptor&)`：参数是写租约本身，它
不可复制、只能移动，所以调用方必须真的独占它。

**三、于是发现 `mapWrite` 本身就是那个洞。**
`ResourceLease` 可复制。只要写入口接受只读租约，「写权限不能同时属于两个人」这句话
就没有任何东西在执行——池的 `allocateImage` 正是直接造一个带 `deviceWrite` 的
`ResourceLease` 交出去的。所以不是加一条路，是**收成一条路**：删掉
`mapWrite` / `mapWriteBuffer`，池改成 `acquireImage` / `acquireBuffer` 返回写租约，
`copyToHost` 的目标也改成写租约。**所有写入只经由 `WritableLease`**，一条规则，
没有例外。

**四、写租约没有析构函数——不发布就永久泄漏。**
这条是前三条改完之后测试直接抓到的真 bug。只读租约靠
`ResourceLease::State::~State()` 回池，写租约压根没有回收逻辑；四个 `= default`
让一块申请了却没 publish 的内存永远留在 `inUse`。而被丢弃的写租约**不是边缘情况**
——submit 校验不过、参数不合法、编译中止，失败路径比成功路径多得多，我自己的新测试
里就有四处。补上析构与移动赋值，三处共用一条 `release()`；移动时必须把源的
`descriptor_` 也清掉，因为 `ResourceDescriptor` 是平凡结构，成员移动之后源里的值
原样还在，只看 `descriptor_.valid()` 会让被移出的对象再回收一次。

七条变异全部被抓，没有惰性的。其中两条专门盯着新补的不变量：「publish 不剥
deviceWrite」和「丢弃的写租约不回池」。

> 四个洞排成一条线，而且每一个都只在**写第一个真实实现**时才露头。这比"某处写错了"
> 更值得记：`supports()` / `submit()` / `ResourceAccess` / `WritableLease` 各自都有
> 测试，各自都过，但它们之间的**接缝**从来没有被任何一条路径穿过。契约测试证明不了
> 契约能用——只有实现者能。

顺带一处夹具外的教训：`Rgba16FloatSpan::rowStride` 的单位是**字节**，尽管 `data`
是 `uint16*`（`rowAt()` 里先转 `uint8*` 再加）。我按元素数换算了一次，16 宽的图给出
64 而不是 128，`validate()` 当场判成"行跨度不足"。适配器里现在显式调用
`span.validate()`，而不是相信自己的换算。

#### 第二个 kernel：`studio1211.cylinder`，和一个从未被定义过的公开函数

三张图（slave 原图、master 原图、AI seam）+ 两块网格缓冲（master / slave 的
texcoord 表）+ 一个参数块（输出尺寸、网格尺寸、四个行区间、stitchWidth、
effect texture height、增稳标志）。行区间是标量所以走参数块——把它们塞进缓冲头部
也能跑，但那样缓冲的元素数就不再等于网格点数，长度校验随之失去意义。

写到链接这一步炸了：**`renderEisCpuCylinderRgba16Float` 的两个公开重载从来没有过
定义。** `pano_rect.hpp` 里声明的参数是 `platforms::host::ImageSpan`，而
`pano_rect.cpp` 里定义的是内部的 `studio1211::View`——两者从不匹配，于是公开 API
一直是一对未定义符号。没被发现是因为**没人调用过**：`View` 声明在
`src/optical_flow_image.hpp` 里，外部根本命不了这个名，库内的调用者都直接用 View 版。

值得记的是**符号审计查不出这种情况**：我先写了一段脚本比对"头文件声明的名字"与
"库里定义的名字"，结果是空——名字在，签名不在。名字级的比对对这一类缺陷完全无效，
只有真的链接一次才会暴露。修法是让公开定义收 `ImageSpan`，内部转成 `View`。

七条变异，第一轮四条惰性。查下去三条是**覆盖缺口**、一条是**被下游遮蔽**：

* 「不校验网格元素数」—— 我根本没写过这个用例，只在 `supports()` 上试过数量。
* 「master / slave 网格接反」「两眼原图接反」—— 夹具里两张网格只差一个 0.1 的 u
  偏移，两眼只差亮度，而断言只有"输出非零"和"换参数后结果不同"。**这两条断言都
  说不出谁进了哪里。** 改夹具：slave 网格的 u 随 x 递减、master 递增，两眼亮度
  0.75 / 0.25，然后断言顶部比底部亮（顶走 slave）、顶部梯度递减、底部梯度递增。
  三条都有了判据之后，两条接反的变异立刻被抓。
* 「不校验 seam 是 BGRA8」—— 下游 `renderEisCpuCylinderRgba16Float` 也会拒。
  但按第 7 条规则「被后面的检查遮蔽不等于没用，去找只有它能拦的输入」查下去：
  下游收的是 `View`，**`sample` 与 `bitsPerSample` 在转换时就丢了，只剩
  ChannelOrder**。所以一张声明成 `unorm16/bgra` 的 seam 下游看不出问题，会被按
  8 位采样——读到的不是错误，是错位的像素。补上这个用例之后这条也被抓住了。

> 顺带一条操作教训：修 `pano_rect.cpp` 时我对 `host_compute.cpp` 执行了
> `git checkout`，把同一批里还没提交的 cylinder 实现一起还原掉了。`git checkout <file>`
> 作用在有未提交改动的文件上就是丢弃，没有确认。

#### 曾经记下来不改的那一处（已在下一节解决）

产品的 PanoRect 一次出**两张** MRT（upper=slave、lower=master），而
`StageRequirement` 只有一个 `output`。当前做法是 kernel 每次只出一张、由 `eye`
参数选，两张就提交两次。这不是理想形状——它让"一次光栅两次采样"的实现无法表达成
一次派发——但把不匹配放在参数里是显式的，而把一个双输出 stage 硬塞进单输出的
StageGraph 会让计划里的尺寸与实际产出对不上。记为 §7 的待确认事项。

#### 多输出：三次撞上同一堵墙之后

前面记了一条"一个 stage 两张 MRT，v1 表达不了，记下来但不改"。写 AI 推理那一步时
第三次撞上同一件事——模型一次跑出**两张**同尺寸的流场（正反两向）。到这里证据够了：

| 场合 | 拆成两次提交的代价 |
| --- | --- |
| PanoRect 的两张 MRT | 整个光栅循环跑两遍 |
| AI 光流的两张流场 | **模型跑两遍** |
| Cylinder | 只有一张，不受影响 |

两处都是**真实的翻倍**，不是难看。所以不再绕，改协议。

改法选了最小的那个：**只声明数量，不逐个列出描述符**——和输入面早就定下的规则一样，
理由也一样（逐个列会让请求结构随 kernel 不断增长）。已知的两个多输出 kernel 里几张
输出的描述符完全相同；真出现异构输出时再按那时的证据改。于是
`ComputeRequest::outputCount` / `InferenceRequest::outputCount` /
`StageRequirement::outputCount`，`submit()` 收 `std::span<WritableLease>`、还回
`std::vector<ResourceLease>`。

`ImageProcessing` **保持单输入单输出**。resize / crop / copy / rotate 各自就是一张进
一张出，给它加数量只会让每个实现都写一段"必须等于 1"。这处不对称是有意的。

直接收益：PanoRect 的 `eye` 参数删掉了。一次派发出两张，`dispatchCount` 也只加一——
它现在如实反映"光栅跑了几遍"。

七条变异，第一轮两条惰性，都不是"代码不承重"：

* **「指纹不含张数」** —— 被 `reservedBytes` 遮蔽了：总预算本来就进指纹，而一张 vs
  两张的预算不同。按第 7 条规则找只有它能拦的输入：**总张数相同、分布不同**的两份
  计划（stage1 出两张 vs stage2 出两张），`reservedBytes` 完全一致，但哪个 stage 要
  同时持有两张面决定了峰值出现在哪里——那是两份不同的计划。补上这组之后被抓。
* **「supports 不检查输出张数」** —— submit 里另有一条数量核对，所以提交路径上拦得住。
  但那条**太晚**：`supports()` 是计划编译阶段的判据，它说 yes 之后编译器会照着一张
  输出排好计划、分配好面，到提交才失败——正是 `media.hpp` 明写要避免的"返回 true
  然后在 submit 里失败"。补一个 `outputCount = 1` 的 supports 用例。

另外把 §7 的 0.6 项（单 stage 多输出）从待确认改成已定。

#### 第一个真实的 `InferenceProviding`，和一条我又写错的性质断言

`Studio1211HostInference` 跑 `studio1211.ai_overlap`：两条 960×96 的带进，两张
480×48 的流场出。模型是无运行时依赖的 CPU 复刻，权重编在
`src/ai_flow_model_data.inc` 里——所以这条路径不需要调用方给模型文件路径，
`InferenceRequest` 用**标识**而不是路径正是为了这一点。

流场用 `rg` + `float32` 的 `ImageDescriptor` 表达，不另起一个面类型：它在资源域、
租约、跨域协商上与图像没有任何区别，另起一套只会多一个交界处。但**行跨度的单位
不一样**——`FlowSpan::rowStride` 以 float 计，`MappedImageView::Plane::rowStride`
以字节计，`flow_field.hpp` 的抬头专门警告过混淆会让流场错位半行。

八条变异，第一轮三条惰性：

* **「两条带格式不同也放行」** —— 查实是**真冗余**。下游
  `runAiFlowModelFromViews` 比的就是同一个 `ChannelOrder` 字段
  （ai_flow.cpp:1471），语义完全一致，找不出任何只有适配器能拦的输入。
  按上一次那条死分支的同样处理：**删掉**，测试用例保留——它现在钉的是下游的契约。
  （与 cylinder 那条 seam 格式校验对照着看：那一条看起来也是重复，但下游收的是
  丢了 `sample` 的 `View`，所以有只它能拦的输入。同样"看起来重复"，结论相反，
  区别只在于**下游到底看得到什么**。）
* **「两张流场的顺序接反」** —— 我的断言是
  `(forward > 0) != (backward > 0)`。**这个式子在交换两个操作数之下恒等**，它
  检测不了自己声称要检测的那个交换。这是我第二次犯同一类错（上一次是用单位阵
  做操作数去断言"D 与 E 不对易"）。改成把每一张该是什么符号直接写死。
* **「行跨度当成字节数用」** —— 夹具的位移处处相同，于是读到别的行也是同样的值，
  错位完全不可观测。改夹具：位移**随 y 变号**（上半幅 +6、下半幅 −6），断言同一张
  流场的上下半幅符号相反。行位置进了断言之后这条立刻被抓。

> 两次"性质断言写成了对称式"说明它不是笔误。**断言一个顺序时，式子本身必须是
> 不对称的**——否则它对顺序无感，而它正是为顺序写的。

#### ~~一处记下来的粗粒度：graph 的 AI stage 比模型大~~ —— 已拆（2026-09-12）

原先的记录：`buildOq101StageGraph` 把「AI seam」声明成一个 `inferenceProviding`
stage、输出 seam 尺寸的 BGRA8。但真实的那一步是：降采样（compute）→ **模型**
（NPU）→ 融合 / 滤波 / warp / 合成（compute）。只有中间那段是推理。

**后果比"粒度不齐"更实在：那个 stage 没有探针可写。** 模型要的是 960×96 进、
480×48 的两张流场出，与"seam 尺寸 BGRA8 进出"对不上；给它编一个探针就是编一个
没有实现者的形状，编译当场失败。没有探针意味着编译期根本没问过候选能不能做这
一步——选中的实现可能一个模型都不认。

现在拆成四步，每步都有真实的形状与探针：

| stage | 能力 | 输入 → 输出 |
| --- | --- | --- |
| `ai.prepare` | compute | 2×seam BGRA8 → 2×960×96 RGBA8 |
| `ai.motion` | compute | 2×960×96 RGBA8 → 2×产品网格 RGBA8 |
| `ai.model` | **inference** | 2×960×96 RGBA8 → 2×480×48 rg/float32 |
| `ai.compose` | compute | 2×seam + 2×motion + 2×流场 → 1×seam BGRA8 |

motion 单独一步是因为它的**尺寸与模型输入不同**，而 `StageRequirement` 是一个
输出描述符加一个数量，表达不了"一步产出两种尺寸的四张图"（§7 的 0.6 就是那么定
的，这里是它第一次真的约束到形状）。

拆分本身由两条对照钉住，都是**逐位**比较：

* `recipe.studio1211.ai_flow_split` —— `estimateAiFlow` 与「降采样 + 推理 +
  后处理」三步的组合。便捷入口现在就是这三步的组合本身，所以两条路不会分叉。
* `recipe.studio1211.ai_stages` —— 四步**按计划**跑一遍（PlanCompiler 选实现、
  StageExecutor 依次派发、推理那一步走的是执行器新加的那条路），结果与直接调
  `stitchAiFlowSeams` 逐位相同。

顺带补了两个洞：

* **执行器只跑 compute 与固定功能 2D**，推理那一种能力从来没有被执行过。
* **绑定只拿得到"上一个 stage 的输出"**，第一次出现"隔一步"的接法就接不上：
  推理要的是降采样的输出（隔着 motion），合成要的是原始 seam（隔着三步）。
  现在交给绑定的是 `StageOutputs`，按 `StageID` 取。只给上一个的话，配方只能
  自己把看过的东西偷偷存下来，于是"这一步的输入是什么"就从绑定里消失了。

## 计划终于被执行了——以及它揭出的两个空洞

### `tryReceive()` 从来没有调用过任何 provider

`PanoramaSession::tryReceive()` 做的是：按计划里最后一个 stage 的描述分配一张
输出面、发布、提交、返回。**没有一个 provider 被调用过**，返回的那张面里是
未初始化的字节。计划编译得出来，但没有任何东西执行它。

所有的会话测试都过，因为它们断言的是状态机——accept / commit / drain 的顺序、
credit、终态不可复用。那些都是真的。**"结果里有没有东西"从来没有人问过。**

于是有了 `modules/Runtime/stage_executor.{hpp,cpp}`。职责分界：

> **运行时管"在哪儿、什么时候"，配方管"是什么"。**

运行时不知道 `studio1211.pano_rect` 需要一张 remap 表；配方不知道计划把这一步排到
了哪个 provider、预算还剩多少。中间靠两样东西接起来：计划里的**探针**（形状）与
配方提供的**绑定**（每帧的输入）。

### 空洞一：用能力+设备解析 provider，会执行计划里没写的那个

`PlannedStage::provider` 是编译期在诸多候选里选定的名字，而 `ProviderRegistry`
原本只有 `acquire<Protocol>(device)`——按能力+设备找，同一设备上注册了两个同能力
provider 时返回**先注册的那个**。执行的于是不是计划里写的实现，而且不会有任何
报错：诊断里写着 A，跑的是 B。补上 `acquireNamed`。

顺带：按名字找到了但能力对不上，是**另一种错误**（调用方拿错了协议，不是没注册），
错误码要分得开——否则说不清该查注册表还是查调用方。

### 空洞二：只按能力筛候选，会选中一个一个 kernel 都不认的实现

写执行测试时注册了两个 computeProviding：一个真实现，一个什么都不做的。
**计划编译选中了后者。** 因为 `PlanCompiler` 只按"注册了这项能力"筛候选，
从不问 `supports()`——而 `ComputeProviding::supports()` 的注释明写着
「不认识的名字要如实拒绝」。注册了能力 ≠ 能做这一步。

结构性的原因是编译器手里没有请求可问：`StageRequirement` 只说能力与输出描述，
不说 kernel 名与各路输入的数量。所以补一个**探针**：

* `StageRequirement::computeProbe / inferenceProbe`——配方声明这一步的形状；
* 探针里的 `output` / `outputCount` 由编译器按 stage 填，配方不写第二遍
  （写两遍就有两份可以分叉的事实）；
* 编译器在**加速判据之前**问候选，拒绝的记进 `ExcludedCandidate`，理由写明是
  "不承担这一步的请求"而不是"不满足加速要求"——对调用方是完全不同的下一步；
* 探针原样进 `PlannedStage`，执行器直接用它派发。

这顺带解决了一处刚写出来的重复：`StageBinding` 本来还有一个 `computeRequest()`，
执行器拿它去和计划核对。有了探针之后那是同一件事的第二份声明，删掉——**核对两份
事实一致，不如只留一份。**

### 九条变异，第一轮四条惰性，全是覆盖缺口

* **「漏绑的 stage 直接跳过」** —— 单 stage 的计划里跳过唯一那一步会落到
  "没有产出任何输出面"，run() 照样失败，所以断言区分不出"拒绝"和"跳过"。
  改用两级链：跳过第二级会让第一级的输出被当成最终结果返回，run() **成功**，
  而少跑了一整步。
* **「没有探针也照跑」** —— 拿一个空请求去问 `supports()` 也会被拒，于是
  "失败了"这条断言照样成立。改成断言**错误码**：没探针是 notReady，
  provider 拒绝是 unsupported，两者必须分得开。
* **「不核对返回的租约数」** —— 真实 provider 永远还对数量，这个缺陷只能由替身
  暴露。加一个接受请求但只还一张租约的假 provider。
* **「按名字解析时不校验能力」** —— 没有任何用例把同一个名字注册在别的能力下。
  补在 Platform 的目录测试里。

> 四条惰性，零条"代码不承重"。这一轮里每一条都指向**我没写的用例**，而不是
> 多余的检查。和前几轮（两条真冗余）对照着看：惰性变异的结论不是固定的，
> 必须每次都查到根因。

### 会话接上执行器：一条断言就能挡住整个回退

`PanoramaSession::tryReceive()` 现在真的跑计划。改完之后 `module.kit.session`
立刻红了——**它此前是在一张未初始化的面上通过的**。那不是回归，那是这个测试第一次
被要求证明结果里有东西。

补一条 `testUnboundSessionCannotProduceAFrame`：不绑定任何 stage 的会话不能交出
结果。没有这一条，退回"分配一张面就当结果"的行为不会被任何东西发现。

顺带把执行器扩到 `imageProcessing`（单进单出），并把 `ImageProcessing` 的替身从
"supports() 恒真"改成**真的看请求**——恒真的 supports 让探针形同虚设：编译器把
destination 填错、甚至根本不填，它都说能做。

七条变异，第一轮五条惰性，五条都是覆盖缺口。其中一条的结论值得记：

> **「固定功能 2D 也允许多输出」惰性**，因为后面那条"返回的租约数与计划不符"
> 把它全覆盖了（`ImageProcessing::submit` 只还一张，所以 outputCount≠1 必然对不上）。
> 找不出只有它能拦的输入。但结论**不是删掉**——而是**挪到编译期**：声明多张输出的
> 固定功能 2D stage 是一份**非法的图**，与谁来执行无关。挪过去之后两条都不冗余，
> 而且诊断指对了地方：原来那条会说"provider 少还了租约"，而错的是图。

### 预算只增不减：跑几帧就"用完"了

写有界预算的用例时发现 `HostAllocator::reserved_` 只增不减——每一帧的输出面即使
早已回池，仍然永久占着预算。长跑的会话里这不是边缘情况，是必然：跑够 N 帧就分配
不出东西了，而内存是空的。

`ResourceAllocator::reservedBytes()` 的注释写的是「**当前**占用」，所以这不是设计
如此，是漏了。改成按池里**在用**的字节算：`HostResourcePool::liveBytes()`。

> 这个缺陷此前不可能被发现：在有真实分配器之前，`reservedBytes()` 从来没有被任何
> 一条"分配—释放—再分配"的路径读过。

四条变异里另有一条惰性——「零字节分配被放行」。查实是真冗余：
`BufferDescriptor::valid()` 与 `ImageDescriptor::valid()` 已经拦住了，语义完全一致。
删掉分配器里那一层，用例改成钉住描述自己的校验。

## 我把 kernel 契约定成了 host 形状

准备写 Metal 的 `ComputeProviding` 时，第一件事是对照 `encodePanoRect` 的签名：

```
encodePanoRect(context, cache, mesh, masks, geometry, masterTexture, slaveTexture)
```

**网格 + 遮罩。** 而我定的 `studio1211.pano_rect` 收的是一张输出尺寸的
`PanoRectCpuRemapPoint` 数组——把网格展开成的逐像素表。那是一个**只有 host 能实现
的形状**：GPU 走顶点属性 + triangle strip，展开成逐像素表正是它要避免的事，8K 输出
时那张表约 0.8 GiB（`renderPanoRectCpuMeshBgra8` 的注释就写着这个数）。

> kernel 名是契约，**契约必须是所有后端都表达得了的形状**。定成 host 形状，第一个
> GPU 后端就只能如实拒绝它——而那时已经有实现者，请求结构已经成了事实契约。

这个错误能被发现，靠的不是审查，是**去写第二个后端**。第一个实现证明协议能跑通；
第二个实现才证明协议是协议，不是第一个实现的形状。

所以改了：四张图（两眼 + 两张遮罩）、两块网格 texcoord 缓冲、参数块里带网格行区间
与两个 sRGB 采样标志。host 侧换成 `renderPanoRectCpuMeshBgra8`——那个入口本来就
"不分配逐像素 remap"，所以 host 也顺带不再付那 0.8 GiB。

### 六条变异，第一轮四条惰性，四条都是断言看错了地方

* **「两张遮罩接反」** —— 遮罩进的是 **alpha**，不是 RGB
  （`renderPanoRectCpuMeshBgra8`：「mask alpha 取代原图 alpha，RGB 不预乘」）。
  我的断言只求和 R 通道，于是遮罩换不换位置它都不动。补一条 alpha 的和。
* **「两块网格接反」** —— 同一类：断言只比两张 MRT 的整体明暗，而那由两眼的
  level 决定，与网格无关。补横向梯度方向（master 网格 u 递增、slave 递减）。
* **「遮罩按整块 memcpy」** —— 主机池的行跨度**总是紧密排列**，所以映射出来的
  `rowStride` 永远等于 `width`，忽略行跨度与逐行拷贝逐字节相同。造带 padding 的
  映射只有一个办法：**分配一张更宽的面，而描述只说逻辑宽度**。`Plane` 把
  rowStride 与 width 分开列出来正是因为两者可以不等。补一条"同样内容、一张紧密
  一张带 padding，结果必须逐字节相同"。
* **「sRGB 采样标志被忽略」** —— 夹具从来只传默认值 1。补一个传 0 的用例。

## 第二个资源域：Metal

主机域证明了协议能跑通。**第二个域才证明它是协议。** 而且这一次的差别不是实现
细节——它正是"资源域"这个概念存在的理由：

| | 主机域 | Metal 域 |
| --- | --- | --- |
| 纹理可作渲染目标 | **否**（那一位不该点） | 是 |
| 纹理可 host 映射 | 是（真映射） | **否** |
| 缓冲可 host 映射 | 是 | 是（shared 的 `contents`） |
| 读纹理 | 直接映射 | 只能显式 `copyToHost` |

`MTLTexture` **没有** `contents`——即使 storageMode 是 shared，读它也只能
`getBytes:`，而那是一次拷贝。`interop.hpp` 早就写死了这种情况该怎么办：
「设备私有纹理允许不可映射，此时 mapRead 必须返回 unsupported，而不是内部悄悄做
一次 readback」。所以 `MetalResourceAccess::mapRead` 一律拒绝。这条注释此前只是
一句设计意图，现在有了第一个真的照它执行的实现。

也正因为图像与缓冲的映射是**分开声明**的，Metal 域才能表达"缓冲可映射而纹理不可"
——`interop.hpp` 在那两个方法上写的理由（"合并成一个方法就等于把这两件事绑成一个
bool"）在这里第一次兑现。

`copyToHost` 的目标在主机域，Metal 的 access 解析不了它，所以它持有一个主机侧的
`ResourceAccess`：**一次传输牵涉两个域，执行它的对象就得同时够得着两边。**

### 一个真缺陷：`AllocationID` 只在域内唯一

两个池都从 1 开始发号。`HostResourcePool::bytesFor` 查表时**只比 allocation 号，
不看域**——于是一个 Metal 域的 allocation 1 拿到主机池去查会命中主机池的 block 1，
代次也可能恰好相同（都是 1）。那不会报错，会读到完全无关的另一块内存。

只有一个域的时候这不可能发生，所以它一直不是问题。第二个域落地的**当天**它就成了
一个可以真的踩到的洞。两个池现在都先看域。

### 十条变异，第一轮五条惰性

四条是夹具或断言的问题，其中两条值得记：

* **「只按像素格式复用纹理（忽略尺寸）」** —— 检查"没有复用尺寸不同的空闲纹理"
  时手里**根本没有空闲纹理**：上一步刚把它复用掉了。恒真的断言。先把它放回空闲，
  确认 `freeBlockCount() == 1` 之后再试。
* **「copyToHost 不等就绪就读」** —— 夹具里的 Completion 全是默认构造（立即就绪），
  `wait()` 是空操作。用一个**失败**的 CompletionSource 来验：wait() 立刻返回错误，
  不用起线程，也不会挂住测试。

最后一条「copyToHost 不校验目标在 host 域」查实被主机池的域检查覆盖了。但结论不是
删掉——**只有它能保证"参数错了不先去等设备"**：它拦在 `wait()` 前面，去掉之后一个
参数本来就错的调用会先在 GPU 栅栏上阻塞，再发现目标压根不对。断言随之改成比**错误码**
（先查参数报 invalidArgument，先等设备报 deviceLost），顺序这才被钉住。

## 同一个 kernel 契约，两个后端

`Studio1211MetalCompute` 与 `Studio1211HostCompute` 实现**同一个** kernel 契约。
这句话是整个 provider 协议的验收标准：第一个实现证明协议能跑通，第二个实现——
而且是在另一个资源域上的第二个实现——才证明协议是协议。

契约为此改过一次（见上一节：逐像素 remap 表 → 网格 + 遮罩）。改完之后 Metal 侧
照着写下来没有再出现"host 能做而 GPU 做不了"的地方。

### 最有价值的一条断言：两边的 `supports()` 必须逐条一致

测试对着九个请求（正常、另一个 kernel、前缀相同的名字、少给输入、少给输出、
参数字节数不对、错的输出格式……）逐条比对两个实现的判断。

> 两边对同一个 kernel 名给出不同的 `supports()`，就等于**同一个契约有两种解释**：
> 计划编译按其中一种排好计划，执行时落到另一种上，而两处都"看起来对"。

这条断言本身有空转的风险——"两边一致"可以由"两边都恒真"或"两边都恒假"意外满足。
所以配了非空性守卫：这批用例里必须既有被接受的也有被拒绝的。

### 为写这个 adapter 顺带改的两处

* **`encodePanoRect` 渲染进缓存自己的纹理**，而 `ComputeProviding` 必须写进调用方
  给的写租约。拆出 `encodePanoRectInto`：老入口从缓存取好资源再委托给它，两条路
  走同一段编码逻辑，所以不会分叉。逐位对照测试立刻确认了行为没变。
* **顶点位置与索引不随请求传**。它们完全由 `meshWidth × meshHeight` 决定
  （`buildPanoRectCpuGrid`），占两个缓冲输入位是多余的——**能推导出来的东西不进
  契约**。adapter 自己按尺寸生成并缓存；`topologyUploadCount()` 把"尺寸没变就不
  重传"变成可断言的：每帧重传一次 8K 网格的顶点与索引是白付的带宽。

### 八条变异，第一轮三条惰性

* **「两块 UV 缓冲接反」** —— 又是"断言看错了地方"：唯一的内容断言是两张 MRT 的
  整体明暗，而那由两眼的 level 决定，与网格无关。补横向梯度方向。这与 host 侧
  那次是同一个错，说明**多输出 kernel 的测试要为每一路输入各配一个判据**，
  否则总有一路是自由的。
* **「资源校验不查空指针」** —— `PanoRectResources` 有十一个 `void*` 绑定点，
  adapter 全填了，所以那层校验没有用例。补一个：拿空结构去调 `encodePanoRectInto`，
  并断言诊断**点名了缺的那一样**——一句"有资源为空"会让人把十一个绑定点挨个试。
* **「允许主机域的输入混进来」** —— 被资源池的域检查覆盖了。但两者报的**错误码
  不同**：池报 `invalidArgument`（"池里没有这张纹理或代次过期"），那对一个跨域
  错误是误导，会让人去查生命周期；adapter 报 `incompatibleSurface`。断言改成比
  错误码之后这条就承重了。

## 第三个资源域：GLES，以及三种可映射性都真实存在

|  | host | Metal | GLES |
| --- | --- | --- | --- |
| 纹理可 host 映射 | 是 | 否 | 否 |
| 缓冲可 host 映射 | 是 | 是 | **否** |

`interop.hpp` 把图像与缓冲的可映射性**分开声明**，当时给的理由是"一个域可以让
缓冲可映射而纹理不可，反过来也成立"。三个域落地之后这张表把它坐实了：合并成一个
bool 的话，中间那一列没法表达。

GLES 这一列的原因很具体：GL 对象是句柄不是地址。纹理只能 `glReadPixels` /
`glTexSubImage2D`，而这个 provider 的入口表里**没有** `glMapBufferRange`，所以
缓冲也只能 `glBufferData`。四个映射入口全部如实拒绝。

两处实现细节值得写下来：

* **回读与上传都逐行做。** `glReadPixels` 只认一个连续的目标缓冲，而目标的行跨度
  可能带 padding；一次读满会把 padding 当成像素写进去，整幅错位。
* **BGRA8 的面在 GLES 里以 RGBA8 存储**（GL ES 没有 BGRA 内部格式），通道顺序由
  着色器与调用方负责。这条必须写在代码里，否则回读出来的 R 与 B 会静默互换。

### 十一条变异，惰性的那一条暴露了一个夹具问题——三处都有

「查表不看域」惰性。查下去不是代码不承重，是**夹具没有真的撞上**：两个用过一阵的
池里 `AllocationID` 恰好错开，于是"拒绝了别的域的描述符"由"本来就查不到"意外满足。

要撞得确定，必须用**全新的池**：新池的第一块必然是 allocation 1 / generation 1，
两边完全相同，只有域不同。改完之后 GLES、Metal、host 三个池的域检查**各自**被
变异验证过一遍。

> 这条也提醒了一件事：跨域的测试里，"两个 ID 恰好不同"是个很容易混进来的隐含前提。
> 断言之前先断言夹具——这里加了两条"两个池的第一块确实同号""代次也相同"。

## 遮罩的编码方式：又一处"参数块里的平行标志"

写 GLES 适配时撞上的第二处契约问题。`studio1211.pano_rect` 原先把遮罩定成
**R8 图像 + 参数块里两个 `maskSrgb` 标志**。GLES 做不到：

* GL ES 的核心里**没有单通道 sRGB 格式**（`GL_SR8_EXT` 是扩展）。
* 所以 R8 的遮罩只能在着色器里算 EOTF，而那与驱动的硬件 EOTF 舍入不同——
  数值会变。按 D-5，重构期间不能在结构变更里改数值。

Metal 侧同理：它有 `BGRA8Unorm_sRGB`，走硬件 EOTF；给它一张 R8 也只能自己算。

也就是说 R8 + 标志**只有 CPU 光栅器能忠实实现**——与上一次那个"每像素 remap 表"
是同一类错误，而且是同一个检验暴露的：**去写第二个后端**。

改法：遮罩是 **4 通道 unorm8**，编码方式写在 `ImageDescriptor::color.transfer`
（`sRgb` / `linear`）里，三个后端各自映射到原生格式：

| | 原生格式 |
| --- | --- |
| host | 读通道 0，`srgb_sampling` 取自 transfer |
| Metal | `BGRA8Unorm_sRGB` / `BGRA8Unorm` |
| GLES | `SRGB8_ALPHA8` / `RGBA8` |

参数块里那两个标志随之删掉——**同一件事的第二份声明，而两份可以分叉**。
`transfer` 为 `unspecified` 时两个后端都如实拒绝：1.2.11 的 PNG 回退路径就是
非 sRGB 的，猜错了整条过渡带的亮度都会偏。

### 五条变异，第一轮三条惰性——两条夹具、一条覆盖

* **「读遮罩的第 1 个通道而不是第 0 个」** —— 夹具四个通道装的是同一个码值
  （产品里确实如此），于是读错通道完全不可观测。改成只有通道 0 是遮罩值，
  其余刻意填别的。**照搬产品数据的夹具会让"读错位置"这一整类错误隐形。**
* **「Metal 池忽略 transfer，一律非 sRGB」** —— 比的是 master 那张遮罩，
  而它的覆盖值是 **255**。255 无论按 sRGB 还是按码值解码都是 1.0，拿它比
  "编码方式有没有生效"永远相等。只有中间调才区分得开：144 按 sRGB 解出约
  0.27，按码值是 0.565。改比 slave 那张。
* **「Metal 的遮罩判据与 host 不一致」** —— `supports()` 看不到输入面，所以
  两边 supports 逐条一致的那条测试覆盖不到它。遮罩的判据在 `submit()` 里，
  只能在 submit 上验——两个后端各补一条 `unspecified` 的用例。

## P4 开工：HighPrecision 是**另一个配方**，不是同一条链的开关

`plugins/recipes/studio1211-highprecision/` 建起来了，第一块是张量的打包与解包。

它**不链** `Pano::RecipeStudio1211`。P4 要证明的是「新增配方不需要修改导出主流程」
——真让它链上 ordinary 配方，那句话当场就不成立了。两者共用 Core / Contracts /
host provider，各有各的 kernel 与数值链。

### 三条会改变结果而不会报错的细节

1. **缩放系数先窄成 float 再参与运算。** 原生把 `2/255` 这个 double 交给 OpenCV
   的 8u→32f 转换，那一步把它窄成 float。判据很干净：窄化之后
   `fma(255, scale, -1)` **略大于 1**，而留在 double 里算 `255*(2.0/255.0)-1.0`
   正好是 1。契约测试就用这一条当判据。
2. **像素数 ≥ 8 走 fma，更小走分开的乘加。** 原生的 out-of-place SIMD 循环会把
   最后八个值重算一遍，所以没有标量余数分支；fma 不做中间舍入，与"先乘后加"
   差一个 ulp。
3. **解包是截断 + uint32 饱和 + 取低字节，不是 clamp 到 [0,255]。** 原生是
   FRINTZ / FCVTZU / XTN / XTN：`2.0` 解出来是 **126**（382 截断后取低字节），
   写成 clamp 会得到 255——而过曝的像素在真实数据里是有的。

逐位对照覆盖了这三条分叉：跨过 8 像素分界的两种尺寸、BGRA/RGBA 两种通道顺序、
以及**含越界值**的张量。

### 八条变异，一条惰性

「不拒绝非 8 倍数的像素数」——用例给的张量长度是 8 像素的，于是形状检查先拦住了
它，那条检查怎么改都测不出来。**张量长度要正好匹配那个非 8 倍数的平面**，
才轮得到它。

> 这是这一轮里第三次遇到同一个形状的问题：**想验 B，却给了一个连 A 都过不去的
> 输入**。B 前面还站着 A 的时候，夹具必须先让 A 通过。


### P4 第二块：两级下采样

产品的 PreProcess 是**两级**：`cv::pyrDown`（floor(W/2)×floor(H/2)、
BORDER_REFLECT_101、[1,4,6,4,1] 可分离核、一次整数舍入）再 INTER_AREA 到 768×96。
两级不能合成一级——直接 INTER_AREA 到底会得到不同的结果，而那不会报错。

三处细节各有判据，逐位对照都覆盖到了：

* **REFLECT_101 不重复边缘像素**（-1 映射到 1，不是 0）。夹具的边缘必须有强
  梯度——整幅平滑的图上这一条完全看不出来。
* **INTER_AREA 有两条路**：整数缩放比走整数累加（2×2 时还是 `(sum+2)>>2` 的
  定点写法），否则走权重表。
* **banker's rounding**（.5 向偶数），不是 `+0.5` 截断。

### 九条变异，三条惰性——两条是**证明过的等价变异**

这一轮值得记的是怎么把"惰性"分类。前面六条直接被抓；剩下三条：

* **「cell 不取 min，直接用 scale」** —— 写脚本扫遍 2 ≤ S < 400 的所有非整数
  缩放比：`source − begin` **零处**不等于 `scale`。原因是 `resizeArea` 强制
  target ≤ source，于是 begin 最大是 S − scale。这是**可证明的等价变异**。
  保留那个 min，因为它是 OpenCV 那份表的构造条件之一：哪天前提放松了它就承重。
* **「1e-3 阈值改成 0」** —— 脚本扫到了确实有别的尺寸（26→10、33→27 等），
  差值是 ~1.8e-15。把那几组加进逐位对照之后**实测仍然逐字节相同**：补出来的
  那一项权重约 1e-15/cell，加进去改变不了任何字节。也是等价变异，但这一条是
  **先找候选、再实测**确认的，不是推出来的。
* **「prepare 不拒绝太小的输入」** —— 去掉前置判断后第二级会因为"只做缩小"而
  拒，照样失败。但那个理由是**误导**：调用方会以为是目标尺寸的问题，而真正的
  原因是输入撑不起产品的两级链。断言改成比错误码之后它就承重了。

> 三条惰性、两种结论。**「测不出来」不等于「测漏了」**——但要说出是哪一种，
> 而且等价的那种要给出证明或实测，不能凭感觉。


### P4 的出口门：用 git diff 证明主流程零修改

P4 要证明的那句话是「**新增配方不需要修改导出主流程**」。现在有证据了：

`highprecision.prepare` 这个全新的 kernel 接到了 `studio1211` 已经在用的同一条链
上——同一个 `ComputeProviding` 协议、同一个 `PlanCompiler`（含探针筛选）、同一个
`StageExecutor`（按名字解析 provider）、同一个主机资源域。

```
git diff --stat <接入前>..HEAD -- modules/Runtime modules/Kit modules/Contracts modules/Platform
（空）
```

接入只动了 `plugins/recipes/studio1211-highprecision/` 下的文件。测试里最硬的一条
断言是：**经过整条链（计划编译 → 租约 → 映射 → 派发 → 回读）出来的像素，与直接
调 `downsamplePyramid` + `resizeArea` 逐字节相同**——链路没有偷偷改数值。

张量**不在**这个 kernel 的输出里：它是模型的输入编码，属于推理那一步；塞进预处理
就等于让它知道下游用的是哪个模型。

### 八条变异，第一轮五条惰性——全是同一个形状

五条全是"想验 B，却给了一个连 A 都过不去的输入"：

* 验"kernel 名不对被拒"用的请求**其余字段也全不一样**，于是被数量检查顺带挡住。
  改成**从一份合法请求只改一个字段**。
* 验"参数尺寸与输出描述不一致"用的是**更大**的尺寸——那会被下游"只做缩小"挡住。
  要用**更小**的：下游照跑，只会往一张 768×96 的面里写进一张 384×48 的图，
  剩下的行是未初始化的，**不报错**。
* "别的资源域的输入"被资源池的域检查顺带挡住，但池报的是 invalidArgument
  （"池里没有这个分配"）——那对跨域错误是误导。断言改成比错误码。

> 这一轮把同一条经验又撞了三次：**B 前面站着 A 的时候，夹具必须先让 A 通过。**
> 最省事的写法是造一个"处处都不对"的输入，而那种输入什么都验不到。


## Rockchip：第一块接到执行协议上的解码胶水

`HevcDecoder` 是一个"提交 access unit、取回 DecodedFrame"的具体解码器；
`VideoDecoding` 是执行协议里的一种能力。两者形状不同，而差别全在**这条协议
关心而解码器不关心**的事上：

* 输出要带**租约**——谁持有那块内存、什么时候能读、复用后旧持有者是否失效。
  `DecodedFrame` 给的是一个 `shared_ptr`，没有这些。
* 背压要是**信号**而不是错误：队列满返回 `wouldBlock`，调用方等 credit。
* 格式变化要能说出来，而不是让调用方拿新尺寸去喂旧池。

### 协议语义拆成了 `DecodedFrameQueue`

队列深度、背压、`formatChanged` 的时机、flush 之后要重新宣告——这些与哪个硬件
解的码无关，所以它们不在 MPP 那一侧。这不只是整洁：**没有 MPP 的机器上
`HevcDecoder::create` 直接失败，队列逻辑一行都跑不到**。拆出来之后它在任何机器上
都测得到，而 Apple VideoToolbox 的适配将来要的是同一份。

两条写进代码的判断：

* **先看队列再解码。** 反过来的话这一次解出来的帧仍然要进队列，`wouldBlock`
  就成了谎话——调用方以为没被接收，其实已经解了。
* **格式变化时那一帧留在队列里。** 直接交出去就等于让调用方把新尺寸塞进旧池。

原生 DMA-BUF 输出（nativeNv15 / nativeAfbc）**构造时如实拒绝**：那需要一个
DMA-BUF 资源域，还没有。声明了却没实现的路径会被误当成"能用"，这个项目已经在
能力标识上栽过一次。

### 九条变异，两条惰性——其中一条是**等价变异**

* **「flush 不重置已宣告的格式」** —— 我用一个尺寸**不同**的帧去验，而那验不出来：
  不重置时它照样与旧格式不同、照样报 formatChanged，断言两边都成立。
  改用"格式一模一样"的帧：seek 之后即使格式没变也要重新宣告，因为调用方已经
  拆过下游了。
* **「按整块 memcpy，不逐行」** —— 查下去不是覆盖漏洞，是**等价变异**：当前主机池
  的行跨度总是紧密排列，`P010Buffer` 也是，没有任何输入能区分两种写法。
  仍然写成逐行，是因为两者相等是那个池的实现细节而不是契约——`Plane` 把
  rowStride 与 width 分开列出来正是因为它们可以不等。这一条写进了代码注释：
  **把"测不出来"的原因写清楚，比让它看起来像漏洞好。**

> 惰性变异的结论有三种，不是两种：夹具不够、覆盖不够、以及**这个变异根本不改变
> 语义**。前两种要补，第三种要写清楚为什么。


## 定了：`PanoramaSession` 的边界**包含**编解码，但由计划决定走哪条口

§7 的 0.5 挡着组合层的 worker 池与调度，这里定下来。

### 为什么必须包含

* **策略只管得着计划里的东西。** `ExecutionPolicy` 的禁用、偏好、拒绝主机搬运，
  全部作用在 `PlannedStage` 上。CLI 自己驱动 MPP 的话，解码路径整个逃出策略管辖
  ——而 P3 的三条负面路径验收（`--deny-host-transfer`、`--disable rga`、无 DMA-BUF）
  恰恰是关于那条路径的。
* **零拷贝的意义全在交界处。** RK3588 上 MPP 解出 DMA-BUF、GLES 直接导入，这条
  边是整个加速的支点。如果业务层自己产出"已解码帧"再交进来，它就必须知道资源域、
  知道 interop 怎么谈——那与「业务层不点名后端」直接冲突。
* 端到端逐字节对拍钉的本来就是**字节流进、字节流出**的整条链。

### 为什么不能只包含

有些调用方手里本来就是已解码的帧：实时相机流、测试夹具、以及只想拼一对图片的人。
逼他们先编码一遍是荒唐的。

### 所以：两个口，由计划决定哪个有效

```
plan 的第一个 stage 是 videoDecoding  → submit(EncodedSample) 有效，
                                         submit(CameraObservation) 拒绝
否则                                   → 反过来
plan 的最后一个 stage 是 videoEncoding → tryReceive 给出编码样本
否则                                   → 给出 FrameResult
```

**不是两套并行 API，是同一个会话的两种合法形态，由已冻结的计划挑。** 走错口不是
运行时惊喜：`PreparedComposition` 在编译完计划的那一刻就知道答案，会话构造时就能
把错的那一口关掉，调用方拿到的错误里写着"这个计划从解码开始，请提交编码样本"。

这条决定的代价是 `PanoramaSession` 的接口变宽（多一个 submit 重载、多一种
receive 结果）。换来的是：**策略能管到编解码**、业务层不必知道资源域、
而"我手里已经有解码帧"这种正当用法没有被赶出去。

### 决定落地：会话按计划决定哪条输入口有效

`PanoramaSession` 现在有两条输入口，由**已冻结的计划**挑：

* 计划第一个 stage 是 `videoDecoding` → `submit(CameraID, EncodedSample)` 有效，
  `submit(CameraObservation)` 被拒；
* 否则反过来。

`decodesInput()` 在构造时定下，不在每次 submit 时判：`PreparedComposition` 编译完
计划那一刻答案就有了，每帧重算一遍只是给两处事实留下分叉的机会。

解码器**每路相机一个**，由 `openDecoder(camera, request)` 从计划选定的工厂开出来
——按名字取，理由与执行器相同。重复开一路如实拒绝：那会把上一路的在途状态丢掉
而不报错。

### 接起来才看得见的两个洞

**一、`VideoDecoding::receive` 没有时间。** 它只给 `ImageSurface`，而里面没有呈现
时间——解码器手里明明有，交出去的时候丢了，而下游两路眼睛正是按呈现时间配对的。
补 `DecodedPicture{image, presentationTime, duration}`。这不是"少了个便利字段"：
丢了它整个会话配不起对，而失败会出现在离解码器很远的地方。

**二、第一次 `formatChanged` 是初次宣告，不是流中途变格式。** 两件事共用一个返回
值——解码器在交出第一帧之前必然报一次（在那之前它根本不知道格式）。我把它当成
"格式变了"直接失败，于是每一路的第一帧都过不去。会话现在按相机记住已宣告的格式，
第一次记下、之后不同才失败。

### 六条变异，第一轮三条惰性

* **「背压被吞掉」** —— 两处问题叠在一起。其一，断言写成
  `if (!blocked) { CHECK(code == wouldBlock); }`——**那条断言被它自己要检验的条件
  守着**：吞掉背压的话 blocked 有值，整个 if 都不进，什么也没验到。其二，
  夹具按"未取走的帧数"判满，而会话每次 submit 之后都把解码器抽干了，它永远不满。
  真实的解码器（MPP 就是）在**输入**缓冲被在途工作占着时会拒收，即使输出已取空。
  夹具改成照那个来。
* **「会话不拒绝编码样本」** —— 去掉那条判断会落到"这一路还没开解码器"
  （notReady），照样是错误。但那个理由是**误导**：这个计划里根本开不了解码器。
  断言改成比错误码。
* **「开解码器时不问 supports」** —— 真冗余：`open()` 必须拒绝 `supports()` 拒绝的
  东西，那是 `VideoDecoderFactory` 的契约。**删掉**——多问一遍只会让同一个拒绝有
  两种措辞，而两种措辞会慢慢分叉。


## 三个后端，一个契约

`studio1211.pano_rect` 现在有三份实现：host（CPU 光栅）、Metal、GLES。

契约为了能被三边都表达，改过两次，**两次都是写下一个后端时才暴露的**：

1. 逐像素 remap 表 → 网格 + 遮罩（GPU 走顶点属性，展开成逐像素表正是它要避免
   的事，8K 时约 0.8 GiB）；
2. R8 遮罩 + 参数块里的 sRGB 标志 → 4 通道遮罩 + 描述符里的 `color.transfer`
   （GL ES 核心没有单通道 sRGB 格式）。

> 两条都不是"写错了"，是**只有一个实现的时候，"能实现"与"是协议"分不开**。

GLES 与 host 的 `supports()` 也有一条逐条比对的测试，配了非空性守卫（这批用例里
必须既有被接受的也有被拒绝的）。

### 一处有意保留的差异

旧的 `encodePanoRect` 里有 `forceSrgb`：无视 `srgbEncoded` 一律按 sRGB 采样。
那是旧 GLES 后端的行为，记在 behavior-baseline 第 4 节、按 D-5 冻结。

**新路径不复制它**——遮罩纹理的格式由描述符的 transfer 决定，所以它采样得是对的。
两条路因此在非 sRGB 遮罩上给出不同结果，这是有意的：复制一个已知错误会让后面的
修复更难，而端到端逐字节对拍现在钉的还是旧入口，不受影响。CLI 切过来的那一刻
就是 D-5 的修复点。

### 十条变异，第一轮三条惰性

* **「每帧都重建拓扑」** —— 断言看的是 `topologyGeneration()`，而那是 **VAO** 的
  重建次数；变异只让 CPU 侧的 `buildPanoRectCpuGrid` 每帧重跑，VAO 不动。
  8K 网格的顶点与索引每帧算一遍是实打实的 CPU 开销，只是没体现在 GL 对象上。
  补一个 `topologyBuildCount()`。**"断言看的东西"和"变异改的东西"必须对上。**
* **「网格槽不重绑 UV attribute」** —— 第二次派发用的是**同一对**缓冲，不重绑
  也一样。改成换一对方向相反的 UV 缓冲，断言横向梯度翻过来。
* **「网格拓扑不校验索引越界」** —— 正常路径上的拓扑来自 `buildPanoRectCpuGrid`，
  永远是对的，所以那条检查没有用例。补一个直接调 `MeshTopology::validate()` 的
  块——它是纯函数，放在上下文初始化**之前**，没有 GLES 的机器上也跑。
  （越界索引在驱动里是未定义行为：有的读到垃圾，有的直接掉设备，都不报错。）

#### 曾经挡着 GLES 适配的两件事（网格槽已解决）

Metal 那边能直接把调用方的 `MTLBuffer` 绑进渲染，所以 adapter 拿到 GLES 域的
UV 缓冲之后照做即可。GLES 不行：`GlesMeshSlot::upload(const WarpMeshView&, bool)`
收的是**主机侧的 span**，而且它自己拥有那五个缓冲。adapter 手里的 UV 已经在
GLES 域的缓冲里了，走这个入口就是**设备 → 主机 → 设备**绕一圈——正是这套协议要
避免的事。

确切的改法：给 `GlesMeshSlot` 一条"顶点位置与索引仍由槽自己按网格尺寸生成、
attribute 1/2 绑到调用方给的缓冲"的路径。顶点位置与索引只随网格尺寸变
（`buildPanoRectCpuGrid`），与 Metal 侧的处理一致——**能推导出来的东西不进契约**；
每帧变的只有两眼 UV，而那两块正是请求里的缓冲输入。

另外两件在动 GLES 适配之前要想清楚的事：

* **`forceSrgb` 的既有差异**。GLES 的 `encodePanoRect` 现在一律按 sRGB 采样遮罩，
  无视 `srgbEncoded`——那是旧实现的行为，而 Metal 与 CPU 光栅器都遵守该标志。
  按 D-5，重构期间不在结构变更里顺手修数值。新的 adapter 必须**保持**这个差异，
  否则端到端逐字节对拍会红，而那时分不清是适配错了还是数值修对了。
* **DMA-BUF 外部纹理**那条路径（`PanoRectInputs::external`）在 `ComputeRequest`
  里怎么表达。它不是格式差异——采样器类型不同、着色器源码不同、program 也不同。
  最可能的形状是它根本不进请求：外部纹理是**资源域的性质**，由 GLES 池在导入
  DMA-BUF 时记在块上，adapter 查块就知道。这样请求里没有这个开关，也就不会有人
  传错。

## EIS 运行时：两处精度顺序，和一条我写错的性质断言

绕开那个岔口，继续迁不被它阻塞的东西。`eis_stabilizer.cpp` 里有两处数值顺序是契约：

* **合成视图矩阵**时 `D·E` 先收窄到 float 再 FMA，外面两次基变换却是 double 从 +0 逐项
  累加（包括零的符号）。混用一种精度会让含零元素的那几项翻符号。
* **采样位置**里行时间在 float 上连乘三次、曝光在 double 上算、相位走整数除法
  `(period / 8) * (8 - phase)`——不是 `period * (8 - phase) / 8`，两者在 period 不是 8 的
  倍数时不同。

`sampleDjiOq101EisAttitude` 是公开入口，240 组逐位对照；`studioView` 是文件私有的，
**逐位对照够不到它**，目前由性质断言约束。这个缺口写在测试头部，并由一条**预告为惰性**的
变异证实：把 `D·E` 的收窄去掉，对照 0 处失败。

另外四条变异都生效：行时间改 double 1 处、相位项先乘后除 3 处、previous 为空时补零而不是
复制当前组 20 处、采样位置的最终舍入不降到 float 11 处。

### 性质断言也会写错

第一版写了「D 与 E 的位置不可交换」，用单位阵当其中一个操作数——`D·I = I·D = D`，两边本来
就相等，断言当场失败。是**断言错了，不是代码错了**。

> 性质断言的好处是不需要 oracle，代价是它自己没有 oracle。写的时候要问一句：**这条性质在
> 我选的这组输入上，是不是恒真？** 恒真的断言和恒假的断言一样没用——后者至少会立刻报错。

顺手修掉一处孤儿注释：`eis.hpp` 里留着 `quaternionSlerp` 的说明而没有声明（声明搬到了
`slice_sampling.hpp`）。悬空的注释会让人以为函数漏迁了。

**硬件状态（2026-09-11 更新）**：开发板已可用——Radxa Rock 5B / RK3588 /
Ubuntu 24.04.4 / GCC 13.3.0 / aarch64，GPU 为 Mali-G610（Panfrost），
FFmpeg / GLES / MPP / RGA / RKNN 后端全部可配置。**P3 不再被硬件阻塞。**
重构后的树在板子上已经 365/365 构建、104/104 测试通过，见
[行为基线 §2.1](validation/behavior-baseline.md)。

**出口门**：
```sh
tools/dev/check-boundaries.sh --rule no-vendor-headers-in-core   # Kit/Runtime/Platform/Contracts/Core 无供应商头
pano-cli export --deny-host-transfer ...      # 明确拒绝并列出被排除候选
pano-cli export --disable rga ...             # 走合法替代路径，输出语义不变
tools/dev/verify-rk3588.sh                    # 常规测试 + 新契约测试
tools/dev/export-parity-rk3588.sh             # 455 帧全片导出与重构前逐字节相同
```

其中最后一条**已经通过**：重构起点 `b31bddd` 与当前树在同一份 455 帧素材上
导出的 MP4，SHA-256 完全相同（`400ef781…`）。这覆盖了 ctest 覆盖不到的整条链
——解复用、解码、P010 转换、RKNN 推理、拼接、编码、封装。详见
[行为基线 §2.2](validation/behavior-baseline.md)。剩下三条负面路径验收待做。
455 帧 OSV 全片导出的 MP4 与 P0 基线 SHA-256 一致；逐设备记录生命周期、复制量、数值与性能（当前 20.663 秒 / 455 帧、约 0.440 实时系数是**记录**，不是新架构的性能承诺）。

**范围决定**：P3 只做 Rockchip。NVCodec / CUDA / VAAPI / V4L2 降为可选的 **P3.5**，仅在实际有设备可验证时启动（见 D-3）。现有 `gpu_compute_cuda.cpp` 与 `hw_video_codec_ffmpeg.cpp` 按实际覆盖迁入，不预建空壳。

---

### P4 · 高精度与传统成像　`规模 L`

**目标**：证明「新增配方不需要修改导出主流程」。

工作项：
1. `plugins/recipes/studio1211-highprecision/`：`high_precision_pipeline.cpp`、`high_precision_prepare.cpp`、`high_precision_temporal.cpp`、`high_precision_tensor.cpp`、`high_precision_compensation.cpp`（源码部分）、`high_precision_*_coreml.mm`；产出 `ImagePatchSolution` 变体。
2. `plugins/recipes/traditional/`：传统成像配方需要**新写**。原 `traditional_compensation.cpp` 经 P0 核查是 DJI Host 包装，已迁入 harness，不能当作已有的自有实现。
3. 补齐高精度的 portable CPU 模型与后处理 —— 这是**真实工程量**，不是空 fallback 接口。
4. 支持尺寸 3840 / 6000 / 7680 作为**配方能力限制**声明，不再是核心常量。

**出口门**：接入过程中 `Kit` / `Runtime` 主流程零修改（用 git diff 证明）；模型组、shape、数值与内存预算在 `ExecutionPlan` 中明确；缺 NPU 模型能力时可在策略允许下选同模型 CPU/GPU 实现，**绝不降级为 Ordinary 后报告高精度成功**；RAW 全链未实现的部分单独列出，不因 `raw_stitcher` 曾存在就宣称支持。

---

### P5 · 收敛公共 SDK，退出旧实现　`规模 M`

工作项：新公共头集合（`include/pano/{core,kit,contracts}/`）+ C ABI + Swift / Python bindings + 文档；按 P0 清单迁出研究与证据；删除旧 `panostitchkit` target、64 个旧公共头与 `panostitchkit.hpp` umbrella；**不发布兼容 façade**。

**出口门**：
```sh
git clean -xdf && cmake --preset release && cmake --build --preset release && git diff --exit-code   # 干净构建后工作树干净
tools/dev/check-boundaries.sh --all
tools/dev/clean.sh --dry-run                  # 分类展示候选，只作用于带 sentinel 的 .work
```
旧路径不在生产依赖与安装包中；源目录只读构建通过；示例与指南只展示新接口。

---

## 4. 文件迁移映射（`src/` 121 个顶层文件 → 目标模块）

| 现有文件组 | 目标归属 | 阶段 | 备注 |
| --- | --- | --- | --- |
| `math.cpp` `int128.hpp` `unorm16_half.cpp` | `modules/Core` | P1 | 接口重新设计，不搬旧签名 |
| `status.hpp` `image.hpp` `image16.hpp` | `modules/Contracts` | P1 | 由 `ImageDescriptor` + `ImageSurface` 取代 |
| `osv_frame_scheduler.cpp` `internal/bounded_channel.hpp` `parallel_for_rows.hpp` `internal/*worker*` `high_capacity_cpu_scope` | `modules/Runtime` | P1 | 帧序契约提升为一等职责 |
| `oq101_main10_stitcher.*` | `Kit` + `Runtime` + `CameraProfile` + `recipes` | P2 | 按职责重新实现装配，**不复制成新的大 Session** |
| `video_metadata.cpp` 的容器层 | `plugins/containers/isobmff/` | P2 | 盒子遍历与样本定位与 DJI 无关，独立成插件 ✅ |
| `video_metadata.cpp` 的 djmd 解码 `dji_model_resource.cpp` `dji_studio_resources.cpp` | `plugins/cameras/dji/` | P2 | 机型语义在此转换一次 |
| `pis_flow_ai*.cpp` `flow.cpp` `seam.cpp` `multiband.cpp` `nn_color.cpp` `sun_glare.cpp` `rgba16_flow.cpp` | `plugins/recipes/studio1211/` | P2 | 保留数值与资源契约 |
| `compensation_*.cpp` `edge_*.cpp` `exposure.cpp` `mps_gaussian_portable.cpp` | `plugins/recipes/studio1211/photometric/` | P2 | 五个 `-ffp-contract=off` 源文件属性随迁 |
| `projection.cpp` `pano_rect.cpp` `eis*.cpp` | `plugins/recipes/studio1211/geometry` + `stabilizing` | P2 | 全局稳定姿态直接交最终投影 |
| `metal_gpu.cpp` `metal_p010.mm` `src/metal/` `*_metal.inc` | `platforms/providers/metal/` | P2 | 按 operation 拆 kernel 包 |
| `video_toolbox_codec.mm` | `platforms/providers/apple-video/` | P2 | |
| `pis_flow_ai_coreml*.{mm,cpp}` | `platforms/providers/coreml/` | P2 | |
| `osv_demuxer_ffmpeg.cpp` `hevc_mp4_muxer_ffmpeg.cpp` `hevc_annexb.cpp` `hevc_configuration.cpp` `dng_metadata.cpp` | `plugins/containers/` + `plugins/sinks/` | P2 | 不承担设备编解码 |
| `gpu_compute.cpp` `gpu_compute_gles.cpp` `gpu_stage_validation.cpp` `*_gles.inc` | `platforms/providers/opengl/` | P3 | |
| `mpp_video_*.cpp` `rga_video.cpp` | `platforms/providers/rockchip-{mpp,rga}/` | P3 | codec 与 2D 图像能力分开 |
| `internal/dma_buf_identity.hpp` `egl_display_lease.hpp` `dma_buf_image.hpp` | `platforms/interop/dmabuf-egl/` | P3 | |
| `gpu_compute_cuda.cpp` `hw_video_codec_ffmpeg.cpp` | `platforms/providers/{cuda,vaapi}/` | P3.5 | 按实际覆盖迁入，不预建空壳 |
| `high_precision_{pipeline,prepare,temporal,tensor}.cpp` `high_precision_*_coreml.mm` | `plugins/recipes/studio1211-highprecision/` | P4 | |
| `p010_bt709.cpp` | `platforms/providers/host/` ImageProcessing | P2 | |
| **8 个 DJI Host**：`pis_flow_ai_ab` `pis_flow_ab_sep` `raw_stitcher` `high_precision` `high_precision_compensation` `dji_eis_runtime` `ml_fis_runtime_lease` `traditional_compensation` | **`research/harness/dji-hosts/`** | **P0 ✅** | 默认不构建，仅作数值 oracle |
| `pis_flow_ai_sep.cpp`（3,283 行） | 拆分：CPST 校验与 `MetalBgra8UnormFrame` 留产品，Host 与指纹校验进 harness | **P0 ✅** | Apple ObjC 辅助提为 `src/internal/apple_objc_runtime.hpp` |
| `stitcher.cpp`（4,414 行） | 拆分：源码管线 → recipes；旧 Host 分支 → harness | P0 + P2 | |
| `*_stub.cpp`（9 个） | 删除 | P1–P3 | 由能力协商取代（债务 B） |
| `pis_flow_ab_sun_glare.cpp` | 待定：确认是自有实现还是 Host 包装后归位 | P0 清点 | |

---

## 5. 可自动化的边界检查（`tools/dev/`）

每条规则在引入它的阶段就要能跑，而不是留到 P5：

| 规则 | 内容 | 起始阶段 |
| --- | --- | --- |
| `no-dji-runtime` | 产品闭包不解析 `PanoPreview.full.bundle` / `ml_fis` / `DualStitcher` / `libdInfer`；安装包不含 DJI 二进制引用 | P0 |
| `no-vendor-headers-in-core` | `Core/Contracts/PluginSDK/Platform/Runtime/Kit` 不出现 Metal / GL / EGL / CUDA / MPP / RKNN / DMA-BUF / FFmpeg 头，无 `#ifdef METAL` 之类平台宏 | P1 |
| `no-glob-sources` | 无递归 GLOB 源文件；新增生产源必须显式改 target | P1 |
| `clean-build` | 干净 checkout 构建后 `git diff --exit-code` 为空；禁止 in-source build；一次性输出只在 `.work/` | P1 |
| `install-closure` | install manifest 不含 research / scratch / 原始 capture / 私有 Host | P0 |
| `plan-explains-transfers` | 导出后 plan 报告的 host transfer / device copy 字节数与实测计数一致，禁止统一打印 `zero-copy=true` | P2 |
| `experiment-lifecycle` | 每个维护中的 experiment 有问题、owner、复现命令、结论与保留级别 | P0 |

---

## 6. 相对架构文档的偏差（我们的决定）

| 编号 | 决定 | 理由 |
| --- | --- | --- |
| **D-1** | C++20 随 P1 的新模块引入；旧 `panostitchkit` target 保持 C++17 直到 P5 删除 | 架构文档 ADR-001 未规定切换时机。同时升级语言与结构会让数值回归难以归因，且旧库要作为 oracle 一直保持可构建。 |
| **D-2** | DJI Host 退出**提前到 P0**（架构文档放在 P5） | 两个理由：一是与项目「运行时不依赖 DJI 真实二进制」的约束直接冲突，不应在产品库里再存在半年；二是它们是当前唯一的对照 oracle，必须先转成 `research/harness` 里的显式工具，否则 P2 之后无法再做数值对照。 |
| **D-3** | P3 只做 Rockchip；NVCodec / CUDA / VAAPI / V4L2 降为可选 P3.5 | 架构文档把它们并列在 P3。没有可验证设备时接入等于新增空壳，违背「不预建空壳」原则。平台隔离的证伪目标由 Rockchip 一套异构组合（NPU + 2D 硬件 + DMA-BUF + GLES + 硬件 codec）已经足够检验。 |
| **D-4** | 音频策略按现状：Linux 已支持标准 2-byte AAC-LC 单/双声道包透传，**保留**；macOS 仍仅视频轨 | 架构文档写「首版保留当前视频轨导出范围」，但工作区实际已有 Linux 音轨透传（455 帧素材 427 个 AAC 包）。重构不得使已交付能力回退。 |
| **D-5** | 已知的 7 组 Linux 数值差异在整个重构期保持**冻结记录**状态 | 修数值与改结构混在一起会让两者都无法验收。P2 完成后单独立项。**已有可证伪的假设**，见下。 |
| **D-6** | ~~RGA 的 YUV→RGB 实际按 BT.601~~ —— **2026-09-12 已改正**，色彩空间字段挪到目的通道上 | 实测确认过它属于**目的**通道，而 legacy 把 YUV→RGB 的值写在了**源**通道上、被静默忽略、回落到 BT.601——代码注释与头文件都写着 BT.709。这是一处真实缺陷。改正时同时改两条路（`src/rga_video.cpp` 与新 provider），契约测试从"钉住缺陷"翻成"钉住改正"。**原先记的影响面是错的**：这条评估写着「作用于每一帧输入：修了会改变全部输出」，而实测只有 `--dma-input rgba` 变了——默认的 `nv15` 是直接导入、RGA 不参与输入，`nv12` 那次是 YUV→YUV 重排、根本没设过这个字段。四个摘要记在 [behavior-baseline §2.3](validation/behavior-baseline.md)。 |
| **D-7** ✅ | ~~**RK3588 上的 `ordinary-fp16.rknn` 输出与同一份权重的参考图不一致，本次迁移原样复现，不修**~~ —— **2026-09-13 修掉了**，而它从来不是一个「改不改数值」的决定，是一个缺陷 | 迁移 RKNN 适配器时量出来的（`tests/test_migration_rknn_inference.cpp`，板子实测）：新适配器与被替换的 `src/internal/ordinary_rknn.hpp` **逐位相同**（46080/46080），新 host provider 与遗留 portable CPU 后端也一致（相关 1.0000）——两侧各自都对。但 **NPU 这条路与参考图不相关**：相关 −0.2001，流场峰值 1.14 对 19.34。再量一步看清了性质：喂一对**全黑**的输入，NPU 给出的流场与喂真实纹理时几乎一样（峰值 1.07 对 1.14，相关 0.79，前八个值完全相同）——**这个 .rknn 在 RK3588 上的输出基本不随输入变化**。已排除的因素：输入归一化（[0,255] / [-1,1] / [0,1] 三种喂法结果几乎不变）、`pass_through` 与 FP16 直喂、R/B 通道顺序、NPU 核掩码（0_1_2 / 0 / auto 完全相同）、输出取法（`want_float` 0 与 1 逐位相同）。**2026-09-12 补上判据：问题在转换，不在复刻。** 迁进 Core ML 的那条路（`sdk.migration_coreml_inference`）跑的是 **.rknn 转换之前**的那个模型，而它与 CPU 复刻的相关是 **1.0000**（峰值 19.3438 对 19.4049，差的是 FP16 输出与 FP32 计算）。所以复刻是对的，剩下的嫌疑全在 .rknn 的转换或它在 RK3588 上的执行——那是模型工具链的事，不是适配层的。**影响面**：`apps/cli/stitch_linux.cpp:151` 在没有显式指定后端时默认走 `--rknn-model`，所以这是 RK3588 产品路径上的缺陷，且早于这次重构。**只在合成纹理上量过**，真实重叠带素材上的表现未测。迁移期原样保留，由 D-7 绊线钉住：那条断言的是**缺陷仍在**，修好的那天它会红，逼这个决定单独立项而不是混进一次重构。 **2026-09-12 归因到四个算子。** 在板子上装 RKNN-Toolkit2 2.3.2 重做了一次转换：新模型与仓库里那份字节不同、行为完全一样（峰值 1.1357、相关 −0.2002），所以不是一次坏掉的转换。导出的 ONNX 用 onnxruntime 验过是**好的**（[0,255] 量级下两种纹理相关 0.935、交换两路相关 0.853）。再用**厂商自己的** `RKNN.inference`（不经过本项目的 C++）跑同一份输入：ONNX 峰值 5.78–14.55、RKNN 峰值 0.99–6.71、两者相关 0.15 / −0.21 / 0.24 / −0.19——这同时排除了本项目的适配、输入喂法与布局、以及导出。编译日志里有**四条** `E RKNN: Unkown op target: 0`，而算子表里恰好四个 `Resize`（`mode=linear`、`coordinate_transformation_mode=align_corners`、`scales=[1,1,2,2]`、`roi` 为空）被指派到 CPU，**而编译仍然返回成功**——那就是它潜伏这么久的机制。修法两条（换上采样表达 / 把四个 Resize 切出模型自己做），各自的代价见 [behavior-baseline §4.2](validation/behavior-baseline.md)。转换工具现在自己验产物：相关低于 0.99 即失败，实测立刻拦下这张图。**2026-09-12 更正了那条修法的代价，并做出了它的第一件东西。** 原先记的是"三个后端都已经有流场重采样"，那句话是错的：`resampleAiFlowMotion` 是输入图的 Gaussian、`ai_resample` 是输入图的双线性、`resizeFlow` 是流场的双线性但用的是 **half_pixel**（`(i+0.5)·W_in/W_out − 0.5`）。三个都不是 align_corners，拿它们顶上就是**悄悄**选了另一条修法。现在有了 `resizeFlowAlignCorners`（host）与 `provider.host.flow_align_corners`，钉住两端精确、线性场精确重建、与 half_pixel 过半位置不同、以及**两次 2× 不等于一次 4×**（模型里是两次）。九个变异抓住七个，漏掉的两个确认不可观测（理由写进源码）。**同日第二次更正：模型手术的代价也记错了。** 原文说那四个 Resize 是"每条流头的最后一步"；直接在 MIL 图上查消费者，**四个都在网络内部**，每一个的输出同时喂给一个卷积和一个残差加法（coarse-to-fine 光流金字塔）。所以"切出模型"是把它切成**五段**、四个边界各做一次上采样、每帧四次跨 NPU 边界，而不是截尾巴——那条修法原本的收益论述随之失效。于是冒出一个此前没问过的前置问题：**Resize-free 的前缀本身转得对吗？**（整图"几乎不随输入变化"比"四个张量插值错了"严重得多，但如果那四个 CPU Resize 返回零，残差不贡献、精化卷积看到零，现象正好一样。）判据已就绪：`export_ordinary_onnx.py` 加了 `--stop-at`，截到第一个 Resize 之前得到 91 节点 / 46 卷积 / **0 Resize**，本地导出通过 `full_check`；交给 `rknn_build_ordinary.py`，它末尾的 `verify()` 就是需要的比较。**这一步现在卡在板子的环境上**：RKNN-Toolkit2 与 onnxruntime 都不在了，系统里也没有 pip 与 curl，要重新装齐。 **2026-09-13 修掉了，而定位方式与此前设想的不同。** 「重做一次转换」不够——重做出来的模型行为完全一样（上面已经量过）。真正有效的是把图**截断**成几段分别与 onnxruntime 对拍：截到第一个上采样之前相关 **0.999997**，截到那个上采样本身（此时它是模型最后一步）**0.999998**，再往后**一个节点**（第一个消费它的 NPU 卷积）塌到 **0.291602**。所以转换是忠实的，坏的是那一道交接。三个算子的最小图复现了它：**NPU 卷积 → CPU `Resize(align_corners)` → NPU 卷积，输出全零**；同一个 Resize 作为模型最后一步精确到 5e-4；换成 `half_pixel` 或 `asymmetric` 则整条留在 NPU 上且正确——**触发 CPU 放置的是那个属性，失效的组合是 NPU→CPU→NPU**。修法是第三条（此前只记了两条）：四步上采样在导出时写成**两次常量矩阵乘**，采样位置与权重与 align_corners 逐个相同（ONNX 上两种写法差 2.4e-6），而编译器把 MatMul 变成转置加 1×1 卷积，整张图留在 NPU 上——模型不用切成五段，也不用换上采样语义。板子实测：重建的模型两路与 ONNX 相关 **0.999999**（取回的那一份 0.17 / −0.18）；真素材上 NPU 峰值 19.3906 对 CPU 复刻 19.4049、**相关 1.0000**（此前 1.14 / −0.2001）。成片上同一个二进制只换模型：十帧 `mse_y` 2.50–3.38，比所有残差项大一个量级。判据补在编译期（截获编译器日志，有 `Unkown op target` 就拒绝发布产物，实测当场拦下旧图的四个算子）——相关性那条仍然需要板子，因为**主机模拟器看不到这个缺陷**（坏模型在模拟器上与 ONNX 相关 0.99999）。`resources/models/ordinary-fp16.rknn` 因此不再是取回的字节。全过程见 [behavior-baseline §4.3](validation/behavior-baseline.md)。 |
| **D-8** ✅ | ~~**GLES 域上光栅化产生的面行序倒置**，与所有其他域相反；`ComputeProviding` 这条路上暂不统一~~ —— **2026-09-12 已统一**：它在混合域的计划上不是记录，是缺陷 | GL 的 framebuffer 首行在**底部**，所以光栅化写出的纹理是自下而上的（compute 写出的不是）。便利入口 `kernels::panoRect()` / `kernels::cylinder()` 在读回时翻转，而 `ComputeProviding` 交出去的是**纹理本身**——于是同一个 `ImageSurface` 在 GLES 域上是自下而上的、在 host / Metal 上是自上而下的，而 `ImageDescriptor` 里没有表达行序的字段。原先的判断是"单独立项，不混进这次重构"，由 `recipe.studio1211.gles_cylinder` 钉住实际行为。**那个判断在产品的计划上是错的**：产品的计划是 GLES 光栅 → host AI → GLES 柱面，中间那一步把纹理读反。板子上真素材实测与旧实现的 PSNR **15.7 dB**，把同一条链压到 host 上（`pano-export --host-only`）是 **32.6 dB**——差别全在 GLES 这一侧。修法就是原先记的那一条：两个光栅 kernel（pano_rect、cylinder）的顶点着色器把 y 翻过来，直接写成自上而下；pano_rect 的 viewport 原点因此与 Metal **一字不差**（`(0, -firstRow)`，之前是它的镜像写法），两条便利入口的读回不再翻。两个 compute kernel 本来就自上而下，不动；`ai_resample` 在 imageStore 里按 `size.y-1-y` 写是模型输入自己的行序约定，也不动。修完板子上是 **34.1–34.8 dB（逐帧，十帧）**，`recipe` 那 22 条在板子上全绿。用例那一段从"倒置后逐位相同"翻成"同序逐位相同"，"倒置时不相同"留作非空性守卫。**而翻转不是数值中性的**：取样点在数学上完全相同（两边的 `y_win` 互为 `h - y_win`，折算回 NDC 逐项相等），但 GPU 求插值用的是窗口坐标的平面方程，那套算术在镜像下不对称——于是落在舍入边界上的少数样本差一个最低位。板子上量到 **0.006%–0.092%，每一处正好差一步**（`最大步数 1`）。三条对照用例（`sdk.migration_gles_pano_rect` / `_cylinder` / `_dmabuf_pano_rect`）因此换成三条断言而**不是**放宽成一个容差：每处不同必须正好差一步（这一条承重——行错位、viewport 原点算错、UV 接反都会差得远不止一步，而且差在几乎所有样本上）、不同的比例不超过 0.5%、以及"与上下倒置的参照差得多得多"这条行序守卫。守卫只在参照自身不上下对称时才要求——产品的取景里有的行区间整段落在某只眼的覆盖之外，那一格全黑，倒置与原样逐位相同——并统计守卫真的跑过多少格（10/12、5/5、10/16），否则"守卫全被跳过"本身会变成新的空洞。判据与理由写在 `tests/gles_flip_parity.hpp` 的抬头里。 |
| **D-9** ✅ | **`ResourceAccess` 只声明了到主机的方向**，于是没有任何中立层能把主机字节送进设备域（已修） | 协议里有 `copyToHost`，没有反方向。上行是每个 provider 自己的入口：`MetalResourceAccess::uploadFromHost` 与 `GlesResourceAccess::uploadFromHost` 的**签名一字不差**，却都不在协议里（Metal 那侧的注释把这件事写成了有意的：「它不在 `ResourceAccess` 协议里，因为协议只声明了到主机的方向」）。配套的第二半是 `DeviceResourceServices` 只给 `allocator()` 与 `executor()`、不给 access——所以即使协议补齐了，拿到一组设备服务的人也还是碰不到映射口。**后果不是"少一个便利函数"**：`test_metal_cylinder_compute.cpp` 与 `test_gles_cylinder_compute.cpp` 各自手写了一份 `uploadImage`，`test_native_decode_chain.cpp` 又写了第三份；而 `Oq101BindingResources`（网格、遮罩、texcoord、七张补偿表）至今只能在用例里装起来，组合根装不出来——这正是 P5 第 2、3 项卡住的地方，也是"三个件都好了，件与件之间那条缝没人穿过"这个反复出现的形状的又一例。**修法**：协议补上 `uploadFromHost` 与 `uploadBufferFromHost` 两条（图像与缓冲分开不是重复——可映射性对纹理与缓冲是两件事：Metal 的缓冲可映射而纹理不可，GLES 两者都不可），五个实现各自补齐；`DeviceServicesEntry` 带上这台设备的 access（**放在平台层而不是契约层**：`DeviceResourceServices` 刻意只给"最小句柄集"，而"哪个 access 属于哪台设备"是装配的事）；再加一份中立的 `pano::DomainUploader`，`Machine::uploaderFor()` 是它的组合根入口。三份手写上传全部删掉。`provider.host.upload` 十个变异抓住八个，两个漏掉的都可证等价或需要别的域的跨度（Metal 那条"目标面请求 hostMappable"由 `recipe.studio1211.metal_cylinder` 抓住）。**顺带炸出一个一直存在却从不显形的缺陷**：`Machine::State` 里 `gpuHandles` 声明在最后、因此最先销毁，而 `MetalResourcePool` 的最后一份引用在 `services` 里，池的析构要用 `MetalContext` 里那个 `ObjcRuntime` 给每一块 `release`——上下文没了，`send` 跳到地址 0。它一直不显形是因为在补上上传之前**没有任何用例真的从 Metal 池里分配过纹理**，池析构里那个循环是空的。改成第一个声明（最后销毁），并由 `assembly.machine` 现在真的上传七张表钉住：把顺序换回去立刻段错误。|

---

## 7. 待确认事项

以下各项不阻塞 P0 启动，但需要在 P1 结束前定下来（架构文档 §17 也把它们列为
「P0 根据素材与硬件确定」）。**2026-09-12：全部已定。**

0. ~~**kernel 参数的传递形状**~~ —— **已定（2026-09-11）**：大资源当输入面传、小标量走
   字节 span。`modules/Contracts/buffer.hpp` 补上 `BufferSurface`，`ComputeRequest` /
   `ComputeProviding::submit()` 随之三路收参。理由见上文——`image.hpp` 的头注释早已预见
   「Buffer 不必能作为 render target，因此两者是不同类型」，这是补齐而非临时选形。
   连带发现并补上了真正的地基：`platforms/providers/host/` 的资源域
   （`HostResourcePool` / `HostResourceAccess`），此前 `ResourceAccess` 与 `ResourceLease`
   没有任何实现。**P3 负面路径的阻塞点现在只剩 0.5。**
0.5. ~~**`PanoramaSession` 的边界要不要包含解码与编码**~~ —— **已定
   （2026-09-12）：包含，但由计划决定走哪条口。** 详见正文"定了"一节。
   计划的第一个 stage 是 `videoDecoding` 时 `submit(EncodedSample)` 有效、
   `submit(CameraObservation)` 被拒，否则反过来；输出端同理。不是两套并行 API，
   是同一个会话的两种合法形态，由已冻结的计划挑，会话构造时就能把错的那一口
   关掉。理由：策略只管得着计划里的东西，而 P3 的三条负面路径验收正是关于解码
   路径的；零拷贝的意义全在 MPP→GLES 那条边上，让业务层自己产出解码帧就等于
   逼它知道资源域。原先的记录如下——
0.5-旧. 现状是**半统一**：
   `StageGraph` 能声明 `videoDecoding` / `videoEncoding` 的 stage（因此能参与计划编译、
   受禁用/偏好/拒绝主机搬运的策略管辖），但 `PanoramaSession::submit()` 收的是已解码的
   `CameraObservation`、`tryReceive()` 给的是 `FrameResult`——**数据通道是"已解码帧进、
   已拼接帧出"**，编解码即使进了 plan 也不在这个循环里。
   现实后果：CLI 自己驱动 MPP / VideoToolbox，只把中间那段交给拼接器。
   两种收法各有代价：包进去则业务层是"字节流进、字节流出"、编解码后端也归策略选；
   不包则业务层得自己拿 `VideoDecoding` 协议驱动，而那又要求它知道 provider，
   与「不点名后端」的设计矛盾。**这处不对齐此前没有被记下来。**
0.6. ~~**单 stage 的多输出**~~ —— **已定（2026-09-12）**：三个请求结构与
   `StageRequirement` 各加一个 `outputCount`，只声明数量不逐个列描述符；
   `submit()` 收 `std::span<WritableLease>`、还 `std::vector<ResourceLease>`。
   `ImageProcessing` 保持单输出（固定功能 2D 本来就是一张进一张出）。
   触发它的是第三次撞墙：AI 光流一次推理出两张流场，拆开就是把模型跑两遍。
1. ~~**`boundedError` 指标与阈值**~~ —— **已定（2026-09-12）**。它一度只是枚举里的
   一个名字：选它什么也不承诺，而"有界误差"这个词让人以为有——**那比 `native` 更糟**。
   现在 `NumericalPolicy` 必须带一个 `ErrorEnvelope`，`validate()` 要求它，与
   `reference` 必须带 profile 是同一条规矩；`native` 反过来**不许**带（带了说明调用方
   以为它有承诺）。

   阈值来自实测，不是编的：behavior-baseline 第 4 节量到 Linux 与 Apple 之间那七组
   补偿/接缝的差异**全部经由 `powf`/`expf` 产生，每一处恰好 1 ulp**——107,074 次
   `powf` 里 259 次不同（≈0.24%），没有一处绕开 `pow`。所以默认上界是
   **单样本 1 ulp + 不同样本比例 0.3%**。两个都要：只限 ulp 不限比例，一张处处差
   1 ulp 的图也算合格；只限比例不限 ulp，少数样本可以差任意多——而那正是"算错了
   一块"的样子。

2. ~~**设备内存预算上限**~~ —— **已定（2026-09-12）：1 GiB**，记在
   `Oq101Limits::deviceMemoryBudgetBytes`，由 `recipe.studio1211.oq101_limits` 核对。

   它是**量出来的**：把 OQ101 链在产品几何上真的编一遍，`reservedBytes()` 给出
   8K 全景（7680×3840 + 3840² 的眼）**293.7 MiB**——225.0 MiB 是最后那张
   RGBA16Float 全景、45.0 MiB 是 PanoRect 的两张 MRT、22.5 MiB 是拼好的 seam、
   AI 三步合计 1.3 MiB。6000 宽 206.1 MiB，4K 125.0 MiB。`colorAdjust` 不改变它
   （七张补偿表是输入，不是输出面）。原先记的"三张输出面即 675 MiB"是把最坏面
   乘了三，实际链里只有一张那么大的面。

   1 GiB ≈ 最坏情况的 3.4 倍，留给两眼输入面（P010 每眼 42 MiB，零拷贝那条更小）、
   会话攥着的那一帧待编码结果，以及编码器自己的缓冲；在 16 GiB 的 RK3588 上是 6%。
   用例把它**当策略交给编译器**再核对余量（至少 2 倍、不超过 10 倍），所以"量出来的
   最坏情况"与"声明的上限"不会分叉：改了几何或加了中间面，余量不够时用例立刻红。

3. ~~**性能目标的固定测试片段与原始证据保留期限**~~ —— **已定（2026-09-12）**。

   **固定片段**：板子上的 `~/test.OSV`（`PANOSTITCHKIT_OSV_TEST_MATERIAL` 指向它）。
   它的事实：Osmo 360 II / `oq102` schema、`dvtm_OQ102.proto`、单眼 3840×3840、
   50 fps、**455 帧**（frameSequence 0–454）、455 个 IMU 帧、910 个元数据样本、
   236,238,714 字节。选它而不是另造一段：端到端逐字节对拍（behavior-baseline §2.2）
   钉的就是这一段，换素材等于同时换掉数值基线与性能基线，那样两者都没法归因。

   **原始证据保留期限**：分两类，理由不同。
   * **量出来的数字**（差异计数、ulp 分布、耗时、`reservedBytes()`）进
     `docs/validation/` 永久保留——它们是文本，几 KB，而且是唯一说得出"当时是多少"
     的东西。
   * **逐帧原始转储**（整幅像素、流场、中间张量）只保留到对应的偏差被归因或关闭
     为止。它们是几百 MiB，而且**可再生**：固定片段 + 那次的提交号就能重跑出来。
     长期留着的代价是仓库与备份，而收益为零——真要复查的是结论，不是字节。
     唯一的例外是 §5 里那些**无法重建**的资产（已列明），它们与这条无关。

4. ~~**P3.5 是否启动**~~ —— **已定（2026-09-12）：不启动。** 手上只有 RK3588 一台
   可持续验证的异构设备（NPU + 2D 硬件 + DMA-BUF + GLES + 硬件 codec 一整套），
   没有 NVIDIA / VAAPI / V4L2 的机器。按 D-3 的理由：没有可验证设备时接入等于新增
   空壳。这条决定的**可证伪条件**写出来，免得它变成永久搁置：拿到任一条那样的设备
   并能长期跑 CI 时重启 P3.5；在那之前 `PANOSTITCHKIT_PLATFORM` 只收 `macos` /
   `rk3588` / `portable` 三个值，而那正是现在的行为。

---

## 7.5 剩余工作的实际构成（2026-09-11 清点）

把"完全未动"的 7,722 行按性质分类之后，剩余工作的形状比行数清楚得多：

| 行数 | 文件数 | 类别 |
| ---: | ---: | --- |
| 2,367 | 17 | Apple 后端胶水（Metal 会话/缓存、CoreML、ObjC 运行时垫片） |
| 1,851 | 15 | GLES 后端胶水 |
| 1,992 | 41 | 其它——见下 |
| 632 | 3 | Rockchip 后端胶水（RKNN 会话、MPP 池与编码器） |
| 555 | 7 | GLSL/MSL 内联片段 |
| 306 | 3 | 桩实现 |
| 19 | 1 | P3.5 |

「其它」那 1,992 行再拆开，也没有成规模的算法：

* **352 行**是 P4 的高精度配方（`high_precision_pipeline / prepare / tensor`）；
  ~~那一阶段还没开始~~ —— **已迁（2026-09-12）**，见五复核；
* **约 700 行**是 `src/internal/` 下的并发与调度设施（`row_worker_pool` 166、`ai_transfer_batch`
  110、`serial_worker` 73、`stage_profile` 68、`high_capacity_cpu_scope` 62、
  `native_dma_completion` 56 …）——属于**组合层**；~~正被上面那两个设计决定挡着~~
  —— 两个决定都已定，其中 `row_worker_pool` / `stage_profile` /
  `high_capacity_cpu_scope` 已迁，另三件在等产出侧（见再复核）；
* **232 行**是 AI 的编排（`pis_flow_ai_{ordinary,pipeline,prepare}`），同样是组合层
  —— 已经以四个 stage 的形式落在 `oq101_graph` 上（见"已拆"那一节）；
* **159 行**是资源路径解析（`dji_studio_resources`）。

### 结论：算法迁移基本做完了，剩下的是三类别的东西

1. **后端胶水**（约 6,000 行，78%）——provider 的会话、缓存、上传下载。它们的**功能**早已由
   portable 版本覆盖并逐位对照过；这些文件是"同一件事的加速实现"，属于 P2/P3 的 provider 工作。
2. **组合层**——会话状态机、worker 池、调度。
3. **P4 的高精度配方**。

> **2026-09-12：这三类都走完了一轮。** 每一类的收尾都记在下面的五次"复核"里，
> 而每一次复核都是被同一件事触发的：真去接的时候接口露了洞。仍然没有的那几项
> 列在上面，共同形状是"等一个还不存在的产出侧，或者等一个数值决定"——没有一条是
> "接到协议上"还没做的。

这解释了为什么按行数的完成度（44.6%）看起来偏低而进展却很快：**分母里有一大半是同一批算法
的第二、第三份后端实现**，它们不需要再做一次数值考古，只需要接到 provider 协议上。

### 2026-09-12 复核：那句"只需要接到 provider 协议上"当时是空头支票

上面那句话在写下的时候是**没有依据的**：当时协议的每一个执行面都只有拒绝型替身，
没有任何一条路径把「配方声明 → 计划编译 → provider 执行」串起来跑过一次。真去接的时候，
接口连着露了一串洞，而且每一个都只在**写第一个真实实现**时才露头：

| 洞 | 在此之前为什么看不见 |
| --- | --- |
| `submit()` 收走写租约却只还 Completion | 五个实现全是拒绝型替身，没人调用过 `publish()` |
| 写租约没有通向可写字节的路 | 同上 |
| `mapWrite(ImageSurface)` 让写权限可被共享 | 池直接发只读+可写的租约，绕开了 `WritableLease` |
| **写租约不发布就永久泄漏** | 只读租约靠析构回池，写租约压根没有析构逻辑 |
| 计划编译只按能力筛候选，从不问 `supports()` | 只注册过一个 provider，挑哪个都一样 |
| 执行器按能力+设备解析会跑错实现 | 同上 |
| `tryReceive()` 从来没有执行过任何 stage | 会话测试断言的是状态机，没人问过结果里有没有东西 |
| 预算只增不减 | 在有真实分配器之前，没有"分配—释放—再分配"的路径读过它 |
| `AllocationID` 只在域内唯一而池不看域 | 只有一个域的时候不可能撞上 |
| kernel 契约被定成了 host 形状 | 只有一个后端的时候，"能实现"与"协议"分不开 |

现在的状态：

* **执行链是通的**——配方声明 stage 图（带探针）→ `PlanCompiler` 问过候选再选 →
  `StageExecutor` 按名字解析 provider 并派发 → `PanoramaSession::tryReceive()` 交出真的帧。
* **两个资源域**：host（真映射）与 Metal（纹理不可映射，读必须显式 `copyToHost`）。
* **两个后端实现同一个 kernel 契约**，并且有一条测试逐条比对它们的 `supports()` 判断。
* 协议侧已落地：`ComputeProviding`（host + Metal）、`InferenceProviding`（host）、
  `ImageProcessing`（执行器支持，替身实现）。

**仍然没有的**（按 2026-09-12 五次复核之后的状态）：

* **线程亲和的 GPU 上下文**（`serial_worker` 的去处）：现在的 GLES provider
  从调用方线程直接用，没有需要固定线程的东西。
* **Metal 的 AI 传输批**（`ai_transfer_batch`），依赖 `ai_metal_cache`，那条路在新树
  里还没有执行面。
* **D-6 的决定**（RGA 的 YUV→RGB 按 BT.601）在等一个"改不改数值"的立项，不在重构的
  范围里。**D-7 已经不在这一列了**（2026-09-13 修掉：那不是一个"改不改数值"的决定，
  而是一个缺陷——四个 align_corners 上采样被编到 CPU 上、在板子上返回零；见
  [behavior-baseline §4.3](validation/behavior-baseline.md)）。
* **P3 出口门的三条负面路径验收**（`--deny-host-transfer`、`--disable rga`、
  没有 DMA-BUF）要在板子上按 CLI 的实际开关跑，属于验收而不是实现。
  **2026-09-12 补**：能做的那一半做了——`interop.policy_paths` 走真实协商方与真实
  计划编译验这三条，每条配一个正面对照。按 CLI 的开关跑那一半仍然要等 CLI 搬到新
  架构上（P5）。

它们的共同形状是：**要么等一个还不存在的产出侧（fence、固定线程、Metal AI 执行面），
要么等一个数值决定。** 没有一条是"接到协议上"还没做的。

> 教训值得单独记：**"只需要接到协议上"这种判断，在没有任何真实实现的时候不能下。**
> 契约测试证明不了契约能用——它们各自都过，但接缝从来没有被任何一条路径穿过。

### 2026-09-12 再复核：组合层的 worker 池与调度

`§7 的 0.5` 已定，这一块随之解锁。做完的是三件，每一件都有真实的消费者——
**没有搬一个还没有人用的工具类过来**：

* **常驻 worker 池**（`platforms/providers/host/worker_pool.{hpp,cpp}`）。
  `parallelForRows` 在非 Apple 平台上一度是"每次调用现建 N-1 条线程、跑完 join"。
  一帧里这条路会被走上几十次（投影、融合、补偿、重采样、时序……），每次都要 N-1 次
  clone 加 N-1 次 join——毫秒量级的纯开销，完全不做任何像素。Apple 那边走
  `dispatch_apply` 复用系统池，所以这个代价**只在 Linux 上付，也只在板子上看得见**。
  搬过来的是遗留 `row_worker_pool` 的四条语义：动态分块、调用方参与、嵌套内联、
  异常在调用线程重抛。七条变异全部被拦下（其中五条表现为挂死，那也是命中）。
* **每个 stage 的耗时**（`StageExecutor::timings()`）。调度要做的第一件事是知道
  时间花在哪儿；只有整帧总时长的话，"这一帧慢了"对任何决定都没有用。**失败的那一次
  也留着已经跑完的那几步**——中止发生在哪一步之后，只有这份记录说得出来。
* **大核偏好**（`pano/core/cpu_affinity.hpp` + `ExecutionPolicy::preferHighCapacityCores`）。
  它冻结在 `ExecutionPlan` 里并进指纹（策略变了就是另一份计划），执行时**只收窄调用
  `run()` 的那条线程**——吞吐 worker 池里的线程故意保持完整掩码，因为吞吐要的是每一个核，
  把它们挤到四个大核上会直接少掉四个小核的算力。这个开关针对的是每个 stage 里那些
  **串行**的部分，它们决定延迟而不是吞吐。

一条变异测试的教训：第一版"动态分块"的断言写的是 `块数 > worker 数`。静态等分给出
4 份加一个余数 = 5 块，照样通过。真正的性质是**单块的大小**（约为等分的 1/8），
改成比这个之后那条变异立刻被拦下。

### 2026-09-12 五复核：ordinary 的 AI 模型在 Core ML 上

`platforms/providers/apple-coreml` 的**第二个**消费者。第一个证明机制能跑；
第二个——而且是另一套形状、另一种输出类型（这个模型的输出是 float16，
HighPrecision 的三个全是 float32）——才证明它是一层机制，不是第一个模型的形状。
`CoreMlTensor::type` 就是为这一条加的：写死 float32 的话第二个消费者接不上，
而"描述对不上"在 Core ML 那边不一定报错，它可能按自己的类型解释那块内存。

与被替换的 `DjiPisFlowAiCoreMlModel` **逐位相同**（0/46080 ×2）。

**顺带给 D-7 补上了判据。** D-7 记的是"RK3588 上的 .rknn 与同一份权重的 CPU
复刻不相关"，但那时缺一个判断：到底是复刻错了，还是那份 .rknn 的转换错了。
Core ML 跑的是**转换之前**的那个模型，而它与 CPU 复刻的相关是 **1.0000**。
所以复刻是对的，嫌疑全在转换或它在 RK3588 上的执行。

DJI dInfer 资源的解码器随之搬到 `plugins/cameras/dji`：**两条链都要它**
（ordinary 的 AI 重叠模型与 HighPrecision 的三个模型用的是同一种封装）。
放在其中一个配方里，另一个就得链它或者抄一份，而抄一份的那天两份会各自漂移。

### 2026-09-12 四复核：输出端的那半（编解码 stage 的执行）

§7 的 0.5 定的是"包含，但由计划决定走哪条口"，而落地时只做了**输入端**：
`decodesInput()` / `openDecoder()` / `submit(EncodedSample)`。输出端那半补上了：

* `encodesOutput()` —— 最后一个 stage 是 `videoEncoding` 时为真，构造时定下；
* `openEncoder()` —— **只有一个**，输出是一条流；
* `tryReceiveSample()` —— 取编码样本，需要时先跑一帧。走错口（以编码结束的
  计划里调 `tryReceive()`）拿到的是一条说得清的错误。

补的过程又露了两个洞，都是"丢字段的地方不会报错"那一类：

* **`FrameResult` 没有时间。** 编码器拿不到呈现时间只能按提交顺序编号，而那在
  丢帧或变帧率时立刻就错。它与 `DecodedPicture` 要解决的是同一个洞，只是在输出端。
* **`CameraObservation` 把时长丢了。** 解码器给了它（`DecodedPicture::duration`），
  观测没有那个字段，于是编码器只能自己按帧率假设一个。

还有一条是执行器的：**它会试着跑编解码 stage 然后失败。** 那两种 stage 由会话
驱动（解码那一步的输入是字节流，编码那一步的输出是字节流，在这条链里根本没有
"绑定"可言），所以执行器跳过它们——但耗时仍然记一笔，"这一步是被谁跑的"在诊断里
看得见，而不是从计划里消失。这个洞在输入端一直存在，只是输入端的用例从来没有
走到 `tryReceive()`。

背压那条路单独钉住了：编码器暂时满时那一帧**已经跑过了**，丢掉是白跑一整帧、
重跑会让有跨帧状态的 provider 多走一次历史，所以它留在 `pendingPicture_` 里。
`finish()` 因此不能"取不到样本就收工"——手里还有帧就要继续，但也不能无限等：
一个永远不收帧的编码器是坏的，而一个不会结束的循环比一个错误更糟，所以给它一个
与剩余帧数成比例的余量，用完如实报告。

顺带修了一条自己制造的惰性断言：`testPrepareExplainsMissingCapability` 原先用
"缺编码能力"做证据，而夹具后来注册了编码工厂——那条用例照样通过，因为 prepare
失败的原因换成了别的。改成用夹具里确实没有的推理能力。

#### cylinder 的第二个后端（2026-09-14 补）

cylinder 这个 kernel 此前只有 host 一个后端，而 `pano_rect` 有三个。差别不是
"还没接"：**Metal 那条柱面着色器总是应用逐列颜色补偿**，colorAdjust=0 那条分支
在 Metal 上没有对应实现（`cylinder.hpp` 的抬头列了它的七张查表纹理）。所以给
cylinder 第二个后端的唯一方式是把那个变体也声明成一个 kernel：

    studio1211.cylinder        3 张图 + 2 块缓冲     host
    studio1211.cylinder_cpst   10 张图 + 2 块缓冲    host + Metal

七张逐列补偿表作为**图像输入**而不是缓冲：在 Metal 域上它们本来就是七张一行高
的浮点纹理，走缓冲会多一次 buffer→texture 的搬运；而它们的宽度各不相同（因子表、
alpha 表、边缘表各有自己的宽度），合成一张表达不了。

三条对照，各自与自己那侧的入口比，**都是逐位**：

* `sdk.migration_cylinder_cpst_kernel` —— host 适配 →
  `renderEisCpuCylinderRgba16Float(..., cpst, options)`（0/256 半字不同）；
* `recipe.studio1211.metal_cylinder` —— Metal 适配 →
  `kernels::cylinder(...)`（0/32768 半字不同）。那条便利入口自己已经与旧实现
  对照过（`sdk.migration_metal_cylinder`），所以这一条把适配层接进了那条链；
* 两个后端的**输出不互比**：`cylinder.hpp` 写着三条路径各自只与自己那侧的旧实现
  对照。在这里让它们互比会得到一条必然失败、然后被放宽成"接近"的断言。

**"故意的不同"被断言了**：host 接 `studio1211.cylinder`，Metal 拒。不写这一条的
话，有人把 Metal"修成一致"（凑一组中性因子）时没有任何东西会红——而那是在发明
一个产品没有的行为。

`textureScale` 是两个后端唯一不对称的标量：Metal 那边它是着色器的参数，host 那条
链里没有对应的缩放。所以 host 实现**如实拒绝** `textureScale != 1`，而不是静默
忽略那个字段。

顺带补了 Metal 池的 RGBA32Float：因子表是四通道，而池原先只认两通道的
RG32Float。用错格式不会报错——采样时多出来的通道读到 0，表现为某一路补偿整体失效。

#### 还没搬的两件，以及为什么不搬

* `serial_worker`（73 行）——它的价值是**保住线程亲和的 GPU 上下文缓存**。新的 GLES
  provider 目前从调用方线程直接用，没有需要固定线程的东西；现在搬过去就是搬一个没有
  消费者的工具类。它会和"EGL 上下文归属一条固定线程"那件事一起进来。
* `ai_transfer_batch`（110 行）——Metal 上"上传 → 计算 → 回读"合成一次提交、中间不插
  CPU fence。它是 Metal AI 路径的优化，依赖 `ai_metal_cache`；那条路在新树里还没有
  对应的执行面。

#### `native_dma_completion` —— 已迁，而它修的是一句谎话（2026-09-14）

原先的记录是"它要 EGL 的原生 fence fd，而新的 GLES provider 一行 `eglCreateSync`
都还没有；这不是遗漏，是顺序"。补产出侧的时候发现**顺序那一头有个真的洞**：

GLES 的 kernel 结尾是 `glMemoryBarrier`，而适配层在它之后发布了**立即就绪**的
Completion。对"同一个 GL 上下文里接着读"的消费者，屏障是够的。对别人不够：

* CPU 映射一块 DMA-BUF 背后的纹理；
* RGA 去读同一块 DMA-BUF；
* NPU 通过 `rknn_set_io_mem` 绑同一个 fd。

这三个都不在那个 GL 上下文里，屏障对它们什么也不保证。发布"已就绪"会让它们读到
还没画完的像素——**而那不会报错**，只会让某几帧的某一块出现上一帧的内容。这条链
（GLES → DMA-BUF → RGA/NPU）正是板子上的产品路径。

所以补的是一整条：

* `platforms/providers/gles/fence.{hpp,cpp}` —— `eglCreateSyncKHR` +
  `eglDupNativeFenceFDANDROID`，把 fd 包成一个重写了 `state()`/`wait()` 的
  `CompletionSource`。**fd 是独占的复制品**，它比 EGLSync 和这个上下文活得更久，
  也可以从任何线程 poll——这正是它比"持有 EGLSync"好的地方。
* `Studio1211GlesCompute` 发布这个 fence，而不是立即就绪。
* 拿不到原生 fence 时退到 `glFinish` 再给立即就绪——那不是假装（glFinish 是阻塞
  完成），只是把等待搬到 CPU 上。**退了要能看出来**，所以有 `fenceSupported()`。

`CompletionSource` 随之变成可派生的（`state()`/`wait()`/`error()` 是虚的）。理由
写在 `completion.hpp` 的抬头：内核推进 fence，我们只能 poll；给每个 fence 配一条
线程去 poll 然后 signal 一个普通的信号源，一帧几个 fence 就是几条线程。

板子实测：Mali-G610（Panfrost）**有**原生 fence，`provider.gles.fence` 与
`recipe.studio1211.gles_compute` 都过。

`state()` **不阻塞**：查询状态的人可能正在决定"要不要等"，让查询本身阻塞会把那个
决定变成一次等待。测试里那一条只能"先问状态、再等"——顺序反了的话等待已经把它推
到终态，"不阻塞"就无从观察。

### 2026-09-12 三复核：P4 的三件

**HighPrecision 的 CoreML 模型与后处理。** 被替换的是 `DjiHighPrecisionPipeline`
加三份各约 150 行的 ObjC++（NNBackbone / NNFlow / PostProcesser）。三份只在
**名字与形状**上不同：指纹校验、解码、写 scratch、缓存、加载、描述校验、
strided 回读，全都是同一段。所以机制收成一份通用的 Core ML 执行器
（`platforms/providers/apple-coreml`），三个模型变成三张**表**。

收成一份的代价必须是零，而这一点由 `sdk.migration_high_precision_inference`
钉住：两帧、warp 与 blend 各一次，**逐位相同**（0/5898240 字节不同 ×6）。
跑两帧是必要的——首帧的 `isFirstFrame` 是 1，模型不信任上一帧的流场，只跑一帧
的话 `prepareFlowInputs` 的三帧滚动一次都没被走到。

资源的解码器**注入**给平台层：提取出来的模型是数据，但它的封装格式属于产出它
的那个产品——那是配方的知识。让"用 Core ML 跑模型"认识某一家的格式，下一个版本
换了格式就要改平台层。

**它是两个 stage，不是一个、也不是六个。** 一个不行：产品在 warp 之后、blend
之前施加光度补偿（Cylinder 在这条带之外用同一组增益，两侧要接到同一片颜色场
上），合成一个就把那个插入点关掉了。六个也不行：中间每一个产物都是张量——192
通道的特征、64 通道的迭代上下文——`ImageDescriptor` 表达不了，也没有别的 provider
能接手其中任何一步。**在能力不变、产物无法表达、也无人可接手的地方切开，得到的
不是调度自由度，是一串只能按顺序跑在同一个 provider 上的假 stage。** 这与 OQ101
那条链拆开的理由恰好互补：那里中间一步要的是另一种能力（NPU），两端是通用计算，
而边界上的东西都能表达。

**传统（PISFlowAB）配方。** 见上一条提交：它链 `Pano::RecipeStudio1211` 取被冻结
的数值入口，而 HighPrecision 不链——两者的理由是同一条、结论相反。

**尺寸声明成配方的能力限制。** `oq101Limits()` 把 960/1920/3840/7680 与
3840/6000/7680 两张表交出去，解析读的是同一份表。`postGeometries()` 同理给出
PostProcesser 的三套几何——那三个宽度与高精度的三个全景宽度一致，不是巧合。

### 2026-09-12 六复核：那份清单里的"设计不符合预期"，逐条

做完之后回头看，这几条里有一条是**真正的根因**，它一直藏在"只有主机域有真实
实现"背后。

**一、`ResourceInterop` 只有替身实现（已补）。** `platforms/interop/negotiator`
是第一个真实实现，四个域的 adapter（host / dmabuf / gles / metal）各自回答自己
能导出/导入什么。板子上 `dmabuf→gles` 是 `nativeShare`——那条零拷贝边是真的；
macOS 上 GLES 不可用，同一条边如实 `unsupported`。

**二、有状态的 provider 与 `ProviderRegistry` 共用实例（已修）。** 注册表发的是
`shared_ptr`，而 AI 合成、传统链、HighPrecision 都带跨帧状态。此前拦着这件事的
只有那三个头文件里的一行注释，而 `PreparedComposition` 能从同一份注册表造任意
多个会话。现在实现自己能说出 `requiresPerSessionInstance()`，`add()` 拒绝这样的
实例，`instantiateForSession()` 给每个会话现造一份。

**三、执行器只有一个分配器——这是根因（已修）。**

`StageExecutor` 从**一份** `DeviceResourceServices` 里取每个 stage 的输出面，于是
所有输出都来自同一个资源域。一个 Metal 或 GLES 的 stage 因此拿到的是主机内存的
租约，而 GPU provider 对那样的租约只能拒绝——**新链上根本不存在能跑的 GPU 路径**。

它一直看不出来，因为在此之前唯一有 `ResourceAllocator` 实现的域就是主机域：
单设备的计划里"按设备取分配器"与"只有一个分配器"完全等价。`MetalDeviceServices`
与 `GlesDeviceServices` 一落地，这条就立刻现形。

顺带露出两件小事：执行器无条件要求 `hostMappable`（GPU 纹理给不了这一位），
以及 `HostAllocator::allocateImage` 直接 `(void)access`——**这个接口参数从来没有
被任何实现看过一眼**。

**四、`StageRequirement` 表达不了逐输出的描述符（不改，记账）。**

`ComputeRequest::outputCount` 的抬头自己定了改的门槛：「已知的两个多输出 kernel
里，几张输出的描述符完全相同；真出现异构输出时再按那时的证据改」。今天仍然没有
一个 kernel 的多张输出彼此不同——prepare 与 motion 的尺寸不同，但那是**两步**，
不是一步的两种输出。改成逐输出的描述符要动 37 个文件、104 处，而换来的是一个
还没有消费者的表达力。按它自己定的门槛：不改。代价是多一个 stage 边界，而那是
看得见的。

**五、`InferenceProviding` 没有张量/缓冲通道（不改，记账）。**

这一条与十条同源：HighPrecision 的 warp→blend 之间传的是没有 `ImageDescriptor` 能
表达的张量（`[1,3,96,768]` 的遮罩、192 通道的特征），于是那份中间状态只能藏在
provider 内部。

但**加通道并不能改善它**。`inference.hpp` 的抬头已经把理由摆清楚了：那些张量
「没有别的 provider 能接手其中任何一步：它们全都跑在同一个 Core ML 实例上」。
把它们从租约里倒一圈再交回同一个实例，换来的不是调度自由度，是一串假 stage 加一层
没有消费者的接口。今天四个推理实现（host / Core ML / RKNN / HighPrecision）**没有
一个**需要缓冲进出——形状全是图进图出。按这个项目自己的规矩：不摆空壳。

真正该修的是那条**看不见的顺序约束**，而它不需要张量通道——见下面第十条。

**十、HighPrecision 的 warp→blend 顺序只在 provider 内部检查（已修）。**
`StageRequirement::dependsOn` 把它声明出来，`PlanCompiler` 在筛选实现之前核对。
图搭反了现在在**编译期**失败，而不是到第一帧才由 provider 报一句"没有待定帧"——那句
话指向一个看起来与顺序无关的原因。中间状态仍然住在 provider 里（那是上面第五条的
结论），而 `requiresPerSessionInstance()` 让它对多条流是安全的。

**六、`studio1211.cylinder`（colorAdjust=0）只有 host 后端（部分补）。**
GLES 后端补上了 **CPST 那个变体**，于是板子上的最后一步不再掉回 CPU。
colorAdjust=0 那条分支在两个 GPU 后端上都**没有对应实现**——DJI 的着色器总是应用
CPST。两个后端都如实拒绝它，而用例显式断言这条"故意的不同"：有人把它"修成一致"
（凑一组中性因子）时必须有东西会红。

**七、AI 四步只有 host 实现（未做，而且**不能只做一半**）。**

先纠正一句我先前写错的判断：GLES 侧**不是**"连平台层的着色器都还没有"。
`platforms/providers/gles/src/kernels/ai_resample.cpp` 已经在了，而 AI 四步里的前两步
恰好就是重采样——`ai_prepare` 是 `prepareAiFlowModelInputs`（seam → 960×96 模型输入），
`ai_motion` 是 `resampleAiFlowMotion`（模型输入 → 产品网格），后者直接就是
`gaussianResampleRgba8`。所以这两步"接一下"是真的可行。

**但只接这两步会让板子变慢，不是变快。** 三个量摆在一起就看出来了：

* 那两步的产物很小：prepare 两张 960×96（0.7 MiB）、motion 两张 480×48（0.2 MiB）；
  真正贵的是 compose，它吃两张 7680×768 的 seam（45 MiB）、出一张 22.5 MiB
  （数字来自 §7.2 那次实测）。
* 板子上的推理在 **NPU（RKNN, DMA-BUF）**上，而协商方量到 **`gles→dmabuf` 是
  `unsupported`**（Mali 这边没有 `EGL_MESA_image_dma_buf_export`；
  `interop.real_domains` 里那条断言就是它）。
* 于是 prepare 落到 GLES 之后，它的产物要进 NPU **只能经主机搬一遍**——而现在
  全在 host 的那条路根本不需要这次搬运。

所以这一条的正确形状是**四步一起**（或者说：由 compose 决定），而 compose 不是
重采样，它是接缝寻优 + 融合那一整套算法。它仍然要单独立项，但**理由不是"缺着色器"，
是"部分迁移是一次退化"**——而这个理由是量出来的，不是估的。

**八、执行器按约定跳过编解码 stage（已修）。** `dispatchCount()` 比计划少，可能
是设计（那两种由会话驱动）也可能是缺陷（漏了一步），而只有一个数字时两者分不开。
`executableStageCount()` 把设计那一半说出来，`run()` 成功返回前核对这一条。

**九、Apple 的行并行没有嵌套内联那道闸（已修）。** Linux 那条路由
`HostWorkerPool` 的 thread_local 标记拦住，Apple 走 `dispatch_apply` 的那条没有，
于是同一段嵌套代码会被超订成 N×N。数值不变、只有吞吐变，而且只在一个平台上变
——最难发现的那种形态。

**十一、`textureScale` 在三个后端上不一致（已修）。** host 拒 `!= 1`，Metal 接。
而计划编译**看不到参数字节**：选谁全凭注册顺序，于是同一份请求在两台机器上的
结果不同。现在配方层的三个后端都只接 1；平台层的 kernel 仍然保留这个参数，那是
它自己的契约（GPU 着色器里真有这条缩放）。

**十二、没有 provider 填 `NativeLayoutToken`（已修）。** 生产者是 MPP 的原生输出：
`AdoptedDmaBufTable` 把解码器的 AFBC 缓冲登记成租约时，`layoutTokenFor` 给它一个
带 DRM modifier 的 token，同时**不声明 `hostMappable`**（按线性解读一块 AFBC 会得到
一张错位的图）。板子上 `sdk.native_decode_chain` 打出的布局是
`interop.dmabuf#576460752303423553`，即 `0x0800000000000041`。

### 2026-09-12 六复核：清单里"必须解决"的两条数值决定

**D-6（RGA 的 YUV→RGB 按 BT.601）**：~~数值决定仍然悬着~~ —— **已改正**（见第 6 节
D-6 那一行：色彩空间字段属于**目的**通道，legacy 写在了源通道上因而被静默忽略）。
下面这段记的是改正之前那一天的状态，保留是因为它说清了"旁边那个洞"为什么必须先修：——目的描述可以声明 `matrix = bt709`，而 `supports()` 从来不看
这一项，于是这条路会**接受**那份声明然后交出 BT.601 的像素。现在
`ColorSpec::Matrix` 有了 `bt601`（契约此前表达不了硬件真的在做的事），
`rgaActualMatrix()` / `rgaMatrixAgrees()` 是请求的纯函数，`supports()` 据此拒绝
不相符的声明。D-6 真落地时要改的是这一个函数加 `rga_im2d.cpp` 里那两行。

**D-7（RK3588 上的 .rknn 与原模型不相关）**：判据已经齐了（Core ML 跑转换前的
模型，与 CPU 复刻相关 1.0000，所以嫌疑全在转换或它在 RK3588 上的执行）。剩下的
是重做一次转换并用真实素材验证——那需要一次立项，不是重构的一部分。契约测试里
的 D-7 tripwire（`agreement < 0.9`）钉住的是**当前的实际行为**：转换修好的那一刻
它会失败，逼这件事被看见。

> **2026-09-13：修掉了，tripwire 也如预期地红了一次。** 结论与这段的判断只差一处：
> "重做一次转换"不够——重做出来的模型行为完全一样（此前量过）。真正的下一步是把图
> **截断**成五段分别对拍，那把嫌疑从"转换或执行"收到了**一个算子边界**：
> `align_corners` 在 RKNN 2.3.2 里没有 NPU 目标，而那一次，一个夹在两个 NPU 算子之间
> 的 CPU `Resize` 在板子上交出来的是**零**（**不是"CPU 算子都会归零"**，见
> behavior-baseline §4.4 的更正：同位置的 CPU `Reshape` 算得对）。修法是在导出侧把四步上采样写成两次常量矩阵乘（等价，
> 且留在 NPU 上）。板子上真素材：相关 −0.2001 → **1.0000**。见
> [behavior-baseline §4.3](validation/behavior-baseline.md)。

### 2026-09-12 七复核：板子上的零拷贝链，以及它剩下的那一半

做完的是**消费侧**：`Studio1211GlesCompute` 现在能直接采一块 DMA-BUF 的两眼
（EGL 导入成外部纹理），而此前它只收 `kGlesDomain`。这件事的形状值得记下来，因为
它是"接缝从来没有被穿过"的又一例：

* 协商方对 `dmabuf → gles` 早就给出 `nativeShare`（板子实测，Mali-G610 有
  `EGL_EXT_image_dma_buf_import`），
* 平台层的 `PanoRectBindings::external` + `DmaBufImportCache` + 改写出来的外部采样
  着色器也早就有，而且与旧实现逐位对照过，
* 可**这条边在 `ComputeProviding` 上用不上**——中间那一层没接。于是三样各自都
  "好了"，合起来仍然跑不通。

用例里最要紧的一条是 `dmaBufImportCount() == 2`：它是"零拷贝真的发生了"的唯一
证据。只断言"跑出了图"的话，一条悄悄经过主机内存的路同样跑得出图。

**产出侧随后也补上了。** `MppVideoDecoding` 原先只接 `hostP010`，抬头写着为什么：
「出的是 DMA-BUF，那需要一个 DMA-BUF 资源域——与 GLES 域的导入是同一件事的两端。
**先不摆空壳**」。那个前提满足之后，三件事一起落地：

1. **`AdoptedDmaBufTable`——收养外来 fd 的所有者，不是池。** 它不分配、不复用，
   做的是登记：给外来缓冲一个 AllocationID 与 generation，让租约那套所有权规则管住
   它；释放时把整条登记删掉，因为那块内存由 `Image::lease` 决定何时真的释放——
   收养不等于占有。**每次收养发新号**：给旧号会让按分配身份缓存的 EGL 导入交出上
   一帧的纹理。
2. **`ImageSource`**：消费侧只需要"把描述符换成原生 `Image`"。写成
   `DmaBufResourcePool&` 的那一刻解码器的帧就进不去了——那些缓冲不是分配来的。
3. **AFBC 带上 `NativeLayoutToken`**（producer = 这个 adapter，payload = DRM
   modifier `0x0800000000000041`），并且**不声明 `hostMappable`**——那一位不是
   "方便与否"，是"读出来对不对"：按线性解读一块 AFBC 会得到一张错位的图。这同时
   消掉清单里的"没有 provider 填 `NativeLayoutToken`"：协商方一直在读它
   （目标域的 `canImport` 会看布局），此前只是没有生产者。

于是板子的链现在是端到端零拷贝：**MPP 解码 → DMA-BUF(AFBC) → GLES PanoRect →
GLES Cylinder**。走 hostP010 的那条路一帧要搬一次 8K P010（60 MiB），它唯一的用处
是没有 GPU 时的功能基线。

`sdk.native_decode_chain` 问的是一个**不能靠"跑出了图"回答的问题**：那一帧到底有
没有经过主机内存。三条证据——面在 `kDmaBufDomain` 上、AFBC 带非线性布局且不可主机
映射、`dmaBufImportCount()` 增长。

链上仍然**掉回 CPU 的只剩 AI 那四步**：它们只有 host 实现，而 GLES 侧连平台层的
着色器都还没有。那是这条链剩下的唯一一段。

### 2026-09-12 八复核：组合根，以及它一装起来就撞到的那件事

清单里"新架构不在产品路径上"剩下的那一半是**没有任何一层能把它装起来**。

架构的每一层都刻意不认识别的层：配方不认识 provider，provider 不认识配方，运行时
不认识两者。这是对的，但推论也跟着来——**装配这件事没有归属**。于是在此之前，唯一装
得起来的地方是测试文件里一段段手写的夹具，"新架构能跑"这句话只对测试成立。

`assembly/` 是唯一允许同时依赖 `platforms/` 与 `plugins/` 的目录（前者不许依赖后者），
这正是"组合根"的定义。两层：

* `Machine::probe()` —— 这台机器上**有什么**：主机域 + GPU（Apple 是 Metal、Linux 是
  GLES）+ DMA-BUF + RGA + 编解码 + 四个域的跨域协商。它**不会因为缺某个后端而失败**，
  缺什么写在 `report()` 里，而每一条"没装"都要说得出原因——"没有 RGA"与"有 RGA 但没有
  DMA-BUF 可喂"是两种不同的下一步。
* `registerStudio1211()` —— 这次导出**用哪份素材**。分开是因为同一台机器可以跑不同
  版本的资源，同一份资源也可以在不同机器上跑。

两条设计决定值得单独记：

* **设备号写死**（host=1、gpu=2、dmabuf=3）。自增会让同一份配置在装了不同后端的两台
  机器上得到不同的计划指纹，而指纹是"这是同一条计划"的唯一判据。
* **显式关闭是产品功能，不是调试开关。** P3 出口门要验"没有 GPU / RGA / DMA-BUF"时的
  行为，那要能从选项里关，而不是靠找一台缺那样东西的机器。

**它一装起来就撞到了一件此前没人撞过的事。** 一个 `MetalContext` 只有一个默认库，而
PanoRect 与 Cylinder 各有自己的着色器源码，两份都定义了 `panostitchkit_valid_uv`
——拼进同一个库直接编译失败。两份源码各自都编得过，Metal 的两个用例也都绿，只是**从来
没有人把它们放进过同一个库**。加包含保护即可，而那个错误本身就是这一层存在的理由：
它是"接缝从来没有被穿过"的又一例，而这一次穿过它的正是装配。

板子上装起来的是 host + GLES(Mali-G610) + DMA-BUF + RGA + MPP——全套后端第一次在一个
对象里。用例里最要紧的一条是：`Machine` + `registerStudio1211` 之后**不写一行夹具**
就能把 OQ101 的六步图编成一条计划。

顺带补上了 Linux 的**输出口**：此前编码侧只有 Apple 一个工厂，于是板子上的
`PanoramaSession` 即使解得了码、拼得出画，`openEncoder()` 也开不出编码器。
`MppVideoEncoding` 与被替换的 `MppHevc8Encoder` 在板子上逐字节相同。

**离 P5 还差什么**（写清楚，免得"组合根有了"被读成"CLI 可以搬了"）：

1. 每帧的 **EIS 网格与 rolling 矩阵**要有人算。它不产图像，所以不在 stage 图里
   ——`Oq101Bindings` 收的是算好的结果。
   * **rolling 网格那一半做完了**：`Oq101GeometryDriver`（`oq101_geometry.hpp`）。
     这一层只有顺序与两份跨帧状态（温度滤波、level-2 网格缓存），算法都在别处也
     都各自逐位对照过。它守住四件不报错就发现不了的事：逐帧旋转写进基准相机的
     **副本**、温度滤波在网格之前、level-2 命中后忽略逐帧输入、失败的一帧不推进
     任何跨帧状态。
   * 它**不认识容器**：姿态由调用方先采好（`sampleSliceAttitudes` 配
     `panoRollingSliceProfile`），与 `eis_runtime.hpp` 立的是同一条界线。
   * `recipe.studio1211.oq101_geometry` 的十四个变异抓住十三个。第一轮只抓住八个
     ——五个漏掉的全是**夹具不足**，而且每一个都指向一类真实的接线错误：两路的后置
     外参都是单位四元数时 master 与 slave 的旋转表**一模一样**，于是"两路接反"可证
     等价；拿新驱动的第一帧去比老驱动的第二帧，跨帧状态本来就不同，于是"把温度
     补偿开关写死成 true"不可观测；等等。剩下那一个（温度状态不用候选而直接改真
     状态）在当前失败面下**可证等价**：温度之后只剩网格一步，而它的失败路径都在
     温度之前就被拦住了。结构保留，理由写在源码里。
   * **全局视图矩阵那一半也接上了**，在同一台驱动里：片段级的 D 只算一次
     （`buildEisDefaultDirection(frame0 的姿态组)`，由调用方给，因为驱动不认识
     容器），每帧只重算 E 再合成 `(C^T·(D·E)·C)^T`。每帧重算 D 不会报错，画面会
     跟着相机慢慢转过去——增稳失效，不是出错。帧号强制从 0 严格递增，与旧
     stabilizer 的规矩一致。
   * 二十个变异现在全部被抓。加上全局那一路之后有两件事变了：一是**温度状态的
     候选/提交从"可证等价"变成载重的**——网格之后终于有了可达的失败
     （`composeEisAndHorizontalRotation` 与 Studio 视图矩阵的有限性检查），这正是
     当初保留它的理由；二是 Studio 视图矩阵那道有限性检查需要一个**有限但过大**
     的 D 才测得到（`D*E` 先收窄到 float，1e300 收窄成 inf），NaN 那一档会被
     上游先拦住。
   * 还有一行确认是**不可观察**的：`reset()` 里清温度滤波。reset 之后帧号必须从 0
     重新开始，而帧号 0 直接采用输入温度、不读上一温度。保留它是因为 `reset()`
     的契约是"等价于销毁并重建"，删掉之后这两条入口只在"帧号 0 恰好不读上一温度"
     这个前提下才等价。理由写在源码里。
2. **逐列颜色补偿的七张表**要有人算并上传。它们是 `cylinder_cpst` 的输入，不是某个
   stage 的产物。
   * **算与摆已经做完。** `compensation_tables.hpp` 是这七张表的槽位与打包格式的
     **唯一**一份定义：枚举 + 通道数 + 名字 + `cylinderCpstImageIndex()`，host / Metal
     / GLES 三个适配和两个 GPU 用例现在都从这一份取，不再各写一遍下标。
     `buildColumnCompensation()` 把一帧求解结果摆成 `ColumnCompensationView`，并复刻
     旧实现那条 `ceil((extent-1)*height)` 的帽长算式（单独一个 .cpp 并关掉浮点收缩：
     旧的 `buildRenderFrame` 顶上就写着 `#pragma clang fp contract(off)`，重组成 fma
     会让帽长差一）。`sdk.migration_column_compensation` 拿旧实现**自己的**分析结果
     喂新组装，再按 host 适配拆表的顺序拆回来，与旧的 `cylinder_cpst` 三帧 × 十行逐位
     相同；九个变异里八个被抓，剩下那个（`extAlphaHeight` 读 caps 长度而不是算式）在
     帽长对照存在的前提下**可证等价**。
   * 这条路**没有边缘表**，那不是还没做：旧实现的注释指明
     `ai_compensateWarpedSeams 0x4ed98..0x4ed9c` 把 load 出来的 s0 当 d0 存，高 32 位
     清掉了 Stitcher +0x14c，于是那个 getter 省略全部 edge key；
     `test_compensation_images.cpp` 与 `test_high_precision_compensation_parameters.cpp`
     早就把这件事钉成了断言，新的对照也断言了它。
   * **"上传"也通了。** 它撞到的契约缺口记成 D-9：`ResourceAccess` 只声明了到主机
     的方向，上行是每个 provider 自己的入口，于是没有任何中立层能把一张表送上 GPU。
     协议补齐之后有了一份中立的 `pano::DomainUploader`，`Machine::uploaderFor()` 是
     组合根入口；三个用例里那三份手写的七步上传全部删掉。`assembly.machine` 现在
     **真的把七张表送上这台机器的 GPU**——那是这一项的出口门。
   * **遮罩那一路也通了**：`resources.hpp` 的 `resolveStudio1211Resources` 与
     `loadOq101PanoRectMasks` / `loadOq102PanoRectMasks`。在它之前，两张遮罩是新链
     **唯一还在靠旧实现读素材**的地方，所以 `Oq101BindingResources` 只能在用例里
     手工造。`sdk.migration_pano_rect_masks` 与旧实现逐字节对照，十二个变异全部被抓。
   * 两处**故意的差别**都写进了断言：新解析器**不回退**到构建期常量
     `PANOSTITCHKIT_DJI_1145_RESOURCE_ROOT`（资源根是配置的一部分，回退会把"用哪份
     素材"藏进编译）；新加载器只写 1.2.11 的最终映射，不保留"先按 1.1.45 读、再交换
     两路并清 sRGB"那两步——那一步没有消费者。
   * 那一轮里四条拒绝路径的变异第一次全都没红，原因同一个：**拿真树去试**。把真树
     的根换成一个文件之后，后面每一级都解析不出来，于是"是不是目录"这条检查怎么改
     都还是拒。补了一棵合成的空树（别处全合法、只有一处类型不对）之后四条才都单独
     可观测；"空根"那一条确认是被 `canonicalDirectory` 的非空检查**顺带拦住**的，
     它换来的是说得清的理由，所以用例改成断言那句理由。
   * **三样也拼起来了**：`assembly/studio1211_bindings.hpp` 的
     `uploadOq101ClipResources`（每片段一次的两张遮罩）与
     `uploadOq101FrameResources`（每帧的网格与七张表）。它住在组合根而不是配方里，
     因为"把主机字节送进设备域"要同时握住那个域的分配器与映射口。十四个变异抓住
     十三个；漏掉那个（遮罩码值数量不核对）确认**走不到**：唯一的调用方喂的是加载器
     的输出，而加载器已经保证了那个长度。留着它是因为少了它就是一次越界读，而越界
     读既不报错也不一定崩——理由记在源码里。
   * 顺手改掉一条**写错的注释**。`Oq101BindingResources::masterTexcoord` 原先写着
     "与 PanoRect 的网格不是同一对：那一对是投影用的，这一对是柱面采样用的"。那是
     错的：旧实现把同一个 `rolling_mesh` 同时交给 `render_views` 与 `render_final`，
     两边都按 meshWidth×meshHeight 的 `PanoMeshTexCoord` 解释。这条注释的代价是让人
     去算第二份 8K 网格，算出来还与第一份逐位相同。
3. **容器两端**的接线（OSV 解复用 → 会话 → MP4 封装）。两个插件都在，缺的是驱动。
   * **搬运做完了**：`assembly/clip_transport.hpp` 的 `transportClip`。它钉四件不
     报错就发现不了的事：背压是信号（`submit` 的 `wouldBlock` 要先排空再重试同一个
     包，不能当错误也不能把包丢掉）、音频要**立刻**透传（封装器的音频前缀缓存只有
     4096 packet / 8 MiB）、EOF 之后的顺序是 `session.finish()` → 取干 →
     `sink.finish()`、卡住要报错而不是安静地转到天荒地老。
   * **它取三个端口而不是直接吃 `Demuxer`/`HevcMuxer`/`PanoramaSession`**，理由是
     可验证而不是可替换：上面那四件事只有用替身才测得到，而真素材那条路要等绑定
     装配齐（遮罩、网格、七张补偿表）才跑得起来。在那之前提交一段没人跑过的循环，
     正是这个仓库反复撞到的那个形状。真家伙那一条是同一个函数的另一个重载，它自己
     按源的时基、帧率、颜色学与音轨建 muxer。
   * 十二个变异全部被抓（"卡死保护去掉"那一条是**挂住**——一个转不完的导出比一条
     错误更难查，所以挂住也算命中）。
   * 顺手删掉一条**永远走不到的分支**：`drain` 里原先同时接受 nullopt 与
     `wouldBlock` 错误两种"尚未就绪"，而 `PanoramaSession::tryReceiveSample` 只会
     给 nullopt。端口的注释现在把这件事写死了。
   * 还差的是**真素材那一趟**：它要一条 decode→…→encode 的计划加上装配齐的绑定，
     也就是第 2 项剩下的那半和第 1 项的产出。
4. 一条**端到端对拍**：新链的导出与 `b31bddd` 的逐字节比较。在那之前不能说"搬完了"。
   * **前置条件已经齐了**，而且已经跑通一条：`assembly.oq101_end_to_end` 从
     `Machine::probe()` 出发，走 `registerStudio1211` → `Context::prepare` →
     `makeFrameSession` → 装配好的绑定，**不写一行夹具注册**跑出一张全景，遮罩是从
     资源根读的真遮罩。`recipe.studio1211.oq101_chain` 证明的是"这六步接得对"，
     这一条证明的是"产品路径能把它们接上"——两件事。
   * 为此给 `Oq101Bindings` 加了 `attachments()`：`PanoramaSession` 也按 stage 收
     绑定，但它住在 Kit 里，让配方去认识 Kit 只为多一个 `attachTo` 重载，是把一层
     依赖换一行代码。
   * 顺手修掉一个会在很远处才失败的默认值：`Oq101BindingResources` 的相机号默认是
     **0/1**，而 `Identifier::valid()` 说 0 是"未指定"、`CameraDescriptor::valid()`
     直接拒绝它——跟着默认走的调用方造不出 rig，而那个失败发生在 `CameraRig::make`，
     离默认值很远。改成 1/2，并让 `Oq101BindingResources::valid()` 要求两个号都合法。
   * **那条计划也有了**：`Oq101GraphOptions::transcode` 在六步前面加一步解码、后面
     加一步编码。位置是契约——`PanoramaSession::decodesInput()` / `encodesOutput()`
     看的就是第一步与最后一步的能力，放中间不会报错，只会让会话以为它不该收编码
     样本。`assembly.oq101_end_to_end` 现在验到：这条计划在一台开着编解码的机器上
     编得出来，会话报的形态是"从解码开始、到编码结束"，而且**已解码的观测那条口
     是关着的**（形态真的改变了行为，不只是两个布尔翻了一下）。
   * 三个开关同时改成了结构体 `Oq101GraphOptions`。四个相邻的 bool 参数是个已知的
     陷阱：调用处 `(config, false, true, false)` 读不出哪个是哪个，而接错两个不会
     报错——它只会换一条计划，而那条计划照样编得出来。位置参数的旧入口保留并转调，
     用例断言两个入口给出同一张图。
   * 十个变异全部被抓（其中"解码放到最后"那一条第一版写成了 `std::swap(a, a)`，
     那不是变异；改成真把那段搬到编码之后，八条断言一起红）。
   * **真码流那一趟通了**：`assembly.oq101_transcode`。码流是用例自己用 VideoToolbox
     现编的（两只眼各四帧 HEVC），喂回去走完八步计划，出来一个真的 MP4。
   * 连起来之后立刻炸出**四件此前没人问过的事**，前两件是每次导出都在丢帧：
     1. **`PanoramaSession::finish()` 把排空时取出的样本扔掉。** 它为了完成排空自己
        把管道推到底（`tryReceiveSample()` / `tryReceive()`），却只看"有没有"、不留值。
        编码器重排序窗口里的那几帧就此消失。**丢帧不报错**：文件是合法的，只是短了。
     2. **`finish()` 从来不排空解码器。** `joiner_.endOfStream()` 在解码器的重排序
        窗口还压着最后几帧时就被调用，那几帧永远不会变成观测。
        四帧进去只出两个样本，就是这两件加起来的结果（修完是 4/4）。
     3. 硬件解码器交 P010、硬件编码器只收 P010，而这条链中间全是 RGBA16Float——
        于是转码那条图必须自己带**解包与打包两步**（`studio1211.p010_decode` /
        `p010_encode`，数值走已对照过的 `convertP010ToRgba16Float` 那一对）。旧实现
        里这两次转换在 stitcher 之外，由驱动解码器的那一层做；新架构把解码放进了
        计划，转换也就必须在计划里有位置。
     4. **`HostAllocator::allocateImage` 自己用 `bytesPerPixel` 算预算**，而那个函数
        不认识 4:2:0 半平面（返回 0）——于是一张 P010 面在池里分得出来、在分配器里
        被拒。尺寸的算式现在只有一份（`HostResourcePool::imageByteSize`）。
   * 九个变异全部被抓，但其中"在解包那一步把两眼互换"一开始是漏的：它**等价于在
     源头互换**，而用例原本只有"对调之后字节不同"这条相对比较——相对比较对这类错误
     是盲的。补了一条绝对的：直接调那个绑定，按 allocation 号认面。
   * **元数据那一半也接上了**：`assembly/studio1211_geometry.hpp` 的
     `makeOq101GeometrySources` / `makeOq101FrameAttitudes`。配方那一层刻意不认识
     元数据（`Oq101GeometryDriver` 收的是已经采好的姿态），于是"哪一帧、怎么插值、
     哪个字段"这件事此前没有归宿。`assembly.studio1211_geometry` 用合成元数据跑通
     三帧网格，十二个变异全部被抓，其中四条是这一层特有的坑：
     * **温度的两条时间轴按轨道序号取，而 0 是 slave、1 是 master**（旧实现就是这么
       接的）；接反不报错，两颗镜头各自往对方的方向修。
     * ITD 必须用 `eisItdValue`（已修正的那一个），不是 `clip.itdValue`；用错整条
       时间轴反向。
     * 每帧的 vsync 相位与曝光时长要用**那一帧的**；用片段级的一份会让时间轴偏一个
       常量。
     * 机型分派按 schema 走：10.2.0 读相机-IMU 的布尔位，10.1.0 读标定温度是否 >=1。
   * 顺带钉正一条关系：**全局那一路与切片表的第 1199 项在产品几何下重合**——参考下标
     1199 正是 `240 + (1920-1)/2`，对应的行就是全局采样器写死的"1920 行域的中心
     959"。用例第一版断言的是"两者不同"，那句话只对到一半（两条代码路径不同，但在
     sliceExtent == 1920 下算的是同一个时刻）。仍然单独采一次，因为全局那条不看切片
     profile。
   * 夹具的**量级本身是一个前提**：第一版把 LRO 随手写成 9，于是整帧读出只有 34.56 µs
     ——远短于 1 kHz IMU 的一个采样周期，2400 条切片全部落在同一对姿态之间、逐位相同，
     "采样位置算错了"因此不可观测。LRO 是每行的纳秒数，对 30 fps 的 3840 行在 8600
     这个量级。
   * **全局旋转那一步此前整个缺着。** 旧实现在 Cylinder 之后还有一步（GLES 那条单独
     调 `renderGlobalRotationRgba16Float`，Metal 那条与 Cylinder 融进一次调用），而新链
     的 `cylinder_cpst` 参数块里没有旋转矩阵，于是谁都没做——交出来的全景没有经过增稳
     与坐标基变换。**不报错，画面只是朝向不对。** 现在它是
     `kOq101GlobalRotationStage`，`Oq101GraphOptions::globalRotation` **默认为真**
     （它是产品链的一部分，不是可选后处理）；位置参数那条旧入口刻意保持六步，用例
     断言这个"故意的不同"。做成单独一步而不是塞进 Cylinder：塞进去要改那个 kernel 的
     参数块，而它的数值被逐位迁移测试钉着。
   * 配套补上 `makeOsmo360GlobalRotation`：从**已经合成好的** Studio 视图矩阵接着做
     （收窄到 float、再乘 `Ry(-π/2)` 与用户旋转）。`D*E` 的收窄顺序是契约，让它在
     `composeStudioViewMatrix` 与 `composeGlobalRotation` 两处各算一遍就是留两份可以
     分叉的事实。`sdk.migration_osmo360_global_rotation` 与旧实现逐位对照，四组 seed ×
     两种用户旋转，拒绝路径（NaN / 超出 float 范围 / 退化）也在同一处拒绝。
   * `assembly.oq101_end_to_end` 现在跑**两帧**，只换旋转矩阵：过半的半字必须不同。
     四个变异（矩阵不进参数块、绑定不挂、图里不加、kernel 忽略矩阵）全部被抓。
   * **补偿求解的逐帧驱动也有了**：`CompensationFrameDriver`（构造 → 分析 → 摆成
     view，跨帧状态整份换出去、失败不推进、alpha 布局片段级只建一次）。
     `recipe.studio1211.compensation_driver` 的七个变异抓住六个；漏掉那个（先换状态
     再摆 view）确认**可证等价**：分析成功之后 `buildColumnCompensation` 不会失败。
     理由与"哪天在它之后再加一步就立刻载重"一起写进了源码——几何驱动那边正是这么
     发生过一次。
   * 变异里"alpha 高度用 renderHeight 而不是 extentHeight"一开始是漏的，因为用例
     从没传过非零的 `extentHeight`（两者相等）。补一组之后立刻抓住（帽长 344 vs 172）。
   * **那件"有设计分歧"的事已经拍了，而四条出路一条都没选。** 记下来的四条
     （侧通道递出 / 每帧两趟计划 / 用上一帧的统计 / 给 `StageRequirement` 加多描述符
     输出）都建立在一个错误前提上：七张表要么是 stage 的产物，要么得绕过 stage 的
     输出契约。**答案在参考实现的形状里**：1.2.11 的 `DjiAiOverlapStitcher::process`
     在 AI 对齐 warp 之后做**一次**补偿分析，那一次的产物有两份——`parameters`
     （逐行 alpha、交错列增益、边缘增益）喂补偿融合，`cylinder_cpst`（七张表）喂柱面。
     所以七张表从来不是某一步的输出面，而是**这一次分析的第二个产物**；而"每帧的
     配方数据怎么进到 stage 里"本来就有一条正路：`StageBinding`。遮罩、网格、texcoord
     走的就是它。
     - `AiCompensationDriver`（一个片段一份）把常规 CPST 与边缘两条分析串起来，
       边缘那条先算后提交，任一条失败时两份跨帧历史不会错开一帧（参考实现用
       "两个首帧标志必须相等"表达这条，这里用帧计数，更强）。
     - `AiCompensationAnalyzing` 是拼接编排的口：要分析的是 warp 之后那一对，
       而它只在 `stitchAiFlowSeamsWithFlow` 内部存在，调用方没法预先算好递进来。
     - `CompensationTableExchange` 是配方内部的一次交接，三步守卫恰好就是执行器
       本来的顺序：绑定 `expect(frame)` → provider `publish(tables)` → 下一步的绑定
       `take(frame)`，取走即清空，帧身份用整个 `FrameID`（只用序号会让 seek 之后的
       第 5 帧与上一段的第 5 帧看起来是同一帧）。
     - 组合根这一侧是 `attachOq101Compensation`：它必须从**会话自己的**注册表取那个
       每会话一个的 AI 实例（`PanoramaSession::providers()`），因为每会话的实例是
       `instantiateForSession()` 之后才存在的。取错了不报错，只会让柱面那一步每帧都
       说"没有可用的分析结果"。
     - `recipe.studio1211.oq101_compensated_chain` 与 `assembly.oq101_end_to_end`
       各跑一遍带补偿与不带补偿，断言两张全景**不同**（8450 / 32768 与
       18233 / 32768 个半字）——否则"补偿接上了"可以由"补偿是恒等的"意外满足。
     - `sdk.migration_ai_compensation` 把那一次分析钉在旧实现的产品入口
       `processForRender` 上：三帧、两个产物、全部逐位相同。八处变异抓住七处，
       漏掉的 `includeDsp` 可证等价（它只填 `columns.dsp`，两个产物都不读）。
   * **顺带炸出一处一直没被走到的契约分歧。** 产品这条路没有边缘表，于是
     `edgeExtAlphaHeight` 恒为 0；而 stage 的图像输入数固定十张，那三张边缘表只能是
     1 宽的占位。host 适配此前把占位当数据拆出来，payload 的 `validate()` 因此拒绝
     整帧（"edge 高度为零但 edge 数据非空"）——那条拒绝是对的，是拆的那一步不该拆。
     既有的 metal / gles 用例都只喂过**非零**的边缘高度，所以它从没显形。现在按高度
     为零跳过，并核对那三张真的是占位：真的边缘表配上 0 高度说明少写了一个参数，
     静静忽略会让边缘补偿整段失效而不报错。两个 GPU 后端的着色器本来就按
     `edge_ext_alpha_ratio > 0` 门控，与这一条一致。
   * **真素材那一趟跑了，而它一次炸出五个缺件。** `pano-export`（只链新目标、不认识
     旧库）在一条真 OSV 上走 Machine → 计划 → 会话 → 配方绑定 → `transportClip`，
     产出 7680×3840 HEVC Main 10。素材是 **oq102（Osmo 360 II）**，455 帧。
     逐条记下来，因为每一条都是"链路通但数值不对"的那一类：
     1. **计划里记了跨域连接，执行器不搬。** 编译会算出"这条边要经主机"并计入预算，
        而执行器把上一步的输出原样递给下一步——GPU 适配如实拒绝（"输入图像无效或
        不在 Metal 资源域上"），而那条拒绝是对的。后果是**混合域的计划从来跑不
        起来**，而产品的计划恰恰是混合域的。链路用例全是单域的，所以它从没显形。
        补上 `pano::DomainTransfer`（同域原样返回、host↔设备各一条、设备间经主机）
        与执行器里那一段，跨域字节数记在 `transferredBytes()` 里。
     2. **PanoRect 渲染的是整幅，而产品要的是中央那一条带。** 参数块里根本没有
        "全幅高度"与"首行"两个数，三个适配都写着 `firstRow = 0; rowCount =
        outputHeight`——于是整个球被压进 768 行。旧实现传的是 `seam_width / 2` 与
        `seam_first_row`。补上 `panoramaHeight` / `firstRow` 两个字段。
     3. **oq102 的两路几何角色是交换的。** 旧实现在十几个调用点各写一遍
        `product_schema == "oq102" ? slave : master`；新架构一处都没有。现在由
        `studio1211EyeRolesSwapped()` 说一次，组合根据它决定哪一路码流喂哪个
        CameraID。弄反的样子是一个半球上下颠倒。
     4. **Metal 的全局旋转着色器没人注册。** 它是预编译 AIR（常数按位型取自提取
        出来的 `.air.ll`），此前只有迁移对照喂过那份 AIR。现在 provider 自己在
        构建期生成并内建，`prepareGlobalRotation(context)` 幂等注册。
     5. **非 Apple 平台缺一条桩**，见 `check-boundaries.sh --rule
        platform-stub-parity`（这一条现在是自动检查）。
   * **第六个缺件，也是那些黑楔子的真正原因：AI 那四步收到的两眼是反的。**
     PanoRect 的输出顺序是 `[0]=lower/master、[1]=upper/slave`（host 适配里写明
     了"按 camera 序号"），而 AI 那条链的入口签名是 `(upper, lower)`
     （`ai_flow.hpp`），旧实现也是 `processSourceSeamUnlocked(views.upper,
     views.lower)`。绑定直接按 `{seams[0], seams[1]}` 递过去，于是两只眼在融合里
     的角色互换——**不报错**，成片上是鱼眼有效圈边界上一圈黑楔子加整体偏暗。
     换成 `{seams[1], seams[0]}` 之后与旧实现的 PSNR 从 **20.3 dB 跳到 32.5 dB**，
     目视已无差别。
   * **定位它的过程本身是一份清单：每一段都在真素材上与旧实现比过。**
     `sdk.real_material_geometry`（缺 `PSK_OSV_MATERIAL` / `PSK_DJI_RESOURCE_ROOT`
     时跳过）逐段对照，全部逐位相同：
     - 每帧网格（28800/28800 点、四个行区间）；
     - 两张遮罩的字节（3686400/3686400）；
     - PanoRect 的覆盖（全白两眼喂两侧实现，5898240 像素全同，不透明数也同）；
     - Cylinder（全白两眼与 seam，7680×3840 全同，两侧都**没有**一个黑像素——
       所以黑楔子不是 UV 出界，这一条排除了当时最像的那个嫌疑）；
     - D、E、studioView 与最终的全局旋转矩阵（9/9 项相同）。
     另外在链外量过：解码（两只眼与 ffmpeg 的解码逐通道差 <0.01）、编码（我们的
     MP4 解回来与编码前的面差 <0.1）、遮罩配对（对调无影响）、逐列补偿（关掉只差
     0.5%）、推理后端（换成产品用的 Core ML 毫无变化）。
   * **那条"分析上排除的假设"是错的，而它就是 macOS 上最大的那笔残差。**
     （2026-09-12 订正）此前记的是：新图把柱面渲在 `outputWidth × outputHeight`，
     旧实现渲在 `cylinderWidth × cylinderHeight`（3840×2160）再由全局旋转放大，
     两者**几何等价**（柱面按归一化坐标采样，旋转按 `outputHeight /
     (outputWidth/2)` 做纵向 aspect 修正，输入一侧按归一化读），所以"差别只有
     分辨率"。几何确实等价，**采样不等价**：渲在 7680×3840 上的柱面比产品那条
     多一倍采样、少一次双线性放大，于是成片比产品**更清晰**——而"更清晰"在对拍上
     就是整幅的宽带差异。真素材上十帧一律 `mse_y ≈ 300`（37 dB）；把柱面改回
     `cylinderWidth × cylinderHeight` 之后第 0 帧 `mse_y 13.8`（50.1 dB），其余帧
     50–60（~44 dB）。**"几何等价"不蕴含"逐像素等价"**，而分析上的排除不能代替
     一次测量。
     * 为什么此前那几条真素材对照一条都没测到它：它们喂的是**全白**两眼与全白
       seam（"Cylinder（全白两眼与 seam，7680×3840 全同）"）。全白对任何采样偏移
       都是不变的——那几条验的是覆盖与几何，不是采样。
     * 修法：柱面 stage 的输出描述与参数块都用柱面自己的分辨率，两处由
       `cylinderTarget()` 说一次（`oq101_bindings.cpp`）。关掉全局旋转时没有人再
       放大，柱面直接渲在输出尺寸上——那是诊断路径。
       `recipe.studio1211.oq101_graph` 断言两个分支，并守住"夹具里柱面分辨率与
       输出分辨率真的不同"；把它改回输出尺寸会红。
   * **十帧的对拍数字（订正后）：第 0 帧 50.1 dB，其余 43.7–46.7 dB。**
     两侧同素材、同帧数、同 400 Mbps：`mse_y` 第 0 帧 13.8，随后升到 50–63 再
     回落到 50。逐帧升高不是我们这条链在漂——`pano-export` 自己的 GPU 与
     `--host-only` 两条互相比也是同一条曲线（22 → 65 → 52），那是 GOP 的形状：
     第 0 帧是 I 帧，后面的 P 帧把微小差异沿预测链放大。
     * **此前写在这里的"逐帧 ~48 dB（亮度 46–47 dB）、mse_y 20–25"是错的对照。**
       那组数字是 `pano-export` 与 `pano-export --host-only` 相比得来的——**新链
       和它自己**，不是与旧实现相比。今天用同一份素材复核过：拿 `pano-stitch`
       作参照时，那个提交上的二进制给出的也是 `mse_y 309`（37 dB），与今天一致，
       所以不是回归，是**当时记错了对照的两侧**。教训与上面那条同源：先写清
       "谁和谁比"，再写数字。
   * **把 P010 打包接到 Metal 上之后，残差一点没动。** 产品在 Apple 上是在 Metal
     上做这一步（`convertGpuRgba16FloatToEncoderP010`），新链此前只有 host 实现，
     所以"两侧只差 P010 编码那一步"看起来像个合理的猜测。接上之后实测：
     `mse_y` 309.39 → 309.39（两条路的成片字节不同，但 PSNR 到小数点后两位相同）。
     **这一步对残差的贡献是噪声级的**，那条猜测因此被排除。它仍然值得接上：跨域
     的字节数从每帧 802 MB 降到 507 MB（全景不再以 RGBA16Float 下行，而是 P010），
     而且这条路上顺带补了三个真缺件（见下）。
   * **顺这条路又炸出三个真缺件，都属于"混合域的计划跑不起来"那一族。**
     1. **执行器不把最后一步的输出搬到下一位的域上。** 计划里最后一条边常常是
        "最后一个计算 stage → 编码"，那条边的跨域搬运在计划里记着、也算进了预算，
        但在此之前没有谁执行它：`run()` 原样交出，会话原样提交，编码器如实拒绝
        （"输入帧无效或不在本编码器的资源域上"）。后果是**"最后一步在 GPU 上"
        这件事本身跑不起来**；它一直没显形，因为在此之前那一步总在 host 上。
        搬运只能由执行器做——会话既没有 `DomainTransfer`，也没有域→设备那张表
        （那张表的唯一正确来源是计划）。
     2. **Metal 的分配器用 `bytesPerPixel` 算预算，而它对平面格式返回 0**，于是
        半平面被分配器拒掉，而池明明装得下；那条拒绝的措辞（"只分配交错排列的
        格式"）还把人引向池。
     3. **一张面的字节数原本有四处各算一遍**（主机池、Metal 池、Metal 分配器、
        计划编译器的预算），而三处的注释都在警告"四份会各自漂移"。现在只有一处：
        `pano::imageByteSize`（Contracts）。Metal 池那一份原来按 `bitsPerSample`
        算，unorm16 容器里的 10 bit 样本会被算成 1 字节——只有交错格式走到过那条
        路，所以它一直没显形。
     另外 Metal 的资源池现在装得下半平面：一个 `AllocationID` 下挂**两张**纹理
     （Y 是 R16Unorm 全分辨率、CbCr 是 RG16Unorm 半分辨率——`MTLTextureType2D`
     只有一个像素格式，Apple 自己那条 `CVMetalTextureCache` 也是按 planeIndex 各
     建一张），`textureFor` 因此多一个平面号，`copyToHost` / `uploadFromHost` 逐
     平面搬。`recipe.studio1211.metal_compute` 把派发口钉在便利入口上（逐位相同），
     并钉住两个平面的格式与尺寸、以及"两个域算出同样的字节数"；十二处变异抓住
     十一处，漏掉的那一处（复用时不比平面数）**在这个池的格式表下不可达**——
     单平面的分配永远不会是 R16Unorm，所以那条比较现在是为将来守的。
   * **推理后端也排除了，而这一次是真的测到了。** 此前记的"换成产品用的 Core ML
     毫无变化"其实**没有测到**：`--coreml-model` 给了模型目录，而计划仍然落在
     `studio1211.host.model` 上——Core ML 那份根本没装起来（路径要给到
     `.mlmodelc` 本身），而 `Machine::report()` 里那句"读不到模型资源"没有任何人
     打印。现在 `pano-export` 打印整份后端报告，并且给了 `--coreml-model` 时把
     host 那份放进 `disabledProviders`（与 `--rknn-model` 同一条理由）。真的跑在
     Core ML 上之后：`mse_y` 309.50 对 309.39——**结论不变，但现在它有依据了。**
   * **板子那一趟也跑了，而它炸出 D-8。** `pano-export` 在 RK3588 上要先过四个坎：
     MPP 的编码器只出 8 位（于是有了 NV12 那条出口与"能力要量、不要信配置"）、
     工厂把 DMA-BUF 的 source 递给了主机输入那一路、封装器的档次默认 Main10、
     以及 GLES 的行序。修完之后板子上逐帧 **34.1–34.8 dB**（十帧，3840×1920，
     8 位），`recipe` 那 22 条在板子上全绿。
   * 残差的归因（2026-09-12 更新）：
     - macOS：最大的一笔是**柱面的渲染分辨率**，已修，第 0 帧 37 → 50.1 dB。
       **只导一帧（两侧都只有 I 帧）也是 `mse_y 13.84`**，与十帧那条的第 0 帧一致，
       所以 P 帧那 ~44 dB 里多出来的部分是 GOP 的放大，不是我们这条链在漂——
       `pano-export` 的 GPU 与 `--host-only` 互相比是同一条曲线，而那两侧的跨帧
       状态逻辑完全相同。剩下的 I 帧残差是亮度 RMS 3.7/1023（0.36%）。
       已排除：P010 打包的后端（309.39 → 309.39）、推理后端（309.50 对 309.39）、
       编码码率（400 Mbps 与 1.2 Gbps 给出同一个数，所以不是压缩）。
     - 板子的 ~34 dB：两侧的 **AI 四步跑在不同后端**（旧实现在 GLES 上做降采样与
       合成，新链在 host 上），而跨后端本来就不保证逐位相同；再加上编码器的设置
       不同（旧实现 FIXQP、新链按码率）。**柱面分辨率那一条在板子上同样成立**，
       所以板子的数字要重量一遍。
     下一步：`ai_compose` 接到 GLES 上——板子上剩下的那一步。

### 2026-09-12 九复核：宽面上的 GLES 搬运一直是坏的，以及 AI 前两步上 GLES

**每一帧，板子上那张 7680×768 的 seam 过 GLES↔host 都是坏的。**

`GlesResourceAccess::uploadFromHost` 与 `copyToHost` 原来都**逐行**调
`glTexSubImage2D` / `glReadPixels`，注释写的理由是"源/目标的行跨度可能带 padding"。
板子上实测那条路在**宽面**上是错的：7680×768 的面上传再读回，从 x≈2059 起出现越来越
密的像素重复（每行从同一列开始，44%–49% 的字节不同）；同一份字节一次传/读整幅就逐
字节正确，而 3840×384 的面两种写法都对。**它只在产品的那个尺寸上显形。**

后果是结构性的：板子上 PanoRect 交出的 seam 正是 7680×768，而 AI 那四步在主机上，
每帧都要经这一步——**模型每帧看到的那张图一直是错的**，而它不报错，只让成片上接缝
一带多一点噪声。修法是一次传/读整幅：padding 由一次紧密拷贝处理，跨度本来紧密且不
需要换 R/B 时连拷贝都省掉。

**怎么找到的，值得记下来，因为这条路可以复用。** 三条对照摆在一起，错的那一条指向的
地方完全不同：

| 对照 | 结果 | 说明 |
| --- | --- | --- |
| kernel 层把级联走一遍（中间量落回主机） | 逐字节相同 | 算法与约定都对 |
| **GPU 驻留**地串起来 | 28% 不同 | 差异在驻留链接上 |
| seam 上传再读回 | 49% 不同 | 差异在搬运本身 |

一路缩到"上传再读回"，那是最小的可复现单元。此前只有前两条中的一条时，我先后怀疑过
翻转约定、采样方式（native / 定点）、纹理过滤、读写同步——**四条都用实验排除了**，
每条一次板子回路十几秒。

**顺这条路把 AI 那四步的前两步接到了 GLES 上。** 它们只是同一个重采样 kernel 的几次
调用，而那个 kernel（`kernels/ai_resample.cpp`）早就在平台层、也早就与旧实现的**单发**
入口逐位对照过——缺的只是接到 `ComputeProviding` 上。这不是性能项：host 那份降采样用
float 双线性加 half 舍入，GLES 这条用驱动的 `texture()` 采样，两者不是同一个数值契约。

* **`ai_resample.hpp` 原来写着 native 那条"只用于与原生实现对照，不用于产品"，那是
  错的**，而且错得刚好会让人在板子上选错：旧实现 GLES 的产品级联（`aiPrepareTextures`）
  每一次调用都传 `native=true`；定点那条复刻的是 **Apple** GPU 的双线性，给 Metal 那侧
  与单发的 `aiResample` 用。已订正。
* 级联中间那几张仍按旧实现的约定**倒置存**、下一次用 `sourceFlipped` 抵消；自上而下
  只在最后一次写回时出现（D-8 之后 GLES 域如此）。这样每一次采样的纹素下标都与旧实现
  一字不差，只有最后一次的写入行号不同——纯粹的行置换。`flipOutput` 因此是 kernel 的
  一个选项，默认真（旧约定）。
* 通道序两边**有意不同**：旧实现交回来的是 BGRA，新架构的模型输入描述符明写 `rgba`，
  host 那条路也真做了 BGRA→RGBA——模型看到的顺序因此在两个 provider 上一致，这正是
  描述符存在的理由。对照时换 R/B，并守住"不换时差得多"（不换正好差一半字节，那个比例
  本身就是"通道接反"的指纹）。
* 夹具的 `transfer` 必须与产品那份 seam 描述符一字不差：写成 `sRgb` 会让池分
  `GL_SRGB8_ALPHA8`，而 sRGB 采样对 RGB 应用 EOTF、对 alpha 不应用——表现是每像素差
  三个字节。那个 3/4 的比例也是一个指纹。
* `ai_compose` 如实拒绝：那一步是 warp + 时序滤波 + 融合 + 逐列补偿分析，还带跨帧
  状态，GLES 侧连平台层的着色器都还没有。**板子上剩下的就是它。**

**板子上十帧对拍：`mse_y` 23.8 → 16.7（亮度 34.4 → 35.9 dB）。** 板子 209 条全绿。

### 2026-09-12 十复核：板子上剩下的那笔残差是**两个不同的高斯**

剩下的 `mse_y ≈ 16.7` 先被定性，再被定位到具体一步。三次测量，每次都排掉一类：

1. **不是编码器。** 码率给 60 Mbps 与 400 Mbps 出来的文件**字节数相同**——MPP 这条
   不按码率走。而且把两边都降采样 4× 之后 `mse_y` 只从 17.7 掉到 11.0（1.6 倍，不是
   16 倍），所以残差**是低频的**，不是量化噪声。
2. **不是 warp。** `sdk.gles_host_divergence` 量到 host 的 AI warp 与旧实现 GPU 那条
   只差**一个最低位**（5%–7% 的字节，最大步数 1）。于是"把 warp 搬到 GLES 上"是
   **性能项，不是对拍项**——这条结论本身值得钉住，它挡住一次几小时的重构。
3. **是补偿统计量的那次模糊。** 同一条用例里：缩放（crop）两边**逐位相同**，而模糊
   **40% 的字节不同、最大步数 94**。那不是舍入，是**两个不同的滤波器**：host 那份
   逐位对齐 **MPS**（四抽头线性采样近似十一抽头核，中间落在 RGBA16Float 上），
   旧实现 GLES 那条是 **5×5 的显式核**（`dispatchAiResample` 的 `weights[25]`）。
   而这张模糊图是**逐列增益求解的输入**，增益按列平滑——低频残差的来源就是它。

**这是一个产品事实，不是一个缺陷**：Apple 那条产品用 MPS，RK3588 那条用 GLSL 的
5×5。与 P010/NV12 同一条理由——统一掉会静默改掉其中一个平台的成片。所以用例断言
**两者不同**并记下量级，让任何"统一"必须先来改它。

**怎么修，是一个需要决定的问题**，三条路的工作量与产品含义都不同：

* **A：把 AI 的统计量（连带 warp）搬到 GLES 上。** 架构上最正：平台事实通过
  **provider 选择**表达出来（GLES provider 自然用 GLES 的核，host/Metal 自然用 MPS），
  而不是靠一个"我在对哪个旧实现"的开关。代价是把 `ai.compose` 拆成 warp → statistics
  → 主机分析 → blend，其中主机分析那一段带跨帧状态，是这条链最精细的部分。
* **B：认下 MPS 那一份是新架构的唯一答案**，把板子上的 ~36 dB 记成预期。最省，但
  意味着板子的成片与旧实现在低频上永远差 1.3% 亮度。
* **C：在 host 上再实现一份 5×5 的模糊，由平台选。** 便宜（crop 已经逐位相同，只差
  模糊），但那个选择开关在计划里没有诚实的来源——它的值是"我在对哪个旧实现"。

### 2026-09-13 十一复核：那个"不同的高斯"接上了，而它**对成片没有影响**

按十复核里的 A 路把补偿统计量的前置立成了一个口
（`AiCompensationStatistics`），并在有 GLES 的机器上注入 GLES 那一份
（`gles_compensation_statistics.hpp`）。口的选择来源是 `Machine::probe()`——**有
GLES 就用 GLES 那一份**，否则用主机那一份（逐位对齐 MPS，正是 Apple 那条产品要
的）。不是参数块里的布尔：那个值会是"我在对哪个旧实现"，在计划里没有来源。

`sdk.gles_host_divergence` 现在钉三件事：host 与旧实现 GPU 的 warp 只差一个最低位；
host 与旧实现 GPU 的模糊是**两个不同的滤波器**；**GLES 那一份与旧实现 GPU 逐字节
相同**（裁剪与模糊都是）。第三条是这次修法的全部依据。

**但端到端量下来它几乎没有影响：`mse_y` 16.72 → 16.66。** 那个 40% 字节、最大步数
94 的差异被增益求解吸收掉了（增益是列均值的比，零均值的模糊差异大部分相互抵消）。
**我原来的归因是错的，而这一次是测量纠正的。** 代价也要记下来：注入 GLES 那一份
意味着每帧把两张 7680×768 再上行一次（约 47 MB），换来约 0.02 dB。留着它的理由是
迁移期的验收规则——每一步与它那个平台的产品逐位相同；等合成那一步 GPU 驻留之后
这笔上行会消失（那时 warp 的结果本来就在 GPU 上）。

### 于是低频残差的嫌疑落到 YUV→RGB 上，而那一条有依据

把两侧的第 0 帧亮度逐像素比过：

* **不是几何偏移**：±0.25/±0.5 像素的双线性平移都试过，`mse` 最好只从 24.3 降到
  22.7（6%）。真的子像素偏移会降到零附近。
* **不是全局增益或偏置**：最佳线性亮度映射 `a ≈ 1.0023·b + 0.46` 只把 `mse` 从
  24.3 降到 23.9。
* **随像素值增长**：暗部（0–95）RMS 约 3.2–3.9，亮部（160–255）到 11–14。
* **自上而下增长**：顶部 240 行 RMS 1.97，底部 240 行 7.37。

这正是 **YUV→RGB 那一步两边不同**的形状。板子上旧实现那条产品路径把解码出来的
**NV15 DMA-BUF 直接绑成外部纹理**（`samplerExternalOES`），于是 YUV→RGB 是**驱动**
做的；而 `pano-export` 眼下走的是"host P010 → 精确 BT.709 limited → 上传
RGBA16Float"。两者不是同一条转换，而且我们复刻不了驱动的那一条。

**所以修法不是"再复刻一遍"，是走同一条路**：把板子上那条零拷贝输入接进产品的图
——解码器的 DMA-BUF 直接喂 GLES PanoRect，不经 host P010。那条链的两端早就验过
（`sdk.native_decode_chain`：面在 `kDmaBufDomain` 上、AFBC 不可主机映射、
`dmaBufImportCount()` 增长），缺的是**图与绑定**那一段：转码那条图现在总是插一个
host 的 P010 转换 stage，而零拷贝那条不需要它（PanoRect 直接收观测）。它同时是
性能项：走 hostP010 每帧要搬一次 8K P010（60 MiB）。

### 2026-09-13 十二复核：板子的残差排掉了八条，而它仍然在

零拷贝那条输入接上了（每帧经主机 507 MB → 165 MB），**而残差一点没动：
`mse_y` 16.7 → 16.7**。至此板子那 `mse_y ≈ 16.7`（亮度 35.9 dB）已经排掉八条，
每一条都是测量而不是推理：

| 嫌疑 | 怎么排掉的 |
| --- | --- |
| 编码器的码率/压缩 | 60 Mbps 与 400 Mbps 出来的**文件字节数相同**（MPP 不按码率走）；两边降采样 4× 之后 `mse_y` 只从 17.7 掉到 11.0 |
| 几何子像素偏移 | ±0.25/±0.5 像素的双线性平移都试过，`mse` 最好只降 6% |
| 全局亮度增益/偏置 | 最佳线性映射 `1.0023·b + 0.46` 只降 2% |
| AI warp 的后端 | host 与旧实现 GPU 只差**一个最低位**（5%–7% 的字节，最大步数 1） |
| 补偿统计量的模糊 | 是两个不同的滤波器（40% 字节、最大步数 94），**接上 GLES 那一份之后 16.72 → 16.66** |
| 输入的 YUV→RGB | 旧实现走外部采样、我们走精确 BT.709；**接上零拷贝之后 16.7 → 16.7** |
| GPU 上的边缘/常规统计量归约 | 旧实现那两条由环境变量开关，**默认关着**（`PSK_GLES_EDGE_STATISTICS` / `..._ORDINARY_...`），所以两边都在 CPU 上 |
| `use_lsc` | 旧实现 `processForRenderer` 的默认参数是 false，与我们一致 |

**剩下的两条还没量**：融合那一步的后端（旧实现在 GLES 上 `blendOverlapWarpedTextures`、
我们在主机上）与动态接缝的输入。而证据的形状对第一条并不支持：差异**自上而下单调
增长**（顶部 240 行 RMS 1.97、底部 7.37），而融合只影响赤道那条重叠带；差异还
**以亮度为主**（亮度 RMS 4.1 码值、色度 0.9），那更像逐列/逐行**补偿量**不同，而
不是两张图的内容不同。

**怎么把它一次问清楚**：旧实现有一个公开入口 `aiOverlap(a, b, flow, seam, sx, sy,
analyzer, device, useLsc)`，它收主机图、在 GPU 上做完 warp + 统计 + 分析 + 融合。
拿它与我们这一整步对拍一次就能定性——但我们这一侧的入口自己找接缝
（`stitchAiFlowSeamsWithFlow`），要对上得先把"给定接缝的融合"拆出来。那是下一步，
**而它必须先于任何"把合成搬到 GPU 上"的重构**：今天已经有两条被这样推翻了。

### 2026-09-13 十三复核：板子那 10 dB **是对拍的配置不同**，不是实现不同

追了很久的 `mse_y ≈ 16.7`（亮度 35.9 dB）**不是实现差异**：旧实现那个 Linux CLI 的
默认是 `--seam-width 960`（降低 AI 重叠带分辨率的性能取舍），而 `pano-export` 用的是
素材原生的 **7680**。两侧的 AI 重叠因此跑在 8 倍不同的分辨率上，补偿的增益按另一个
网格解出来——成片上就是整幅的低频亮度差。

把这一个参数对齐之后（两种配置都量了）：

| 两侧的 seam 宽度 | `mse_y`（十帧） | 亮度 PSNR |
| --- | --- | --- |
| 旧实现 960 / 新链 7680（**此前一直这么比的**） | 16.7 | 35.9 dB |
| 两侧都 960 | **1.24–1.76** | 45.7–47.2 dB |
| 两侧都 7680 | **1.38–1.90** | 45.4–46.7 dB |

**板子与 macOS 因此都在 46–50 dB，都基本对上了。** 剩下的 `mse_y ≈ 1.6` 正是此前逐步
量到的那几项之和：warp 差一个最低位、整个合成那一步 6% 的字节差 ≤8 步、D-8 的光栅
舍入一个最低位、补偿统计的模糊。

**这次的教训比上一次那条更锋利。** 上一次（十复核前）是"记错了对照的两侧"；这一次
两侧记得没错，**错在没对齐配置**——而配置差异恰好藏在一个"性能取舍"参数的默认值里，
它不出现在常规日志里。代价是八条"实现嫌疑"被逐条排除（每一条都是真实测量），而它们
回答的是一个错误的问题；其中两条还为此写了代码。

**那两段代码仍然值得留着，而这一次有依据了**：在配置对齐之后重测，注入 GLES 那一份
补偿统计把 `mse_y` 从 1.32–2.10 压到 1.24–1.76（第 0 帧 −29%）——此前量到的"几乎没有
影响"是被 seam 宽度那个更大的差异掩盖了。零拷贝那条输入的收益本来就是搬运量
（507 → 165 MB/帧），与数值无关。

**`pano-export` 现在能表达同一个配置。** `--seam-width` 此前在这条路上给不进去：重叠带
的降分辨率是 GLES 那条链的产品限制（`oq101Limits`），而 CLI 没有声明计算后端，于是
那条限制把它拒掉——拒绝的理由听起来像"这个值不合法"，其实是"你声明的后端不是 GLES"。
机器探测因此挪到了几何之前：几何要声明后端，而那件事只有探测回答得了。

### 顺带记下的一个缺口：GLES 的缓冲搬不回主机

`--no-color-adjust` 在板子上失败：`GLES 域的缓冲不可 host 映射`，指向 Cylinder 那一步。
成因是真实的——`colorAdjust=0` 那个变体 GLES 不实现（着色器总是应用 CPST），于是计划
把柱面排到 host 上，而网格的 texcoord 缓冲是按 GPU 域上传的；`DomainTransfer::buffer`
的设备→主机那条依赖 `mapReadBuffer`，而 GLES provider 的入口表里**没有**
`glMapBufferRange`（头文件明写）。两条候选修法：

* 给 GLES provider 补上缓冲的读映射（`glMapBufferRange` 配 `GL_MAP_READ_BIT`，旧实现
  读边界列时用的就是它），于是设备→主机那条对两个 GPU 域都成立；
* 或者让资源上传**按消费方的域**来：装配那一侧有计划，知道哪一步在哪个域上，
  同一块网格可能要在两个域各有一份。

产品路径不碰这条（柱面在 GLES 上），所以它是诊断路径上的缺口；那条错误是**如实**
拒绝，不是静默。

---

## 7.6 现在的状态（2026-09-13 清点）

**两个平台的产品链都在跑，都与各自的旧实现基本对上了。**

| | 配置 | `mse_y`（十帧） | `psnr_avg` |
| --- | --- | --- | --- |
| macOS | 两侧同素材/同帧数/400 Mbps，输出 7680×3840 | I 帧 13.8（10 bit 标度） | 50.1 dB；P 帧 43.7–46.7（GOP 放大） |
| RK3588 | 两侧 seam 都 960，输出 3840×1920 | 1.24–1.76（8 bit 标度） | 46.7–48.2 dB |
| RK3588 | 两侧 seam 都 7680 | 1.38–1.90 | 46.4–47.7 dB |

残差已经逐步量到，每一项都有对拍钉着：

* **warp**：host 对旧实现 GPU 差一个最低位（5%–7% 的字节）。
* **整个合成那一步**（warp + 覆盖扫描 + 补偿分析 + 补偿融合）：6% 的字节差 ≤8 步。
  **所以"把合成搬到 GPU 上"是性能项，不是对拍项**——那次大重构因此不做。
* **补偿统计的模糊**：两个平台是两个不同的滤波器（MPS 对 GLSL 5×5），已经按机器上的
  GPU 选（注入 GLES 那一份把板子的 `mse_y` 从 1.32–2.10 压到 1.24–1.76）。
* **D-8 的光栅舍入**：一个最低位，0.006%–0.092% 的样本。
* **macOS 的 P 帧**：GOP 放大，`--host-only` 与 GPU 互比是同一条曲线。

## 7.7 旧实现退场（2026-09-13）

**P5 做完了主体：`src/`、`include/panostitchkit/`、`bridge/`、
`research/harness/dji-hosts` 与 `tests/` 里以旧实现为预言器的那一百三十六条用例全部
退场，552 个文件、约六万三千行。** 调用方的决定是"完全按照新实现来"。

### 一、退场之前先补齐的两件

不然这次退场会直接丢功能：

* **高精度拼接此前只有旧 CLI 有**（`pano-stitch --high-precision`）。新架构里配方的
  六件都在，但组合根一行都没登记它，也没有产品入口。现在
  `assembly/high_precision.{hpp,cpp}` 把两个配方拼成一条链（studio1211 的解码 /
  PanoRect / Cylinder / 旋转 / 编码 加 highprecision 的 warp / blend），配方那一侧只多
  一个开关 `Oq101GraphOptions::externalSeam`——"重叠带从外面来"，它不知道谁来填。
  逐列补偿在 warp 与 blend 之间（新 kernel `studio1211.compensate_pair`），七张表经
  同一个 `CompensationTableExchange` 交给柱面。真素材实测（macOS 两帧、7680×3840、
  与旧实现同码率）：`mse_y` 33.3 / 58.1、`psnr_avg` 46.3 / 44.0 dB；补偿接上之前是
  75.8 / 100.7 与 42.8 / 41.7 dB。
* **`pano-inspect` 读的是旧库那份元数据解析。** 同一批字节此前有两份解析，而留着
  两份就是留两个可以分叉的事实。现在它只链 `Pano::CameraDji`，并且多打了
  `eisItdValue`（wire 上的 ITD 与采样要用的 ITD 是两个值）。少了 DNG 那一节：新架构
  里没有对应件，所以不装作有。
* **SDK 的出口此前只有旧库一个 target。** `cmake/SdkExport.cmake` 把新架构的二十八个
  target 装出去（静态库的传递依赖必须在同一个 export set 里，技术上没有选择），文档
  上的入口仍然是两个：`PanoStitchKit::Assembly` 与 `PanoStitchKit::Kit`。

### 二、退场带走了什么

| | |
| --- | --- |
| 七十八条迁移期等价性对照 | 预言器就是旧实现。它们**证明的那件事已经结束**，结论都在这份 ROADMAP 与 behavior-baseline 里 |
| 其余五十八条旧实现自己的用例 | 被测的实现走了 |
| 迁移桥 `bridge/dji-osv` | 它的退出条件（"OSV 解析迁成插件之后删除"）早就满足了 |
| DJI Host 研究对照 | 它的类型是旧实现的类型。不在产品里；要针对新架构重建一个 oracle 是另一件事 |
| MNN 与 GLES 原生浮点两个推理后端 | 新架构里没有对应的 provider（只有 host / Core ML / RKNN）。**这是真实的能力损失** |
| 旧 CLI 那十来个 DMA/调度开关 | 在新架构里是策略而不是开关 |

留下的是：`package.relocation`、两条跨层集成（真实 AFBC 帧的 GLES 导入、零拷贝解码
链）、一条两侧都是新架构的逐位对照（`cylinder_cpst` 的 host 后端）。

### 三、端到端那条证据没有断，但判据换了

`export-parity-rk3588.sh` 现在拿 **git 历史里的旧实现二进制**与当前的新链比逐帧
PSNR。整片 455 帧第一次跑完就否掉了我按十帧样本定的单帧门槛：

| | |
| --- | --- |
| 中位 | 46.43 dB |
| 平均 | 46.11 dB |
| 最高 | 48.14 dB（第 1 帧） |
| **最差** | **40.39 dB（第 378 帧）**，66 帧低于 45 dB |

那一段（374–385 帧）**不是缺陷**：差集中在顶部 120 行（mse 63 对其余的 ~5），是一个
+4.8/255 的低频亮度偏置（8 列平均之后 rms 一点不掉），而顶部正是两眼重叠退化的天顶；
帧间活动在那一段与前后没有区别，所以不是场景切换；最差行逐帧下移
（0→14→25→47→58→72→81→92→99→125→142），是内容在动。它与"补偿统计的模糊是平台
事实"同一性质，只是随内容放大。

所以判据是**中位 ≥ 44 dB 加最差 ≥ 38 dB 的地板**，而不是单帧门槛——单帧门槛会被最差
的那一帧绑死：定在 40 拦不住真的坏掉（D-7 那次只换模型是 44.3–45.6 dB），定在 45 就
每次都红。中位而不是平均：平均会被这一段低谷拉下来。

### 四、跟着搬的三件

* Metal 着色器的 AIR 源码从 `src/metal/` 搬到 `platforms/providers/metal/shaders/`
  ——它是**资产**，不是旧代码，而它唯一的消费者是那个 provider。
* EGL/GLES 的探测从 `cmake/Library.cmake` 搬到 `cmake/Gles.cmake`。**漏了这一步板子
  上直接配置失败**（"RK3588 stitching requires GLES_GPU"），而那句话指不出真正的原因
  ——GPU 栈一直在，缺的是探它的那几行。
* `no-dji-runtime` 那条边界检查换了范围：源码侧 `modules platforms plugins assembly`，
  二进制侧从旧库那一个 `.a` 换成装进 `bin/` 的两个命令——**只查其中一个静态库等于
  不查**。

### 五、验收

macOS 89/89、modules 87/87、板子 90/90、五条边界检查全过、整片对拍中位 46.43 dB。
删掉两个"打开之后什么都不改变"的开关（`ENABLE_CUDA_GPU`、`ENABLE_MNN`）：一个看起来
是能力、实际什么都不做的开关，比没有它更糟。

---

## 7.8 GridSample 上了 NPU，warp 与 blend 有了自己的实现（2026-09-13）

§7.7 结尾那三件里，第一件的两个子项都动了。

### 一、`GridSample` 走自定义算子，板子上验收通过

librknnrt 2.3.2 **没有 `GridSample` 的 CPU kernel**：只含一个它的最小 .rknn 在板子上
`rknn_init` 就失败，而 NNFlow 里有十个（相关性查找）。编译期对此是沉默的——产物照常
生成、那一步被标成 CPU，而"标成 CPU"与"CPU 上有这个 kernel"是两件事（这正是 D-7 的
教训）。

厂商给的路是自定义算子。做完的是三段：

* **编译期**。导出器加一个 `--custom-grid-sample`，把 `resample` 写成
  `rknn.custom` 域里的 `cstGridSample`。NNFlow 于是编得出来：670 个算子，十个自定义
  节点落在 CPU 上、FLOAT16，`status=0`。
* **运行期**。`platforms/providers/rockchip-rknn/src/grid_sample_custom_op.cpp` 把
  `platforms::host::gridSampleBilinearBatch` 挂上去。**数值没有第二份**——那一份对着
  onnxruntime 的六组黄金数据逐值验过。批量入口是新加的：NNFlow 的查找是
  `[288,1,6,48]` 与 `[1152,1,12,96]`，逐批调单张版等于在一个每帧十次的回调里做一千多
  次小分配。
* **判据**。六个只含一个 `cstGridSample` 的最小 .rknn（三种填充 × 两种
  alignCorners），参照来自 onnxruntime，六组两两差 0.41–1.54。板子实测最大差
  6.1e-5–2.4e-4（fp16 的输出舍入）。另有一次**故意不注册**：那一次必须失败，否则
  "六组都对"不能排除这一步被别的实现接走。

四件只有板子能答、而文档答不了的事，逐条量了下来：

| 问题 | 量出来的答案 |
| --- | --- |
| `rknn_input::fmt` 填 NCHW 行不行 | **不行**。算子收到**全零**，而 `rknn_inputs_set` 与 `rknn_run` 都返回 0。图的输入在产物里是 NHWC（dims 被 permute），要自己排好再喂 |
| 注册会不会试调一次 `compute` | 不会（+0 次），所以"回调被调用了恰好一次"数的是真正的派发 |
| 在不含该算子的模型上注册会不会被拒 | **接受**。于是 `RknnInference::create()` 无条件注册，不需要先问模型用了哪些算子 |
| 属性能不能是字符串 | 不能。`rknn_custom_op_get_op_attr` 只给 `rknn_tensor_type` + 定长数组，所以 `padding` 编码成整数 0/1/2 |

工具链那一侧还有一条值得记：**`reg_custom_op` 的 `compute` 必须返回列表**。返回裸
ndarray 时工具链去取它的第一片，症状是一个形状上说 `Invalid rank for input: sampled
Got: 3 Expected: 4`、另一个形状上是 graph_optimizer 里的 `IndexError`——两条都指不到
真正的原因。

**NNFlow 整张图在板子上 `rknn_init` 过了**：412 MB 的产物，859 ms，init 后 RSS
836 MB，19 进 2 出全是 fp16。这一步此前是失败的。

### 二、PostProcesser 的 warp 与 blend 由我们自己实现

那半边编不上 NPU（四个 `scatter`、`reduce_sum`、`real_div`、`logical_not` 都没有 NPU
目标），而它本来也不是神经网络：166 + 22 个算子里**没有一个学出来的权重**。

按算子逐条搬会得到 188 段代码；读懂之后它是一条可读的流水线：清掉遮罩的两条行带 →
沿高度淡化两路光流 → 用光流取遮罩并二值化 → 7×7 腐蚀 → 每列数有效行 → 把缺口变成
修补遮罩 → 模糊 → 乘回光流 → 用最后 7 列闭合 360° 的缝 → 重采样（四次 96×768、两次
全尺寸）；blend 则是 腐蚀两张遮罩 → 配一条常量行斜坡 → 3×3 模糊 → 权重升到全尺寸 →
按它把两张图混起来。

**三个"权重"全是算得出来的**，所以代码里没有嵌任何一个数：

| 常量 | 闭式 | 与包里那一份的差 |
| --- | --- | --- |
| warp 的 9×9 深度卷积核 | σ = 1.7 的可分离归一化高斯 | 7.45e-9（相对 1.3e-7） |
| blend 的 3×3 深度卷积核 | σ = 0.8 | 2.98e-8 |
| blend 的常量行斜坡 `var_95` | `clamp((57−r)/18, 0, 1)` | **1 ulp**（七行，方向两边都有） |

前两个是从包里的核反推的：可分离（SVD 残差 1.4e-9 / 3.7e-9）、各通道逐位相同、和为
1，而可分离因子的对数比差是**等差**的 −0.34602，也就是 σ² = 2.8900002。第三个没有找
到逐位相同的写法（linspace、累减、逐项相除都试过），5.96e-8 落在一个混合权重上是 8 位
色阶的 1.5e-8——用闭式并由用例把它钉在 1e-7 内，比猜作者当年的运算顺序诚实。

还有三条"图里这么写就得这么写"：

* 两条带是**交叉**的：side 00 的网格来自 `flow_lr_01`（上半淡入），配 side 00 的修补
  遮罩。
* blend 的节点 13 是 `clip_0 − clip_0·(1−m)`，数学上等于 `clip_0·m` 而在 float 里不是
  同一个数。
* 低分辨侧在**三套几何里都是 96×768**，只有最后那次网格升采样的比例不同（4×5 /
  6.25×7.8125 / 8×10）。所以一个实现带一个几何参数，不是三份。

判据是 `recipe.highprecision.warp`：对着那份 Core ML 验过的 NumPy 参照，warp 的图像
3.7e-7、遮罩 6.0e-6，blend 的成片 **1.5e-8**。夹具**只用整数运算**（没有一个 `sin`），
所以 Python 与 C++ 逐位相同，这条用例因此在没有 Core ML 的机器上也是判据。

顺带把 `verify_post_processing.py` 的门槛拆成两条：warp 2e-5、blend 1e-5。warp 的输出是
输入的一次重采样，残差 = 输入梯度 × Core ML 把归一化坐标舍到 fp16 那一位（在一份每
像素跳 1/256 的陡夹具上量到等效 0.08 px）；blend 的输出是加权和，没有重采样，落在
1e-7。**两条门槛不该合成一条。**

### 三、验收

macOS 92/92、modules 90/90、板子 94/94、五条边界检查全过。

---

**D-7 在 2026-09-13 修掉了**，它此前是这张清单的第一条。四个 align_corners 上采样在
RKNN 2.3.2 里没有 NPU 目标，被编到 CPU 上，而板子上那个夹在两个 NPU 算子之间的 CPU
`Resize` 交出来的是**零**（同位置的 CPU `Reshape` 算得对，所以归零是那个算子特有的）；导出时把它们写成两次常量矩阵乘（等价、留在 NPU 上）之后，真素材
上 NPU 与 CPU 复刻的相关从 −0.2001 变成 **1.0000**，峰值 19.3906 对 19.4049。成片上只换
模型的影响是 `mse_y` 2.50–3.38，比所有残差项大一个量级。判据补在了编译期（有算子落到
CPU 上就拒绝发布产物）与板子上（`sdk.migration_rknn_inference` 的正向验收，另加一条
峰值同量级——相关对整体缩放不敏感）。全过程见
[behavior-baseline §4.3](validation/behavior-baseline.md)。

**还差的，性质各不相同（2026-09-13 更新）：**

1. **HighPrecision 在非 Apple 上：三块算法都做完了，还差把它们接进产品命令。**
   Apple 上 `pano-export --high-precision` 是一条完整的产品链（§7.7）。板子上原本要两件，
   **两件都做完了**：

   * **NNBackbone 与 NNFlow 的 RKNN 转换** —— 做完了，见 §7.8 与
     [behavior-baseline §4.6](validation/behavior-baseline.md)。NNBackbone 与 ONNX 相关
     1.000000；NNFlow 切成七段（四处批量轴排列与那个对应场注意力交给主机）之后
     **0.999895 / 0.999859**，比 Core ML 自己的 fp16 路（0.9990 / 0.9987）更准。判据
     `provider.rockchip.nnflow_chain`。
   * **PostProcesser 的 warp 与 blend 由我们自己实现** —— 做完了，见 §7.8 二。对着
     Core ML 验过的参照：warp 的图像 3.7e-7、遮罩 6.0e-6，blend 的成片 1.5e-8。判据
     `recipe.highprecision.warp`。

   **剩下的是接线，不是算法**（清单见 §7.9 第四节）：warp/blend 现在是纯函数、
   NNFlow 现在由 `RknnTensorChain` 驱动，两者都还没有各自的 `InferenceProviding`，
   所以计划编译器选不到它们，`pano-export --high-precision` 在板子上仍然拒绝。
2. ~~**旧实现退场**~~ —— **2026-09-13 做完了，见 §7.7。**
3. **GLES 的缓冲搬不回主机**——只影响诊断路径（`--no-color-adjust` 在 GPU 机器上）。
   两条候选修法记在十复核那一节；调用方选了"先只记录"。

**性能上剩下的两件**（都不影响对拍）：把合成那一步搬上 GPU（省两次 7680×768 的
往返），以及 P010 打包在 Apple 上已经在 Metal 上了、NV12 打包在板子上还在主机。

## 7.9 功能清单（2026-09-13 清点）

前面各节是按"问题"记的。这一节按**功能**记：一个使用者能做什么、在哪个平台上能做、
以及那句话是由哪条判据支撑的。

### 一、产品命令

| 命令 | 做什么 | macOS | RK3588 | 判据 |
| --- | --- | --- | --- | --- |
| `pano-export` | 一条 OSV 片段 → 拼接好的全景 HEVC/MP4 | ✅ | ✅ | `assembly.*`、`sdk.*`、整片对拍中位 46.43 dB |
| `pano-export --high-precision` | 同上，但中间四步换成 warp + blend | ✅ | ❌ | `recipe.highprecision.*` |
| `pano-inspect` | DJI OSV 的元数据（含 EIS/IMU） | ✅ | ✅ | `container.osv.*` |
| SDK 安装包 | 文档上两个入口（`PanoStitchKit::Assembly` / `::Kit`），实际装出整个静态库闭包（macOS 上量到 28 个 `.a`） | ✅ | ✅ | `package.install`、`install-closure` |

板子上那个 ❌ **不是静默失败**，它指名道姓：

```
导出失败：pano.platform/invalidArgument: per-session 工厂造不出实例
         [provider=highprecision.coreml.models]
```

也就是"这条链要的推理 provider 在这台机器上造不出来"——正是第四节那三件接线要补的东西。

### 二、两条拼接链

| 链 | macOS | RK3588 | 数值状态 |
| --- | --- | --- | --- |
| **OQ101（ordinary）** 完整产品链 | ✅ | ✅ | 两平台都与各自旧实现基本对上：macOS 50.1 dB（I 帧）、板子 `mse_y` 1.24–1.90 / 46.4–48.2 dB。残差逐项有对拍钉着（§7.6） |
| **HighPrecision** 完整产品链 | ✅ | ⚠️ 零件齐全、未接线 | Apple 上 46.3 / 44.0 dB。板子上三块算法各自验收通过（下表），但还没接成 provider |

### 三、各能力的后端（"这台机器上有什么就用什么"）

| 能力 | Apple | RK3588 | 主机兜底 |
| --- | --- | --- | --- |
| 解码 | VideoToolbox | MPP（含 DMA-BUF NV15 零拷贝） | FFmpeg |
| 编码 | VideoToolbox | MPP | — |
| 2D 图像操作 | — | RGA | ✅ |
| 通用计算（kernel） | Metal | GLES compute | ✅ |
| 推理 | Core ML | RKNN（含自定义算子 `cstGridSample`） | ✅ |
| 容器 | ISO-BMFF / HEVC / OSV / MP4 / DNG（平台无关） | 同 | — |

### 四、HighPrecision 上板还缺的接线（三件，都不是算法）

1. **一个 host 的后处理 provider**：`warpPostProcess` / `blendPostProcess` 现在是
   `plugins/recipes/studio1211-highprecision` 里的纯函数，要包成 `InferenceProviding`
   才能被计划编译器按能力选到。
2. **把 `RknnTensorChain` 接成 NNFlow 的推理 provider**：现在它是
   `platforms/providers/rockchip-rknn` 里一个独立的会话/链，只有板上用例在驱动它。
3. **那条链的资产要有个家**：七段 392 MB 进不了仓库，现在靠
   `PANOSTITCHKIT_NNFLOW_CHAIN_DIR` 指路。产品要一个"从哪里装、怎么校验"的约定
   （`resources/models/` 那套 README + SHA256SUMS 是现成的模式）。

做完这三件，`pano-export --high-precision` 在板子上就能跑；三块算法的数值都已经各自
验收过，所以这一步的风险是接线错误，不是精度。

### 五、验收现状

| | 用例数 | 备注 |
| --- | --- | --- |
| macOS（`ctest --preset macos-dev`） | 93/93 | Metal / VideoToolbox / Core ML 相关的只在这里构建 |
| 中立模块（`ctest --preset modules`） | 91/91 | 零硬件依赖 |
| RK3588（`tools/dev/verify-rk3588.sh`） | 97/97 | MPP / RGA / RKNN / GLES 全开 |
| 边界检查（`tools/dev/check-boundaries.sh --all`） | 5/5 | 含 `no-dji-runtime` |

不在这四项里的（需要素材或产物，因此按需跳过）：整片对拍
（`tools/dev/export-parity-rk3588.sh`，中位 46.43 dB）、NNFlow 七段链
（`PANOSTITCHKIT_NNFLOW_CHAIN_DIR`）、PostProcesser 对 Core ML
（`scripts/models/verify_post_processing.py`，macOS）。

## 8. 一句话总结

> **架构重构做完了**：`modules/`（Core / Contracts / Platform / Runtime / Kit）→
> `platforms/providers/` → `plugins/` → `assembly/` 的分层立起来了，编译期的整链后端开关
> 换成了运行期按能力选 provider，旧的 `panostitchkit` STATIC target 与 121 个平铺源文件
> 连同以它为预言器的 136 条用例一起退场（552 个文件、约六万三千行），SDK 出口重建。
> 两个平台上 **OQ101 是完整的产品链**；**HighPrecision 在 Apple 上也是**，在 RK3588 上
> 三块算法都验收通过、还差把它们接成 provider（§7.9 第四节）。
> 剩下的是一条诊断路径（GLES 的缓冲搬不回主机）与两件性能项，都不影响对拍。
