# DJI Studio 1.1.45 traditional selector 对齐记录

本文记录 build 26798 的非并行 traditional dynamic 与 ordinary AI 完整
selector。正式 C++ Host 位于
`include/panostitchkit/traditional_compensation.hpp` 和
`src/traditional_compensation.cpp`；研究入口为
`research_traditional_compensation_oracle.mm` 与
`research_traditional_compensation_local.cpp`。

## 职责与路由

Host 直接调用产品私有入口：

```text
FlowStitchSeams:seam1:isDynamic:isCompensate:useLSC:
                 deviceType:enableSunGlare:sgGammaTex:

aiStitchSeams:seam1:isCompensate:useLSC:enableSunGlare:sgGammaTex:
```

支持范围为：

| 后端 | product |
| --- | --- |
| dynamic / method 0 | `00.1.0`、`10.1.0`、`10.2.0`、`53.0.0` |
| ordinary AI / method 1 | `00.1.0`、`10.1.0`、`10.2.0` |

`53.0.0` 的 AI 使用独立 `PISFlowAiAB`，不能送入 ordinary AI Host。并行
dynamic/AI 也分别由 `_Sep` 两阶段 Host 负责，不经过这里。

## setup 与资源

`StitcherSetupInfo` 固定为 128 字节。DJIStudio
`-[DualStitcher initWithPanoContext:]` 先清零整块 setup；正式 method 0/1
均不写 `+0x50/+0x54/+0x58/+0x5c`。Host 把四项固定为零，不公开探针自由度。
主要字段为：

- `+0x00/+0x08`：Metal device 与 command queue；
- `+0x10`：RGBA8Unorm 或 BGRA8Unorm 的真实物理格式；
- `+0x18`：method 0/1；
- `+0x30`：ordinary AI 或 NNColor 所需 model root；
- `+0x48/+0x4c`：Hwide 与 seam width；
- `+0x60/+0x64`：原始 float top/bottom ratio；
- `+0x70`：product；
- `+0x79`：traditional dynamic SunGlare 低档；
- `+0x7a`：`use_dinfer=false`；
- `+0x7b`：初始化时 low-level color-adjust。

color-adjust 还必须同步调用公开 `setLowLevelColorAdjust:`；只写公开 setter
不会创建 NNColor 资源，只写 setup 又会漏掉 dynamic 帧级 apply 行为。
`setLowLevelColorBlend:` 同样在初始化后写入。

Host 对 DualStitcher、openmcv2、ml_fis、MNN、dInfer、default.metallib、
ordinary AI 模型和 NNColor 模型逐文件校验 SHA-256，并通过 canonical path
确认 metallib 属于实际加载的 framework。model root 可使用 framework 原目录
或精确副本，空值解析到构建期版本锁定资源包。关键模型为：

| 文件 | SHA-256 |
| --- | --- |
| `abc023446689def0.bin` | `19ea2e120f50760f00108f7783891d88a10bbc116a35223aa8704ceb1e7da0fe` |
| `abc223406689def0.bin` | `6dd1dc7fbef7d28999993f6718a16140f1fe006afb0dd2f6bacd9d87ec7cb64e` |

## ordinary AI 的 Hwide/core/output

SharedContext 使用未截断的原始 float ratio：

```text
factor = 2 * min(top, bottom) / (top + bottom)
coreH  = fcvtas(float(Hwide) * factor)
若 double(fabsf(factor - 1)) > 1e-6，则 coreH &= ~1
need_crop = double(fabsf(top - bottom)) > 1e-6
```

两个比较都先完成 float 运算，再提升为 double 与 double `1e-6` 比较；
`need_crop` 与偶数对齐条件不能合并。`need_crop=true` 时输出布局固定为：

```text
upper [0, Hwide-coreH)
blended core
lower [coreH, Hwide)
```

所以 `outputH=2*Hwide-coreH`，且 top/bottom 交换不会交换 upper/lower 方向。
`960×96、top=1.25、bottom=1.0` 的产品 oracle 与正式 Host 均报告
`coreH=84、outputH=108`，输出 FNV-1a 64 均为 `a37d07224a0cea2d`。

## Compensator、LSC 与 color-adjust

- `isCompensate=false` 时 selector 不读取 `useLSC`。
- 普通分支的 `useLSC=true` 进入产品 EdgeCompensator，不能用 portable 增益场
  近似替换。
- DEVICE_TYPE 4、compensate=true、color-adjust=true 时进入 NNColor，旁路
  普通 Compensator/useLSC。
- traditional dynamic 的 DEVICE_TYPE 2/3 也读取公开 color-adjust setter；它会
  改变 Compensator/EdgeCompensator 的 apply 阶段。10.1.0 dynamic 固定夹具在
  compensate=true 时，color-adjust=false/true 的输出分别为
  `1bcd455fda797792` 与 `a975142dd0c70b80`。
- ordinary AI 的 DEVICE_TYPE 2 不读取该 setter，不能把 dynamic 结论外推。

严格 seam dispatcher 的非并行 ordinary AI 无条件要求完整 Host；dynamic 在
`compensate=true` 时同样强制要求 Host。`useLSC=false` 仍进入产品 Compensator
和专用融合，DEVICE_TYPE 4 NNColor 也只有完整 selector 哈希得到验证。portable
AI/补偿仅保留在底层兼容 API，不能在严格分派中冒充产品。外部 gain field 与
portable static boundary 不是产品参数，选择 Host 后拒绝注入。

## 状态与安全边界

dynamic 可调用公开 `resetTemporalState`。产品同名方法不重置 ordinary
PISFlowAi/NNColor 时序对象，因此 AI Host 返回 `unsupported`，换片段必须
`reset()` 后重新 `initialize()`。

正式 traditional setup 的两个 mask 路径均为 nil，DJIStudio 每帧传
`isDynamic=true`。Host 只接受 `update_dynamic_boundaries=true`，不伪造没有来源
的静态边界。

对抗探针还发现若只校验 int32，产品会在小纹理或派生 flow 上 assert/越界：

- dynamic DEVICE_TYPE 2：`Hwide>=2`，且 `floor(width*30/Hwide)>=191`；
- ordinary AI DEVICE_TYPE 2：`coreH>=6`、`width>=20`，派生 flow 宽至少 160；
- 所有输入、输出和派生 flow 不超过目标 Metal 2D 上限 16384；
- NNColor 小输入会打印缺少模型输出但仍保留成功状态位，故 Host 保守要求
  `width>=960` 且 `coreH>=96`。

这些下限是已观察到的安全边界，不代表更小输入在其他 device 上绝对无解；版本
锁定 Host 宁可返回 `unsupported`，也不进入已知会终止进程或假成功的区域。
输出与 gamma 的 CPU 缓冲在 selector 前预分配，避免产品时序已经推进后才发生
分配失败。`MTLCreateSystemDefaultDevice` 的 retained 所有权只释放一次。

## 证据范围

上述哈希来自确定性合成 seam；它们证明对应 selector、开关与资源组合，不证明
产品 CSV/EIS PanoRectPass、PanoSpherePass 或真实媒体端到端逐像素一致。不同
类型 Host 同时持有时的 MNN/dInfer 全局状态也没有产品 oracle，调用方应一次只
保留一个相关 runtime Host。
