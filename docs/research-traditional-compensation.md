# DJI Studio 1.1.45 非并行 traditional 补偿与 LSC

本文锁定 DJI Studio 1.1.45（build 26798）arm64 的两条非并行完整 seam
selector：traditional dynamic（`PISFlowAB`）和普通 AI（`PISFlowAi`）。正式封装
位于 `traditional_compensation.hpp/.cpp`。它直接调用产品 runtime 的完整 selector，
让 `useLSC` 进入 `EdgeCompensator`，没有用 SDK 曝光增益或 CPU 颜色校正近似 LSC。

本文不覆盖并行 `_Sep`、`53.0.0` 的 `PISFlowAiAB`、HighPrecision、RawStitcher，
也不包含 DJIStudio 上游的双鱼眼提取、mesh/EIS remap 和最终全景回填。

## 1. 完整 selector 与分支

dynamic 的完整入口位于 framework `0x4bd94`：

```text
-[Stitcher FlowStitchSeams:seam1:isDynamic:isCompensate:useLSC:
                         deviceType:enableSunGlare:sgGammaTex:]
```

普通 AI 的完整入口位于 `0x4de6c`：

```text
-[Stitcher aiStitchSeams:seam1:isCompensate:useLSC:
                       enableSunGlare:sgGammaTex:]
```

`0x4dda0` 的普通 AI 三参数重载只把 `useLSC` 固定为 `false` 后转调完整入口。
产品字符串到 device type 的映射为 `10.1.0 -> 2`、`10.2.0 -> 4`、
`53.0.0 -> 3`，`00.1.0` 和未知字符串按 type 2。版本锁定 Host 只接受应用已
确认路由：dynamic 接受 `00.1.0/10.1.0/10.2.0/53.0.0`；普通 AI 接受前三者，
明确拒绝应进入 `PISFlowAiAB` 的 `53.0.0`。

两条 selector 都只在 `isCompensate=true` 时读取 `useLSC`：

- dynamic 在 `0x4beb8/0x4bf78` 调
  `compensateWarpedSeams:seam1:useLSC:`；
- 普通 AI 在 `0x4e174` 调
  `ai_compensateWarpedSeams:seam1:useLSC:`；
- `isCompensate=false` 时补偿链完全跳过，`useLSC` 不产生作用；
- type 4、初始化时开启 low-level color adjust 且本帧补偿开启时，两条入口都
  旁路普通 `Compensator/EdgeCompensator`，改走 `NNColorSeamProcessor`。此时
  `useLSC` 同样不进入执行链。

dynamic 的边界阈值在补偿帧为 `0.99`，未补偿帧为 `0.5`。普通 AI 也保留这
一覆盖语义。不能只在 SDK 结果上追加一个曝光增益，就声称复现了完整 selector。

## 2. 普通补偿、LSC 与 low-level color

`compensateWarpedSeams` 位于 `0x45ce8`。它读取公开
`lowLevelColorAdjust` 属性，随后：

1. `Compensator::calc` 的 apply 参数取 `!lowLevelColorAdjust`；
2. `EdgeCompensator` 同时收到该 apply 值与 selector 的 `useLSC`；
3. low-level color adjust 为真时，跳过 `0x45de4` 的普通
   `compensateWithEdge` 写回。

所以 low-level color adjust 不只影响 type 4 NNColor。dynamic 的 type 2/3
普通补偿也会改变结果和执行阶段，dispatcher 必须把它纳入 Host key。

`ai_compensateWarpedSeams` 位于 `0x45e5c`。其顺序为 Compensator crop/stat、
带 `useLSC` 的 EdgeCompensator hook、Compensator calc、Edge CPU finish。它不读取
上述公开 low-level setter。普通 AI 在补偿后还使用专门的
`AiCompensateAndSeamBlendShader` 消费 Compensator/Edge 缓冲；即使
`useLSC=false`，该完整路径也不等同于“CPU 算一个 gain 后走普通 AI blend”。

low-level color 必须同时写两处：

- setup `+0x7b` 决定初始化阶段是否建立 type 4 NNColor 资源；
- `setLowLevelColorAdjust:` 写 Stitcher 的另一份帧级属性（对象 `+0x2e9`）。

漏掉任意一处都不是 DJIStudio 行为。`setLowLevelColorBlend:false` 选择
`runAndBlendMultiBand`，为真选择 `runAndBlendNovelLinear`。

## 3. 正式 setup 的证据

`StitcherSetupInfo` 的 runtime 编码对应 128 字节结构。关键偏移为：

| 偏移 | 内容 |
| ---: | --- |
| `+0x00/+0x08` | Metal device / command queue |
| `+0x10/+0x18` | pixel format / stitch method |
| `+0x20/+0x28` | 两个 mask 路径 |
| `+0x30` | AI/NNColor 模型根目录 |
| `+0x48/+0x4c` | `Hwide` / seam width |
| `+0x50..+0x5c` | 其他应用几何字段 |
| `+0x60/+0x64` | top / bottom crop ratio |
| `+0x70` | product 字符串 |
| `+0x79/+0x7a/+0x7b` | SunGlare low / dInfer / low-level color |

DJIStudio 主程序 `-[DualStitcher initWithPanoContext:]`（运行时
`0x101eff9f0`）先把 128 字节 setup 整块清零。method 0 的正式 nonparallel
dynamic 分支和 method 1 的普通 AI 分支均不写 `+0x50/+0x54/+0x58/+0x5c`；
四项保持零。只有其他 Raw/HighPrecision 分支写其中字段。因此 Host 把四项
内部固定为零，不向调用方暴露伪自由度，并用 offset `static_assert` 锁住 ABI。

正式 traditional setup 的两个 mask 路径也保持 `nil`。产品对象本身虽有
`isDynamic=false` 保留既有静态边界的行为，但正式 app 每帧传 true，且本 Host
没有可信的初始静态边界来源，因此只接受 true；外部边界数组、自定义 mask 和
false 路径均不开放。

## 4. 普通 AI 的 wide/core/cap 几何

两张普通 AI 输入纹理的高度必须是 setup `+0x48` 的 `Hwide`。产品在
`StitcherSharedContext` 中按 **float** 顺序计算：

```text
factor = 2 * min(top, bottom) / (top + bottom)
core   = round_away_from_zero(Hwide * factor)
```

产品先计算 `fabsf(factor - 1.0f)`，再提升为 double 与 `1e-6` 比较；大于阈值
时把 core 向下对齐为偶数。是否需要 cap 裁剪是另一项独立判断：先做
`fabsf(top - bottom)`，再提升为 double 与 `1e-6` 比较。即使两 ratio 判为相等，
denominator/factor/core 仍会先计算；例如两个 `FLT_MAX` 产生的 `inf/inf` 必须在
进入产品前拒绝。

当 `need_crop=false` 时，selector 直接返回 `Hwide` 高结果。若极端 float 输入
让独立 factor 计算得到 `core != Hwide`，Host 明确拒绝该互相矛盾的尺寸分支。
当 `need_crop=true` 时，`0x4e000` 一带把 upper 尾部和 lower 头部裁成 core，融合
后在 `0x4e490..0x4e4f8` 回填：

```text
upper cap: [0, Hwide-core)
blended core
lower cap: [core, Hwide)

output_height = 2 * Hwide - core
```

因此非对称 crop 下，完整普通 AI 的输出通常比每张输入高；dispatcher 不能继续
假定输出高度等于输入或 core。dynamic 不使用该 cap 路径，输入和输出高度均为
`Hwide`，正式 setup 的 crop 固定 `1.0/1.0`。

## 5. 状态与时序

method 0 初始化成功位是 `0x1`。产品还可能同时带 `0x1000` 可选资源位，不能
把它误判成失败。method 1 的初始化成功/失败位为 `0x10/0x20`，执行成功/失败位
为 `0x40/0x80`；常见最终成功状态是 `0x50`。

两种后端都应按视频帧序复用。`resetTemporalState` 能恢复 traditional dynamic
的 `PISFlowAB` 首帧状态；DJI 1.1.45 的同名 selector不触及普通 `PISFlowAi` 和
NNColor 时序对象。因此 Host 对普通 AI 返回 `unsupported`，seek 或换片段必须
`reset()` 后用同一 options 重新 `initialize()`，不能只把 SDK 帧计数清零。

## 6. 资源锁定

Host 校验 framework、直接依赖、实际所属 metallib 和模型目录；进入 runtime
的路径最终都 canonical 为绝对路径。DJI Studio 1.1.45 对应 SHA-256 为：

| 文件 | SHA-256 |
| --- | --- |
| `DualStitcher` | `9700867ec91e6c656c90173012cff47b87fa7266aa64f9c11a6b4c051af7fe17` |
| `openmcv2` | `a083a0b1db932b40ed6393270e3c184b73f611232687c6cfdd8d65f441db57a9` |
| `ml_fis` | `308f663fa8e971e5134e73ddcba0f1faccffd830d250b99c744b962a8ad60278` |
| `libMNN.3.1.2.dylib` | `da33015df632cdfcb234bb261314301e42b09f87ce13e6f54a137e2f5df9810f` |
| `libdInfer.dylib` | `ddcce3bb7a5e1a69cbc30d1961afc6586c9a93eaabdc3e26544026c7e0fd30d9` |
| `default.metallib` | `77750d7ec3feaa14469474e6c04b6ce91c3cf313a37a90f443e439c2b4793e9e` |

普通 PISFlowAi 模型 `abc023446689def0.bin` 的 SHA-256 是
`19ea2e120f50760f00108f7783891d88a10bbc116a35223aa8704ceb1e7da0fe`；
NNColor 模型 `abc223406689def0.bin` 是
`6dd1dc7fbef7d28999993f6718a16140f1fe006afb0dd2f6bacd9d87ec7cb64e`。
模型根可使用当前 framework 的原目录，也可使用保持同一相对结构的 canonical
精确副本；非空显式路径优先，为空则解析仓库中的 1.1.45 版本锁定资源包。两种
位置都逐文件校验上述 SHA-256。`default.metallib` 仍必须属于实际加载的
DualStitcher framework。

## 7. 产品与 Host 数值 oracle

固定 960x96 BGRA8 研究输入的 packed FNV-1a 64 位结果如下；本地 Host 与产品
oracle 逐项一致：

| 路径 | 关键开关 | 哈希 |
| --- | --- | ---: |
| dynamic 10.1 | compensate=false | `08ac49285a96ba96` |
| dynamic 10.1 | compensate=true, lowAdjust=false | `1bcd455fda797792` |
| dynamic 10.1 | compensate=true, lowAdjust=true | `a975142dd0c70b80` |
| dynamic 10.2 | NNColor, lowBlend=false | `01164419585903de` |
| dynamic 10.2 | NNColor, lowBlend=true | `4df0c60cf6bac298` |
| 普通 AI 10.1 | compensate=false | `aff89f96387651d5` |
| 普通 AI 10.1 | compensate=true | `cf0b420220449f25` |
| 普通 AI 10.2 | NNColor | `30a4e5965e842750` |
| 普通 AI 10.1 | crop=1.9/2.1，输出 960x102 | `0bfa3e7d8a29f641` |
| 普通 AI 10.1 | crop=1.25/1.0，core=84，输出 960x108 | `a37d07224a0cea2d` |

当前合成样本中部分 `useLSC=false/true` 结果相同，只能说明该样本的 LSC 没有
改变最终量化字节，不能推出 LSC 恒为 no-op。1:1 承诺来自相同二进制、资源、
setup、selector ABI 和实际分支调用，而不是用这组相等哈希省略 LSC。

研究入口为 `tools/research_traditional_compensation_oracle.mm`、
`tools/research_traditional_compensation_local.cpp` 和
`tools/research_traditional_geometry_contract.cpp`。

## 8. dispatcher 接线边界

完整 Host 存在且初始化 key 全匹配时，让它接管整个 traditional selector，key
至少包含 backend、product/device type、宽度、输入 `Hwide`、物理像素格式、
AI crop ratios、SunGlare low 档、low-level color adjust/blend。dynamic 帧参数的
`update_dynamic_boundaries` 必须来自 `options.flow.update_dynamic_boundaries`。

严格 seam dispatcher 的非并行 ordinary AI 无条件要求完整 Host，因为
portable MNN 仅有数值误差级 oracle；dynamic 在 `compensate=true` 时也要求
Host。后者的
原因是 `useLSC=false` 仍执行产品 Compensator、Metal apply 和专用融合，type 4
NNColor 也必须使用初始化时写入两份 low-level 开关并加载真实模型的 selector。
这些路径都不能由 portable gain/颜色融合冒充。普通 CPU AI/compensate 只保留给
底层兼容 API，不能标成完整产品的像素级等价。任意外部 `exposure_gains` 也不得
与产品 Host 混用。

`simpleStitchSeams` 的 ABI 没有 `useLSC` 参数，内部固定传 `false`，不属于本
Host。普通 AI 虽保留 SunGlare/gamma ABI 参数，但 build 26798 不读取它们；
dynamic 才把两者交给 `PISFlowAB`。这些路径均没有接收外部 exposure gain 的
selector 参数。
