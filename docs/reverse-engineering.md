# DJI Studio 1.1.45 拼接与增稳兼容性说明

本文记录 PanoStitchKit 针对 DJI Studio 1.1.45（build 26798）的逆向证据、
已恢复行为和明确边界。文中的“精确”仅约束对应函数、输入域和 oracle；除非另有
说明，不代表从媒体解码到最终导出的整条应用链已经逐像素 1:1。

## 证据口径

本项目按以下等级描述结论：

1. **逐字节 oracle**：固定输入经产品运行时与本实现输出相同字节或相同哈希。
2. **数值 oracle**：逐元素比较，通过已记录的精确值或误差上限。
3. **控制流恢复**：由反汇编、符号、参数和运行时拦截确定调用顺序与分派。
4. **独立兼容实现**：行为与接口已按证据实现，但尚无覆盖真实素材的全链黄金图。

不能把某一子阶段的一级或二级证据外推为整套 DJI Studio 已对所有输入逐像素一致。

## 目标应用指纹

分析对象为 DJI Studio 1.1.45（build 26798）。主要文件 SHA-256：

| 组件 | SHA-256 |
| --- | --- |
| `DJIStudio` | `3e1de6610043d0d225fa6ed5819ff0d223159877909471d9e70719270912cb54` |
| `MKMediaEditor` | `486455673a0acd3e8e2057e1117d6545c011292def1cb986cd599aec854b0500` |
| `DualStitcher` | `9700867ec91e6c656c90173012cff47b87fa7266aa64f9c11a6b4c051af7fe17` |
| `DualStitcher default.metallib` | `77750d7ec3feaa14469474e6c04b6ce91c3cf313a37a90f443e439c2b4793e9e` |
| `pano.metallib` | `910f58b8b9c1c207125c2cefd1e845d3f0460eee8f7203647eb7adba1988d25f` |
| `eis.metallib` | `361c7ddddb277a8d251094871a51e75ba3be06ba1dd75112a9d1514101514abe` |

所有版本私有偏移、模型、哈希和负向行为只对该指纹成立。

## 已提取 seam 的接口边界与整图近似边界

Studio 正式图像路径不是“全景中央裁一条带，再逐行贴回”。已恢复的职责为：

```text
原始相机纹理
  -> MLTSeamExtractingNode / PanoRectPass
     （产品 CSV mesh、相机 mask、逐帧 EIS 纹理坐标）
  -> 上下两张 seam 纹理
  -> DualStitcher 的 simple / PISFlowAB / PISFlowAi / PISFlowAiAB /
     HighPrecision 内核
  -> MLTStitcherNode / PanoSpherePass
     （原始纹理、拼接 seam、EIS 坐标、矩阵和 gamma）
  -> 最终全景
```

因此，本库把两种入口严格分开：

- `stitchDjiSimpleSeams`、`stitchDjiSeamsWithDjiPisFlow`、
  `stitchDjiSeamsWithDjiPisFlowAi`、`stitchDjiHighPrecisionSeams`、
  `stitchDjiHighPrecisionSeamsWithCompensation` 和
  `stitchExtractedDjiSeamsWithDjiStudioDispatch` 接收已提取 seam；这些 API
  定义产品拼接内核的职责边界。各后端的逐字节、数值或控制流证据必须分别判断。
- `stitchDualFisheyeWithDjiPisFlow` 和 `stitchDualFisheyeWithDjiPisFlowAi`
  使用本库 f-theta 全景视图和中央裁剪。Studio dispatcher 只有显式设置
  `allow_approximate_pano_passes=true` 才运行同一近似，否则默认拒绝。它们都
  没有产品 CSV/EIS mesh、mask、seam UV 和 PanoSpherePass 回填，只能称为
  上游投影/回填近似。

整图便捷入口返回的 `seam_crop_y`/`seam_crop_height` 是该近似裁剪范围，不能
解释成产品 extractor 的实际像素来源。

## seam 几何与收窄顺序

`calculateDjiStudioSeamGeometry` 保留了产品的 double/float 转换点及整数舍入。
设 `S` 为 `PanoContext+0x98` 的 double 半幅尺寸：

```text
W = trunc(2 * S)
even_size(x) = 2 * round_away(float(x) * 0.5)
```

这里 `even_size` 对应产品“乘 0.5、`frinta`、自加、`fcvtzs`”的顺序，不能用
任意语言默认的银行家舍入替换。

### 普通 seam

普通 `stitchType` 的默认 `seam_overlap_ratio` 为 `0.038f`：

```text
r2 = float(2 * seam_overlap_ratio)
H = even_size(float(S * double(r2)))
```

`S=3840` 时得到 `W=7680`、`H=292`。

### 普通 AI seam

默认值为 `inner=0.1f`、`top=1.0f`、`bottom=1.0f`。产品不是直接取固定
10:1 高宽比，而是按以下顺序计算：

```text
B      = fcvtas_i32(S * double(inner))
Hw0    = fcvtms_i32(float(top + bottom) * float(B))
rw     = float(double(Hw0) / S)
Hwide  = even_size(float(S * double(rw)))

T      = trunc_i32(top)
D      = trunc_i32(bottom)
factor = float(2 * min(T, D)) / float(T + D)
H      = fcvtas_i32(float(Hwide) * factor)
若 abs(factor - 1) > 1e-6，则 H &= ~1
```

先得到 `Hwide`，再计算内部 `H`；顺序和精度收窄均可影响边界值。默认
`S=3840` 时 `Hwide=768`、`H=768`。非对称 top/bottom 时不得跳过最后的
比例和偶数收窄。

上式的 `T/D=trunc(top/bottom)` 属于上游 extractor 几何。普通
`aiStitchSeams` 与并行 `PISFlowAi_Sep` 的 SharedContext 会另用未截断的原始
float ratio 计算 runtime `coreH`：

```text
factor = 2 * min(top, bottom) / (top + bottom)
coreH  = fcvtas_i32(float(Hwide) * factor)
若 double(fabsf(factor - 1)) > 1e-6，则 coreH &= ~1
need_crop = double(fabsf(top - bottom)) > 1e-6
```

两个阈值独立。同步 selector 在 `need_crop=true` 时固定拼接 upper 的尾部与
lower 的头部，然后输出 `upper 头部 + blended core + lower 尾部`，高度为
`2*Hwide-coreH`；top/bottom 谁大都不交换方向。并行 AI 只输出 core，外层负责
后续布局。便携整图入口没有产品 composer 坐标，因此明确拒绝非对称比例。

### HighPrecision seam

默认 `high_precision_ratio=0.2f`：

```text
H = even_size(float(S * double(high_precision_ratio)))
```

产品发布的三组尺寸为 `3840×384`、`6000×600`、`7680×768`。

## 应用层分派

同步“已提取两 seam”的 `MLTStitcherNode::stitch` 先检查独立 HighPrecision
标志，再解释 `stitchType`：

| `stitchType` | 路径 |
| --- | --- |
| `0` | dynamic flow |
| `1` | simple |
| `2` | equal weights |
| `3` | AI flow |
| `4` | equal weights with mask |
| 其他（含 `5`） | 回退到 simple |

正式整图 plane/cylinder render 不能复用上表：`5` 选择四 seam RawStitcher，
其他未知值回退 dynamic。seam geometry 则只把 `3/5` 视为 wide，其余未知值
使用普通高度。`resolveDjiStudioStitchType` 因兼容既有 API 只表达同步两 seam
规则；整图入口使用独立的 `resolveDjiStudioWholeImageStitchType`。

路径差异来自直接控制流而非推测：PanoPreview 同步分支
`0x100147394–0x1001478ac` 把非 0..4 值送入 simple；正式 plane/cylinder
render 分别在 `0x101ebd558`、`0x101ed8e48` 特判 type 5 调 raw，并让其他
未知值落到 dynamic。并行 predicate 仍只接受原始值 0/3。

`DEVICE_TYPE` 是另一个独立维度，由产品字符串决定：

| 产品字符串 | `DEVICE_TYPE` |
| --- | --- |
| `10.1.0` | `2` |
| `10.2.0` | `4` |
| `53.0.0` | `3` |
| 其他 | `2` |

所以 `stitchType=3` 只表示“选择 AI”，并不等于 `DEVICE_TYPE=3`。

其他已确认分派规则：

- HighPrecision 优先级高于 `stitchType`。
- dynamic 中 `low_level_color_blend=false` 选择
  `MultiBandBlendLowHighFrequOpt`；为 `true` 时选择 `NovelLinearBlend`。
  主编辑路径通常为 `false`，proxy/transcode 路径可设为 `true`。
- dynamic 的 PIS 构造尺度由产品类型固定：DEVICE_TYPE 2/4 为
  `coarsest_scale=1`，DEVICE_TYPE 3 为 `2`；未知产品按 type 2 使用 `1`。
  应用 dispatcher 会覆盖底层 flow 选项。
- 并行路由先检查独立总开关 `enable_parallel_stitch`（配置缺失时的代码
  fallback 为字符串 `"0"`），再检查 fallback 为 `0xff` 的
  `parallel_stitch_mask`。本次审查机器的 `PerformanceSettings` 显式设置
  总开关 `"1"`、未覆盖 mask，因此有效值是 `true/0xff`。总开关开启、HighPrecision
  关闭且产品属于 `10.1.0`/`10.2.0`/`00.1.0` 时，dynamic 用 bit 0、AI 用
  bit 1；其他 stitchType、`53.0.0` 与未知产品均不走 Sep。mask 的缺省值不能
  单独证明正式运行时启用了并行。SDK options 默认采用本次已审计环境的有效值；显式
  false 用于复现配置缺失时的底层 fallback。
  该有效配置来自 `~/Library/Application Support/DJI Studio/setting.ini` 的
  `PerformanceSettings` JSON，而不是从二进制字符串 fallback 猜出。
  ARM64 `-[DualStitcher isParallelStitchingEnabled]`（`0x101f02790`）的三个
  产品比较常量也只包含上述白名单；`-[DualStitcher initWithPanoContext:]`
  （`0x101eff9f0`）在选择 `initWithStitcherInfoSep:` 前先调用它。framework
  虽能在手工 Sep setup 下构造 `PISFlowAiAB_Sep`，但 `53.0.0` 的正式应用路径
  不可达该类，不能把它接入 dispatcher 后仍称为 1:1。
- `use_lsc`、`low_level_color_adjust`、`low_level_color_blend` 是三个独立开关。
- DEVICE_TYPE 4、`isCompensate=true` 且 NNColor 初始化有效时，
  `low_level_color_adjust` 会跳过普通 Compensator；`low_level_color_blend`
  为 false/true 时分别调用 `runAndBlendMultiBand`/`runAndBlendNovelLinear`，边界
  仍按“已补偿”的 `0.99` 阈值刷新。traditional dynamic 在 DEVICE_TYPE 2/3
  也读取公开 color-adjust setter：它改变 Compensator/EdgeCompensator 的 apply
  阶段，不能按“非 DEVICE4 一律忽略”处理。ordinary AI 的 DEVICE_TYPE 2
  不读取该 setter。
- simple 固定选择 `NovelLinearBlend`；equal 两条 selector 不接收曝光补偿或
  SunGlare 参数，相关开关在产品中没有可观察作用。
- 普通 `DEVICE_TYPE 2/4` AI 固定使用 seam 线性融合，其函数签名不接收
  SunGlare/gamma。
- DEVICE_TYPE 3 AI 固定进入版本锁定的 `PISFlowAiAB` Host，应用层强制
  `isCompensate=false`。Host 缺失或资源指纹不符时明确失败，不回退普通 AI。
- type 5 的正式整图 setup 选择 method 2，并调用九参数、四 seam 的 raw
  selector；当前整图便捷 API 缺少四 seam 输入时必须返回 `unsupported`。
  同步两 seam selector 的直接调用仍按其真实 default 分支走 simple。
- 未实现的产品专属组合应返回 `unsupported`，不能换算法后仍标记为对齐。

## 普通 PISFlowAi 与 PISFlowAiAB

两者是独立产品后端，不能互换。

### 普通 PISFlowAi

普通 AI 资源为 `abc023446689def0.bin`。其固定张量为：

| 名称 | 形状 | 布局 |
| --- | --- | --- |
| `input0`、`input1` | `[1,3,96,960]` | float32 NCHW |
| `output0`、`output1` | `[1,2,48,480]` | float32 NCHW |

模型将 0～255 输入乘 `0.007842999882996082` 后减 1。固定图含 79 个卷积和
716,076 个浮点参数，使用卷积、depthwise 卷积、标量运算、残差、拼接、布局
转换和 `align_corners=true` 的双线性上采样。C++ 实现嵌入权重，不依赖 MNN。

确定性非平凡输入上，两路原始模型输出相对 MNN CPU 后端的最大绝对误差约为
`4.9e-5` 和 `8.7e-5`，平均绝对误差约 `5e-6`。这属于模型层数值 oracle，
不是整幅全景的逐字节 oracle。

普通宿主链已按产品顺序恢复：

```text
按原始 float ratio 裁 upper 尾部/lower 头部 -> 多级抗锯齿缩放
-> alpha 129 门控与 RGB NCHW
-> 两路模型光流 -> 尺寸/位移缩放 -> 动态 seam
-> FusionMaxFlow(maxclip=7) -> 可选运动时域滤波
-> 完整二维 5×5 box -> 环形 edgeProcess
-> AI threshold/三角 warp -> 边界刷新 -> seam_linear 融合
-> 同步 selector 回填 upper 头部/lower 尾部 cap
```

`FusionMaxFlow` 是逐分量限制相反方向候选后选择绝对值较强方向，不等同于
`(l2r-r2l)/2`。文档和代码不再把早期对称平均近似描述为产品 AI 宿主。

### DEVICE_TYPE 3 的 PISFlowAiAB

`product_version == "53.0.0"` 的 AI 分派构造独立 `PISFlowAiAB`，拥有独立
模型/Host、SunGlare 和融合链，不是“普通 PISFlowAi 加一个旋转参数”。已确认的
外层顺序包含两图 180° 翻转、输入交换、AB 处理和结果翻回；最终使用
`NovelLinearBlendShrink`，即先求普通 NovelLinear 区间，再把交叉淡化收窄到
seam 高度的 35%～65%。

任何兼容实现都必须走独立 AB 后端。若独立后端或其版本资源不可用，分派器应明确
失败，绝不能静默调用普通 `PISFlowAi`。

正式 `DjiPisFlowAiAbHost` 通过纯 C++17 的 `dlopen`/Objective-C runtime 调用
DJI 原始 MNN/Metal 实现，并校验 DualStitcher、openmcv2、ml_fis、MNN、dInfer、
metallib 和 `abc323446689def0.bin` 的 1.1.45 SHA-256。960×96 fixture 的产品
直连与 Host 输出都是 `0x8216304a224858f5`。3840×384 的产品直连自身出现过
`0x9473b8648ab1f1bf` 与 `0x7c9781f30249ee07` 两种跨进程结果；Host 命中同一
集合，但现有证据不足以解释产品内部的选择，不能声称该尺寸有单一确定哈希。

AB selector 允许 SunGlare bool 与 gamma 指针的四种组合。只有 true+非空会
实际执行 SG，并要求固定 789×394 RGBA16Float；true+nil 与 false+nil 跳过，
false+非空也跳过并原样返回 gamma。详细资源指纹、状态位与 oracle 见
`tools/research_pis_flow_ai_ab_notes.md`。

## SunGlare 路由与逐字节 oracle

`SunGlarePass` 的 CPU 实现保留 Apple GPU 的关键量化行为：逻辑 RGBA/BGRA
通道、UNorm 量化、纹理线性权重以及 binary32 到 binary16 的向零舍入（RTZ）。
对抗探针证明这里不是 RNE；例如一个边界值产品写出 `0x3185`，RNE 会得到
`0x3186`。

三组固定正式 fixture 的 FNV-1a 64 如下，U、D、gamma 均逐字节一致：

| 模式 | U | D | gamma |
| --- | --- | --- | --- |
| RGBA8，正常 | `0x575e625549f24a13` | `0xb058fc920f157464` | `0x27fded53d4479f25` |
| BGRA8，正常 | `0x7d5c8efcad45ea9c` | `0xe3658aed70377345` | `0x2a9032476c491105` |
| RGBA8，low-level | `0x3b071d23624cc618` | `0xfa18f4bcee2468b9` | `0x8c9ac5f2a4cd1945` |

产品路由必须严格区分：

- `PISFlowAiAB` / `_Sep` 持有并调用该 pass。
- simple 的入口是独立 `PISFlowAB::calcSunGlare`。
- traditional dynamic 在 `PISFlow/PISFlowAB::calcBidirection` 的前导中运行
  对应传统宿主控制流。
- 普通 `DEVICE_TYPE 2/4` 的 `PISFlowAi` 签名没有 gamma/SunGlare 参数。

传统 wrapper 已按 `calcSunGlare` 的独立控制流接入，并在三类产品 oracle 上
逐字节一致：RGBA8 正常档输出 U/D/gamma 为
`dec869b89e924116`/`49a446b9b9d90a75`/`2725be4540d6fddc`；BGRA8 正常档为
`f6b9d85cf27f7210`/`17518844b84f005f`/`5d6fc2b0dfbbf3bd`；dynamic 低档为
`b3a11339d4f89e8e`/`14c3b7ecb1725e6b`/`22be12d7b75aa9e9`。

dynamic 的顺序尤其不可交换：先从原 full U/D 构造 low，SG 只修改 full，PIS
继续用 SG 前 low 估流，最终 warp 才读取 SG 后 full。本库为此提供 prepared-low
估流入口；直接在 SG 后调用会再次下采样的普通 flow API 仍不是产品等价路径。
完整阶段哈希见 `docs/research-pis-flow-ab-sun-glare.md`。

### 并行 PISFlowAB_Sep

`00.1.0`/`10.1.0`/`10.2.0` 的 parallel dynamic 路径使用独立
`DjiPisFlowAbSepHost`，而不是同步 PISFlowAB。应用先查询产品实际光流尺寸，
再分配 usage=7 的 RGBA32Float 外部纹理；10.x method 0 的无边框尺寸为
`floor(seam_width*30/seam_height) × 30`。框架内部还有左右共 10 列边框，但
在对外 `_bidir_flow` 前已扣除。两阶段必须用同一 flow 与 fence 顺序执行
`dynamicStitchCalcFlow`、`dynamicStitchWarpFusion`。

960×96 的 10.1/10.2、RGBA/BGRA 首帧/次帧/reset 以及传统 SG 组合均命中
产品逐字节哈希。`00.1.0` 的 runtime ivar 与输出又确认实际对象同为
PISFlowAB_Sep；二进制保留的 PISFlow_Sep 不在该白名单映射上。该证据只覆盖
已提取 seam；并行 AI 的模型、流尺寸与 selector 均不同。资源表、控制流和完整 oracle 见
`tools/research_pis_flow_ab_sep_notes.md`，`00.1.0` 的独立反证见
`docs/research-pis-flow-ab-sep-001.md`。

### 并行 PISFlowAi_Sep

同一三个产品的 parallel AI 使用 `DjiPisFlowAiSepHost`。它固定 method 1，
默认正式 `use_dinfer=true`，先尝试随包加密 Core ML `model_a`，再由产品自行
处理 MNN fallback；显式研究模式可用 `use_dinfer=false` 直接加载同包 MNN。
外部 flow 是 usage=7 的 RGBA32Float ABI 占位纹理，实测保持全零；真正对齐场
从版本锁定 `PISFlowAi_Sep` 私有 CVMetalTexture 读回，几何是
`floor(seam_width*48/coreH) × 48`；CalcFlow 与 WarpFusion 必须复用同一 flow、
fence 和 command queue。输出为 `seam_width × coreH`，不会执行同步 selector
的 cap 重建。

10.1.0 BGRA 与 10.2.0 RGBA 的固定首帧哈希分别为
`8a4c62eeeefa2294`、`40bfe3b478ac3166`。普通 Sep 不读取 SG/gamma，非空
789×394 RGBA16Float gamma 保持原样；compensate/useLSC 与 DEVICE_TYPE 4
NNColor 仍在 WarpFusion 阶段生效。完整 ABI、资源、crop 和状态证据见
`tools/research_pis_flow_ai_sep_notes.md`。
DEVICE_TYPE 2 的正式 `compensate=true` 还会读回两组 vertical alpha、
HOR_FACTORS 与 EdgeGains，并按 `AiCompensateAndSeamBlendShader` 在 RGBA16
上执行 YCrCb 补偿和 SeamBlend；dInfer/MNN 的合成代理 oracle 最大误差均为 1。

Host 在初始化前额外封锁目标 Metal 2D 上限、ordinary AI 已验证的小尺寸故障
边界和小 NNColor 假成功。普通 AI Sep 成功后状态可保持 `0x10`，因此以 FIFO
完成、`0x10` 存在且 `0x20/0x80` 均不存在为成功条件。CPU 输出/gamma/私有几何
缓冲也先于两阶段 selector 分配，防止失败后 Host 计数与产品时序脱节。
已观察的 active-crop 样本会触发 GPU flow 越界诊断，所以当前 Host 按产品
`fabsf(top-bottom)>1e-6` 条件拒绝 active crop；待 ratio/方向/backend 矩阵形成
无诊断 golden 后才能缩小该门禁。dynamic Sep 的正式 crop 则固定为 1.0/1.0。

## HighPrecision 可选 runtime Host

当前 arm64 HighPrecision 使用 `ml_fis`、`libdInfer` 和加密 Core ML 资源，
不是 `Stitcher-Mac.bundle/case_00/model_v1.0.1_96x960.bin`。旧的 ml_fis Host
与完整 DualStitcher 补偿 Host：

- 仅支持 macOS arm64 和 DJI Studio 1.1.45（26798）资源；
- framework、动态库与日志根要求调用方显式提供绝对路径，不搜索
  `/Applications`；模型/配置根为空时解析版本锁定资源包，非空时显式路径优先；
- 先逐文件校验 SHA-256，再加载依赖；
- 严格接收物理 BGRA8，可接受有 padding 的 stride，并在调用 C ABI 前逐行压紧；
- 两种 Host 在同一份 PanoStitchKit 链接镜像内共用 `ml_fis` 租约，并复现首帧标志、
  `StepA → StepB` 和产品错误状态；完整 Host 还执行位于两步之间的
  `ai_compensateWarpedSeams`；
- 只接受 `3840×384`、`6000×600`、`7680×768`。

关键动态库 SHA-256：

| 文件 | SHA-256 |
| --- | --- |
| `ml_fis` | `308f663fa8e971e5134e73ddcba0f1faccffd830d250b99c744b962a8ad60278` |
| `libdInfer` | `ddcce3bb7a5e1a69cbc30d1961afc6586c9a93eaabdc3e26544026c7e0fd30d9` |

正式确定性输入的首帧输出 FNV-1a 64：

| seam 尺寸 | 输出哈希 |
| --- | --- |
| `3840×384` | `0x465559de6ef7ab1f` |
| `6000×600` | `0x0b23eb225da1bade` |
| `7680×768` | `0x93007f89f8acfb52` |

`ml_fis` C ABI 只覆盖旧 Host 的 StepA/StepB；产品 `isCompensate=true` 的
`ai_compensateWarpedSeams` 位于两步之间的 DualStitcher Metal 层，现由完整
Host 调用。DJIStudio 主程序只使用把 `useLSC` 固定为 `NO` 的三参数入口，故
应用 dispatcher 会忽略 HighPrecision 的顶层 `use_lsc`；底层四参数入口仅供
直接研究。一个探针中打开补偿恰好得到相同哈希，不能据此证明补偿普遍为恒等；
当前沙箱又无法创建 Metal device，因此现有精确声明是资源、ABI、selector、
控制流、尺寸/格式与状态位，而不是所有真实素材上的补偿逐字节结果。

完整模型与配置文件清单见 `docs/research-high-precision-oracle.md`。其他版本、
x86_64 stub、资源缺失或指纹不符均不是支持范围。

## 传统 PISFlowAB

传统路径使用 8×8 patch、步长 5。普通配置 `coarsest_scale=1`，最细网格高
30 像素；大配置 `coarsest_scale=2`，最细网格高 60 像素。主要顺序为：

1. 按产品系数生成灰度与 alpha 掩码，建立高斯抗锯齿金字塔。
2. 计算 Sobel 梯度和 patch 一、二阶张量。
3. 列优先执行 `PISFwdCPUNew` 的候选、传播、逆误差权重和四步 Newton。
4. 从右下向左上执行 `PISBwdCPU` 的邻居传播、救援和门限状态机。
5. 残差加权稠密化并逐层细化两个方向。
6. 移除边框，计算 `(first_to_second-second_to_first)/2`，再执行产品 5×5
   滤波与可选时域 EMA。

arm64 oracle 覆盖方向、尺度、正负位移、噪声、高度和粗流种子；384 组打印的
binary32 patch 分量没有差异。该证据约束 patch 求解器，不自动覆盖产品
PanoRectPass 或真实视频整链。

### Traditional 完整 selector 与补偿

`DjiTraditionalCompensationHost` 不是只替换一个增益函数，而是直接调用完整
`FlowStitchSeams`/`aiStitchSeams`。正式应用先把 128 字节 setup 清零；method
0/1 都不写 `+0x50/+0x54/+0x58/+0x5c`，Host 因而把四项固定为零，不向调用方
暴露研究探针中的伪自由度。ordinary AI、DEVICE_TYPE 4 NNColor 需要的 model
root 允许使用 canonical 精确副本或构建期版本锁定资源包，并继续逐文件校验
SHA-256。只有 `default.metallib` 保留 framework 归属约束，因为产品并不读取
setup 中的另一份 metallib 路径。

`low_level_color_adjust` 同时写 setup `+0x7b` 和公开 setter：前者参与 NNColor
资源创建，后者改变 traditional dynamic 的 Compensator apply 控制流。完整 Host
还原样传入 isDynamic、isCompensate、useLSC、deviceType 与 dynamic SunGlare，
并返回产品 stitch status。严格 seam dispatcher 的非并行 ordinary AI 无条件
要求完整 Host，因为 portable MNN 只有数值误差级 oracle；dynamic 则在
`compensate=true` 时强制要求 Host，因为 useLSC=false 的普通 Compensator/
专用融合和 DEVICE_TYPE 4 NNColor 同样不是 portable 完整 selector。外部 gain
field/static boundary 不是产品 selector 参数，
选择 Host 时会被拒绝。固定哈希与开关矩阵见
`tools/research_traditional_compensation_notes.md`。

## Raw 四 seam selector

正式整图 type 5 使用独立的四纹理 ABI：两张 BGRA8 sRGB seam 负责引导，两张
RGBA16Uint RAW seam 负责输出，且两对几何互相独立。返回纹理固定跟随 RAW
宽高；`useLSC` 参数在 build 26798 中不读取，compensate=false/true 分别进入
RawNovelLinearBlendShrink 与 RAW 增益补偿加 MultiBand。

随包 `abc023446689def0.bin` 是新版加密封装，而 Raw 路径使用固定 XOR("101")
解包，stock 构造器打印 `Invalid model` 后终止进程。正式
`DjiRawStitcherHost` 只校验原包 framework、依赖、metallib 和模型精确指纹，
随后安全返回 `unsupported`；原包模型的重定位副本同样无法改变解包协议。研究
重封装模型仅用于隔离锁定 selector ABI，既不
进入仓库也不受正式 Host 接受。故当前只能声明 Raw ABI/失败边界对齐，不能声明
stock 1.1.45 Raw 拼接可运行。详细记录见 `docs/research-raw-stitcher.md`。

## warp、动态 seam、曝光与融合

`FlowResizeWithRGBAWarpFragment` 在归一化坐标采样，X 在全景接缝处环绕一次，
Y 越界为透明黑。归一化输出行 `t` 上，上图采样 `p-tF`，下图采样
`p+(1-t)F`。AI warp 另外应用逐列 flow threshold。

`updateSelfiStickMaskInfoShader` 逐列扫描 alpha：上图从底向顶找最后有效行，
下图从顶向底找第一有效行；无补偿阈值为 `0.5`，补偿后为 `0.99`。

动态水平 seam 默认把候选区域缩放到 120×36，综合光流分歧、梯度、坏流膨胀、
中心/运动代价和时域约束，再以三前驱动态规划求解。持久状态限制小网格 seam
每帧最多移动一行。

曝光 `Compensator` 已恢复直方图预处理、块统计、Y/Cr/Cb 增益求解、无效块修复、
异常值删除、时域匹配、空间平滑、扩展和应用。视频应复用
`DjiExposureTemporalState`。

融合实现包括 NovelLinear、NovelLinearShrink、seam linear、两类 equal、固定
5×5 双带 multiband 以及学习型颜色变体。`NovelLinear` 只在有效重叠中间一半
交叉淡化；`NovelLinearShrink` 再限制到 seam 高度的 35%～65%。

## 像素格式与 BGRA 契约

`PixelFormat::rgba8` 与 `PixelFormat::bgra8` 表示真实物理字节顺序。Metal 对
BGRA texture 采样仍向 shader 提供逻辑 RGBA，所以 CPU 路径必须通过
`logicalChannelIndex` 映射，不能把内存 B 当作逻辑 R。

正式契约为：

- 两张配对输入必须具有相同尺寸和相同像素格式；RGBA/BGRA 混用返回错误。
- alpha 仍位于第四字节；覆盖 `0`、`128`、`129`、`255` 的门限行为有回归测试。
- 非紧密 `row_stride` 受支持；校验同时防止紧密行宽和末行地址计算溢出。
- AI 预处理诊断图统一规范化为物理 RGBA8，但保留逻辑 R/G/B/A 数值。
- HighPrecision 是独立 ABI，只接受物理 BGRA8，绝不自动交换 R/B。

## 元数据、相机数学与滚动快门

### DNG

标签 `0x100E` 载荷为 `0xC90` 字节：两个前导 `u32`、姿态数量、最多 200 个
`wxyz` float 四元数和一个尾部 float。SDK 对外转换为 `xyzw`；未知字段使用
中性名称，不猜测业务含义。

标签 `0x100D` 是两个连续 `0x258` 字节标定记录，顺序为 master、slave。
已解析 `cx/cy/fx/fy/xi`、径向和切向系数、温度、尺寸、欧拉角、相机与 IMU
外参及温度补偿。不透明区域原样保留。

XMP 支持 `ReadoutTimer`、`SensorDirection`、`ImuSamplingRate`、`ITDValue`、
`SensorWidth`、`SensorHeight` 和产品实际拼写 `EposureEIMode`。

### 视频 ProductMeta

经典 `stsz`/`stz2`、`stsc`、`stco`/`co64` 采样表用于定位 `djmd`/`xtmd`。
已实现 acb203、acb204、oq101、oqb101、wab341、wab520、wab521、wab530 和
assemble profile，并恢复当前/前一/后一姿态、曝光有理数、vsync 和产品版本
字段。Osmo 360 2.0.x 的 `dvtm_oq101.proto` 与 OQB101 使用相同 wire 字段，
但仍单列版本锁定 profile，避免未知 schema 的结构推断丢弃 clip 级 EIS 时序。

OQ101 的 `ProductMeta.stream_meta.pano_dewarp_params` 还内嵌静态双目 Innate。
wire 的 `native_refine_slave/master` 顺序与公开 `PanoramaCalibration` 相反，解析器
已经换成 master、slave。`DewarpParams.q`、`cam_extri_q` 和公共
`Quaternion` 均按 `wxyz` 保存，不能直接拷贝到 SDK 的 `xyzw`；
`cam_imu_extri_q` 是另一个独立字段。测试素材未写入后者且
`cam_imu_cali_enable=false`，因此相机到 IMU 四元数保持单位阵，但最终
`panorama_to_imu` 仍必须乘入 master 的 `Ry(yaw)*Rz(roll)*Rx(pitch)`，并非单位阵。
真实素材恢复值为：

```text
master yaw/pitch/roll = 0.1621435732, 90.0764846802, 0.7908253074
slave  yaw/pitch/roll = -179.967819214, 90.0019149780, 0.2508003712
panorama_to_imu xyzw  = 0.7075679274, 0.0058829774,
                        0.0038754428, 0.7066102176
```

当前不支持分片 BMFF、加密/压缩 ProductMeta 和未观察 schema。

### 相机模型

相机射线取 `theta=atan2(sqrt(X²+Y²),Z)`，使用 f-theta 奇次径向多项式和
两项切向畸变。CPU 球面网格经度为 `-pi..+pi`、纬度为
`-pi/2..+pi/2`；slave 覆盖 0～65%，master 覆盖 35～100%。DNG
`ExtrinsicType=0` 使用 `Ry(yaw)*Rz(roll)*Rx(pitch)`。

这些数学与静态 35%/65% 覆盖已恢复，但不能代替产品 CSV mesh、mask 和逐帧
EIS texcoord。

## EIS 与 DirectionLock

`getSliceRotations` 路径会拼接前一组前缀、当前组和后一组，保留 ITD、LRO、
传感器高度、vsync、曝光、float 中间量和 slerp 舍入。`product_name ==
"53.0.0"` 使用独立时序公式。最后执行：

```text
sample * inverse(reference) * post_rotation_0 * post_rotation_1
-> Gimbal 到 Camera 轴置换 -> 4×4 列主序矩阵
```

DirectionLock 的分派字段是 `VideoMode`，不是 `VideoResource`：

- `panoramic=0`：使用当前姿态首样本，修正前后物理姿态的半球符号，以
  `1.5×fps` 间隔维护四个锚点，在 `2×fps` 半径窗口执行产品排除中心滤波，
  再进行 SQUAD；同时保留水平轴选择和迟滞状态。
- `hyperlapse=3`：使用经过前一/当前/后一姿态组采样的姿态，以两侧各 25%
  窗口构造 FTR，窗口上限为 24，再按帧号间隔执行系数 `0.95` 的时序低通，
  并保留独立水平轴迟滞。

`53.0.0` 还具有独立的水平参考轴语义：第二轴为 `+Y`，其他产品为 `-Y`，
且 panoramic 首帧强制选择第二轴。`updateDjiDirectionLockFromVideoMetadata`
会从产品名自动传播该分支。

正式渲染不会把 DirectionLock 当作 `getSliceRotations` 的 external reference。
MLTEisNode 分路计算 rolling mesh 与全局矩阵；全局侧由项目的
`panorama.direction_lock` 选择 D 分支。关闭时每帧都把 frame 0 的完整
IMU/曝光/时间字段交给 `EisGetMatrixForDirection`；开启时才使用有状态
`EisGetMatrixForDirectionLock`。随后由当前帧姿态、fine-tuned rotation
和内外参链取得 E。wrapper 计算 `D*E`，并生成 row-major 连续值
`C^T*(D*E)*C`；这些值在 GLK/Metal 中按列解释，所以 shader 的
数学矩阵实际是 `(C^T*(D*E)*C)^T`。PanoRenderer 最终以
`Q_user * M * Ry(-pi/2)` 投影，最右侧固定 cylinder 坐标基不是
用户 Euler，也不能用导出后旋转代替。仓库的 `DjiEisRuntimeHost` 已用版本锁定的
`PanoPreview.full.bundle` 对真实 OQ101 前五帧取得 D/E/M oracle；可移植
DirectionLock 状态机仍适合独立数值审计，但不能替代 E 或后置投影消费链。

目前对齐声明可扩展到有效产品输入域内的“元数据采样 + 默认
Direction/显式 DirectionLock +
getSliceRotations 采样后链”，以及 rect 静态 remap GridInt/CSV、sphere 活动
CSV1/遗留 CSV2、LensType 0/1/2/3、
CamLensType 5/8 的静态 CPU mesh、温漂/外参，以及 Pano rolling 整数索引
1/3 轮迭代、level-2 静态 cache 和 VideoMode 4 强制层级。`EisBase` 只把请求
1/2 作为独立分支，其他值一律归一为三轮；level-2 的 master/slave 指针分别
位于 `+0x680/+0x678`，无 frame/温度/level key，且仅在 `EisBase` 析构时释放。
连续相位 derollingMapHex 仍不是正式 Pano rolling 路径；D/E 与 CPU rect 各自
已有真实媒体 oracle，但完整解码、AI seam、后置球面投影和编码后的最终视频仍需
端到端黄金图验收，不能只凭任一子链宣称最终视频逐像素 1:1。

二进制对 ordinary 10-bit 的静态格式链已给出更窄的结论：
DJIStudio `0x101e0908c–0x101e090a4` 表明 profile bitdepth=10 时，
`filter_mika_panorama` 把 PanoContext pixelFormat 设为
`0x73`/`MTLPixelFormatRGBA16Float`；MKMediaEditor
`get_opengl_render_texture_internal_format` (`0x125af0`) 表明未显式
覆盖时，高位深 OpenGL render texture 默认为
`0x881A`/`GL_RGBA16F`。DJIStudio `0x101e09254–0x101e09270` 表明
只有 `out_tex_format=0x8D76` 才设置 16UI shader 标志。普通 half PanoRect
把 seam 写入 `0x50`/BGRA8 render target，DualStitcher context 也固定为
`0x50`。因此正式 ordinary Main10 是 `RGBA16Float`/half → BGRA8 AI
seam，不是 `RGBA16Uint`/16UI 默认链。

OQ101 CPU rect 的几何与 mask 子链已锁定为：240×120 mesh、按 projected-v
的产品 rolling 索引与双视频请求 level 0→三轮迭代、两片三角形像素中心
栅格、10.1 默认 `101_mask_fisheye_91_8_l/r` 的 MTK sRGB 码值采样、
以及未预乘的双 MRT 语义。当前 8K 16UI 实验重建使用融合入口直接从
mesh 采两眼原图，不再先物化逐像素 remap；它不是产品 Main10
16F/half 像素 oracle。旧的“240×240、mask 未合并”限制已经失效。

OQ101 条件 16UI CPU cylinder 也已按真实 `initCylinderWithCpuGrid` 锁定：顶行
`tc02.v=0`、底行 `tc02.v=1`，顶部外围采 Camera01/slave，底部外围采
Camera00/master，中央 seam 向下递增采样。`rectEisCpuCylinder16UISamplingShader`
的定制 ushort 双线性与后续 `eisCylinderRotatePass` 分别有直接 Metal
oracle。这只约束显式 `out_tex_format=0x8D76` 且
`colorAdjust=0, enable_gamma=0` 的条件基础分支，不扩展到 ordinary
Main10 默认的 16F/half 渲染与补偿。

跨帧全局视图不属于上述 rolling mesh。本素材项目的
`direction_lock=0, horizon_correction=1`，版本锁定的
`DjiEisRuntimeHost` 因而每帧都以 frame 0 锚点调用
`EisGetMatrixForDirection` 得到 D，并以当前帧调用
`EisGetMatrixForEisAndHorizontal` 得到 E。只有显式
`direction_lock=1` 时 Host 才改调有状态的
`EisGetMatrixForDirectionLock`。正式 runtime 矩阵为
`(C^T*(D*E)*C)^T`，其中 `C=[[0,0,1],[0,-1,0],[1,0,0]]`；
这个整体转置是 wrapper 行值到 GLK/Metal 列的存储语义，也是
shader `M*d` 反向采样所需的逆旋转。最终有效矩阵为
`user_rotation * runtime * B`，
`B=[[c,0,-1],[0,1,0],[1,0,c]]`、`c=-4.371138828673793e-08f`，
也就是产品 `cosf(pi/2)` 结果构造的 `Ry(-pi/2)`。Host 对
OQ101 元数据、标定、arm64 bundle SHA-256 与严格递增帧序执行
fail-closed；DirectionLock 的 first-physical 向量先以当前帧
容器 PTS `t`（微秒）查询 `[t-4000,t]` 和 `[t+1,t+4001]`，每个端点最近邻映射
到帧号后，再按半开帧区间展开其中全部物理姿态。把首帧 quaternion 直接
折入 2400 张 rolling rotation 仅保留为显式实验 fallback，不能标为 Studio 1:1。

`DjiDirectionLockState` 保存跨帧窗口和锚点。常量锚点便捷函数只适合兼容旧调用；
真实视频应调用逐帧接口或 `updateDjiDirectionLockFromVideoMetadata`。

## 当前验收结论与禁止外推

当前可作出的精确声明包括：

- 传统 PIS patch 求解器在 384 组 arm64 oracle 上逐 binary32 分量一致。
- 普通 PISFlowAi 固定模型在记录输入上满足上述 MNN 数值误差。
- 普通 PISFlowAi 同步 selector 的 raw-float core 裁剪、固定 upper/lower 方向、
  cap 重建和输出坐标已按反汇编恢复；非对称整图 composer 不在便捷入口声明内。
- SunGlarePass 三组固定 U/D/gamma fixture 逐字节一致。
- 传统 PISFlowAB SunGlare 的 simple RGBA/BGRA、dynamic 低档、禁用与 nil
  控制流逐字节一致，且 dynamic 复用 SG 前 prepared low。
- 53.0.0 PISFlowAiAB 的版本锁定 Host 在 960×96 命中产品哈希，并在
  3840×384 命中产品自身已观察到的两个结果集合；不外推为跨进程单一哈希。
- 两个并行 Sep Host 在已记录产品/格式/帧序列上命中产品哈希；ordinary AI
  Sep 另锁定 raw-float core 几何、MNN/dInfer 资源和 NNColor 双字段契约。
- Traditional Host 已锁定完整 selector ABI、Compensator/useLSC、dynamic
  color-adjust apply 与 DEVICE_TYPE 4 NNColor 路由；哈希只约束记录的合成 seam。
- Raw 已锁定四 seam ABI、格式、独立几何、补偿/LSC 控制流及 stock 模型的
  致命失败边界；正式 Host 安全拒绝 stock，不宣称 Raw 可运行。
- HighPrecision 旧 Host 的三组正式尺寸首帧哈希与产品一致；完整 Host 已锁定
  `StepA → 可选补偿 → StepB` ABI 和状态位，但补偿分支尚缺本环境的真实 GPU
  数值回归。
- DirectionLock 两种 VideoMode、滚动快门采样和多个融合/warp 子阶段有独立
  回归与 oracle。
- 真实 OQ101 Main10 解码素材已通过 ordinary half 前 150 帧全链烟测：每帧
  MNN 状态均为 `0x10`，rolling mesh 与 global matrix 各变化 149 次，且同帧
  7 路 CPST、color-adjust cylinder、默认 Direction/EIS 与固定 cylinder
  坐标基均实际执行。全部 CPST payload 均为 factor 宽 7680、
  `ext_alpha_h=400`、`edge_ext_alpha_h=0`；单帧打开/关闭 CPST 的平均 PSNR
  约 55.96 dB，能排除颜色校正未消费的假实现。产物为 7680×3840、
  30000/1001、150 帧 HEVC Main10；它仍不构成 Studio ordinary Main10
  端到端黄金图。

当前不能据此声称：

- 中央裁剪便捷入口等价于产品 PanoRectPass/PanoSpherePass；
- 非对称 ordinary AI 的扩展 seam 已被正确映射回最终球面全景；
- 普通 PISFlowAi 等价于 `53.0.0` 的 PISFlowAiAB；
- 绕过 traditional wrapper、只调用裸 SunGlarePass 仍等价于完整
  `calcSunGlare` 路由；
- 一个补偿样本哈希不变意味着 HighPrecision 补偿已经实现；
- Raw 研究重封装模型可替代 DJI 原包，或可作为 SDK 发布依赖；
- ordinary Main10 已恢复的 `RGBA16Float`/half → BGRA8 AI seam →
  CPST color-adjust half cylinder 子阶段已经等于 Studio 端到端最终像素；
- 将显式 `out_tex_format=0x8D76` 条件下 selector 与 rect16 AIR 的
  ABI 不一致外推到 ordinary Main10 默认 half 分支；该矛盾只约束
  条件 16UI 子分支，当前工具不能拿 type5/raw 参数替换；
- 测试工具的 `rgba64le`↔half 边界适配已由 Studio Main10 端到端
  oracle 证明为产品解码、色彩管理和编码的像素 1:1；
- 没有真实素材黄金图时，完整拼接与增稳链已经逐像素 1:1。

最终全链验收必须由调用方使用合法持有的同一源素材、同一解码/去马赛克结果、
标定、ProductMeta、模式开关、产品 extractor/composer 和目标版本运行时进行。
输入解码、色彩管理或任一上游纹理不同，最终像素都会改变。

为防止上述边界被调用方误解，`stitchDualFisheyeWithDjiStudioDispatch` 默认对
缺失的 PanoRectPass/PanoSpherePass fail-closed；仅在显式设置
`allow_approximate_pano_passes=true` 时执行中央裁剪便携近似。
私有资源和已知 ABI 不命中同样失败闭合；工具与 Studio 最终像素
的差异则只作诊断，当前不因差异非零而失败。
