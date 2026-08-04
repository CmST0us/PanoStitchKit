# DJI Studio 1.1.45 PISFlowAi_Sep 对齐记录

本文记录 DJI Studio `1.1.45`（build `26798`）普通 AI 并行拼接后端的
版本锁定结果。正式实现位于
`include/panostitchkit/pis_flow_ai_sep.hpp` 与
`src/pis_flow_ai_sep.cpp`。它通过原始 `DualStitcher` 私有 ABI 直接执行
`PISFlowAi_Sep`；没有用非并行 `PISFlowAi`、`PISFlowAiAB_Sep` 或自写 MNN
推理近似替代产品实现。

## 路由边界

应用层必须同时满足并行总开关和 `ParallelStitchingMask` 的 AI 位，才会进入
本后端。还必须区分“framework 在手工调用 Sep 初始化时能构造什么”和“DJI
Studio 主程序实际会不会调用该初始化”：

| product | DEVICE_TYPE | 手工进入 method=1 Sep 时的类 | 主程序可达 | 本 Host |
| --- | ---: | --- | --- | --- |
| `00.1.0` | 2 | `PISFlowAi_Sep` | 是 | 支持 |
| `10.1.0` | 2 | `PISFlowAi_Sep` | 是 | 支持 |
| `10.2.0` | 4 | `PISFlowAi_Sep` | 是 | 支持 |
| `53.0.0` | 3 | `PISFlowAiAB_Sep` | **否** | 明确拒绝 |

`53.0.0` 的 AB 模型、旋转/换序和融合过程都不同，不能把它当成普通 AI
产品别名。非并行入口 `aiStitchSeams` 也不是并行两阶段 ABI 的兼容包装。

主程序 ARM64 的 `-[DualStitcher isParallelStitchingEnabled]`
（`0x101f02790`）在检查总开关、stitch type、mask 和 HighPrecision 后，只比较
`10.2.0`、`10.1.0`、`00.1.0` 三个 CFString。`53.0.0` 不在白名单。
`-[DualStitcher initWithPanoContext:]`（`0x101eff9f0`）先调用该谓词，再决定是否
调用 `initWithStitcherInfoSep:`。因此正式 `53.0.0 + AI` 始终使用同步
`PISFlowAiAB`；把私有 `PISFlowAiAB_Sep` 接进正式 dispatcher 反而会偏离
DJI Studio 1.1.45。测试同时锁定 stitch type 0 和 3 在 `53.0.0` 下均返回 false。

### framework 内保留但正式不可达的 PISFlowAiAB_Sep

`-[Stitcher initWithStitcherInfoSep:]`（framework `0x4615c`）仍保留完整 type 3
分支：method 1 会在 `0x46f3c–0x47078` 构造 `PISFlowAiAB_Sep`。这是可由研究
工具直接触发的私有实现，不是主程序遗漏的一条正式调用路径。其 setup 仍是同一
128 字节结构，并且确实读取 `use_dinfer`：false 加载
`abc323446689def0.bin`，true 加载 `abc323476389def0.mlmodelc`。这两套原包资源
均已按原目录复制进版本资源快照；MNN 文件 SHA-256 为
`f1356b9695eb01b129186f5eb039701fd0d89e9ac6025b6805b28eefb3a082fa`。

直接两阶段探针确认以下私有 ABI：

- `getAiFlowLrSize:flow_w:` 对 960×96 返回 480×48；active crop
  `1.9/2.1` 得到 `coreH=90` 时仍返回 480×48，即 AB Sep 外部 flow 宽度按
  `floor(W*48/Hwide)`，不能套用 ordinary AiSep 的 coreH 公式；
- CalcFlow 先把两张输入各旋转 180°，再交换上下顺序交给
  `PISFlowAiAB_Sep::calcFlow`；WarpFusion 使用同一交换后的输入，执行
  `NovelLinearBlendShrink`，再把输出旋转 180°写回调用方纹理；该分支不读取
  `isCompensate` 和 `useLSC`；
- MNN 与 dInfer 都能初始化，`isAllAllocated=YES`、初始化状态为 `0x10`。
  CalcFlow/WarpFusion 成功后状态仍为 `0x10`，没有 ordinary Host 所假定的
  `0x40/0x80` 帧级位；
- 公开 `resetTemporalState` 没有访问 Stitcher `+0x48` 的 AiAB Sep 对象。
  MNN 连续探针在 reset 后没有恢复首帧；dInfer 因相同输入本来就得到相同 flow，
  不能据此反推 reset 生效；
- 3840×384 的 active SG 探针会改写 789×394 RGBA16Float gamma，首帧哈希为
  `b10ebac098266efa`；`enable=false + gamma` 保持输入哈希
  `75f9733106f68135`，`enable=true + nil` 也不执行 render。

MNN 私有 Sep 的合成输入结果在独立进程间出现两组哈希，且产品没有提供该对象的
有效 reset 或帧级成功位；这些都不应被包装成“正式 1:1 Host”。当前只保留中文
证据、直接 oracle 与正式不可达回归，不把它挂入产品 dispatcher。

正式 setup 为 128 字节 `StitcherSetupInfo`。本路径固定写入：

- Metal device、command queue、实际 RGBA8/BGRA8 pixel format；
- `stitch_method=1`，原始 `seam_width` 与裁剪前 `seam_height_wide`；
- 两个原始 `float` crop ratio；
- `case_00/ai_stitcher_model` 的 canonical 原目录或精确副本，以及 product；
- 默认 `use_dinfer=true`，以及 SunGlare 低档位和 low-level color-adjust 字段；
  显式 MNN 研究模式写入 false，其他 setup 字节不变。

`+0x20/+0x28` mask、`+0x38/+0x40` 和 `+0x50..+0x5c` 在应用的普通 AI
路由中保持零。Host 不为“提高兼容性”填入猜测值。

## Hwide、coreH 与裁剪位置

### SharedContext 的 core 高度公式

`StitcherSharedContext` 构造器 `0x5299c` 使用 setup 中未截断的两个
`float` ratio：

```text
factor = 2 * min(crop_ratio_top, crop_ratio_bottom)
           / (crop_ratio_top + crop_ratio_bottom)
coreH  = round-to-nearest，遇到 .5 远离 0 (factor * Hwide)
if abs(factor - 1) > 1e-6:
    coreH &= ~1
```

对应 ARM64 证据位于 `0x52bb0–0x52bec`：`fminnm/fadd/fdiv`、
`fcvtas`、`fabs`，再把 float 差值提升为 double，按 double `1e-6` 条件
选择偶数对齐结果。context 保存：

```text
+0x40 coreH
+0x44 seam width
+0x48 Hwide
+0x4c flow height
+0x50 flow width
+0x188 crop_ratio_top
+0x18c crop_ratio_bottom
```

上游 `calculateDjiStudioSeamGeometry` 在提取 seam 时另有一次将 ratio
先截断为整数的计算。那是 extractor 层几何，不是本 runtime Host 的
SharedContext 公式；二者不可合并。比如 `1.9/2.1, Hwide=96` 在 runtime
得到 `factor=0.95, coreH=90`。

### need_crop 的独立条件

同步和并行初始化入口分别在 `0x489a4–0x489c8` 与
`0x461c8–0x461ec` 计算：

```text
need_crop = fabsf(crop_ratio_top - crop_ratio_bottom) > 1e-6
```

这里比较的是两个 ratio 本身，不是上面的 `factor`：`fabd` 先得到 float
差值，`fcvt` 提升为 double 后再比较。常量地址 `0xeda10` 保存 double
`1e-6`。该 bool 作为构造参数写入普通 `PISFlowAi +0x53f`
和 `PISFlowAi_Sep +0x59f`。所以“coreH 是否偶数对齐”和“是否执行 crop”
是两个独立判断，边界用例不能用一个条件代替另一个。

### 精确行区间

`aiStitchSeams` 的 `0x4e00c–0x4e05c` 调用 `CropCopyTo`；并行
`aiStitchCalcFlow` 的 `0x4f620–0x4f680` 调用 `CropCopyToSep`。两个函数
都是 Metal blit，不做缩放或插值。只要 `need_crop=true`，产品固定取：

```text
delta = Hwide - coreH
seam0 / upper: source rows [delta, Hwide) -> cropped rows [0, coreH)
seam1 / lower: source rows [0, coreH)     -> cropped rows [0, coreH)
```

这个方向与 ratio 大小关系无关。`top>bottom` 和 `bottom>top` 都不会交换
seam0/seam1，也不会改为中心裁剪。例如 `Hwide=96` 时：

| ratio | coreH | seam0 输入区间 | seam1 输入区间 |
| --- | ---: | --- | --- |
| `2/1` | 64 | `[32,96)` | `[0,64)` |
| `1/2` | 64 | `[32,96)` | `[0,64)` |

这是修复 portable 非并行 ordinary AI 时必须保留的非对称语义。

同步 `aiStitchSeams` 在 crop 后还会重建外侧条带，最终纹理高度不是
`coreH` 或 `Hwide`，而是：

```text
resultH = 2 * Hwide - coreH

result [0, delta)          <- seam0 [0, delta)
result [delta, Hwide)      <- blended core [0, coreH)
result [Hwide, resultH)    <- seam1 [coreH, Hwide)
```

证据位于 `0x4e480–0x4e4f8`。并行 `PISFlowAi_Sep` 不执行这层重建；调用者
提供的 `blended_out` 就是 `width × coreH`，外层 composer 负责后续布局。

## 两阶段 ABI 与纹理合同

应用的并行 ordinary AI 顺序为：

1. `getAiFlowLrSize:flow_w:` 查询 flow 几何；
2. 创建 `MTLPixelFormatRGBA32Float`、usage `7` 的外部 flow；
3. 创建一个 `MTLFence`；
4. 调用
   `aiStitchCalcFlow:seam1:enableSG:sgGammaTex:flowLr:fence:`；
5. 调用
   `aiStitchWarpFusion:seam1:flowLr:blended_out:fence:isCompensate:useLSC:`；
6. 在同一 command queue 上等待 FIFO 完成。

公开的外部 `flowLr` 只是全零 ABI 占位纹理。FIFO 完成后，Host 从
`Stitcher+0xb8` shared_ptr 首字取得 `PISFlowAi_Sep`，再以
`CVMetalTextureGetTexture(PIS+0x2a0)` 读取实际 RGBA32Float 最终对齐场；
threshold 位于 `PIS+0x180`，blend seam 位于 `PIS+0x6e0`，左右边界位于
`Stitcher+0x210/+0x218`。每项都在版本指纹外再校验格式、尺寸和精确长度。

几何为：

```text
input0/input1 = seam_width × Hwide，初始化时指定的 RGBA8 或 BGRA8
output         = seam_width × coreH，同一颜色格式
flow_height    = 48
flow_width     = floor(seam_width * 48 / coreH)
flow format    = RGBA32Float
flow usage     = shaderRead | shaderWrite | renderTarget (7)
```

Host 会同时查询产品返回值和重算公式，并拒绝任何不一致。输入允许带 padding
的 row stride，上传和读回均逐行处理；不会把 BGRA 字节静默解释成 RGBA。

`enableSG` 与 `sgGammaTex` 虽然保留在正式 selector 中，但普通
`PISFlowAi_Sep` 不读取它们。应用创建的 gamma 是固定 `789×394`、
`RGBA16Float`、usage `7`。四种 `enable/gamma` 组合的 flow 和 blended
完全相同，非空 gamma 的 half 位模式也不变。真正执行 `SunGlarePass` 的是
`PISFlowAiAB(_Sep)`，不能把 AB 结论外推到本后端。

`compensate` 和 `useLSC` 会原样进入第二阶段。`10.2.0` 在
`compensate=true && low_level_color_adjust=true` 时还会进入 NNColor
分支；setup `+0x7b` 与 Objective-C `setLowLevelColorAdjust:` 是两处不同
状态，Host 会同时写入。`low_level_color_blend` 同样通过产品属性传入。

10.1.0 DEVICE_TYPE 2 的正式 `compensate=true` 使用
`AiCompensateAndSeamBlendShader`。Host 还会从 Compensator 读回两组
`ver_alpha[H]`、两组 `HOR_FACTORS[W]`，从 EdgeCompensator 读回两组
`EdgeGains[W]`，并严格校验六个 MTLBuffer 的精确长度与有限值。
`blendDjiPisFlowAiSepCompensatedRgba16` 按 AIR 的 YCrCb gain、垂直 alpha、
水平边缘增益和逐列 SeamBlend 顺序重放。dInfer 与显式 MNN 的合成代理
compensated oracle 降到 8 位后最大误差均为 1 个码值。

## 模型与版本指纹

Host 默认 `use_dinfer=true`。产品先尝试
`abc023476389def0.mlmodelc/model_a`；dInfer 初始化失败时由产品自身回退
`abc023446689def0.bin` 的 MNN 路径。显式 `use_dinfer=false` 研究模式已经
通过同一 Host 验证，会直接加载该 `.bin`（产品日志 MD5 为
`79fb1928625574e2d1bbc216691f3465`）。Host 不接受
额外 `model_b`：build 26798 的目标目录本来没有它，多出该目录会改变原始初始化
语义。

另一个曾遗漏的可达资源分支是 `10.2.0 + low_level_color_adjust` 的
NNColor。Sep setup 同样把 `use_dinfer=true` 传给 NNColor：产品优先加载
`abc223406389def0.mlmodelc`，失败才回退 `abc223406689def0.bin`。因此 Host
现在同时锁定这两套文件，不能只校验 ordinary AI 的 model_a。

固定 SHA-256 如下：

| 资源 | SHA-256 |
| --- | --- |
| `DualStitcher` | `9700867ec91e6c656c90173012cff47b87fa7266aa64f9c11a6b4c051af7fe17` |
| `openmcv2` | `a083a0b1db932b40ed6393270e3c184b73f611232687c6cfdd8d65f441db57a9` |
| `ml_fis` | `308f663fa8e971e5134e73ddcba0f1faccffd830d250b99c744b962a8ad60278` |
| `libMNN.3.1.2.dylib` | `da33015df632cdfcb234bb261314301e42b09f87ce13e6f54a137e2f5df9810f` |
| `libdInfer.dylib` | `ddcce3bb7a5e1a69cbc30d1961afc6586c9a93eaabdc3e26544026c7e0fd30d9` |
| `default.metallib` | `77750d7ec3feaa14469474e6c04b6ce91c3cf313a37a90f443e439c2b4793e9e` |
| `abc023446689def0.bin` | `19ea2e120f50760f00108f7783891d88a10bbc116a35223aa8704ceb1e7da0fe` |
| `model_a/analytics/coremldata.bin` | `a7dd72cc3d940c243ee2f64c505dca04dd131254cfc0b58fa8132cee98e9029c` |
| `model_a/coremldata.bin` | `df1641e45955caea650d04d50c5f8b5ddd8d63cf6599eb5bab9767ff0d77066e` |
| `model_a/metadata.json` | `e57021052a77d713a90baa4e9a946e397dcec050c307ff9f542a0781203549fb` |
| `model_a/model.mil` | `c24bf9ad2aa05690017d85b2dd432a1338d08b848f65d3602c1a94fc3154765c` |
| `model_a/weights/weight.bin` | `d991b650f7f718aaae4f3c86429951adcb2cd5806328c4363aeb3cf2ea8fe652` |
| `NNColor MNN abc223406689def0.bin` | `6dd1dc7fbef7d28999993f6718a16140f1fe006afb0dd2f6bacd9d87ec7cb64e` |
| `NNColor/analytics/coremldata.bin` | `10c2e6ecbb6393a1876ab962626fc4d1558a7d31ca05b6435096ad470aec2ace` |
| `NNColor/coremldata.bin` | `fa0c0d86dfa7abb4154e322b8142ee1274daed7e5144443bd913f40fca571dd7` |
| `NNColor/metadata.json` | `3676283eee49ec846b37d8a080b2fcd25832469756475342702b8ad865181508` |
| `NNColor/model.mil` | `8e0c7e3ec24f6ed69338c041c69eb679f82520a4f1237c54f7e1e131c412f298` |
| `NNColor/weights/weight.bin` | `6127cb98d899e58dabe8ed03438608dcfbb608b43a3cc43ad4d94b7a3413017d` |

model root 非空时使用其 canonical 精确副本，为空时解析构建期 1.1.45 资源
包；两种位置都执行上述逐文件指纹校验。metallib 的语义不同：产品从实际加载
的 DualStitcher framework 相邻目录读取，所以 Host 仍校验其 framework 归属。

## 固定 oracle 与状态边界

确定性 `960×96` seam fixture 的 packed blended FNV-1a 64 位结果：

| product / 格式 | 第一帧 | 第二帧 | 调公开 reset 后再次送首帧 |
| --- | ---: | ---: | ---: |
| `10.1.0` / BGRA8 | `8a4c62eeeefa2294` | `5aeb030403976243` | `6bb06d1b8010ebb4` |
| `10.2.0` / RGBA8 | `40bfe3b478ac3166` | `0d6946418f787c15` | `141c7d10c5a5d60d` |

`00.1.0` 与 `10.1.0` 的 BGRA 首帧均为 `8a4c62eeeefa2294`；四种 SG
组合得到相同 blended。oracle 的 gamma fixture 哈希始终为
`75f9733106f68135`，本地 Host 的另一组 gamma fixture 为
`3f90d0032c0dae7d`，前后保持不变。

`10.2.0 + compensate + low-level color-adjust` 的 NNColor 路径观测为：

```text
first       e8599e9aea13fa4b
second      2519bb060f28f538
after reset 69c8cac4682f2227
```

产品公开 `resetTemporalState` 没有触及普通 `PISFlowAi` 或
`PISFlowAi_Sep` 的时序对象，因此 reset 后不会恢复首帧结果。Host 对该操作返回
`unsupported`，不伪造 frame counter 或 EMA 归零。真正换片段时必须销毁并重新
初始化 Host。本 Host 类型内部会阻止重复初始化；不同类型 Host 的
DJI/MNN/dInfer 全局状态并存尚无产品 oracle，调用方仍应在同一进程同一时刻只
保留一个需要这些运行时的 Host。

非对称小数 `1.9/2.1, 960×96` 的直接产品探针报告
`coreH=90, flow=512×48`，与公式一致。但实际 warp 在当前 Apple GPU 驱动上
打印了 flow 宽度越界诊断，虽然命令最终完成且产生输出。这说明产品允许该 setup
通过初始化，却不保证所有极端/小数非对称组合在内部 kernel 上安全；正式 Host
因此按产品原条件拒绝 `need_crop=true`，不把一次异常完成的哈希升级为稳定
golden。它还限制 Metal 2D 上限、已验证的小尺寸故障边界与 NNColor 最小
960×96 core。普通 AI Sep 成功后可保持初始化位 `0x10`，所以 Host 以 FIFO
完成、`0x10` 存在且 `0x20/0x80` 均不存在为成功边界。CPU 读回缓冲在 selector
前分配，避免失败后产品时序与 Host 帧计数脱节。

## 研究入口与声明范围

- `tools/research_pis_flow_ai_sep_oracle.mm`：直接 Objective-C++ 两阶段
  产品 oracle，覆盖 product、RGBA/BGRA、dInfer/MNN、SG 四组合、补偿、LSC、
  color 属性、flow 查询和公开 reset 行为；
- `tools/research_pis_flow_ai_sep_local.cpp`：正式 C++ Host 的资源、stride、格式、
  私有 flow/逐列缓冲、补偿六缓冲、RGBA16 重放和 `studio|mnn` 输出对照；
- 本文中的裁剪区间来自 `CropCopyTo/CropCopyToSep` 调用参数与纯 blit
  反汇编，不是根据图像观感猜测。

当前证据锁定的是 build 26798 的 ordinary AI seam backend。它依赖 DJI 私有
二进制 ABI、固定模型和本机 Metal 能力；未知版本一律拒绝。现有 golden 主要是
合成 seam，不等于真实 DJI 媒体从解码、专有 extractor/mesh、EIS、拼接到编码的
完整端到端 1:1 证明，部署时也需要单独确认私有资源的授权与分发条件。
