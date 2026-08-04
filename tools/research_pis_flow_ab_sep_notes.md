# DJI Studio 1.1.45 PISFlowAB_Sep 对齐记录

本文记录 build 26798 中传统 dynamic 的并行后端。正式实现位于
`include/panostitchkit/pis_flow_ab_sep.hpp` 与
`src/pis_flow_ab_sep.cpp`；它是版本锁定的 runtime Host，直接执行产品原始
`PISFlowAB_Sep`，没有把已恢复的非并行 `PISFlowAB` 当作近似替代品。

## 应用路由边界

并行存在两个独立配置，不能混为一个“默认开启”：

- `enable_parallel_stitch` 总开关默认值是 `0`；
- 总开关开启后，`ParallelStitchingMask` 决定具体 stitch type，mask 的 AB
  配置默认值才是 `0xff`；dynamic 检查 bit 0，AI 检查 bit 1；
- 产品白名单为 `10.1.0`、`10.2.0`、`00.1.0`，HighPrecision 会关闭并行；
- framework 把 `00.1.0` 与 `10.1.0` 都映射为 `DEVICE_TYPE=2`，
  `10.2.0` 映射为 `DEVICE_TYPE=4`；method 0 的 2/3/4 分支均构造
  `PISFlowAB_Sep`，所以本 Host 锁定三个白名单产品；
- Mach-O 确实保留 `_pis_flow_sep` 与 `PISFlow_Sep`，但它仅在 device
  type 不属于 2..4 的 fallback 中构造。公开 product 映射只会产生
  2/3/4，`00.1.0` 绝不命中该 fallback；
- 并行 AI 构造 `PISFlowAi_Sep` 或设备专属的 AI Sep 类，模型、流尺寸和
  selector 均不同，不属于本 Host。

因此 dispatcher 只有在总开关与 mask 同时命中后才能要求本 Host。总开关关闭
时仍应走已经恢复的非并行路径。

## 应用传入的 setup

主程序 ARM64 `-[DualStitcher initWithPanoContext:]` 位于 `0x101eff9f0`。
它先把 128 字节 `StitcherSetupInfo` 清零。method 0 分支只写入：

- Metal device、command queue 与像素格式；
- `stitch_method=0`、product、SunGlare 低档位；
- `seam_width`、`seam_height` 与两个值为 1 的 crop ratio。

当 `low_level_color_adjust=true` 时，正式路径还会同时写
`setup+0x7b` 和公开 `setLowLevelColorAdjust:` 属性，并把
`resource_directory` 指向 `ai_stitcher_model`。这两个
布尔字段不是同一存储；只调 setter 会让 NNColor 实际分支保持关闭。若写入
`+0x7b` 却让模型目录为 nil，1.1.45 会在 NNColor 初始化中崩溃，因此 Host 会在
进入 runtime 前把空路径解析到版本锁定资源包；显式路径则 canonical 化。
只有 `10.2.0` 的 DEVICE_TYPE 4 实际构造 NNColor，因而只在该产品下校验
`abc223406689def0.bin` 指纹；00.1.0/10.1.0 仍忠实传递 setup 路径，但不会把
未消费的模型错误当成必要依赖。`default.metallib` 与模型不同，仍必须属于实际
加载的 DualStitcher framework。

`+0x20/+0x28` 的 mask 文件路径在该真实分支保持 nil，framework 因而创建全有效
context mask；`+0x50..+0x5c` 的 single/double fisheye 字段也保持零。旧研究工具
曾为求稳把四个字段写成 seam 尺寸，数值 oracle 已改回真实的零值，并确认输出
哈希不变。Host 固定遵守实际 method 0 setup，不允许调用方注入另一套含义不明的
字段。正式 setup 的两个 crop ratio 同样固定为 `1.0/1.0`，Host 不开放产品应用
不存在的动态比例。

## 两阶段 ABI

应用不会在 Sep 对象上调用同步 `dynamicStitchSeams`。实际顺序是：

1. `getOpticalFlowSizeWithStitcherType` 取得外部 flow 几何；
2. 分配 usage=7 的 `MTLPixelFormatRGBA32Float` flow 与一个 `MTLFence`；
3. 调用 `dynamicStitchCalcFlow:...:bidir_flow:fence:`；
4. 调用 `dynamicStitchWarpFusion:...:bidir_flow:blended_out:fence:...`；
5. 在同一 command queue 上等待 FIFO 完成。

三个并行白名单产品的 `coarsest_scale=1`，所以无边框外部流为：

```text
flow_height = 30
flow_width  = floor(seam_width * 30 / seam_height)
format      = RGBA32Float
usage       = shaderRead | shaderWrite | renderTarget
```

构造器内部 `sharedWidth` 还包含左右各 5 列边框；`prepareBuffers` 创建对外
`_bidir_flow` 时会减掉这 10 列。外部 flow 因此是上式的无边框宽度，不能误加
`+10`。

输入和最终输出可分别为物理 RGBA8 或 BGRA8，但一台 Host 初始化后不能混用。
Host 逐行上传有 padding 的输入，不把 BGRA 字节静默解释为 RGBA。

## 与非并行 PISFlowAB 的差异

两者共享 8×8 patch、stride 5、30 行低分辨率域以及传统 SunGlare 的高层数据
依赖，但实现不能互换：

- Sep 使用独立 `PISFlowAB_Sep::PISFwdCPUNew/PISBwdCPU`、双向 patch 搜索和
  `CalcPyramidFlow`；
- 它在带边框流上运行 `prepareMotion(int)` 与 `EMAFilterBordered(int)`，首帧位
  位于对象 `+0x4c`；
- `flowFlter_sep` 使用两个 compute encoder，把无边框融合流写入调用方纹理，并
  在第二个 encoder 更新调用方 fence；
- warp/fusion 位于独立的第二阶段，由 `Compensator::upsampleFlowWithImgWarp`
  消费同一 flow，然后才处理补偿、边界、颜色和 MultiBand/NovelLinear；
- Sep 的 command buffer 走 `CommandCommitSep`，不能用一次同步 non-Sep 调用
  伪装为同一调度与时序行为。

SunGlare 的关键顺序与传统 non-Sep 一致：先从原始 full U/D 生成 low 与边框，
再可选原地修改 full U/D；PIS 继续使用修改前的 low，最终 warp 才读取修改后的
full。活跃 SG oracle 中 flow 哈希与禁用场景完全相同，而 blended/gamma 哈希
发生变化，直接证明了这一数据依赖。

## 版本锁定与状态

Host 校验下列 build 26798 资源 SHA-256：

| 资源 | SHA-256 |
|---|---|
| DualStitcher | `9700867ec91e6c656c90173012cff47b87fa7266aa64f9c11a6b4c051af7fe17` |
| openmcv2 | `a083a0b1db932b40ed6393270e3c184b73f611232687c6cfdd8d65f441db57a9` |
| ml_fis | `308f663fa8e971e5134e73ddcba0f1faccffd830d250b99c744b962a8ad60278` |
| libMNN | `da33015df632cdfcb234bb261314301e42b09f87ce13e6f54a137e2f5df9810f` |
| libdInfer | `ddcce3bb7a5e1a69cbc30d1961afc6586c9a93eaabdc3e26544026c7e0fd30d9` |
| default.metallib | `77750d7ec3feaa14469474e6c04b6ce91c3cf313a37a90f443e439c2b4793e9e` |
| NNColor `abc223406689def0.bin`（仅 color-adjust） | `6dd1dc7fbef7d28999993f6718a16140f1fe006afb0dd2f6bacd9d87ec7cb64e` |

同时验证 metallib 确实属于所给 DualStitcher framework。未知 product、未知
二进制、非 macOS arm64、混合格式、变化的 seam 几何和危险的 active gamma
均明确失败。

进入私有 runtime 前还会检查 seam/flow/gamma 的 Metal 2D 上限；10.2.0
NNColor 只开放已有无诊断 golden 的最小 960×96 输入。输出与 gamma 的 CPU
缓冲在两阶段 selector 前分配，避免产品 EMA/补偿状态已推进后才发生 OOM。

`PISFlowAB_Sep` 的 EMA 状态跨帧保留。`resetTemporalState()` 调用产品公开
selector；build 26798 的实现把 `_pis_flow_ab_sep+0x4c` 以及补偿器的
新帧标志重置。因此 flow 下一帧精确恢复首帧路径；它不是简单
清空 Host 计数器。开启 exposure compensation 时，产品 GPU 归约在
reset 后观测到两个合法 blended 哈希，所以 Host 只承诺调用原始
selector 与恢复 flow 状态，不虚构产品自己不具备的字节级确定性。

## 固定 oracle

输入为 960×96、alpha 全覆盖的确定性图案。表中是 packed bytes 的 FNV-1a
64 位哈希；第一、第二帧在同一 Host 连续执行。未开启补偿时，reset 后
第一帧重新命中相同值。

| product | seam 格式 | 第一帧 flow | 第二帧 flow | 第一帧 blended | 第二帧 blended |
|---|---|---:|---:|---:|---:|
| 00.1.0 | BGRA8 | `9bebf172f34a21f7` | `abc149205c5382df` | `e1c410075ebd8ce8` | `a2b8b23205896cb2` |
| 10.1.0 | BGRA8 | `9bebf172f34a21f7` | `abc149205c5382df` | `e1c410075ebd8ce8` | `a2b8b23205896cb2` |
| 10.2.0 | BGRA8 | `9bebf172f34a21f7` | `abc149205c5382df` | `e1c410075ebd8ce8` | `a2b8b23205896cb2` |
| 00.1.0 | RGBA8 | `c5061ac46a1ec50c` | `fa915ea96452a7cc` | `c59562e58c398d9d` | `d0c339002e2c8ab7` |
| 10.1.0 | RGBA8 | `c5061ac46a1ec50c` | `fa915ea96452a7cc` | `c59562e58c398d9d` | `d0c339002e2c8ab7` |
| 10.2.0 | RGBA8 | `c5061ac46a1ec50c` | `fa915ea96452a7cc` | `c59562e58c398d9d` | `d0c339002e2c8ab7` |

BGRA8、正常档 active SG 使用 128×64 gamma 时：

| 帧 | flow | blended | gamma |
|---|---:|---:|---:|
| 第一帧 | `9bebf172f34a21f7` | `94c5b55362a7e560` | `4de99365dcd65c55` |
| 第二帧 | `abc149205c5382df` | `80a6dfc1fd986ca7` | `43cc7b0da93fb165` |

`00.1.0` 的低档 active SG 使用同一 128×64 gamma 时，首帧
blended/gamma 分别为 `b238fcbd33ad4508`/`9050b003b82cde25`，
次帧为 `04c03d904deea4f2`/`f49653bc85886445`；flow 仍与禁用
SG 时完全相同。

`enable=true + gamma=nil` 不执行 render，同状态下 blended 为
`e1c410075ebd8ce8`。`false + 非空 gamma` 同样不执行，并由 Host 原样返回 gamma。

`00.1.0` 的开关 oracle 还确认：

- `useLSC=true` 但 `compensate=false` 时不进入补偿，哈希与默认相同；
- `compensate=true` 时首/次帧常见 blended 为
  `260336e76724c3dc`/`7aa91b6940b927ac`；`useLSC=true` 在这组全有效
  fixture 上得到同值，这只说明默认 LSC 资源对该输入是单位效果，
  不是说 selector 被忽略；
- `lowLevelColorBlend=true` 使融合改走 `NovelLinearBlend`，无补偿首/次帧
  为 `887ac5a456e6bf0d`/`886cc55a5d99bde5`；
- `lowLevelColorAdjust=true` 会让 `Compensator::calc` 只计算颜色因子而不将
  普通曝光补偿写回 seam。主程序只应在配套的 NNColor 路径上开启它；
  Host 保留该原始语义，不会代替产品自行“修正”矛盾开关。

研究入口：

- `tools/research_pis_flow_ab_sep_oracle.mm`：独立 Objective-C++ 产品 oracle，
  同时检查 `_pis_flow_ab_sep`/`_pis_flow_sep` ivar 与产品 `getFlowSize`；
- `tools/research_pis_flow_ab_sep_local.cpp`：正式 C++ Host、stride、格式拒绝和
  temporal reset 的对照工具；
- `tools/research_pis_oracle.cpp`：Sep CPU helper 的 patch/PIS 底层探针。

这些证据证明已提取 seam 上 method 0 Sep 子阶段的产品等价性。它不证明整幅
双鱼眼的专有 extractor、mesh/mask、EIS texcoord 和最终 PanoSphere composer
已经恢复，也不能扩展为并行 AI 的 1:1 声明。
