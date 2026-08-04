# DJI Studio 1.1.45：00.1.0 并行 dynamic 后端核验

## 结论

DJI Studio 1.1.45（build 26798）把 `product=00.1.0` 的并行
`stitch_method=0` 分发到 `PISFlowAB_Sep`，不是 `PISFlow_Sep`。正式实现因此
扩展现有 `DjiPisFlowAbSepHost` 的版本白名单；项目没有新增一个名称正确但底层
调用错误的伪 `PISFlow_Sep` Host。

## 二进制证据

ARM64 `-[Stitcher initWithStitcherInfoSep:]` 的关键控制流为：

- `00.1.0` 没有专用 product 比较分支，按 framework 默认映射得到
  `DEVICE_TYPE=2`；运行时也打印 `product_typ: 2`；
- method 0 在 `0x470c4` 按 device type 分发；type 2 跳到 `0x47b68`；
- `0x47bb0` 调用 `allocate_shared<PISFlowAB_Sep>`，结果写入 Stitcher
  的 `_pis_flow_ab_sep`（对象偏移 `+0x58`）；
- `allocate_shared<PISFlow_Sep>` 只位于 `0x47c04` 的 type 不属于 2..4
  fallback，写入 `_pis_flow_sep`（对象偏移 `+0x68`）；
- framework 的公开产品映射只产生 type 2、3、4，所以该 fallback 不会被
  `00.1.0` 命中。

`-[Stitcher getFlowSize:flow_w:]`、`FlowStitchCalcFlow` 与
`resetTemporalState` 也都在 type 2..4 分支访问 `+0x58` 的
`PISFlowAB_Sep`。其中 calc flow 直接调用
`PISFlowAB_Sep::calcFlow`；reset 把该对象 `+0x4c` 的首帧标志置回 1。

运行时 oracle 又读取 ObjC ivar metadata 和 shared_ptr 的首指针，确认
`_pis_flow_ab_sep != null`、`_pis_flow_sep == null`。这排除了“日志字符串复用，
实际对象仍是 PISFlow_Sep”的可能。

## setup 与两阶段 ABI

应用给 method 0 的 128 字节 setup 先整体清零，再写 device、queue、像素格式、
product、seam 宽高、两个值为 1 的 crop ratio 和 SunGlare 档位。
mask 路径以及 `+0x50..+0x5c` 的其他几何字段保持零。

每帧严格执行：

1. `dynamicStitchCalcFlow:seam1:enableSG:sgGammaTex:bidir_flow:fence:`；
2. `dynamicStitchWarpFusion:seam1:bidir_flow:blended_out:fence:`
   `isCompensate:useLSC:`；
3. 在同一 Metal queue 上等待 FIFO 完成。

应用外部 flow 与产品 `getFlowSize` 的共同结果为：

```text
height = 30
width  = floor(seam_width * 30 / seam_height)
format = MTLPixelFormatRGBA32Float
usage  = shaderRead | shaderWrite | renderTarget  // 数值 7
```

960×96 返回 300×30；1001×101 返回 297×30，证明宽度不是固定值，也没有把
内部左右各 5 列边框误加到外部纹理。

## 数值 oracle

固定 960×96、alpha 全覆盖输入的 packed FNV-1a 64 位哈希如下。第一、第二帧
连续执行；无补偿 reset 后首帧恢复相同哈希。

| 格式 | 第一帧 flow | 第二帧 flow | 第一帧 blended | 第二帧 blended |
|---|---:|---:|---:|---:|
| BGRA8 | `9bebf172f34a21f7` | `abc149205c5382df` | `e1c410075ebd8ce8` | `a2b8b23205896cb2` |
| RGBA8 | `c5061ac46a1ec50c` | `fa915ea96452a7cc` | `c59562e58c398d9d` | `d0c339002e2c8ab7` |

这些值与 `10.1.0` 完全相同，符合二者同为 type 2 的构造事实。正常档 active
SunGlare 的首帧 blended/gamma 为 `94c5b55362a7e560`/
`4de99365dcd65c55`；低档为 `b238fcbd33ad4508`/
`9050b003b82cde25`。两种情况下 flow 都与禁用 SG 时逐字节相同。

`enableSG=true、gamma=nil` 不执行 SunGlare render；`enableSG=false、gamma`
非空也不修改 gamma。`useLSC=true` 只有在 `isCompensate=true` 时进入补偿链。
`lowLevelColorBlend` 选择 NovelLinear；`lowLevelColorAdjust` 保留 framework
“计算颜色因子但不写回普通曝光补偿”的原始语义。

补偿器包含独立 GPU 归约。重复 oracle 中，首轮常见 blended 为
`260336e76724c3dc`，reset 后还观察到 `3e6f44f482bdbf8d`；flow 始终精确恢复。
因此版本锁定 Host 承诺调用产品原始 selector 和恢复 PIS 时序，不虚构产品自身
没有提供的补偿输出逐字节确定性。

## 正式 Host 的防错边界

Host 校验 DJI Studio 1.1.45 的 framework、直接依赖和 metallib SHA-256，要求
所有资源使用绝对路径，并在初始化后调用产品 `getFlowSize` 反查实际几何。
它接受 `00.1.0`、`10.1.0`、`10.2.0`，明确拒绝：

- `53.0.0` 与未知 product：应用路由不会让它们进入并行 dynamic；
- RGBA/BGRA 物理格式错配、变化的 seam 尺寸和危险的 gamma 几何；
- 非 build 26798 二进制、错误 metallib 所属关系和非 macOS arm64 环境。

研究入口为 `tools/research_pis_flow_ab_sep_oracle.mm` 与
`tools/research_pis_flow_ab_sep_local.cpp`。这些证据只证明已提取 seam 子阶段；
不包含专有双鱼眼 extractor、mesh/mask、EIS texcoord 或最终全景 composer。
