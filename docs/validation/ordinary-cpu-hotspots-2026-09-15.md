# 普通 NN 光流后处理与补偿 CPU 热点（2026-09-15）

诊断实现：42d4f11，基于 fc1212c。本轮仅增加 opt-in 计时，没有改算法、浮点规则或平台依赖。

## 方法与边界

Apple M1 Max，macos-dev Release，-O3 -DNDEBUG。原始素材
`/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV` 前 600 帧，普通 NN，
7680×3840、50fps、Speed + RealTime，预取关闭，颜色补偿开启。
顺序运行，不与构建、测试、转码并行。一次关闭诊断、一次粗分诊断、一次细分诊断。

使用 `PANO_PROFILE=1`，按 `OQ101 AI 合成` 结束记录分帧，确认 600 帧，
取第 51–550 帧的 500 个样本。每帧同名范围先相加，再计算均值及 nearest-rank P95。
计时为 CPU 函数范围的墙钟时间，含校验、分配、复制和嵌套日志开销；不是硬件周期或
Time Profiler 采样。这里列出的纯 CPU 函数不包含 GPU 提交等待。父子范围不可叠加。
本轮没有测量逐条指令的占比，也没有确认编译器已经向量化哪些循环。

| 运行 | 总耗时（含启动/收尾） | 第 50→550 帧稳态 |
| --- | ---: | ---: |
| 关闭诊断 | 18.589s | 44.289fps |
| 粗分诊断 | 14.925s | 44.469fps |
| 细分诊断 | 14.470s | 44.912fps |

后两轮更快不能解释为插桩带来的优化。启动和运行波动明显；这组数据只能说明
诊断运行的稳态在同一数量级，不能精确扣除插桩开销。600 帧为 12 秒，仍未达到完整导出 1:1。

## 光流

| 范围 | 均值 ms/帧 | P95 ms | 分析 |
| --- | ---: | ---: | --- |
| 全部后处理 ordinary.native.flow | 1.067 | 1.137 | 包含下面各项及阈值/包装等开销 |
| 时序滤波 | 0.655 | 0.714 | 最大子项 |
| └ 像素循环 | 0.624 | 0.678 | 两眼 RGB 查表、halfRound、运动权重与双通道融合 |
| └ 当前图像转换/光流复制 | 0.017 | 0.021 | 非主要瓶颈 |
| └ 历史状态更新 | 0.005 | 0.007 | 非主要瓶颈 |
| 5×5 box | 0.229 | 0.249 | 每输出、每通道依序累加 25 taps |
| 双向流融合 | 0.081 | 0.092 | 独立元素，含逐元素有限值检查 |
| wrap 边缘处理 | 0.051 | 0.072 | 优先级低 |

源码：`plugins/recipes/studio1211/src/ai_flow.cpp`，
`applyAiTemporalFilterFromViews`、`filterAiFlowBox5x5FromViews`、`fuseAiFlowsFromViews`。
时序循环约占时序阶段 95%，优化复制的收益很小。当前 RGB 差值用 256×256 float 查表，
后续仍有软件 float→half→float 舍入；应先用独立向量化原型评估像素循环，逐位核验舍入、
查表替代、有限值报错和帧间状态。不承诺 NEON 有固定倍数收益。
Box 可让相邻输出成为独立 SIMD lane，并保持各 lane 的 25 次累加顺序；
直接改成可分离/滑动求和会改变累加顺序，不属于本轮保持输出一致的优化。

## 补偿

| 范围 | 均值 ms/帧 | P95 ms | 解释 |
| --- | ---: | ---: | --- |
| 边缘补偿全部 CPU 求解 | 0.547 | 0.591 | compensation.edge_solve |
| └ solveEdgeGains | 0.273 | 0.299 | 包含统计归约 |
| 　 └ reduceEdgeLightStatistics | 0.264 | 0.291 | 主要耗时在校验 |
| 　 　 └ 输入校验 | 0.234 | 0.254 | 约占归约范围 89% |
| └ extendEdgeGains | 0.115 | 0.128 | 列展开、双向递归平滑、复制与输出 |
| 普通补偿 solveCompensationFrame | 0.455 | 0.496 | 从颜色统计求增益并更新历史 |
| └ smoothColumnGains | 0.239 | 0.264 | 最大子项 |
| 　 └ 输入校验 | 0.100 | 0.110 | 约占该范围 42% |
| 　 └ 滤波、复制与输出 | 0.133 | 0.153 | 列间递归，通道间独立 |
| └ extendGains | 0.065 | 0.075 | 列展开与插值 |
| └ calculateGains | 0.034 | 0.044 | 小规模增益方程，低优先级 |
| 前置 reduceHistogram | 0.053 | 0.064 | 不在 solveCompensationFrame 内 |
| 前置 searchBoundary | 0.075 | 0.088 | 不在 solveCompensationFrame 内 |
| 前置 calculateGrayStatistics | 0.028 | 0.032 | 不在 solveCompensationFrame 内 |
| 前置 trustedColorBlocks | 0.002 | 0.002 | 不在 solveCompensationFrame 内 |

源码：`edge_compensation.cpp`、`compensation_postprocess.cpp`、`compensation_gains.cpp`、
`compensation_histogram.cpp`、`compensation_frame.cpp`，均在 `plugins/recipes/studio1211/src/`。

`reduceEdgeLightStatistics` 先扫描两眼、4 plane×8 region 的统计浮点数组，逐个检查有限性和范围，
再归约；归约父范围减校验约 0.030ms，包含分配与日志等，并非纯求和指令时间。
`smoothColumnGains` 校验 4 路 RGBA 列数组，随后双向递归滤波。
因此不能把 0.27ms 全部归因于增益方程，也不能把 0.24ms 全部归因于滤波。

## 建议实施顺序

1. **向量化两个大数组校验循环。** 合计约 0.334ms/帧，连续输入，失败都返回同一类错误。
   保留 NaN/Inf、上下界、灰度通道例外、尾部与完整输入验证，不能直接删除内部校验。
   先检查优化后的机器码，再比较可移植批量写法与平台 SIMD 实现。
2. **时序光流像素循环。** 约 0.624ms/帧，是收益空间最大的单项；开发和逐位验证难度较高。
   先保留数据布局和 half 舍入规则，测试 SIMD 原型；不要优先改只有约 0.022ms 的准备/历史复制。
3. **5×5 box 的相邻输出向量化。** 约 0.229ms/帧；保留 tap 顺序和边界 clamp，可独立验证。
4. **列曲线递归滤波。** 普通补偿滤波/复制范围约 0.133ms，边缘展开全范围约 0.115ms。
   相邻列有前后依赖，应考虑跨通道/眼睛并行，不能直接重排列递归。

平台专用实现应放在既有 provider/平台边界，保留中立接口与标量回退，不能把 ARM intrinsic
直接引入中立配方公共接口。所有收益必须由 Release 全链导出复测确认。

测得的光流父范围与不重叠补偿范围约 2.23ms/帧（不声称覆盖所有 CPU 工作）。
44.289fps 对应约 22.58ms/帧，距 50fps 约差 2.58ms。即使这些范围整体减半，简单串行估算也只
到约 46.6fps；实际流水线重叠与编码限速会改变收益。CPU SIMD 有价值，但不能承诺单靠它达到 1:1。

## 验证与留存

- Release 构建通过；7 项相关测试全部通过（详见 JSON），四项架构边界检查通过。
- 关闭诊断与最终细分诊断导出各 600 帧；去掉 SEI 后 600 个视频包 framemd5 完全一致，
  hvcC 一致，has_b_frames=0。不声称 MP4 容器或 SEI 字节一致。
- 保持原有浮点编译规则和 contract(off) pragma，没有 fast-math、算法或画质参数调整。
- 保留小型测量记录与压缩 profile；临时 MP4、运行日志和脚本清理，原素材/模型保留。

[全部数值与验证](ordinary-cpu-hotspots-2026-09-15.json)；
[最终原始 ProfileScope 记录](ordinary-cpu-hotspots-2026-09-15.profile.tsv.gz)。
