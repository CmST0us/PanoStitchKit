# EIS 外参射线缓存与启动诊断（2026-09-15）

基于 79da78f；缓存实现 2e9ccc1。完整 1:1 导出仍未达成。

## 保留的计算优化

5 秒 CPU sample 中，项目内突出的叶节点是 fillCameraCoordinates（362 个样本），
其次包括 atan2f（76）。采样包含启动和等待，样本数不是 CPU 时间或硬件利用率，
只用于选择进一步检查的函数。

相机外参先以 double FMA 作用于固定射线，再收窄成 float，随后才进行逐帧 float
旋转与镜头投影。新实现把前半部分的已舍入结果加入现有线程局部 RayCache，
不合并矩阵、不改变 FMA 嵌套或舍入位置。

缓存键包含网格宽高、pano lens 类型和两眼各九个 double 外参的位型；
标定或网格改变时重算。姿态、滚动快门、温度与内参仍逐帧应用。
沿用 262144 网格点缓存上限，更大网格继续直接计算。
最多额外保留两组 262144 个 PanoMeshVertex，约 8 MiB/调用线程；
这是有界内存换少量计算，不是零内存代价，也没有宣称进程总内存只有这个数。

新增测试分别改变主眼外参、副眼外参、lens 和网格尺寸，使用新线程的冷缓存
作为相同输入的参照，逐位比较两眼浮点坐标。它验证失效规则；数值与旧实现的
一致性另由真实导出视频包验证，而不是把两次新实现自比当作独立算法 oracle。

## 导出测量

Apple M1 Max / macOS，macos-dev Release（-O3 -DNDEBUG）。原始
`3 8k50p Dlog-M iso max 800.OSV`，普通 NN，7680×3840 / 50fps，
Speed + RealTime，补偿、预取开启。模型 all，禁止 B 帧。
PANO_TIMELINE=1；各轮独立进程、顺序执行，不与构建/测试/采样/转码/分析并行。
总耗时由 /usr/bin/time -p 记录。稳态按 frame.execute 开始时间的索引
50→550 / 50→2950 计算，GPU/CPU 阶段统计取 [50,550) / [50,2950)。

| 执行顺序 | 配置 | 帧数 | 全程 | 稳态 fps | 网格平均 |
| --- | --- | ---: | ---: | ---: | ---: |
| cache600 | 外参缓存 | 600 | 16.78s | 49.881 | 当时未加网格 scope |
| baseline600 | 原实现 | 600 | 13.45s | 50.292 | 1.505ms |
| cache-long | 外参缓存 | 3000 | 68.17s | 47.041 | 1.456ms |
| baseline-long | 原实现 | 3000 | 64.37s | 47.644 | 1.522ms |

同长度网格阶段测得约 -0.066ms（-4.3%），中位数 1.456→1.392ms。
整链没有观察到稳定加速，本轮缓存长测的 fps 反而略低。
保留的是消除固定外参重复计算的小改动，不将局部收益包装成 1:1 已实现，
也不以单轮结果给出保证的提升百分比。

各轮去 HEVC SEI 后全部视频包 framemd5 与旧版本对应帧数基线一致，
ffprobe 的尺寸、帧数正确且 has_b_frames=0。每轮选中范围均 6 次 GPU 提交/帧，
回调错误为 0，编码提交与回调平衡。未声称容器或 SEI 字节相同。

## 启动与未覆盖时间

增加可选 export.*、metadata.*、geometry.mesh 时间线。分析器新增
unframed_cpu_scopes，收集整份记录中无 PTS 的 CPU scope；它不受逐帧筛选窗口限制。
所有范围是 inclusive，生命周期与内部阶段不能相加。

最初 60 帧诊断中启动约 765ms、素材读取约 421ms。
下一轮启动约 405ms，元数据约 79ms、demux 约 4ms。
之后几轮元数据约 382–388ms，其中读取 payload/发现 schema 约 346–351ms，
解析内容约 34–35ms；容器打开约 4ms。不能把该波动全部解释为重复 CPU 计算，
也没有以这两轮宣称某项硬件缓存因果关系已证实。

cache600/cache-long 的外部总时间比首末时间线跨度多约 3.48/3.47s；
原实现约 0.35/0.37s。这些早期记录没有 main 入口/退出事件，
差额既可能在时间线开始之前，也可能在结束之后，不能归到收尾。
后续添加 export.lifecycle、machine/session lifetime 和 transport 范围，
一次 60 帧诊断中启动 727ms、transport 1451ms、run 总计 2298ms，
transport 后约 120ms，并未复现 3 秒收尾停顿。

进一步由父进程使用 CLOCK_MONOTONIC_RAW 与 C++ steady_clock 时间戳核对，
两次相同新构建程序的结果：

| 运行 | 进入 main 前 | 离开 main 后 | 全程（60 帧） |
| --- | ---: | ---: | ---: |
| first-launch | 244.919ms | 6.075ms | 2.511s |
| second-launch | 46.816ms | 6.416ms | 1.994s |

此前额外约 3 秒仍未定位，不能确诊为析构、dyld、系统扫描或调度。
没有关闭系统安全机制、修改编码质量或丢弃异常运行。

## 检查与复现

Release、modules、sdk-only 构建通过（macOS 主机）。几何、assembly 几何及
isobmff 三项测试通过；no-vendor-headers、platform-stub-parity 检查通过。
60 帧诊断、5 秒采样所用 600 帧视频也分别验证并清理；采样运行不参与性能对比。

```sh
/usr/bin/time -p env PANO_TIMELINE=1 build/macos-dev/bin/pano-export \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' /tmp/result.mp4 \
  --resources /Users/eki/Project/AI/PanoStitchKit/resources/dji-studio/1.2.11-build28782 \
  --frames 3000 --output 7680x3840 --encoder-policy speed --inference-prefetch
```

[数值与验证](ordinary-geometry-cache-2026-09-15.json)，
[CPU 栈采样（省略 Binary Images 列表）](ordinary-geometry-cache-2026-09-15.sample.txt.gz)。
原素材、模型保留；本轮临时视频、日志、采样和辅助脚本清理。
下一步应继续检查投影循环的向量化机会及全程耗时波动，而不是扩大缓存或并发深度。
