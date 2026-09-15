# realtime 分支：Metal 线程组实验（2026-09-15）

基于 705709e，保留实现为 3a23ed6。目标仍是完整导出 1:1，本轮未达到。

## 保留改动

通用 Metal 像素 compute 的线程组不再直接取 pipeline 允许的最大线程数，
改为最多 256 线程，同时遵守 pipeline 的硬件上限、保持完整 SIMD 行。
没有修改 shader 算术、模型、分辨率、时序状态、编码参数或资源生命周期。
改动只在既有 Metal provider；未增加平台依赖或改变非 Apple stub。

这项选择在当前 M1 Max 测量中有小幅收益，不宣称所有 Apple GPU 都是最佳值。
线程组内没有新增共享存储或同步，现有调用 shader 未使用线程组坐标作为算法输入。

## 测量条件

macos-dev Release / -O3 -DNDEBUG，Apple M1 Max，macOS。
普通 NN，原始 `3 8k50p Dlog-M iso max 800.OSV`，7680×3840 / 50fps，
Speed + RealTime，补偿开启，禁止 B 帧。除最后一轮外预取均关闭。
PANO_TIMELINE=1，PANO_PROFILE 未设置；每轮独立进程，顺序运行。
导出计时不与构建、测试、转码或日志分析并行。总耗时包含初始化及收尾；
稳态 fps 使用进度回报第 50→550 / 50→2950 帧的单调时钟差。

```sh
PANO_TIMELINE=1 build/macos-dev/bin/pano-export \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' /tmp/result.mp4 \
  --resources /Users/eki/Project/AI/PanoStitchKit/resources/dji-studio/1.2.11-build28782 \
  --frames 3000 --output 7680x3840 --encoder-policy speed --progress-every 50
```

短测将 frames 改为 600；最后一轮增加 `--inference-prefetch`。
初次基线启动因 resources 传相对路径失败（1.265s，无帧），改成绝对路径后重跑，
该配置失败不计为成功导出的性能结果。

## 全部成功导出（执行顺序）

| 运行 | 配置 | 帧数 | 总耗时 | 稳态 fps |
| --- | --- | ---: | ---: | ---: |
| baseline | 原线程组 | 600 | 16.040s | 45.179 |
| block | 原线程组，2×2 P010 解码 | 600 | 16.656s | 42.317 |
| group256 | 256 线程 | 600 | 14.894s | 46.466 |
| group128 | 128 线程 | 600 | 15.091s | 46.086 |
| group256-long | 256 线程 | 3000 | 69.388s | 44.266 |
| baseline-long | 恢复原线程组 | 3000 | 70.588s | 43.435 |
| private | 原线程组，private 大图实验 | 600 | 17.556s | 46.241 |
| group256-repeat | 256 线程复测 | 3000 | 67.279s | 45.577 |
| group256-prefetch | 256 线程＋预取 | 3000 | 66.608s | 45.891 |

256 两轮长测相对本轮原配置为 +1.9% / +4.9%；存在局部停顿和运行波动，
不能把这个范围当成保证值。原配置长测第 1500–1600 帧附近有较明显延迟；
保留该轮，不据此宣称固定提升。256 第一轮前处理 GPU 平均 1.357ms（原配置 1.408），
motion 0.081ms（原配置 0.095），warp＋统计 2.788ms（原配置 2.946），
P010 和后处理差异很小。没有采集温度、频率或硬件带宽，不能确诊波动来源。

预取只补测一轮，没有证明稳定优于关闭，默认仍关闭。
全部 3000 帧导出都超过 60 秒，目标仍未完成；不能用短窗口或稳态代替全程 1:1。

## 撤回的实验

- 2×2 解码：在每个线程读取一次 CbCr，按 dy/dx 循环处理四个 Y，保持每像素的
  原 FMA、裁剪和 half 转换顺序；派发宽高减半。输出一致，但 P010 GPU duration
  从 1.188ms 增至 2.593ms，撤回。不能只根据运算次数预测 GPU 性能。
- 128 线程：短测没有优于 256，未保留。
- private 大图：临时在资源池 acquireImage 为 float16 且 width > 960 的纹理选择
  private，其他保持 shared。只是探索性筛选条件，不是正式 SDK 策略。
  P010 / 后处理 GPU duration 为 1.141 / 3.506ms，基线为 1.188 / 3.544ms，
  没有明显收益。正式启用还需处理显式上传/回读，因此撤回，没有留下不完整的传输支持。

## 验证

- Release 构建成功，四项相关测试通过：metal_compute、metal_ai_images、
  metal_compensation、compensation_driver；metal_compute 含两眼解码与 CPU oracle
  逐位对比。2×2 实验也单独通过该测试后才测性能。
- 九轮成功导出的全部视频包去 HEVC SEI 后 framemd5 与先前对应帧数基线一致；
  ffprobe 检查尺寸、帧数正确、has_b_frames=0。不声称容器或 SEI 字节一致。
- 每个选中范围均为 7 次 GPU duration/帧，无 unmatched，时间线完整，
  编解码回调错误为零，编码提交与回调平衡。
- no-vendor-headers、platform-stub-parity 检查通过。
- 各轮 MP4 验证后立即删除；本轮临时日志、实验源码副本已清理，保留数值摘要。

下一项：检查 P010 解码与 PanoRect 能否共用提交，在保留资源生命周期和输出一致性的
前提下减少同步边界。

[完整计时、输出摘要与阶段统计](ordinary-threadgroups-2026-09-15.json)。
