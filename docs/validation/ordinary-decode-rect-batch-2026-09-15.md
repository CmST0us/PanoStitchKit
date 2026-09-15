# P010 解码与 PanoRect 合并提交（2026-09-15）

基于 bcb80bc，保留实现 a4bc4e5。完整导出 1:1 尚未验证达成，目标继续。

## 实现与资源约束

- 两个既有 Metal kernel 入口增加可选 commandBuffer。默认独立提交并等待；
  显式传入时只编码，由调用方负责提交、等待和资源保活。非 Apple PanoRect stub 同步更新。
- 普通 batchCommands 路径将双眼 P010 解码编码到一个有界 MetalCommandBatch，
  发布真实 completion，并保留输入、两个解码输出租约。批次由 provider 强持有，
  资源池注释和 completion 对批次只作弱引用，沿用既有无循环的生命周期。
- PanoRect 仅在两眼来自同一批次时继承批次；其他输入仍等待 readiness。
  完成 PanoRect 编码后立即结束该批次，再发布已就绪的输出。
  遮罩、网格和 PanoRect 输出写租约在同步调用期间有效。
- 独立读取解码输出会通过 completion 刷新批次；不能追加到已提交/完成批次时，
  PanoRect 等前序完成后走原独立提交路径。关闭 batching 时保留原同步路径。
- 不改变 shader、模型、运算顺序、编码设置或 GPU 大图驻留方式。平台接口仍只在 Metal provider。

## 验证

macos-dev Release、modules、sdk-only 构建通过（均在 macOS 主机，不代表实体其他平台运行）。
六项相关测试通过：runtime.prefetch、recipe.studio1211.metal_compute、metal_ai_images、
assembly.apple_video_bridge、provider.metal.resource_pool、context。
metal_compute 实际在 Apple M1 Max 执行，含两眼解码与 CPU oracle 逐位对比；
resource_pool 覆盖批次完成、失败、拒绝已完成批次追加和有界链。
no-vendor-headers、platform-stub-parity 检查通过。

所有成功导出视频包去 HEVC SEI 后 framemd5 与先前对应帧数基线一致。
新实现各轮 ffprobe 确认 7680×3840、帧数正确、has_b_frames=0。
不声称 MP4 容器或 SEI 字节相同。每轮验证后立即删除视频。
选中时间线范围完整、无 GPU unmatched、编解码回调错误为零、编码提交与回调平衡。

## 测量

Apple M1 Max，普通 NN，原始 8K50 Dlog-M OSV，7680×3840，Speed + RealTime，
补偿开启，PANO_TIMELINE=1，未设置 PANO_PROFILE。除名称带 prefetch 的两轮外预取关闭。
逐轮执行，导出期间没有构建、测试、转码或日志分析；/usr/bin/time -p 记录完整进程时间。
稳态 fps 来自 frame.execute 开始时间：600 帧取索引 50→550，3000 帧取 50→2950。
这与之前使用进度回报的口径略有不同，不将跨轮差异全部归因于改动。

| 运行 | 帧数 | 全程 | 稳态 fps | GPU 提交/帧 |
| --- | ---: | ---: | ---: | ---: |
| baseline | 600 | 14.45s | 45.975 | 7 |
| fused | 600 | 14.55s | 46.227 | 6 |
| fused-long | 3000 | 68.27s | 44.802 | 6 |
| fused-prefetch | 3000 | 61.08s | 50.246 | 6 |
| fused-prefetch-repeat | 3000 | 63.47s | 48.312 | 6 |

短测中前两批 CPU commit/wait 合计由 2.603ms 变成合并后 2.387ms；
GPU duration 合计从 2.006ms 变为 1.924ms。阶段合并后解码 CPU scope 不再包含等待，
不能把这项 scope 的下降当成算法加速。每帧 7→6 次提交是已验证的结构性减少。
短测完整耗时 14.45→14.55s，未变快；长测仍有波动，不宣称稳定固定比例提升。
预取第一轮稳态虽达 50.246fps，但完整 60 秒素材仍需 61.08 秒，不能算完成 1:1。
预取默认继续关闭，模型保持 all。后续仍需压缩计算/同步时间和初始化成本。

复现（短测 frames 改为 600，预取两轮增加 --inference-prefetch）：

```sh
/usr/bin/time -p env PANO_TIMELINE=1 build/macos-dev/bin/pano-export \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' /tmp/result.mp4 \
  --resources /Users/eki/Project/AI/PanoStitchKit/resources/dji-studio/1.2.11-build28782 \
  --frames 3000 --output 7680x3840 --encoder-policy speed --progress-every 50
```

[完整数值与分线程、GPU 阶段统计](ordinary-decode-rect-batch-2026-09-15.json)。
原素材、模型保留；本轮临时视频、日志和辅助脚本清理。
