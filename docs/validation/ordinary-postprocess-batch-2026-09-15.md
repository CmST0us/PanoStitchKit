# 普通 NN 后处理 GPU 提交合并（2026-09-15）

实现：0dc3c92。将 compensated blend → Cylinder → global rotation → P010 packing
保留为原有 kernel、合并进同一个 Metal command buffer，编码器消费前完成同步。
整帧已记录的 Metal 同步提交从 10 次降为 8 次。没有启用曾经变慢的融合旋转 kernel。

## 工程与生命周期

- Metal provider 提供最多四阶段的 command batch，超过上限先完成已有工作，
  调用方回到同步路径；不允许跨帧无限积累。
- MetalResourcePool 给活跃 allocation 关联弱引用，查询检查 generation，资源归还
  时清除；无需修改中立 Completion 或图执行接口，也没有全局批次注册表。
- batch 持有输入/输出 lease 和临时 warp 缓冲的 owner。Completion 只弱引用 batch，
  防止资源/完成信号形成引用环。生产者下一次提交和析构时收尾，避免复用尚在使用的缓存。
- 普通消费者 wait、poll 都能推动批次完成；已提交或已完成的批次不会再追加，
  后续阶段同步执行。编码失败推进完成信号为失败，资源在未提交或完成后释放。
- Cylinder 的外部 command 参数同步更新 Apple 与 unavailable 实现。原有独立
  kernel API、非普通 NN 的调用仍可完成并读取输出。
- 没有修改 shader 运算、模型、分辨率、码率或帧率；default / speed 均继续
  RealTime=true、禁止帧重排。

## 性能

Apple M1 Max / macOS，macos-dev Release（-O3 -DNDEBUG）。同一 OSV 素材前 600 帧
= 12 秒，普通 NN、7680×3840、50fps、60Mbps Main10、Speed + RealTime，现有 EIS /
颜色补偿开启、预取关闭。所有计时顺序执行，没有同时构建、测试或转码。
总耗时包含启动/收尾；稳态按第 50→550 帧完成进度时间计算。

| 版本 | 总耗时 | 稳态 |
| --- | ---: | ---: |
| 本轮修改前 | 17.241s | 41.230fps |
| 合并后首次 | 16.256s | 42.947fps |
| 合并后复测 | 15.302s | 43.316fps |
| 合并后时间线 | 15.569s | 43.118fps |
| 最终版本，含四阶段上限 | 15.541s | 43.930fps |

最终版本稳态相对本轮基线提高约 6.5%；整个测量区间约提高 4–6.5%。总时间受启动
和运行波动影响，不能当作固定收益。12 秒素材仍需约 15–16 秒，尚未达到 1:1。

时间线取第 51–550 帧：500 帧对应 4000 次 GPU duration，即每帧 8 次提交。
整帧执行平均 22.511ms；上一轮前处理批量化后为 23.539ms。新的后处理批次平均
4.432ms（CPU 提交等待范围）；编码提交平均 0.428ms，回调错误 0。
AI 合成与 Cylinder 的 CPU 阶段耗时下降部分来自工作推迟到最后提交，不能分别
当作算法计算成本下降，更不能把嵌套时间相加。
本轮时间线在加入四阶段上限前捕获；正常路径恰好四阶段，最终版本另行计时、测试
并验证编码图像一致，不把时间线伪称为最终二进制重新采集。

## 验证

- 基线与合并后首次、复测、时间线、最终版本：每组 600 包，去除 SEI 后全部编码包
  的 framemd5 与基线一致，hvcC 编码配置一致。不声称完整 MP4 或 SEI 原始字节相同。
- 默认模式及可选预取各导出 120 帧，均 120 帧/120 包、has_b_frames=0；这些是运行
  与流结构检查，没有重新进行独立画质测量。
- 7 项回归通过：Metal resource_pool、recipe metal_compute、metal_cylinder、
  metal_ai_images、metal_compensation、assembly.clip_transport、apple_video_bridge。
  新测试覆盖批次 lease 保留/释放、陈旧 generation、失败传播、析构收尾、追加上限；
  既有测试覆盖独立读取、轮询以及批量与同步路径像素一致。
- macos-dev、modules、sdk-only 构建通过；no-vendor-headers、platform-stub-parity、
  no-dji-runtime、install-closure 通过。后两种配置在 macOS 主机构建，未做实体
  Linux/RK3588 运行验证。
- 临时视频、基线二进制和日志已清理；原始素材和模型保留。

[原始测量与验证](ordinary-postprocess-batch-2026-09-15.json)；
[压缩时间线](ordinary-postprocess-batch-2026-09-15.trace.json.gz)。
