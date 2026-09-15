# 普通 NN 并发执行策略实验（2026-09-15）

基于 29e3588，继续调查准备结果复用后仍存在的并发阶段变慢。
本轮没有获得可保留的运行时加速；实验改动全部撤回，CoreML 保持 all，预取默认关闭。
提交的是分析工具改进和实验记录，不是已解决并发瓶颈的声明。

## 条件和复现

Apple M1 Max，macOS，macos-dev Release（-O3 -DNDEBUG）。
原素材 `/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV`，普通 NN，
7680×3840 / 50fps，Speed + RealTime，补偿开启，单帧预取开启。
PANO_TIMELINE=1，PANO_PROFILE 未设置。每轮顺序运行；导出期间不构建、测试或转码。

```sh
PANO_TIMELINE=1 build/macos-dev/bin/pano-export \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' /tmp/result.mp4 \
  --resources /Users/eki/Project/AI/PanoStitchKit/resources/dji-studio/1.2.11-build28782 \
  --frames 3000 --output 7680x3840 --encoder-policy speed \
  --progress-every 50 --inference-prefetch
```

短测改为 600 帧。稳态 fps 使用进度到达第 50→550 / 50→2950 帧的单调时钟差；
总耗时包括进程启动、模型初始化和收尾。计时结束后才做输出验证。

实验一：仅将 `plugins/recipes/studio1211/src/coreml_inference.cpp` 普通模型的
`request.units` 从 `CoreMlComputeUnits::all` 改为 `cpuAndNeuralEngine`，重新构建。
这一策略排除 CoreML 使用 GPU，但不保证所有运算实际运行在 ANE；未采集设备分配轨迹。

实验二：恢复 all，在 `platforms/providers/metal/src/render_pass.cpp` 的
`commitAndWait` 中，TimelineScope 之后、commit 之前增加函数局部静态 mutex，
持锁到 wait、错误检查结束。它只串行化经过该同步入口的批次，不能控制 CoreML、
VideoToolbox 或其他异步提交。这是粗粒度诊断实验，不能据此否定所有队列调度方案。
未将全局锁或实验环境开关加入正式 SDK。

## 全部运行结果（按执行顺序）

| 运行 | 策略 | 帧数 | 总耗时 | 稳态 fps |
| --- | --- | ---: | ---: | ---: |
| baseline | all | 600 | 15.154s | 44.173 |
| ane | CPU + ANE | 600 | 18.857s | 44.446 |
| ane-long | CPU + ANE | 3000 | 65.630s | 46.709 |
| serial | all + 同步提交全局锁 | 600 | 23.563s | 26.863 |
| restored-long | all，恢复原实现 | 3000 | 64.930s | 47.161 |

CPU + ANE 长测稳态较恢复后的 all 低约 0.96%，没有可确认的收益；
两轮不是完整重复 ABBA，不作统计显著性或精确因果结论。
短测全局锁较 baseline 低约 39.2%，已停止该方向并恢复原实现。
所有 3000 帧运行仍超过素材的 60 秒时长，没有达到完整导出 1:1。

| 长测平均阶段 | CPU + ANE | 恢复 all |
| --- | ---: | ---: |
| 生产端推理阶段（CPU 范围） | 8.605ms | 8.576ms |
| 消费端推理结果发布（CPU 范围） | 0.053ms | 0.060ms |
| warp + 补偿统计 GPU duration | 5.377ms | 5.321ms |
| 后处理 GPU duration | 4.705ms | 4.630ms |

排除 CoreML GPU 后，没有观察到这些阶段明显缩短。不支持“只要把模型移出 GPU
就能解决争用”的方案。尚未测量频率、温度、内存带宽和设备调度，不能将剩余现象
确诊为其中某项。下一步需要设备级调度/带宽证据，再决定细化投递节奏还是减少大图访问；
不继续用增加并发深度或全局串行锁代替测量。

## 验证与分析工具

五轮全部视频包去 HEVC SEI 后 framemd5 与之前对应帧数基线一致，hvcC 一致，
7680×3840、帧数正确、has_b_frames=0。验证后立即删除临时 MP4。
不声称 MP4 容器或 SEI 字节相同。
所有选中范围均为每帧 7 条 GPU duration，时间线完整、编解码回调错误为 0、
编码提交/回调数量平衡。原素材和模型保留，临时构建及运行日志清理。

`analyze_pipeline_timeline.py` 新增按线程分组 CPU scope、frame.execute 所在线程，
以及按 enclosing scope 分组 GPU duration。保留原字段兼容已有读者。
GPU 归属使用线程、精确 PTS/clock、command-buffer source 和作用域时间范围，
避免地址复用误归属；不能匹配时显式记为 unmatched。GPU duration 包含调度影响，
不同队列可能重叠，不可将总和视为硬件利用率。

改进后的分析器在五份真实日志中验证总数一致、无 unmatched；另外使用合成时间线验证
同名跨线程 scope 分离，以及相同 command-buffer 地址跨帧复用的归属。
SDK 实验版本和恢复版本均完成 Release 构建及实际导出。本轮最终没有 SDK 源码变更，
未重复运行无关平台构建和测试套件。

[完整数值、分线程阶段、GPU 批次统计与输出摘要](ordinary-concurrency-policy-2026-09-15.json)。
