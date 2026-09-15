# 8K Main10 编码速度策略评估（2026-09-15）

> 后续配置变更：默认与 Speed 均启用 RealTime，见
> [实时模式与无 B 帧验证](encoder-realtime-no-b-2026-09-15.md)。
> 本文以下表格保留变更前的参数和实测数据，不能直接当作新默认模式的性能。

**建议将 `--encoder-policy speed` 作为可选加速模式，保留默认策略。**
修正色彩标签后的纯编码从 29.38 提升到 53.13 fps；完整普通 NN 导出从 29.42
提高到 37–39 fps。存在可测量的画质损失，仍没有达到完整链路 50 fps / 1:1。

实现：`c07b7c2`，公共配置依赖修正：`c2bf2a5`，均推送 GitHub / GitLab。
[原始时间点、逐帧画质统计和验证记录](encoder-policy-2026-09-15.json)。

## 条件与前次基准更正

Apple M1 Max / macOS，CMake `macos-dev` Release，`-O3 -DNDEBUG`，保留既有逐源
浮点选项。素材为 `/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV`。
全部策略保持 7680×3840、Main10 硬件编码、50 fps、60Mbps 目标平均码率、limited
BT.709、禁止帧重排及现有有界队列。不修改模型、拼接分辨率或帧数。

前次纯编码工具使用 `p010Descriptor`，该 helper 默认标记 BT.2020/PQ；正式导出
是 BT.709。因此前次“同配置纯编码”描述不严谨。本轮显式设置 BT.709 后全部重测，
并更正旧报告，历史原始数据保留。默认策略仍约 29.38 fps，原有瓶颈判断得到重新验证。
此前整条导出的色彩参数和时间线不受影响。

本轮参考输入为默认拼接输出的前四帧，解码成 packed P010 后一次性上传 GPU，
各编码器读取同一组不可变图像循环 600 帧。它是**再编码评估**，不是与 SDK 的
无压缩拼接输出做全片对照。预读、生成和上传不计入纯编码计时，压缩样本计时后
封装。稳态取完成第 50→550 帧；计时不并行构建、测试、ffmpeg 或另一路导出。

## 策略 A/B

| 策略 | RealTime | PrioritizeEncodingSpeedOverQuality | 纯编码稳态 | 实际平均码率 |
| --- | --- | --- | ---: | ---: |
| default | false | 不设置，沿用默认 | 29.385 fps | 61.590 Mbps |
| speed | false | true | 53.126 fps | 61.312 Mbps |
| realtime | true | 不设置，沿用默认 | 47.339 fps | 61.315 Mbps |
| speed-realtime | true | true | 52.701 fps | 61.312 Mbps |

速度优先纯编码吞吐提高约 **81%**。码率是平均目标的软约束，12 秒片段实际值会有
偏差；本次四组实际码率接近，收益不是靠将码率减半获得的。所有输出均为 600 帧，
无同步/异步丢帧错误，ffprobe 验证 Main10、BT.709 和 50/1 fps。

本机 SDK 的 `VTCompressionProperties.h` 将 speed 描述为可以牺牲质量的速度偏好，
并说明 HEVC 硬件编码默认偏质量；它不是保证无损的调度开关。RealTime 是实时场景
提示，也不应仅因目标为 1:1 就认定必须启用。本次只选 speed：realtime 更慢，
speed-realtime 未更快，且去 SEI 后其全部 600 帧编码数据与 speed 完全一致。

## 画质

同一份原始 P010 编码输入作为参考，比较每组输出的前 120 帧：四张图像循环、
两个 GOP，8K 全分辨率、10 位 YUV，使用 FFmpeg PSNR/SSIM，没有缩放或转成 8 位。
输入经过相同有理数时间基对齐，两个统计文件均恰好 120 行。

| 策略 | PSNR average | SSIM All |
| --- | ---: | ---: |
| default | 42.069917 dB | 0.993102 |
| speed | 41.642097 dB | 0.991610 |
| realtime | 41.625525 dB | 0.991609 |
| speed-realtime | 与 speed 编码图像数据相同 | 与 speed 相同 |

speed 相对 default 下降约 **0.428 dB**，SSIM 下降约 **0.001492**。这证明存在画质
代价，不能称为无损提速，也不能把该数值直接换算成主观画质损失百分比。
四帧循环不能覆盖其他场景、复杂运动、细节或后期调色需求，因此保留默认，速度
优先由调用方明确选择；没有用这些局部指标宣布所有素材视觉等价。

## 完整导出

普通 NN、颜色补偿与 EIS 均开启，同一素材前 600 帧 = 12 秒。总耗时含进程启动、
模型/管线初始化及编码收尾；启动和运行波动导致总时间与稳态比例不完全相同。

| 配置 | 总耗时 | 稳态 |
| --- | ---: | ---: |
| default | 22.282s | 29.424 fps |
| speed | 16.964s | 38.735 fps |
| speed 复测 | 18.517s | 37.224 fps |
| speed + 既有 NN 预取 | 17.487s | 37.108 fps |

speed 的完整吞吐提高约 **27–32%**，12 秒素材约 17–18.5 秒导出，仍未到 1:1。
预取本次没有稳定额外收益，继续默认关闭。三次 speed 导出（含预取）去除 SEI 后
全部编码包和 hvcC 一致，均为 600 帧。完整视频实际平均码率 default 60.749Mbps、
speed 60.760Mbps，进一步排除“大幅降码率才变快”的解释。

编码本身超过 50 fps 不代表拼接、GPU、编码同时运行就必然达到该速度。下一步应
在 speed 下重新测整帧关键路径，当前完整导出仍约 26–27ms/帧，目标是 20ms/帧。
本轮未擅自扩大队列或启用 NN 预取默认值。

## 工程与使用

- Apple 策略定义在对应 provider，Machine 组合根显式配置它。中立的
  `VideoEncoderRequest` 没有加入 VideoToolbox 常量或 Apple API。
- 公共 MachineOptions 的 provider 依赖在所有平台声明；非 Apple 使用既有
  provider stubs，Apple frameworks 仍仅在 APPLE 条件中链接。非 Apple 平台
  拒绝非默认 Apple 策略；禁用 codec 后显式指定策略也被拒绝，不静默忽略。
- 不支持请求属性时返回设置错误，不自动回退。无参数保持原有默认行为。
- Release、modules、sdk-only 构建通过；后两项是 macOS 配置构建，不是实体 Linux
  或 RK3588 运行。4 项策略相关回归及原有相关测试通过，四项架构边界检查通过。
- 校验完并归档数据后，临时 MP4、354MB P010、构建及质量日志清理，输入和模型保留。

CLI：

```sh
build/macos-dev/bin/pano-export \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' /tmp/ordinary-speed.mp4 \
  --resources "$PWD/resources/dji-studio/1.2.11-build28782" \
  --frames 600 --output 7680x3840 --encoder-policy speed
```

组合根配置：

```cpp
pano::assembly::MachineOptions options;
options.appleEncoderPolicy.prioritizeSpeedOverQuality = true;
auto machine = pano::assembly::Machine::probe(options);
```

纯编码基准可用 `--policy default|speed|realtime|speed-realtime`；可选 `--output FILE`
将计时中收集的压缩样本在计时后封装，供画质验证。输入 raw 文件须至少包含四帧
7680×3840 packed P010：

```sh
build/macos-dev/bin/tools/pano-bench-apple-codec encode 600 /path/to/real4.p010 \
  --policy speed --output /tmp/encoded-speed.mp4
```
