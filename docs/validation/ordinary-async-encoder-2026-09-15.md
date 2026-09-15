# 原生编码有界异步提交（2026-09-15）

基于 4225c95。保留实现；完整导出出现低于 1:1 的结果，但尚未稳定达到目标。

## 实现与生命周期

AppleVideoEncoding 的原生输入路径此前在输出线程调用 encodeNative，等待
VTCompressionSessionEncodeFrame 返回后才继续拼接。现在创建一个持久工作线程，
接收已校验和导出的 native owner、PTS、duration，按提交顺序调用 encodeNative。
主线程可继续下一帧拼接。CPU 映射输入路径保持同步。

沿用 nativePending_ 的 16 帧总窗口，覆盖待提交、正在提交、VT 在途和未消费样本，
达到上限返回 wouldBlock；消费一个样本才归还一个额度。不是额外再缓存 16 帧。
工作线程持有原生 owner，之后由 encodeNative 的 nativeFrames 持有至 VT 回调。
完成批次在同一互斥锁下发布；只有工作队列空闲时调用方才直接 drain VT，避免
后到批次超越先到批次。后台错误保留并在 submit、receive、drain 返回。

drain 等待所有提交结束后再 CompleteFrames。析构先停止工作线程并丢弃未提交项，
等待当前调用结束，再销毁编码器。成员顺序保证线程先于其依赖销毁。
线程创建失败转换成 Result 错误。Threads::Threads 作为 Apple video provider 的
私有构建依赖，不加入平台中立接口；未改变编码参数或模型并发。

## 验证

macos-dev Release、modules、sdk-only 构建通过。provider.apple.video_codec 和
assembly.apple_video_bridge 通过。后者增加未排空销毁、无效时间、工作线程失败
传播测试，并核对背压重试后的 17 帧 PTS 顺序；原有测试覆盖 native owner 释放、
16 帧窗口、排空和原生/主机解码一致性。平台边界检查及 diff --check 通过。

## 实际导出

Apple M1 Max，原始 `3 8k50p Dlog-M iso max 800.OSV`；普通 NN、7680×3840、
50fps、Speed + RealTime、补偿和单帧预取开启，CoreML all。默认预取设置不变。
PANO_TIMELINE 和 PANO_PROFILE 均从环境移除，progress-every=50。
各轮顺序执行，计时期间不与构建、测试、采样或转码并行。

全程用父进程 CLOCK_MONOTONIC_RAW 从创建子进程前计至 wait 返回。稳态按
第 50、N−50 帧进度日志的到达间隔计算。同名 JSON 保存原始进度与校验摘要。

| 配置 | 帧数 | 全程秒 | 稳态 fps |
| --- | ---: | ---: | ---: |
| 前一轮同步基准（9d69775，同生产参数） | 3000 | 61.750 | 49.548 |
| 异步短测 | 600 | 12.890 | 52.680 |
| 异步长测 | 3000 | 58.162 | 52.700 |
| 异步长测复测 | 3000 | 60.603 | 50.953 |

同步值是前一轮记录，不是本轮交替 A/B。两次长测都比该值快，但有明显波动；
一次低于 60 秒不足以认定完整导出稳定达到 1:1。不能把稳态大于 50fps 当作
全程完成，也不把所有差异都归因于提交重叠。

三个视频均验证尺寸、帧数、has_b_frames=0。去除 HEVC SEI 后的 stream-copy
framemd5 非注释行 SHA-256 与既有基准一致：600 帧
`3b30dcf6810a3cc020afd405cd5fb70fb23b6c0e1b0b6cb1f67c3dcd210ef8d5`；3000 帧
`d9612dcc0743a3bd6b4b6e4283e0f5895bca240b33464b93533e7af1b56e166a`。
视频逐个在校验后立即删除，汇总保存后清理临时日志和实验文件。
