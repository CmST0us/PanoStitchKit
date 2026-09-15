# 行列预计算后的生产配置验证（2026-09-15）

代码 9d69775，Apple M1 Max，macos-dev Release。完整 1:1 尚未达成。

原始 `3 8k50p Dlog-M iso max 800.OSV` 前 3000 帧（60 秒），普通 NN，
7680×3840、50fps，Speed + RealTime，补偿、单帧预取开启，CoreML all。
从环境中移除 PANO_TIMELINE 和 PANO_PROFILE，progress-every=50。
计时期间不并行构建、测试、转码或采样。

父进程用 CLOCK_MONOTONIC_RAW 从启动子进程前计时至 wait 返回：
全程 **61.750 秒**。第 50、2950 帧进度日志到达间隔计算的稳态为
**49.548 fps**。进度口径与诊断 frame.execute 开始索引略有不同。
这里只记录单轮生产测量，不将关闭追踪当作有受控证据的加速。

ffprobe 验证 7680×3840、3000 帧、has_b_frames=0。移除 HEVC SEI 后
stream-copy framemd5 非注释行 SHA-256 为
`d9612dcc0743a3bd6b4b6e4283e0f5895bca240b33464b93533e7af1b56e166a`，
与既有基准一致。验证后立即删除视频，保留同名 JSON 的计时和进度数据。
构建通过；本轮未修改 SDK 实现。

## 后续调查结论

modules/Kit/src/kit.cpp 的 receiveSampleFromEncoder 在 runFrame 后同步调用
encoder_->submit。AppleVideoEncoding::submit 在原生输入路径调用
HevcEncoder::encodeNative，后者同步进入 VTCompressionSessionEncodeFrame。
因此即使 VideoToolbox 后续编码和回调异步，该提交调用仍占据输出线程。
此前追踪里的 vt.encode.call 平均约 0.8 ms，是一个待验证的重叠机会，
不等于全部可以回收的端到端时间。

下一步候选为原生编码提交的有界工作队列。需保证：已接收帧持有 native lease，
提交顺序稳定，队列满返回 wouldBlock，异步错误不丢失，drain 等待提交结束后
再 CompleteFrames，销毁先停止工作线程再销毁编码器，并维持无 B 帧与画面包一致。
本轮只确认现有同步路径，尚未实施该队列或宣称其性能收益。
