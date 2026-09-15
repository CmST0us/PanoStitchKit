# 默认与 Speed 实时编码、无 B 帧验证（2026-09-15）

按用户要求，AppleEncoderPolicy 和底层 HevcEncoderConfig 默认启用 RealTime。
默认和 Speed 导出均继续显式设置 AllowFrameReordering=false；属性设置失败会报错，
不静默回退。RealTime 是独立的实时编码提示，禁止帧重排不依赖该提示。

| 参数 | default | speed |
| --- | --- | --- |
| RealTime | true | true |
| PrioritizeEncodingSpeedOverQuality | 不设置 | true |
| AllowFrameReordering | false | false |
| Quality | 不设置 | 不设置 |

CLI 保留 realtime / speed-realtime 作为对应模式的兼容别名。
SDK 调用方仍可显式设置 realTime=false；底层配置也保留帧重排的显式选项，
正式导出两种策略均不启用帧重排。

旧版四策略性能和质量数据保留在原报告，旧 realtime 对应现在 default，
旧 speed-realtime 对应现在 speed。不能将旧 default 的性能、质量归于新默认。
本轮仅验证输出结构，不重新宣称完整链路达到 1:1。

## 验证

Apple M1 Max，macOS，macos-dev Release（-O3 -DNDEBUG）。同一 OSV 素材
`/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV` 前 120 帧，普通 NN，
7680×3840、50 fps、HEVC Main10、60 Mbps 目标码率，分别使用 default 和 speed 导出。

ffprobe 解码检查全部帧的 pict_type，同时读取 has_b_frames 和全部包的 PTS/DTS。
两组均为 2 个 I 帧、118 个 P 帧、0 个 B 帧，has_b_frames=0；
120 个包全部 PTS=DTS，DTS 严格递增，无缺帧。
[输出结构检查结果](encoder-realtime-no-b-2026-09-15.json)。

Release 构建及 provider.apple.video_codec、provider.apple.video_decoder、
assembly.machine、assembly.clip_transport、assembly.apple_video_bridge 共 5 项测试通过。
既有 Machine 全硬件关闭测试验证新的默认策略不会让无硬件配置被误判为显式调优；
非默认 Apple 策略仍保留平台和 codec 启用检查。没有将 Apple 原生依赖引入中立模块。
no-vendor-headers、platform-stub-parity、no-dji-runtime、install-closure 四项边界检查通过。
未在实体非 Apple 平台运行。验证后清理临时视频和构建日志，保留结构化结果。
