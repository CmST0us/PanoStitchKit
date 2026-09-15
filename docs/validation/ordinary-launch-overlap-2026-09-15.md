# 启动延迟定位与元数据/设备探测重叠（2026-09-15）

基于 cdfc5df。完整 1:1 仍未稳定达成。

## 可复用诊断

新增 tools/dev/measure_export_launch.py，macOS 上用与 libc++ steady_clock 相同的
CLOCK_MONOTONIC_RAW，在父进程记录启动与退出，并读取现有 export.lifecycle、
export.startup 标记和进度日志。Python monotonic() 在这里不是同一个时钟，不能
用它减去 C++ 时间戳。工具强制启用 PANO_TIMELINE，保存日志与 JSON；它本身不
校验、删除视频，也不修改 SDK 设置。非 macOS 拒绝混用未经验证的时钟。

```sh
python3 tools/dev/measure_export_launch.py --log /tmp/launch.log \
  --output /tmp/launch.json -- build/macos-dev/bin/pano-export \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' /tmp/launch.mp4 \
  --resources /Users/eki/Project/AI/PanoStitchKit/resources/dji-studio/1.2.11-build28782 \
  --frames 600 --output 7680x3840 --encoder-policy speed \
  --inference-prefetch --progress-every 50
```

## 发现与实现

捕获到一次父进程启动后 **3.295 秒**才出现 main 中首条 lifecycle 标记；随后
export.startup 为 0.676 秒，末条 lifecycle 标记至退出约 6 ms。这次额外延迟
在启动标记之前，不在导出排空，也不在 run() 内的初始化。该标记是 main 的
首条语句，但数据不足以进一步归因于加载器、系统安全检查、调度或静态初始化。

另将原二进制复制到新路径进行诊断：首次启动的 probe 为 639 ms、providers
为 891 ms，原路径分别约 50、73 ms；复制路径是调查变量，不当作普通生产基准。

CLI 现在让独立的元数据读取在一个 std::async 任务上运行，与调用线程上的
Machine::probe 重叠。GPU 初始化留在调用线程，保留其他后端的线程约束；future
在继续使用元数据前 get，错误/早退会等待任务完成。没有共享文件游标，没有
减少元数据验证。Threads::Threads 是 CLI 私有构建依赖，SDK API 不变。
原 export.source 改为 export.source_wait，表示探测完成后等待元数据及 demux；
完整元数据工作在工作线程上的 export.metadata 中独立记录。

## 测量

Apple M1 Max，macos-dev Release。原始素材、普通 NN、7680×3840/50fps，
Speed + RealTime、补偿和预取开启，CoreML all、异步编码开启。PANO_PROFILE 移除。
导出顺序执行，计时期间无构建、测试、分析或转码；父进程只采集诊断日志。

| 顺序 | 配置 | 帧数 | 全程秒 | 首条 main 标记前秒 | startup 秒 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 串行原路径 | 600 | 12.801 | 0.253 | 0.745 |
| 2 | 串行复制路径首次运行 | 600 | 14.418 | 0.306 | 2.147 |
| 3 | 元数据重叠 | 600 | 16.357 | 3.295 | 0.676 |
| 4 | 元数据重叠 | 3000 | 60.333 | 0.043 | 0.371 |

两个重叠实验由事件区间交集确认分别重叠 44.642、47.681 ms；串行实验交集为零。
这个小收益不能解释全部全程差值，也不能视为修复首条标记前的延迟。长测进度
第 50 到 2950 帧区间为 50.396 fps，但全程仍超过 60 秒，目标尚未稳定达成。

## 验证与清理

Release 构建、平台边界检查、diff --check 通过。四个实际视频尺寸、帧数正确且
has_b_frames=0；移除 HEVC SEI 后 stream-copy framemd5 非注释行 SHA-256 与基准相同：
600 帧 `3b30dcf6810a3cc020afd405cd5fb70fb23b6c0e1b0b6cb1f67c3dcd210ef8d5`；3000 帧
`d9612dcc0743a3bd6b4b6e4283e0f5895bca240b33464b93533e7af1b56e166a`。
缺失输入路径测试在约 96 ms 返回状态 1，不生成输出文件，未遗留等待任务。
本轮没有修改 SDK 或平台 provider，不额外重复它们的构建矩阵。
视频逐个校验后立即删除；保留同名 JSON 后清理临时日志、复制的二进制与脚本。
