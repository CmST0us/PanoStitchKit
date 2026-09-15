# 普通 NN 导出：编解码吞吐与整帧时间线（2026-09-15）

> 后续更正：本报告的纯编码工具继承了 P010 helper 的 BT.2020/PQ 标签，
> 与正式导出的 BT.709 标签不同，因此旧纯编码表不是严格同配置对照。
> `c07b7c2` 已将工具显式改为 limited BT.709；同一素材重测默认策略为
> 29.385 fps，仍与完整导出吻合。原始数据保留，最新策略与画质评估见
> [编码策略报告](encoder-policy-2026-09-15.md)。本报告的整帧时间线与正式导出参数不受影响。

**当前默认编码配置的实测吞吐约 29.4 fps，已经限制 50 fps / 1:1 目标。**
双路纯解码约 182 对帧/秒，完整导出也约 29.4 fps。下一步优先评估编码器速度策略；
本轮没有修改编码质量、码率、模型、调度或队列上限，也没有宣称达到 1:1。
这不是“M1 Max 在任何编码配置下都不能超过 30 fps”的结论。

实现提交：`670d709`（原生编解码基准）、`3c06a7e`（可选时间线与分析工具），
均推送 GitHub / GitLab。
[测量数据](ordinary-codec-timeline-2026-09-15.json) 保存原始时间点与测试结果；
[完整时间线](ordinary-pipeline-2026-09-15.trace.json.gz) 可解压后用 Perfetto/Chrome trace viewer 打开。

## 测量条件

- Apple M1 Max / macOS；素材 `/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV`。
- CMake `macos-dev`，Release / `-O3 -DNDEBUG`，保留已有逐源文件浮点选项。
- 双路输入各 3840×3840；输出 7680×3840、50/1 fps、HEVC Main10、60Mbps、BT.709。
- 与导出相同的 native VideoToolbox/Metal factory、硬件要求与默认编码策略；
  旧纯编码的色彩标签差异见上方更正。
  不设置额外 quality 或 prioritizeSpeedOverQuality，禁止帧重排；保留 factory 的有界信用。
- 每轮 600 帧（解码为 600 对）；稳态按第 50→550 个完成输出计时。
  计时期间没有并行构建、测试、ffmpeg 或另一条导出。

纯解码预读 252,570,445 字节压缩视频包，排除磁盘和 demux，包含双解码器异步执行、
回调、原生 Metal 图像导入和排空；收到图像立即释放，不做拼接或大图 CPU 读回。
预读有 512 MiB 上限。纯编码使用四帧不可变的 GPU P010 循环，生成/读入/上传在计时前，
计时包含原生提交、回调、provider 轮询与最终排空，输出样本计数后丢弃，不做 mux。

## 编解码吞吐

| 测量 | 600 帧计时范围耗时 | 稳态 fps |
| --- | ---: | ---: |
| 双路纯解码，首次 | 3.333s | 182.375 对/秒 |
| 双路纯解码，复测 | 3.309s | 182.170 对/秒 |
| 纯编码，预生成渐变 P010 四帧循环 | 20.573s | 29.406 |
| 纯编码，真实拼接 P010 四帧循环 | 20.579s | 29.367 |
| 完整普通 NN 导出，关闭时间线 | 21.970s | 29.382 |
| 完整普通 NN 导出，开启时间线 | 23.461s | 29.237 |

纯 codec 的耗时排除预读/准备；完整导出耗时包含进程启动、初始化、编码和收尾，
因此两类总时间不能直接相减。开启时间线的一轮稳态比关闭的一轮低约 0.50%，
该差异包含记录开销与运行波动；不将其当作精确的 instrumentation overhead。

真实 P010 来自本轮拼接输出前四帧，经解码转换到 packed P010 后一次性上传。
四帧循环不能覆盖任意复杂运动场景，但渐变与真实画面都达到相同数量级，足以说明
**当前配置的编码端不满足 50 fps**。这不是所有 VideoToolbox 策略的物理速度上限。

## 时间线证据

`PANO_TIMELINE=1` 打开独立于旧 `PANO_PROFILE` 的诊断。记录 steady-clock 墙钟、
线程、begin/end/instant、原始有理数 PTS、时钟域及实例/命令标识。时间戳不靠浮点
PTS 对齐。默认关闭时不记录时钟、格式化或输出；不改变执行策略。

600 帧共 49,222 条事件，分析第 51–550 帧（500 帧），begin/end 完整，codec 回调无错误。
CPU 范围是包含耗时，**不能把嵌套范围相加**；回调延迟含排队，不等于硬件执行时长。

| 观察项 | 中位数 | 含义 |
| --- | ---: | --- |
| 等待可用解码帧 | 0.003ms | 消费端没有因解码缺帧长时间等待 |
| 已入队帧到取出 | 68.019ms | 两帧有界队列保持有货 |
| producer 等待帧队列空位 | 33.207ms | producer 受消费速度限制 |
| frame.execute | 28.629ms | 图执行 CPU 包含范围；均值 30.576ms |
| VTCompressionSessionEncodeFrame 调用 | 3.399ms | API 本身存在内部等待；均值 3.221ms |
| 原生编码调用开始到编码回调 | 273.518ms | 多帧在编码端排队，不是单帧纯计算时间 |

500 次稳态取帧后队列均还剩 1 帧。SDK 显式 `encoder.backpressure` 为 0，说明不能
只靠 `wouldBlock` 计数识别编码端限制。按提交开始/回调统计，在途编码帧数在 275/500
次提交时为 9（含当次新提交），也出现 1–8 的数量；并不是每次固定 9 帧。
纯编码上限、完整吞吐、队列状态和内部提交等待共同支持当前编码端限制吞吐的判断。

Metal 命令额外记录 GPU 实际 duration；它与 CPU submit/wait 范围分开。
没有把 GPU duration 伪装成已知的跨设备调度起止时间，也没有把 CPU/GPU 的差值全部
归因于队列等待。源码层记录同一 PTS 可继续用于评估后续编码策略或调度变化。

下一步应在独立编码基准中 A/B 测当前默认策略和显式速度策略，再验证画质、码率与
完整导出。即使编码突破 50 fps，图执行仍需重新测量，不能保证整条链立即达到 1:1。

## 工程与验证

- benchmark 位于 assembly 组合根，使用既有 provider/bridge。仅 Apple + tests +
  FFmpeg demux 构建，不安装、不加入自动 CTest。没有向中立模块引入 Apple 头。
- Core 的时间线只使用标准 C++ 和已有时间契约；VT 回调计时在 Apple provider，
  GPU duration 在 Metal provider。`modules`、`sdk-only` 配置构建通过（macOS
  构建主机，并非实体 Linux/RK3588 运行验证）。
- 7 项相关回归分别在时间线关闭、开启时通过：Kit session、execution conformance、
  Apple codec/config、Metal context、clip transport、Apple Metal video bridge。
- no-vendor-headers、platform-stub-parity、no-dji-runtime、install-closure 均通过。
- 开关时间线两次导出的 600 帧 VCL 图像编码数据与 hvcC 全部一致；去除 SEI 后全部
  包校验一致；首帧解码像素校验一致。原始 HEVC 包存在 SEI 差异，因此不声称文件
  或全部原始包逐字节相同。ffprobe 确认 600 帧、8K Main10、50 fps、BT.709。
- 临时视频、354 MB 原始 P010、构建/运行日志在数据归档后清理；保留输入素材及模型。

## 复现

```sh
cmake --preset macos-dev
cmake --build --preset macos-dev
build/macos-dev/bin/tools/pano-bench-apple-codec decode \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' 600
build/macos-dev/bin/tools/pano-bench-apple-codec encode 600
# 可选第三个参数：含至少四帧 7680×3840 packed P010 的文件。
# build/macos-dev/bin/tools/pano-bench-apple-codec encode 600 /path/to/real4.p010

PANO_TIMELINE=1 build/macos-dev/bin/pano-export \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' /tmp/timeline.mp4 \
  --resources "$PWD/resources/dji-studio/1.2.11-build28782" \
  --frames 600 --output 7680x3840 --progress-every 50 2>/tmp/timeline.log
python3 tools/dev/analyze_pipeline_timeline.py /tmp/timeline.log \
  --output /tmp/summary.json --trace /tmp/trace.json.gz
```
