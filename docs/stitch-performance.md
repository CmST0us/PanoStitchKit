# 拼接性能验证

目标是 60 秒视频在 60 秒内完成导出，验收包含初始化、解码、拼接、编码与封装。
8K50 的持续吞吐要求为 50 fps；短片预热后的单帧时间不能替代整段导出时间。
本轮保持 1.2.11 的普通 NN 算法、8K50 输出、增稳及补偿参数。

## 已实施的优化

- 顶层单配置 CMake 构建默认使用 Release，显式 Debug 配置仍然有效。原生示例将导出、解码和编码线程至少设置为 `USER_INITIATED`（保留已有的更高优先级），适配 Apple 混合核心调度。SDK 调用方仍自行决定所属线程的调度级别。
- 复用 Metal 程序、pipeline、command queue 和有上限的纹理工作集，避免逐帧编译、分配。
- 图像预处理的降采样链合并到一次 GPU 提交，保留各级 UNORM8 量化边界。
- 普通 NN 直接接收 PanoRect 的 GPU 图像；自动阈值、变形、掩码边界与补偿小图准备在 GPU 上衔接，消除两张 PanoRect 大图的 CPU 读回及后续重复上传。
- 大图读回和上传使用线性共享缓冲区与 GPU blit，减少纹理布局转换。
- CPU 独立行计算复用系统线程池，滚动快门网格按行并行，并复用与帧无关的投影射线。普通 GPU 导出将下一帧的几何、PanoRect 和 AI 估计，与当前帧的变形、补偿及最终渲染重叠。两个阶段各自按帧序处理时序状态；失败、reset 或析构会先等待后台计算结束。
- 亮度/色彩补偿与边缘补偿并行计算，成功后一起提交时序状态。
- 从原始 Metal 打包核取得完整 256 项字节归一化表，复用精确浮点位值，消除每帧模型输入打包的 GPU 往返。
- 验证解密后的模型内容并复用稳定的临时模型目录，减少 Core ML 因目录变化重复准备模型的开销。

只读 Metal 程序跨线程共享，工作纹理缓存按线程隔离，上限为 512 MiB；输出池最多缓存四张各不超过 32 MiB 的纹理，并用 lease 保护仍被调用方持有的帧。超大或超量输出独立分配；传输缓冲区另计。临时模型目录位于系统临时目录，
名称包含内容摘要；每次加载仍先核验源资源，复用时再次核验缓存内容。缓存损坏不会绕过源资源检查。
当前普通 NN 集成路径通过 `DjiAiOverlapStitcher::estimateGpu` 和 `renderGpuEstimate` 分阶段使用 GPU 输入和输出；原有完整图像 API 和同步 GPU API 保留。
跨帧入口通过 `DjiOq101Main10GpuInput` 显式预告下一帧，下一次调用必须消费相同索引和纹理；
SDK 持有其 lease，调用方不得在消费前修改纹理。示例的输入池固定为六槽（三组双目输入），
PanoRect 池固定为四槽（两帧），解码和编码队列各只预取一帧。
最终接缝纹理独立持有，直接交给 Cylinder。普通 NN 的原图、PanoRect、接缝及最终全景均不跨越 CPU，
但模型输入、光流及补偿统计的小型数据仍包含 CPU/GPU 同步。高精度路径仍保留原有图像桥接。

## 复测

在仓库根目录构建 TUI 默认使用的原生入口：

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release -DPANOSTITCHKIT_BUILD_TESTS=OFF
cmake --build build/sdk --target pano_stitch_dji_osv_main10 -j 8
python3 examples/stitch-tui/stitch.py input.OSV panorama.mp4
```

对于 50 fps 输入，下面命令导出前 3000 帧，即 60 秒。必须使用不存在的新输出文件名：

```sh
/usr/bin/time -p build/sdk/pano_stitch_dji_osv_main10 input.OSV benchmark-60s.mp4 \
  --frames 3000 --progress-every 50 \
  --resources "$PWD/resources/dji-studio/1.2.11-build28782"
```

最终日志中的 `frames`、`duration_seconds`、`elapsed_ms` 是验收数据；
`elapsed_ms / (duration_seconds * 1000)` 必须不大于 1 才算达到目标。
进程外的 `time` 还包括进程退出和清理。调试热点可在命令前加 `PSK_PROFILE=1`，
但正式吞吐测试应关闭逐阶段日志。

## 本机验收结果

2026-09-08，M1 Max / 32 GB，接电、低电量模式关闭。素材为 `3 8k50p Dlog-M iso max 800.OSV` 的前 3000 帧。
通过 TUI 示例的 `--no-tui` 入口计时；包含进程启动、初始化、解码、拼接、编码、封装、清理及最终文件发布。

| 配置 | 视频时长 | 完整墙钟耗时 | 时间比 | 结论 |
| --- | ---: | ---: | ---: | --- |
| 本轮较早的 GPU 常驻版本，原编码策略 | 60 秒 | 90.25 秒 | 1.504 | 未达标 |
| 跨帧流水线，原编码策略（当前默认） | 60 秒 | 67.93 秒 | 1.132 | 未达标 |
| 跨帧流水线，显式编码速度优先 | 60 秒 | 58.23 秒 | 0.971 | 本素材、本机达标 |

两种当前配置都输出 7680×3840、50/1 fps、HEVC Main10 / yuv420p10le、3000 帧、60.000 秒，
目标码率为 170 Mbps，无掉帧或分辨率降档。速度优先使用系统公开属性
`kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality`，会改变压缩搜索/画质策略，
不是拼接算法变更；默认不启用，不能把此模式的成绩归给默认模式。

```sh
/usr/bin/time -p python3 examples/stitch-tui/stitch.py input.OSV benchmark-60s.mp4 \
  --frames 3000 --no-tui --encoder-speed-priority
```

默认模式中，累计拼接调用为 52.756 秒、编码提交阻塞为 60.988 秒（阶段并行，不能相加）；
速度模式分别为 48.207 秒和 53.184 秒。独立编码探针的同帧 300 帧测试：单会话 6.546 秒、
双会话合计 10.480 秒，因此没有默认增加编码会话数量。后台负载和素材复杂度会影响结果，
58.23 秒仅有约 1.77 秒余量，不代表所有素材或所有设备的保证。

### 一致性验证

- 新跨帧 GPU 路径：16 帧原始 RGBA16Float 对照，共 1,887,436,800 个 half 数值，差异 0。
- 新跨帧编码入口：16 帧 P010 对照，共 707,788,800 个 uint16 数值，差异 0。
- 原编码策略的 3000 帧 HEVC 图像编码数据（去除 SEI）与本轮早期 GPU 版本完全相同，SHA-256 为
  `9fce3f62bcbadae447243f2c2ba8dc0cb6154575bd190657c5bc20f8d5cd57e6`。
- 速度模式压缩数据不同，不能宣称其压缩画质逐像素不变。源拼接阶段沿用上述完全一致的算法路径。
- GPU 池容量、池满拒绝、跨 reset 的帧生命周期、错误帧序恢复和 TUI 输出发布/取消测试通过。

首 16 帧用对应原始渲染的 P010 作为参考，FFmpeg 在 yuv420p10le 平面计算压缩误差：

| 编码策略 | PSNR average | SSIM All |
| --- | ---: | ---: |
| 原策略 | 38.9933 dB | 0.978328 |
| 速度优先 | 39.0248 dB | 0.978428 |

这个小样本未观察到指标下降，但不能据此保证整段视频或其他素材的感知画质相同。
速度选项仍需调用方显式选择。高精度模式不在本次实时性能验收范围内。
