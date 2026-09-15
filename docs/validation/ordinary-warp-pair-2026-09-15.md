# 普通 NN 双眼 warp 共享光流插值（2026-09-15）

基于 d597f64，保留此改动；完整 1:1 尚未达到。

## 改动

此前两个 warp dispatch 分别读取同一光流网格、插值同一位置，并计算同一组
归一化坐标。现在一个 warpPair kernel 为同一位置计算一次光流，随后分别
执行两眼原有的坐标公式、边界处理、双线性采样和 uchar4 量化。
两眼输入、输出缓冲区仍独立，读写量不变；共享的是计算与光流读取。

保留 precise::divide、显式 FMA、采样顺序和量化方式，不启用 fast-math，
不改变光流模型、分辨率、时序、补偿或编码配置。每帧 warp dispatch 从两个
减少到一个，但 command buffer 总数仍是六个。改动仅在 recipe 的 Metal
实现内，无新依赖或公开接口变化。CPU fallback 和其他平台实现不变。

## 测量

Apple M1 Max，macos-dev Release，原始 `3 8k50p Dlog-M iso max 800.OSV`。
普通 NN，7680×3840、50fps，Speed + RealTime，补偿和单帧预取开启，CoreML all。
默认预取开关仍关闭。各轮独立进程顺序执行，计时期间无并发构建、测试或采样。
PANO_TIMELINE=1，PANO_PROFILE 未设置，progress-every=50。

全程为父进程 CLOCK_MONOTONIC_RAW 从创建子进程前到 wait 返回的间隔。
稳态以 frame.execute 开始时间索引 50 到 N−50 计算，阶段统计选择 [50,N−50)。

| 顺序 | 实现 | 帧数 | 全程秒 | 稳态 fps | warp + 统计 GPU 均值 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 合并 | 600 | 14.028 | 46.593 | 5.077 |
| 2 | 原实现 | 3000 | 65.902 | 46.702 | 5.547 |
| 3 | 合并 | 3000 | 65.889 | 48.838 | 4.904 |
| 4 | 合并复测 | 3000 | 61.686 | 49.597 | 4.847 |

长测 warp 与补偿统计阶段 GPU 均值下降约 0.64–0.70 ms（11.6–12.6%），
稳态均高于本轮基准，但全程第一轮几乎持平，第二轮才明显下降。
存在启动及运行波动，不能把最好一轮作为保证，也不能宣称完整 1:1。
GPU 阶段持续时间可跨队列重叠，不能简单相加推算全程；本实验没有进一步
确认全程与稳态差异的原因。同名 JSON 保存各轮完整阶段统计。

## 验证

- macos-dev、modules、sdk-only 构建通过。
- recipe.studio1211.metal_ai_images 与 recipe.studio1211.metal_compensation 通过。
  已有随机光流测试与 CPU reference 比较两眼输出，并覆盖原生输入、融合统计、
  失败消费者及 scratch 生命周期。
- no-vendor-headers、platform-stub-parity 与 git diff --check 通过。
- 四个实际导出全部核对 7680×3840、帧数、has_b_frames=0。
  去除 HEVC SEI 后的 stream-copy framemd5 非注释行 SHA-256 与原基准一致：
  600 帧 `3b30dcf6810a3cc020afd405cd5fb70fb23b6c0e1b0b6cb1f67c3dcd210ef8d5`；
  3000 帧 `d9612dcc0743a3bd6b4b6e4283e0f5895bca240b33464b93533e7af1b56e166a`。
- 所选范围 callback errors 为零，每帧六个 GPU duration 事件。
- 每个视频校验后立即删除，保存汇总后删除临时日志和实验文件。

初次试跑因 resources 使用相对路径而在初始化阶段失败，修正为绝对路径后
重新测量，失败试跑不计入表格；上一轮文档的复现命令也同步修正。
