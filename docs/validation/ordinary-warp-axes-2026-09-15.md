# 普通 NN warp 行列坐标预计算（2026-09-15）

基于 948c8a0，保留行列预计算；完整 1:1 尚未达到。

## 实现

warpPair 原先每个像素执行两次 precise::divide，再计算光流网格的 clamped
坐标及相邻索引。横向部分只依赖列，纵向部分只依赖行。新增 warpAxes kernel
分别计算这些值，写入同一 GPU 缓冲区；warpPair 读取相应行列记录。

每轴每位置一个 float4：归一化位置、网格浮点坐标、两个整数索引的 float 表示。
光流网格尺寸已限制在 16384 以内，索引可精确表示为 float。原有除法、FMA、
clamp、floor 和插值运算顺序不变，不使用 CPU 近似、不启用 fast-math。
每帧重新计算，避免跨帧尺寸变化或失败提交导致缓存失效问题。

额外 GPU 缓冲区为 16×(图像宽+高) 字节，由已有 cache 管理。增加一次小型
compute dispatch，与 warpPair 编入同一 command buffer，不增加 CPU/GPU 同步。
每帧仍六次 GPU 提交。新增实现仅在 recipe 的 Metal 内部，无平台依赖变化。

## 同轮测量

Apple M1 Max，macos-dev Release；原始 `3 8k50p Dlog-M iso max 800.OSV`。
普通 NN，7680×3840、50fps，Speed + RealTime，补偿、单帧预取开启，CoreML all。
默认预取设置不变。PANO_TIMELINE=1、PANO_PROFILE 未设置、progress-every=50。
各轮顺序执行，不与构建、测试、转码、采样并发。

全程由父进程 CLOCK_MONOTONIC_RAW 从启动子进程前计至 wait 返回；稳态按
frame.execute 开始时间索引 50 到 N−50 计算。阶段统计范围 [50,N−50)。

| 顺序 | 实现 | 帧数 | 全程秒 | 稳态 fps | warp+统计 GPU 均值 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 线程内直方图实验 | 600 | 14.182 | 47.420 | 5.055 |
| 2 | 基准 | 600 | 16.544 | 50.072 | 4.763 |
| 3 | 行列预计算 | 600 | 14.543 | 47.232 | 4.705 |
| 4 | 行列预计算 | 3000 | 60.405 | 50.518 | 4.579 |
| 5 | 基准 | 3000 | 66.131 | 48.618 | 4.928 |
| 6 | 行列预计算复测 | 3000 | 61.017 | 50.366 | 4.578 |

两个长测的 warp+统计阶段均比穿插基准低约 0.35 ms（7.1%），稳态也较快。
短测没有明显整链收益；全程有波动，不把全程差值都归于该改动。
两次完整导出均超过 60 秒，不能以稳态超过 50fps 宣称完整 1:1。
下一步在关闭诊断的生产配置验证全程表现。

线程内直方图实验把 48 个整数桶改为线程内累计、最后写回；短测阶段耗时
和稳态均不优于基准，因此已撤回，没有与行列预计算一起合入。

## 验证与清理

- macos-dev、modules、sdk-only 构建通过。
- recipe.studio1211.metal_ai_images 和 recipe.studio1211.metal_compensation 通过，
  包含 CPU reference 对两眼随机光流输出的比较及融合统计、生命周期检查。
- no-vendor-headers、platform-stub-parity、git diff --check 通过。
- 六个导出均核对 7680×3840、帧数和 has_b_frames=0；去除 HEVC SEI 后
  stream-copy framemd5 非注释行的 SHA-256 与既有基准完全一致：
  600 帧 `3b30dcf6810a3cc020afd405cd5fb70fb23b6c0e1b0b6cb1f67c3dcd210ef8d5`；
  3000 帧 `d9612dcc0743a3bd6b4b6e4283e0f5895bca240b33464b93533e7af1b56e166a`。
- 所选范围 callback errors 为零，GPU duration 事件数为每帧六个。
- 每个视频在验证后立即删除，汇总保存于同名 JSON，临时日志和实验文件清理。
