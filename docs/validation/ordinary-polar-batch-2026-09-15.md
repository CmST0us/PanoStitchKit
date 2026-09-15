# FTheta8 分批投影实验（2026-09-15）

基于 b6708cb。结论：撤回实验，完整 1:1 尚未实现。

## 实验与决定

把 fillCameraCoordinates 的 FTheta8 路径按每行最多 32 点分块：第一遍保留
原始旋转、float sqrt/fma 和标量 atan2；第二遍计算原有 double 多项式投影。
有界栈数组承载中间结果，保留 FMA 嵌套、精度转换、尾块及其他镜头路径。
无 fast-math、近似数学库或平台依赖。Release arm64 汇编中确认第二遍出现
fmul.2d / fmla.2d / fdiv.2d；atan2f 仍是标量调用。

短测 geometry.mesh 均值从 1.481628 ms 降到 1.253462 ms（约 15.4%），
但短测整链无收益。关闭诊断的长测两轮均慢于中间穿插的旧实现，所以不合入。
样本量与环境波动不足以证明差异完全由分批引起，也不足以支持性能提升。

另试在 CLI 主线程设置现有 host helper 的 USER_INITIATED QoS，短测没有收益，
也已撤回。最终源码和运行策略保持 b6708cb，默认预取仍关闭；本页实测显式开启。

## 条件与结果

Apple M1 Max，macos-dev Release（-O3 -DNDEBUG），原始
`3 8k50p Dlog-M iso max 800.OSV`，普通 NN，7680×3840、50fps，
Speed + RealTime、补偿、单帧预取开启，CoreML all，禁止 B 帧。
所有导出顺序执行，计时期间不构建、测试、转码或采样。

| 追踪开启的实验 | 帧数 | 全程秒 | 稳态 fps | mesh 均值 ms |
| --- | ---: | ---: | ---: | ---: |
| 旧实现 | 600 | 14.57 | 45.042 | 1.481628 |
| 分批 | 600 | 14.84 | 44.958 | 1.253462 |
| 分批 | 3000 | 66.23 | 46.093 | 1.255662 |
| 分批 + CLI QoS | 600 | 18.14 | 43.449 | 1.290986 |

追踪开启时使用 /usr/bin/time -p 测全程，稳态为 frame.execute 开始时间
索引 50 到 N−50；阶段统计选择 [50,N−50)。每帧六次 GPU 提交，所选范围
无未匹配 GPU 事件及 callback 错误。CPU scope 包含等待，不能与 GPU 时间相加。

随后移除 PANO_TIMELINE、PANO_PROFILE 环境变量，以正常生产配置顺序运行：

| 顺序 | 实现 | 3000 帧全程秒 | 稳态 fps |
| --- | --- | ---: | ---: |
| 1 | 分批 | 69.205 | 44.106 |
| 2 | 旧实现 | 66.142 | 46.379 |
| 3 | 分批 | 72.400 | 43.972 |

全程用父进程 CLOCK_MONOTONIC_RAW，从创建子进程前计至 wait 返回，包含启动与
收尾。稳态为 progress-every=50 的第 50、2950 帧日志到达间隔对应的 2900 帧，
和追踪的索引口径略有不同。不能把跨轮追踪开关结果作为追踪开销的受控对比。
60 秒素材仍需至少 66.14 秒；此处不声称已达到 1:1 或稳定的性能提升。

生产配置复现命令（输出路径应使用临时目录）：

```sh
env -u PANO_TIMELINE -u PANO_PROFILE build/macos-dev/bin/pano-export \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' /tmp/pano-production.mp4 \
  --resources /Users/eki/Project/AI/PanoStitchKit/resources/dji-studio/1.2.11-build28782 \
  --frames 3000 --output 7680x3840 --encoder-policy speed \
  --inference-prefetch --progress-every 50
```

## 正确性与清理

实验代码通过 recipe.studio1211.oq101_geometry 和 assembly.studio1211_geometry。
全部七个视频用 ffprobe 核对帧数、分辨率、has_b_frames=0；移除 HEVC SEI
（filter_units=remove_types=39|40）后，stream-copy framemd5 非注释行的 SHA-256
与此前基准完全一致：600 帧为
`3b30dcf6810a3cc020afd405cd5fb70fb23b6c0e1b0b6cb1f67c3dcd210ef8d5`，3000 帧为
`d9612dcc0743a3bd6b4b6e4283e0f5895bca240b33464b93533e7af1b56e166a`。
这是实际测试片段的编码画面包一致性证据，不是所有输入的数值等价证明。
视频均在校验后立即删除。汇总与生产进度时间保存在同名 JSON。

下一步优先重新定位推理与大图 GPU 并发的关键路径；此次局部 CPU 收益不足以
转化为导出收益，不继续把这一微优化作为逼近 1:1 的依据。
