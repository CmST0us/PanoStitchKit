# 补偿计数复用实验与固定版本复测（2026-09-15）

基于 a857097。复用实验已撤回，SDK 源码保持该版本。
固定版本三轮完整导出平均已低于素材时长，但单轮仍有超过 60 秒的情况。

## 实验及决定

statEdge 和 statHistogram 都对同一列计算 norm[alpha] > half(.99) 的有效像素数。
实验先运行 statEdge，把计数缓冲区传给 statHistogram，省去后者首遍 alpha 扫描。
只在同一批次的同一对图像上复用；独立直方图调用仍自行扫描。
图像/补偿测试和真实视频包一致性均通过，但长测整链无明确收益，最终撤回。
不把短测阶段收益外推为稳定加速。

工具 measure_export_launch.py 新增 --no-timeline，移除 PANO_TIMELINE 环境变量，
用相同父进程时钟和进度记录进行生产计时。该模式没有 C++ 起止标记，报告不会
伪造 main 前后或 startup 时间；JSON 显式记录 timeline_enabled。

## 结果

Apple M1 Max，macos-dev Release，原始 `3 8k50p Dlog-M iso max 800.OSV`。
普通 NN，7680×3840、50fps，Speed + RealTime，补偿、单帧预取和异步编码开启，
CoreML all。默认预取设置不变。PANO_PROFILE 移除。各轮独立进程顺序执行，
计时期间无并发构建、测试、分析或转码。

全程从父进程创建子进程前计至 wait 返回；稳态按第 50 到 N−50 帧进度日志
到达间隔计算。诊断阶段统计选择 [50,N−50)。

| 顺序 | 实现 | 追踪 | 帧数 | 全程秒 | 稳态 fps | warp+统计 GPU 均值 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | 复用 | 开 | 600 | 12.821 | 52.801 | 4.346 |
| 2 | 基准 | 开 | 600 | 13.181 | 51.025 | 4.557 |
| 3 | 复用 | 开 | 3000 | 60.775 | 50.450 | 4.518 |
| 4 | 复用 | 关 | 3000 | 60.480 | 50.527 | — |
| 5 | 基准 | 关 | 3000 | 57.855 | 53.189 | — |
| 6 | 基准复测 | 关 | 3000 | 60.398 | 50.597 | — |
| 7 | 基准复测二 | 关 | 3000 | 59.230 | 51.672 | — |

后三轮保持相同代码、二进制和配置，不重建或改变缓存设置。60 秒素材的三轮
平均为 **59.161 秒**，范围 **57.855–60.398 秒**。这证明当前配置的平均表现
接近并略快于 1:1，但不能说每次都已稳定低于 60 秒；目标继续保留。
三轮稳态也有波动，因此不能把差异全部解释成 main 前启动延迟。

生产计时示例：

```sh
python3 tools/dev/measure_export_launch.py --no-timeline \
  --log /tmp/production.log --output /tmp/production.json -- \
  build/macos-dev/bin/pano-export \
  '/Users/eki/Downloads/3 8k50p Dlog-M iso max 800.OSV' /tmp/production.mp4 \
  --resources /Users/eki/Project/AI/PanoStitchKit/resources/dji-studio/1.2.11-build28782 \
  --frames 3000 --output 7680x3840 --encoder-policy speed \
  --inference-prefetch --progress-every 50
```

## 验证与清理

实验 Release 构建、recipe.studio1211.metal_ai_images 和
recipe.studio1211.metal_compensation 通过。恢复原实现后重新构建并完成后三轮。
所有七个输出尺寸、帧数正确且 has_b_frames=0。移除 HEVC SEI 后 stream-copy
framemd5 非注释行 SHA-256 与既有基准一致：600 帧
`3b30dcf6810a3cc020afd405cd5fb70fb23b6c0e1b0b6cb1f67c3dcd210ef8d5`；3000 帧
`d9612dcc0743a3bd6b4b6e4283e0f5895bca240b33464b93533e7af1b56e166a`。
视频在每轮校验后立即删除；汇总保存在同名 JSON，临时日志及实验文件清理。
