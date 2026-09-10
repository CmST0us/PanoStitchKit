# Rock 5B 部署记录

## 当前交付方向：先跑通，再达速，最后精度

2026-09-09 已在新地址 `flange@172.17.30.177` 继续部署和验证。
新增可选 `--async-gpu`，同份 455 帧素材实测 17.718 秒，仍未达到实时；
输出与下述基线逐字节一致。原生 RKNN 输入、GPU 计时及本轮测试范围见
[性能续做记录](rock5b-performance-handoff.md)。
另有默认关闭的快速投影 `PSK_DMA_DIRECT_MESH=1`，与异步入口组合实测
首次为 **15.318 秒**，按需插值网格后两次为 **14.831、14.903 秒**，成片哈希
与首次快速路径相同；该路径改变采样顺序，保留 4K50 全部帧，尚未完成 1:1 精度验收。
可复现命令及全片画面对比也记录在上述续做文档。

2026-09-10：默认将 NN 所需六张小图合并为一次 GPU 打包读回。
同轮快速路径完整导出从 14.906 降到 **14.038 秒**，成片 hash 不变；
`PSK_GLES_PACK_READBACK=0` 可恢复旧读回。仍未实时。组合测试另发现显存复用
相关失败（旧读回也能复现），独立 callback 和真实 MPP 生命周期通过；
复现命令、诊断性绕过及尚未解决的范围见上述性能续做记录。
测试成片使用临时目录自动清理，仅保留日志、指标和代表成片。

同日继续合并补偿统计图与列边界读回：快速路径两次为 **13.130、13.261 秒**，
同轮关闭该项为 14.032 秒，完整 hash 不变。默认启用，
`PSK_GLES_PACK_STATISTICS=0` 可关闭。独立统计/回调和真实 MPP 生命周期通过；
完整套件仍能复现上述显存问题，现在无需加载 NN 即可触发。详见性能续做记录。

### 可选 GPU → RKNN 模型输入

`PSK_RKNN_GPU_INPUT=1` 已接入普通 RKNN FP16 的 resident GLES / DMA 拼接链。
GPU 直接把两张 960×96 模型纹理写到 NPU 输入缓冲，保留原 RGBA8 舍入，
通过 native fence 交给推理线程；三组输入槽按 lease 复用。模型输入不再经
CPU 读回和打包，运动/接缝小图及模型输出仍供 CPU 算法使用。

该项**默认关闭**，且不能与 `PSK_RKNN_NATIVE_INPUT=1` 或 INT8 同用。
同份 455 帧 AFBC 快速配置，普通输入两轮平均 10.922 秒，GPU 直写平均
11.078 秒，成片 hash 相同，但整片未提速。没有以去掉拷贝等同于实时达标。
接口、测试及显式 TUI 命令见 [RKNN 输入说明](../tools/nn/rknn-ordinary.md#optional-resident-gles--rknn-input)。

后续新增可选两帧预取 `PSK_DMA_AI_LOOKAHEAD=2`，使 N+2 准备与当前帧 CPU
补偿重叠，仍使用三槽输入池。搭配 GPU 输入和可选 `PSK_CPST_BIG_CPU=1`，
最终两轮完整导出平均 **10.672 秒**，同轮原配置平均 10.911 秒，减少约
2.2%；TUI 为 **10.908 秒**，hash 不变，仍未实时。CPU 偏好只在原允许范围
内选择系统报告能力最高的核并在计算结束后恢复，不改频率或其他线程。
默认仍为单帧预取，CPU 偏好默认关闭；普通输入搭配两帧预取曾更慢，不能泛化为通用优化。
排空、公告身份、第二帧准备错误、失败/reset/析构和重放均已验证，详见
[最新性能记录](rock5b-performance-handoff.md#两帧预取与补偿计算重叠2026-09-10-续做)。

可选 `PSK_MPP_RGBA_INPUT=1` 让 GLES RGBA DMA 输出直接进入 MPP，
省去输出 RGA 和三块 NV12 缓冲。三轮完整导出平均 **10.545 秒**，同轮原
编码输入平均 10.682 秒；TUI **10.734 秒**，仍未实时。MPP 与 RGA 的色彩
转换舍入不同，完整成片对比 PSNR 46.82 dB、hash 不同，默认继续用 NV12。
输入契约、显式 TUI 命令及验证方式见 [MPP RGBA 说明](linux-mpp.md#可选-rgba-dma-编码输入2026-09-10)。

### 可选自适应旋转网格

可选 `PSK_DMA_ROTATION_GRID=16` 在直接 mesh 投影中使用 GPU UV 插值，
未通过局部误差检查的区域回退到逐像素计算。默认 0，允许 8/16/32；
非零要求 DMA、直接 mesh 和 `GL_OES_texture_float_linear`，缺失会明确报错。
保持原 3840×1920、50 fps、455 帧和 seam 960，最终三轮平均 **10.078 秒**，
同轮逐像素投影平均 10.578 秒，减少约 **4.7%**；TUI **10.222 秒**，仍未实时。
这项近似会改变像素，完整样片相对逐像素投影 PSNR 为 **47.02 dB**；
不是原版 1:1，也没有证明所有像素的误差上限，因此保持默认关闭。
命令、适用条件和验证范围见 [旋转网格记录](rock5b-performance-handoff.md#可选自适应旋转网格2026-09-10-续做)。
测速输出通过基准工具自动清理，本轮共删除约 703 MB 视频，保留小体积证据。

### 可选独立 NN 推理线程

`PSK_DMA_SPLIT_ESTIMATION=1` 让下一帧 NN 推理与当前帧后处理重叠，
时域和接缝状态仍逐帧串行。默认关闭，要求普通 source AI、resident GLES
和 DMA。上述 RKNN/GPU 输入、两帧预取及旋转网格 16 配置，四轮完整导出
平均 **9.934 秒**，同轮原调度 **10.065 秒**，减少约 **1.3%**；TUI 为
**10.082 秒**，完整 hash 不变，仍未实时。MNN CPU 也通过完整 455 帧
调度前后 hash 对照，但没有确认整片提速。完整命令、资源生命周期和
测量范围见 [NN 调度记录](rock5b-performance-handoff.md#可选-nn-推理与后处理重叠2026-09-10-续做)。

### 默认复用 SDK 固定 mask

DMA 路径默认跳过 SDK 私有固定 mask 的重复字节比较；公共可变 mask 的
修改检测保留，身份按初始化生命周期失效。最新完整组合四轮平均
**9.401 秒**，同轮关闭该项为 **9.944 秒**，减少约 **5.5%**；TUI
**9.573 秒**，成片 hash 不变。现有命令自动使用，`PSK_DMA_FIXED_MASKS=0`
可恢复原路径。该阶段是仅视频；仍是 9.1 秒素材，实时、Main10 与原版 1:1 尚未验收。
18 组资源复用/失效测试和真实 MPP 生命周期通过，MNN 完整成片 hash 也
保持一致；详见 [固定 mask 记录](rock5b-performance-handoff.md#sdk-固定-mask-默认复用2026-09-10-续做)。

### Linux 默认保留 AAC 音轨

Linux CLI 和 TUI 已直接将兼容的 AAC-LC 音轨封装进最终 MP4，不增加音频
转码或中间视频。原样保留负时间戳与 AAC priming，首视频帧前的缓存有数量
和字节上限。`--no-audio` 可恢复原仅视频导出。

9.1 秒 OQ102 素材的全部 427 个音频包、时间戳及解码 PCM 与原始音轨一致，
视频的压缩包和时间戳摘要与仅视频基线一致；整片解码通过。截取 1/50 帧、
串行 DMA 与 MNN 路径也通过音频对比。接口、AAC 配置范围、按包裁切的尾部
时长说明及复现验证命令见 [音频适配说明](linux-full-port.md#aac-音轨直接保留)。

### 历史基线：GPU 图像常驻与 DMA 分配复用

完整 TUI 导出 `/home/flange/test-ai-allocation-full.mp4`：**18.030 秒**，
3840×1920、50 fps、455 帧、9.1 秒、HEVC Main 8-bit、仅视频轨。
GPU 图像常驻阶段为 18.718 秒；进一步融合 edge 统计、复用 DMA allocation
后为 18.030 秒。相对本轮开始的 20.663 秒共减少约 12.7%，实时系数 0.505，
仍未达到实时。按这份短素材折算，1 分钟视频约需 1 分 59 秒；没有用 60 秒
素材实际测量。日志 `/home/flange/test-ai-allocation-full.mp4.hqqgigob.log`。
拼接累计 17.734 秒、解码 1.709 秒、输出 RGA 3.751 秒、编码 6.953 秒；
这些阶段并行，不能相加当作导出总耗时。

```text
OSV → MPP NV15 DMA-BUF → EGL / GLES PanoRect 纹理
    → GPU prepare → 小图 / RKNN / CPU 时域光流
    → GPU 阈值扫描 / warp / 补偿准备 → 小图统计 / CPU 补偿参数
    → GPU blend 接缝纹理 → Cylinder / 全局旋转 → RGBA8 DMA-BUF
    → RGA NV12 DMA-BUF → MPP HEVC Main 8-bit → MP4
```

- PanoRect、warp 与最终 seam 不再经 CPU 图像读回或上传。同一 GLES
  session 使用三组 Pano 纹理槽和两个 seam 槽；shared lease 保活 current/next，
  池满拒绝覆盖，reset 使旧句柄失效，句柄析构不调用 GL。
- DMA 缓存分离 allocation 与 frame 引用。EGL image 通过 dup fd 保留底层
  allocation，匹配内核文件身份及完整布局；正在执行的 GPU 任务单独保留帧
  lease，到完成同步后才释放，MPP 因而能复用帧缓冲。每角色最多 24 个
  allocation 槽，与解码器原有 24-buffer 上限对应；pending 帧 lease 最多 8 个，
  超限前先同步。50 帧中每眼 import 从 50→10，hit=90、evict=0，pending peak=5。
  公共 lookahead 仍核对原 frame owner；不同 fd 指向同一 allocation 的输出别名会拒绝。
- NN worker 只接收拥有独立存储的小尺寸准备图，模型和时域历史继续串行推进；
  补偿仍逐帧执行。GPU alpha 阈值扫描与 warp 后边界扫描分别保留原判定。
- 455 帧实际累计 `pano_readbacks=0 seam_uploads=0 explicit_image_readbacks=0`。
  计数来自执行入口，旧路径生命周期测试也验证能记录非零传输。NN 张量、
  统计小图、列边界和参数仍有传输，因此不是整个算法完全零拷贝。
- 合成 DMA 图像测试的 prepare、接缝和最终投影与旧路径最大码差为零；
  覆盖双帧保活、池耗尽/恢复、跨 session、reset/stale 和真实 MPP lookahead。
  GPU、重采样及旧常驻补偿回归通过。
- 完整输出与 20.663 秒版本 SHA-256 相同：
  `709ef92ed0fb0f13b87cb70f317f88e550c416e75dfe6a8344e9f44a20563619`。
  这只验证本次数据通路优化未改变该样片，不代表原版 1:1 精度验收。

原 TUI 命令无需变化。`PSK_GLES_RESIDENT_IMAGES=0` 可恢复上一版的
中间 CPU 图像路径做对照；`PSK_GLES_RESIDENT_OVERLAP=0` 也会关闭新句柄路线。
DMA allocation 复用也默认启用，`PSK_DMA_ALLOCATION_CACHE=0` 恢复原有
三个 frame-owner 缓存槽。上述 GPU 开关在初始化时固定，启动日志记录实际路径。
异步引用、CPU 改写同 allocation、dup fd/同数字 fd 重用、29 轮小图压力和
部分导入失败测试通过，压力下 pending peak=8；真实 MPP/RKNN lifecycle 通过。


融合 edge 统计还取消了一张中间 mask 图及两次额外采集调度，保留每列
逐行累积顺序。板端 1,920 组采集、16 帧结果/历史及 14 项错误输入检查通过；
合成 1920×146 的中位时间从约 5.88→4.30 ms（有效区）、3.48→2.50 ms（边界区）。
真实 50 帧 A/B 为 2.358→2.338 秒，文件 hash 相同，整体收益很小；不能把
组件降幅当作全片降幅。`PSK_FUSED_EDGE_STATISTICS=0` 可恢复旧采集路径。

### 可选 GPU 边缘统计

`PSK_GLES_EDGE_STATISTICS=1` 直接在常驻统计纹理上计算边缘补偿输入，默认关闭。
沿用原列内 FP16 累积顺序和精确范围表；保留 ordinary CPU 分析和 edge solver。
表与 SSBO 有界复用，结果独立持有，原图/warp 不增加 CPU 往返。AFBC、直接
mesh、异步 GPU、FP16 配置的完整 455 帧交错测量均值从 12.282 降至
11.890 秒，文件 SHA-256 相同；仍未达到 9.1 秒素材实时导出的目标。
完整用例、开关组合和清理记录见 `rock5b-performance-handoff.md` 文末。

### 可选 GPU 普通补偿统计

`PSK_GLES_ORDINARY_STATISTICS=1` 将 ordinary histogram/color 采集接入常驻
blur 纹理，默认关闭。与 `PSK_GLES_EDGE_STATISTICS=1` 同时启用时，省去两张
CPU 统计小图；只传回边界、紧凑直方图与两种颜色候选，CPU 保留原来的
边界、灰度、候选选择、solver 和时域历史。单独启用任意一项仍保留所需小图。

完整 455 帧 AFBC / async / direct mesh / FP16 / seam960 的交错均值从仅
GPU edge 的 11.913 秒降至 11.289 秒（约 5.2%），成片 hash 相同，仍未实时。
168 组算法对照、常驻路径 24 组尺寸/阈值、8 帧连续历史、128 个错误输入、
4 种开关组合、RKNN 回调和实际 MPP 生命周期验证通过；不代表原版 1:1 验收。
驱动首次使用时逐位验证全部 UNORM8 float 值，不满足时明确返回 unsupported。

两项 GPU 统计均完成后，剩余 CPU 补偿现在在调用线程顺序执行，省去短任务的
线程交接；缺少任意一项预计算统计时继续并行采集。相同完整配置的两轮交错
测量均值从 11.265 降至 **10.969 秒**（约 2.6%），最终 CLI 为 10.974 秒、
TUI 为 11.120 秒，成片 hash 均未改变。9.1 秒素材仍未实时，测试视频验证后
自动删除；没有新增调度环境变量或修改系统 CPU 绑定。

```sh
PSK_DMA_DIRECT_MESH=1 PSK_GLES_EDGE_STATISTICS=1 PSK_GLES_ORDINARY_STATISTICS=1 \
python3 examples/stitch-tui/stitch.py /home/flange/test.OSV output.mp4 \
  --dma-buf --dma-input afbc --async-gpu \
  --rknn-model build/ordinary-fp16.rknn --seam-width 960
```

公共 `prepareAiOverlap` 增加 `GpuAiStatisticsRequest` 重载。旧的尺寸/edge 阈值
调用仍返回小图；新请求只有在 `retain_images=false` 且两个采集结果都存在时
才省略图像。两个预计算结果均为独立 CPU 数据，不带 GPU 句柄；分析仅在
两个结果齐全且元数据匹配时接受空 image views。默认调度和 prepare-next
回调都在最终 blend 成功后才推进历史。

### 可选实验：补偿分析期间准备下一帧

GPU overlap 拆为 `prepareAiOverlap` 和 `blendAiOverlap`。两组独立 warp
槽位通过 lease 保留当前图像；CPU worker 持有统计小图和补偿历史副本，
调用线程可以用同一 GLES session 准备下一帧。回调返回失败或抛出异常时
先等待 worker，只有最终 blend 成功才提交补偿历史。

`PSK_COMPENSATION_LOOKAHEAD=1` 开启该调度，**默认关闭**。本轮 50 帧
对照为 2.338 秒（开启）和 2.290 秒（默认）；455 帧完整导出为 19.576 秒
和 17.963 秒，均输出相同 SHA-256，三个图像传输计数仍为零。完整日志为
`/home/flange/test-ai-compensation-full.mp4.q0u93ocz.log` 和
`/home/flange/test-ai-compensation-control-full.mp4.pueoo1kk.log`。
没有获得导出加速，因此继续使用默认调度。50 帧 profile 排除前两帧后，
补偿等待约 0.185 ms，但当前 NN 等待从 0.006 增至 7.957 ms，
说明提前隐藏补偿并未缩短当前流水线。

板端合成测试覆盖 split/synchronous 两帧像素及补偿一致性、双眼 lease、
池耗尽、跨 session/reset 和错误参数。实际 RKNN 回调测试覆盖同 session
准备、错误返回、异常、历史不提交及 reset 后重放；真实 MPP lookahead
测试也在开启实验调度时通过。可复现回调测试：

```sh
build/linux/pano_test_gles_resident_images --callback-only \
  --rknn-model build/ordinary-fp16.rknn
```

### 可选实验：GPU alpha 按列分段扫描

`PSK_GLES_PARALLEL_ALPHA=1` 将每列串行扫描改为 8×8 工作组分段扫描，
通过 shared memory 归并整数行号；保留 warp 的 0.5 和 overlap 的 0.99
判定、行方向和后续浮点公式。该开关在 session 创建时固定，**默认关闭**。

50 帧开启/关闭分别为 2.320/2.311 秒；完整 455 帧开启时为 18.077 秒，
与本轮默认调度 17.963 秒没有可确认的提升，输出 SHA-256 仍相同。
完整日志 `/home/flange/test-ai-alpha-parallel-full.mp4.sr5909k1.log`。
实际 GPU 的 42 组合成测试通过，覆盖 7 种尺寸、全空/全满、alpha
127/128 和 252/253、断续洞、尾部线程及 CPU 阈值/边界交叉对照。
原有 resident images/overlap 回归也通过。专项命令：

```sh
build/linux/pano_test_gles_resident_images --alpha-only
```

本轮进度及后续候选见 [性能续做记录](rock5b-performance-handoff.md)。

### 历史实测：跨帧推理、DMA 缓存与 CPU 光流后处理

最终 TUI 导出 `/home/flange/test-ai-dma-lookahead-final.mp4`：**20.663 秒**，
3840×1920、50 fps、455 帧、9.1 秒、HEVC Main 8-bit、仅视频轨。
相对上一轮 27.644 秒减少约 25.3%，实时系数 0.440；仍未达到实时目标。
按这份短素材折算，1 分钟视频约需 2 分 16 秒，不能当作 60 秒素材实测。
日志 `/home/flange/test-ai-dma-lookahead-final.mp4.xijgt4dd.log`。
拼接累计 20.356 秒，解码 1.160 秒、输出 RGA 3.906 秒、编码 6.845 秒；
这些阶段并行，不能相加当作总耗时。

最终 35,390,000 字节文件与上一轮已通过 FFprobe 实际数帧、FFmpeg 整片
解码的 `test-ai-resident-full.mp4` **逐字节相同**，SHA-256 为
`709ef92ed0fb0f13b87cb70f317f88e550c416e75dfe6a8344e9f44a20563619`。
这证明本次调度与缓存修改未改变这份素材的输出，不扩大为原版 1:1 精度结论。

- DMA 主线程保留 current＋next 输入，N+1 的准备和串行 NPU 推理与 N 渲染重叠。
  主 GLES 上下文留在调用线程；模型/时域状态与补偿状态分开推进。最终帧传空 next。
  SDK 复制输入描述符并持有 lease，消费时检查帧索引、所有布局字段和 ownership。
- 每个输入角色仍只保留三个 EGL 导入槽，改为 LRU。50 帧中每只眼的导入从
  97 次降为 50 次，避免预取 N+1 时淘汰还要渲染的 N，也不扩大 MPP 缓冲占用。
- 480×48 光流后处理使用已有 CPU 两遍 FMA＋环边滤波，减少 GPU 队列争用。
  板上合成中位耗时 0.595 ms，GLES 为 1.175 ms，输出 hash 相同；
  12 项 finish、96 项 temporal 检查通过。组件耗时不等于全片收益。
- DMA 全景旋转由 GPU 一次生成每行/列的 sin/cos 小表，保留后续旋转和采样。
  150 帧 A/B 为 7.183→7.111 秒，收益较小；输出尺寸或纹理存储变化会使缓存失效。
- 新的真实 MPP/RKNN 生命周期测试覆盖三帧推进、announcement 快照、错帧、
  描述符变化、同 fd/指针但不同 owner、未消费 pending 的 reset/析构与重初始化。
  GPU 回归、DMA identity/worker 单测、macOS 构建与九项 TUI 检查通过。

原 TUI 命令仍可使用，DMA 并行模式默认启用跨帧估计；`--no-ai-lookahead`
只关闭该重叠，`--serial` 关闭外部流水线。诊断旧路线可设置
`PSK_AI_FINISH_GLES=1`、`PSK_DMA_CACHE_FRONT=1`、`PSK_DMA_GLOBAL_TRIG=0`。
同版本 50 帧输入路径比较：直接 NV15 2.628 秒、RGA NV12 2.701 秒、
RGA RGBA 2.973 秒，继续使用 NV15。原始鱼眼和最终全景的 CPU 像素拷贝为零；
该版 PanoRect/AI 小图、统计和接缝仍有 GPU/CPU 传输；后续优化见本页顶部。

### 当前实测：GPU 常驻接缝与几何预取

完整成片 `/home/flange/test-ai-resident-full.mp4`，仍为 3840×1920、50 fps、
455 帧、9.1 秒、HEVC Main 8-bit、仅视频轨，35,390,000 字节。
FFprobe 实际读取到 455 帧，FFmpeg `-xerror` 全片解码与 2 秒位置预览通过。
导出耗时 **27.644 秒**，
上一版为 30.736 秒，减少约 10.1%；实时系数 0.329，仍未达到实时。
按此短素材折算，1 分钟视频约 3 分 2 秒，未将该估算当作 60 秒素材实测。
日志 `/home/flange/test-ai-resident-full.mp4.00roz0af.log`。

- 变形双眼、边界扫描、补偿准备与混合连续在同一 GLES 上下文运行。
  CPU 只读取统计图、列边界和最终接缝；补偿历史在最终 GPU 输出成功后提交。
- RKNN 直接输出 FP16，省去 FP32 中间输出；5 组合成输入的 460800 个
  half 值与旧输出逐位相同。该优化独立节省约 0.38 ms/次。
- 时域滤波用 UNORM 查表和受 FPCR 检查的硬件 half，板端合成耗时
  1.15→0.245 ms/帧。96 项 temporal、12 项 finish 原有检查通过。
- 下一帧几何只持有元数据、网格与矩阵，最多一个任务。输出顺序、失败/reset
  与析构均等待相关任务完成。同步与预取模式的 50 帧 framemd5 一致。

原 TUI 命令继续可用。诊断时可分别设置 `PSK_GLES_RESIDENT_OVERLAP=0`
或 `PSK_GEOMETRY_PREFETCH=0`；启动日志会记录实际启用项。
内部 GPU 混合在合成连续帧中与完整 CPU 补偿结果最多相差 1 个码值，
仍不能宣称原版精度验收。GPU、resampling、缓存、常驻链及 TUI 检查通过。

本节是跨帧 NN 管线接入前的基线；最新实现与测速见本页顶部。

### 当前实测：MPP NV15 直连 GLES，输出使用 RGA（2026-09-09）

```text
OSV → MPP NV15 DMA-BUF → EGL external texture → GLES PanoRect
    → ordinary RKNN FP16 / CPU 补偿 / rolling mesh / D/E
    → GLES Cylinder + 全局旋转 → RGBA8 DMA-BUF
    → RGA NV12 DMA-BUF → MPP HEVC Main 8-bit → MP4
```

原始鱼眼和最终全景不经过 CPU 像素拷贝；AI 重叠区和 NN 主机张量仍有
GPU/CPU/NPU 传输，不能称为整个算法完全零拷贝。输入不再生成两张
3840×3840 RGBA 中间图，MPP lease 保持到 GLES 完成。两眼 NV15 使用真实
4864 字节 pitch 和按 padded storage height 计算的 UV 偏移。

完整 TUI 导出 `/home/flange/test-ai-zero-copy.mp4`：**455 帧、9.1 秒素材
耗时 30.736 秒**，3840×1920、50 fps、HEVC Main 8-bit、仅视频轨，
35,389,448 字节。相对上一版 64.845 秒耗时减少 52.6%，约 2.1 倍吞吐。
当前实时系数为 0.296，按本次短素材折算，1 分钟素材约需 3 分 23 秒；
这不是实际 60 秒素材的测量，仍未达到实时目标。日志：
`/home/flange/test-ai-zero-copy.mp4.m4ulvfz5.log`。
FFprobe 实际读取 455 帧，FFmpeg `-xerror` 全片解码通过；2 秒位置的
预览确认 NV15 采样没有步长或色彩损坏。GPU 缓存回归覆盖原地修改、
双眼独立更新、同面积尺寸变化和重复调用，板上全部通过。

```sh
cd ~/PanoStitchKit
python3 examples/stitch-tui/stitch.py ~/test.OSV ~/panorama-ai.mp4 \
  --dma-buf --dma-input nv15 --rknn-model build/ordinary-fp16.rknn --seam-width 960
```

`--dma-input nv12` 保留 RGA NV15→NV12 备用输入路径；`rgba` 保留旧兼容
路径，省略该选项时仍默认 `rgba`。明确选择的路径不支持时返回错误。
最终输出保持原帧率、全帧和 3840×1920，内部 seam width 960 是显式取舍。
最新 50 帧热阶段约为几何 4.75 ms、PanoRect 5.92 ms、AI/补偿/接缝
37.38 ms、Cylinder/全局旋转 13.34 ms；接缝链和 GPU 阶段仍需继续优化。
流水线分项耗时有重叠，不可相加当作导出总时间。

### RKNN 与内存访问优化（2026-09-09）

已接入可选 `--rknn-model`，使用板上资源转换出的完整普通 FP16 图。
运行库通过三核 RKNPU 执行主要算子；4 个 Resize 在 CPU 上合计约
0.053 ms。合成 NN 热推理 12.797 ms，包含输入/输出传输，不能当作
全片速度。模型生成与输入布局见 [RKNN 说明](../tools/nn/rknn-ordinary.md)。

SDK 构建增加以下绝对路径参数，运行库保留在项目内：

```sh
cmake -S . -B build/linux \
  -DPANOSTITCHKIT_RKNN_INCLUDE_DIR="$PWD/build/rknn-runtime" \
  -DPANOSTITCHKIT_RKNN_LIBRARY="$PWD/build/rknn-runtime/librknnrt.so"
cmake --build build/linux --target pano_stitch_linux -j6
```

同时部署了 GPU 常驻预处理级联、补偿统计按列分块、ARM 原生 half
转换、普通/边缘统计并行和持久行线程池。GPU 级联只读回需要的结果，
补偿不再读回未使用的裁剪图。线程池在板上合成调度基准中由每次
275.6 µs 降至 26.3 µs；这也不是全片倍速。

同一素材前 50 帧、3840×1920/50 fps、seam width 960 的完整导出：

| 路径 | 含初始化耗时 |
| --- | ---: |
| MNN 静态卷积＋GPU 级联 | 6.335 秒 |
| RKNN＋统计优化＋持久线程池，RGA RGBA 输入 | 4.545 秒 |
| RKNN 直接图像打包＋更多统计优化＋静态 mask 缓存，MPP NV15 直连 | 3.672 秒 |
| 相同优化，RGA NV12 输入 | 3.735 秒 |

其中 RKNN RGBA 路线的 50 帧实际读取与全片解码通过，文件
`/home/flange/test-ai-rknn-rgba50.mp4`，日志 `build/rknn-rgba50.log`。
这是 1 秒素材的短测量，尚未达到实时；后续完整样片测量应优先于该短测。
输出仍为 HEVC Main 8-bit、仅视频轨，未完成原版精度验收。

MNN 备用模型还可通过 `tools/nn/optimize_mnn_fusions.cpp` 将 77 个卷积
的常量权重嵌入算子并融合 49 个安全 ReLU；CPU4 热推理由 42.415 ms
降至 35.165 ms。静态内核改变部分浮点结果，保留旧模型作对照。

2026-09-09：完整普通 AI 接缝、补偿、rolling mesh、D/E 增稳与 MP4
导出已在 Rock 5B 跑通。新入口是 `tools/pano_stitch_linux.cpp`，可与
`examples/stitch-tui/stitch.py` 共用进度协议。精度研究不再作为启用门槛。

较早验证的 RGBA 兼容链路：

```text
OSV → MPP NV15 DMA-BUF → RGA RGBA8 → GLES PanoRect / AI / Cylinder / D/E
    → RGBA8 DMA-BUF → RGA NV12 → MPP HEVC Main 8-bit → MP4
```

MPP 解码帧通过引用计数保留原始缓冲，不再进行 CPU NV15→P010 展开。
RGA 接收 NV15 的真实字节步长（该素材为 4864），并显式使用 BT.709
limited 色彩转换。GLES 通过 EGLImage 导入共享 RGBA 缓冲，Cylinder
保留在 GPU，最终结果直接写进供 RGA/MPP 使用的 DMA-BUF。RGA 同步调用、
GLES `glFinish` 和同步 MPP 编码保证缓冲重用前工作完成。

DMA-BUF 入口默认使用三个固定缓冲槽：解码及输入 RGA、顺序 AI/GLES/EIS、
输出 RGA 及编码三个阶段并行。只有设备完成消费后才归还槽位；队列有界，
失败时取消所有等待并汇合线程。EGLImage 按槽缓存，避免循环导入。CLI
`--serial` 保留同参数串行对照。队列的顺序、EOF 和取消唤醒测试通过。

**原始鱼眼和最终全景无 CPU 像素拷贝；AI 重叠区仍有 GPU/CPU 交换，
还不是整条算法零拷贝。** 当前输出是 HEVC Main 8-bit、仅视频轨，
不作为 Main10、音频保留或 1:1 精度验收。尚未达到实时导出。

```sh
cd ~/PanoStitchKit
python3 examples/stitch-tui/stitch.py ~/test.OSV ~/panorama-ai.mp4 \
  --dma-buf --nn-native-float
```

不带 `--frames` 会导出完整视频。`--seam-width 960/1920/3840/7680`
是显式速度/接缝细节取舍，只改变内部 AI 重叠区，成片仍默认
3840×1920、原帧率且逐帧处理。默认保留源重叠区宽度。

首轮验证：3 帧 DMA-BUF 导出为 3840×1920、50 fps、0.06 秒，FFprobe
帧数为 3，FFmpeg 解码与首帧查看成功。热运行 Cylinder+D/E 约 29–45 ms；
旧 CPU 图像边界的首次测量约 905 ms（包含传输与首次运行开销，非严格吞吐比）。
整图 GLES 整数 NN 约 1.7 s，原生浮点约 1.0 s；完整 MNN CPU 图的独立
自生输入基准约 58 ms。MNN C++ 已集成，12 帧完整导出约 2.499 秒，
含初始化；热运行 NN 约 54 ms。该轮使用 `--seam-width 960`。
同机 MNN Vulkan 实测约 554 ms/帧，暂用更快的 CPU ARM82 后端。

完整串行 TUI 导出：455 帧、9.1 秒素材耗时 **82.736 秒**，视频为
3840×1920 HEVC Main、50 fps，FFprobe 读取到 455 帧，FFmpeg 全片解码无错误。
日志分项为解码 1.015 s、RGA 转换 10.689 s、拼接 64.226 s、编码 6.505 s。
并行版 50 帧耗时 7.872 s，处理阶段约 6.46 fps；对应前 50 帧的
FFmpeg framemd5 与串行完整版相同，三缓冲没有改变帧顺序或画面。
这是 1 秒短片测量，不作为 60 秒实时吞吐验收。

MNN 完整入口（板上已转换 `build/ordinary-packed.mnn`）：

```sh
python3 examples/stitch-tui/stitch.py ~/test.OSV ~/panorama-ai-mnn.mp4 \
  --dma-buf --mnn-model build/ordinary-packed.mnn --seam-width 960
```

如需重建，`tools/nn/export_ordinary_mnn.py MODEL_DIR OUTPUT.mnn` 在本机
用已有资源构建整图；运行时只依赖 C++ MNN，不调用 Python。MNN 来源
为官方 `alibaba/MNN` 标签 `3.6.1`，提交
`d407447ed56c4121a11ccbd266dc184ca1ead0c2`，CPU 使用 ARM82 FP16。
SDK 构建需设置 `PANOSTITCHKIT_MNN_INCLUDE_DIR` 和
`PANOSTITCHKIT_MNN_LIBRARY`，本次分别指向 `build/MNN-source/include`
及 `build/MNN-runtime/libMNN.so` 的绝对路径。

保持 NC4HW4 卷积布局的 `build/ordinary-packed.mnn` 在同机独立 C++ 基准
中由 50.98 ms 降到 42.34 ms/次，Raster 从 10.69 ms 降到 1.13 ms。
仅替换原生插值未明显提速（50.85 ms）。CPU 2/4/8 线程比较为
69.73/50.98/78.22 ms，因此保留 4 线程；这些是推理时间而非导出时间。

该可选布局模型由以下命令在板上生成，原模型仍保留：

```sh
c++ -O3 -std=c++17 tools/nn/optimize_mnn_interpolation.cpp \
  -Ibuild/MNN-source/include -Lbuild/MNN-runtime -Lbuild/MNN-runtime/express \
  -Wl,-rpath,"$PWD/build/MNN-runtime" -Wl,-rpath,"$PWD/build/MNN-runtime/express" \
  -lMNN_Express -lMNN -o build/optimize_mnn_interpolation
build/nn-port-venv/bin/python tools/nn/export_ordinary_mnn.py \
  resources/dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc \
  build/ordinary-packed.mnn --native-interp-helper build/optimize_mnn_interpolation \
  --packed-convolutions
```

转换工具拒绝覆盖现有模型。使用该模型时显式传 `--mnn-model build/ordinary-packed.mnn`。

三缓冲加 NC4HW4 模型的完整 TUI 导出耗时 **64.845 秒**，同一 9.1 秒素材
仍为 3840×1920、50 fps、455 帧、HEVC Main 8-bit。FFprobe 实际读取
455 帧，文件 35,826,576 字节。相对串行 82.736 秒耗时减少约 21.6%，
稳定处理约 7.06 fps，**仍未达到 50 fps 实时导出目标**。
各阶段计时会重叠，不能相加作为流水线总耗时。
成片 `/home/flange/test-ai-mpp-rga-pipeline.mp4`，日志
`/home/flange/test-ai-mpp-rga-pipeline.mp4.jcmc9u6r.log`。

RGA 开发头文件来自官方 `airockchip/librga`，运行库复用板上
`librga.so.2.1.0`。构建时设置
`PANOSTITCHKIT_RGA_INCLUDE_DIR=build/librga-source/include` 的绝对路径。
模型转换只在板上复用已有资源，不上传参考张量或私有运行库。

以下为较早的部署和精度研究记录。

## 目标设备

- 主机：`flange@192.168.10.65`，部署目录 `/home/flange/PanoStitchKit`。
- Ubuntu 24.04.4 LTS，aarch64，内核 `6.1.115-g847bc9cd7ecd`，16 GB 内存。
- GPU 驱动为 panthor；EGL 实测 `Mali-G610 (Panfrost)`、OpenGL ES 3.1、Mesa 25.2.8。
- `/dev/mpp_service`、`/dev/rga` 和 RKNPU 节点存在；系统 FFmpeg 没有 rkmpp 编解码器。

2026-09-09 更新：已部署并重建 AArch64 NEON Main10→P010 解包、MPP
解码诊断及基础 MPP/GLES 桥接程序。解包内核约 2.75×，实际 455 对帧
解码单次对照 28.4843 秒→26.7572 秒；前三帧双目哈希一致，测试和
桥接单帧验证通过。完整 AI/EIS 与实时导出仍未验收，详情见
[Linux MPP 记录](linux-mpp.md#2026-09-09aarch64-neon-main10-解包)。

同日继续部署有界 P010 帧缓冲池：455 对帧完整解码两次为 11.5591
秒、8.29504 秒（前一版 26.7572 秒），前三帧双目哈希和 PTS 一致。
解包/生命周期测试及基础 MPP→GLES 12 帧验证通过，首帧与优化前
逐字节一致。缓存最多两帧/解码器，不复用仍被外部持有的帧；
完整拼接与实时导出仍未验收，详见 [Linux MPP 记录](linux-mpp.md)。

同日已更新普通 AI GLES 成对整数卷积与 SDK 静态库：完整图两组
数学输入由约 2.04–2.06 秒降到 1.70–1.72 秒。31 个卷积几何用例、
公共 SDK 的 10 个原生哈希，以及两帧光流/接缝/重置重放检查均
通过。仍未达到实时推理或完整拼接验收，详见 [完整移植记录](linux-full-port.md)。
- 本次用户明确同意先部署基础版本，再继续完整移植；基础版不作为 1:1 算法交付。

## 已部署入口

```sh
ssh flange@192.168.10.65
cd ~/PanoStitchKit
python3 examples/stitch-basic/stitch.py ~/test.OSV ~/panorama.mp4
```

默认输出 3840×1920、原帧率、H.264 8-bit MP4；存在音轨时复制音频。
程序不会覆盖已有文件，需覆盖时显式加 `--overwrite`。
`--width 1920 --frames 10` 可以先做较小的短预览。
密码不写入脚本、仓库或文档。

## 实机验收（2026-09-08）

- 输入 `/home/flange/test.OSV`：OQ102，双路 3840×3840 Main10，50 fps，455 帧（9.1 秒）。
- 成片 `/home/flange/test-basic.mp4`：3840×1920 H.264 yuv420p，50 fps，455 帧，AAC 音轨，85,751,821 字节。
- FFprobe 核对帧包数、尺寸、帧率和音轨；FFmpeg 全片解码无错误；预览方向正常。
- 首次全片导出耗时 270.859 秒，同时存在编译和测试负载，且使用串行映射版本。
  后续已部署按行并行的映射版本，10 帧短片成功导出；尚未取得独占负载下完整性能数据。
  当前不能宣称达到“一分钟视频一分钟导出”。
- 基础 Python 测试 5 项通过；板上 SDK 基础测试和 EIS stabilizer 测试通过。
  本机串行与并行映射的两帧导出解码 MD5 一致。
- EIS rotation 严格黄金测试失败：case 6 / stage 5 / cell 0。未修改基准或放宽比较。

### 完整 EIS 的首个跨平台差异

独立探针关闭隐式浮点收缩与内建函数替换，比较 `atan2(28,-25)` 后的半角三角函数：

| 值 | macOS arm64 | Ubuntu aarch64 |
| --- | --- | --- |
| atan2 / norm | `0x1.265af738f47dbp+1` | `0x1.265af738f47dbp+1` |
| sin(norm/2) | `0x1.d34c73ab3ad15p-1` | `0x1.d34c73ab3ad14p-1` |
| cos(norm/2) | `0x1.a27446fcaf88dp-2` | `0x1.a27446fcaf88dp-2` |

该输入的正弦相差 1 ULP，矩阵首元素因此不同。完整移植需要对齐数学函数的舍入行为，
随后重新核验全部 EIS 黄金值；该探针不能证明这是所有差异的唯一原因。

## 完整移植剩余工作

以下内容可以在板上原生构建：标定解析、静态拼接，以及现有 GLES 渲染模块。
GPU 探针已用真实 Mali-G610 跑通小尺寸全局旋转和 Cylinder；这只能证明该阶段可运行，
不能证明完整 AI 管线、8K 吞吐或跨平台逐位一致性。

完整 ordinary AI / Main10 入口目前仍依赖 macOS：

1. Core ML 图执行和模型输入打包；Linux 构建仍使用明确返回 unsupported 的占位实现。
2. Metal/MPS 图像预处理、光流后处理、时序滤波、变形及补偿图像阶段。
3. 主链需接入现有 GLES 模块，补齐跨阶段数据传输和纹理复用。
4. VideoToolbox 需替换为 Linux 解码、编码和调度，MPP 需另行集成与验证。
5. 逐帧验证必须覆盖模型张量、光流、EIS 网格、接缝及最终图像；不能用“编译通过”替代。

原版基准仍为 DJI Studio 1.2.11 build 28782。基础预览的任何输出均不用于宣称完整链
1:1 一致，RKNN 量化或替换模型也不能无条件沿用 macOS 的验收结果。

完整算法阶段的后续移植与数值验收见 [Linux 完整算法移植](linux-full-port.md)。
# C++ ordinary NN 更新

时序运动检测和 EMA 的 C++ CPU 实现已部署；
`build/linux/panostitchkit_ai_temporal_portable_tests` 输出 `temporal_failures=0 checks=96`，
覆盖 48 个原版帧哈希与 reset 重放。后续 5×5 平滑/边缘阶段尚未移植，不能将本项
通过视作完整时序后处理、GPU 加速或全片拼接完成。

正式 Linux 预处理 API 现已连接 GLES，板上
`build/linux/panostitchkit_ai_resample_tests` 全部通过：32 个单次渲染、36 个级联输出、
24 个 alpha mask 原版哈希，级联边界与非法参数检查通过，无 DJI 私有库加载。
每线程复用 GPU 资源；各级仍有 CPU 读回/上传，尚未完成驻留 GPU 的性能优化。

最新 GLES 单次预处理已通过全部 32 个原版哈希（线性/Gaussian、RGBA/BGRA、四种
尺寸及双眼），日志 `build/ai-resample-fixed4-precise.log`。实现采用字节域定点采样和
显式 UNORM8 舍入，并用 `precise` 保留浮点余数。完整级联及正式 API 仍待验证接入。

GLES 预处理研究工具 `build/linux/pano_ai_resample_probe` 也已部署：32 个原版哈希
中 16 个匹配，整数比例缩小通过，两个非整数比例尺寸仍失败。候选保留在内部后端，
尚未替换正式预处理 API；日志 `build/ai-resample-gles.log`。

当前部署已包含独立 C++ ordinary 模型和 Linux 公共模型接口，替换普通模型的
Core ML unsupported stub。板上已有的锁定模型资源被直接校验、读取；无需 Python、
Core ML、MNN 或 DJI 私有运行库。`all` 参考策略可用，其余策略明确拒绝。

板上 `build/linux/pano_verify_ordinary_cpp` 已通过五组样例、十个原版最终哈希。
前三组耗时 7.50075、7.51981、7.45957 秒/输入对，距离实时导出仍很远。
百万定点乘积、half 舍入、SHA-256 和非法输入检查通过。完整拼接仍受预处理、
时序融合、warp/blend 等未完成的 Metal→GLES 移植限制。

### 2026-09-09：EIS 方向矩阵跨平台差异已修复

前文记录的 case 6 半角 sin 差异已用独立 C++ 数学实现解决，随后
case 11 的 atan2 差异也已对齐。两项实现均部署到本机 Rock 5B SDK，
不依赖 Apple 或 DJI 私有动态库。

实机 `panostitchkit_eis_rotation_tests` 与
`panostitchkit_eis_stabilizer_tests` 均通过；rotation 保留原有全部
2,016 个 double 黄金值与零符号检查。半角正弦 1,069,122 个数学样本、
atan2 2,010,304 个数学样本的结果哈希均与 macOS 系统函数一致。
这更新了前文“rotation 黄金测试失败”的阶段状态，不能据此认定完整
画面增稳或完整 AI 拼接已经验收。

2026-09-09 补偿统计更新：板端 SDK 已重建，公共
`collectDjiCompensationHistogram` 接入可移植 CPU 源码，替换此前
unsupported。24 组板端自生成数学输入通过公共 API，输出与独立
源码运行相同；取回本机与 Metal 比较的 5,970,416 字节全部一致。
本机另通过 90 组原生参考与 ASan/UBSan。仅源码部署，原生参考
数据留在本机。此项不代表完整补偿或 GLES warp 已完成，详见
[完整移植记录](linux-full-port.md)。

2026-09-09 颜色统计更新：已重建板端 SDK，公共
`collectDjiCompensationColorStatistics` 接到逐像素 half 累加的
CPU 源码。直方图→颜色统计的 24 组板端数学用例结果取回本机，
6,426,096 字节与 Metal 相同；本机另通过 216 组参考及 ASan/UBSan。
公共 API 与独立源码路径结果一致。完整 GLES warp、补偿准备及
渲染链仍未完成。

2026-09-09 MPS 滤波替代源码更新：SDK 已加入并重建内部
`blurMpsGaussian15Portable`，CPU 实现 sigma=1.5 的纵向→横向
合并采样与 half 中间量化。板端自生成 32 组数学图像的
6,621,824 字节取回后与本机系统 MPS 完全一致；本机 ASan/UBSan
通过。源码部署不包含参考数据。该组件尚待与裁剪缩放共同接入
补偿准备接口，不代表完整 GLES 准备/渲染已经完成。

2026-09-09 补偿准备更新：公共 `prepareDjiCompensationImages` 已
接入 ROI 裁剪/缩放→sigma=1.5 滤波的 CPU 源码链，板端 SDK 已
重建。36 组板端自生成随机图像的 35,749,056 字节取回后与本机
Metal/MPS 完全一致；本机 48 组完整原生参考、ASan/UBSan 及无效
几何检查通过。倒数模块复用板端已有实现，参考数据未上传。
边缘补偿及最终 warp/渲染仍需移植，完整导出未验收。

2026-09-09 边缘掩码更新：公共 `collectDjiEdgeCompensationMaskStatistics`
已接入 portable CPU 源码并在板端重建。48 组板端自生成数学图像
输出取回后与本机 Metal/MPS 的 49,108,352 字节完全一致。
本机 60 组原生参考及 ASan/UBSan 通过。部署包只包含源码。
边缘亮度统计和最终 GLES 渲染仍未完成，尚不能验收完整导出或实时性能。

2026-09-09 边缘亮度与分析更新：已部署并重建 portable CPU
`collectDjiEdgeCompensationLightStatistics` 和
`analyzeDjiEdgeCompensationImages`。板端公共亮度接口生成的
48 组数学结果（12,197,056 字节）取回后与本机 Metal 完全一致。
本机 144 组原版统计、32 帧图像分析序列和新源码 ASan/UBSan
通过；本次板端未执行完整分析序列原版对照。仅传输源码。
最终图像校正、GLES warp/混合及完整实时导出仍待完成。

2026-09-09 独立图像校正更新：公共 `correctDjiAiSeamImages`
已接入 CPU 源码并在板端重建。板端公共接口 54 组数学图像
输出下载后与本机 Metal 的 131,711,232 字节完全一致。
本机另外通过 48 帧原版参数/校正图像参考；ASan/UBSan 通过
54 组边界图像和无效输入检查。仅部署源码，未上传参考。
最终 GLES warp/混合及全素材导出仍待完成。

2026-09-09 接缝混合更新：`blendDjiAiSeamImages` 已接入 CPU
源码并部署重建。48 组板端自生成测试的 76,052,064 字节输出
下载后与本机 Metal 完全一致。本机另通过 24 组原版图像参考、
48 组 ASan/UBSan 和非法输入检查。仅上传源码。带补偿融合接口、
最终 GLES warp/渲染以及完整实时导出仍待完成。

2026-09-09 融合补偿混合更新：`blendDjiAiCompensatedImages` 已
接入 CPU 源码并在板端重建。48 组自生成数学结果的 76,053,728
字节下载后与本机 Metal 全部一致。本机 64 组原版混合参考、
48 帧分析参数生成后的原版输出及数学探针 ASan/UBSan 通过。
只部署源码。最终 GLES warp/渲染及全素材实时导出仍待完成。

2026-09-09 GLES warp 坐标修正：三处 FMA 顺序已按本机原版图像
哈希门控的坐标诊断修正并部署。相同 UV/flow 下 1,530,688 个
源坐标分量全部一致。板端完整 warp 仍 22/48 图像匹配，差异
字节降到 14,436（此前 15,426），最大差仍 220。公共 warp
尚未启用，光栅 UV 及全链路导出仍待对齐。仅传输源码。
