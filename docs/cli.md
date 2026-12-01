# 命令行工具

## 1. pano-export

```
pano-export <输入.osv> <输出.mp4> --resources <DIR> [选项]
```

`pano-export` 把一个 OSV 文件导出为全景 MP4。启动时它会先打印后端报告和执行计划，说明每个 stage 由哪个 provider 在哪个资源域上执行，然后开始导出。

### 1.1 拼接模式

| 参数 | 模式 | 平台 |
| --- | --- | --- |
| （不加） | 传统光流 PISFlowAB，不调用模型，对应 DJI Studio 的"普通拼接" | 全部 |
| `--ai-flow` | 内部 AI 光流（PISFlowAi） | 全部 |
| `--high-precision` | 高精度：Backbone、NNFlow、Warp/Blend（macOS 走 Core ML；Linux x86_64 走 CUDA 上的同一份 MIL 模型） | macOS / Linux x86_64+NVIDIA |
| `--smart-stitch` | Studio 1.2.41 智能增强。双层光流分别对齐上下目，融合后补偿接缝及其两侧的色差 | macOS / Apple Silicon |

```sh
pano-export input.osv output.mp4 --resources resources/studio --smart-stitch
```

三个显式模式互斥。智能增强默认启用接缝颜色模型，`--no-color-adjust` 可单独关闭。工作台的“智能增强”使用相同的模型。SDK 调用方可使用 `pano_recipe_studio::phase3::Phase3Stitcher`，切换片段或跳帧时调用 `reset()`。

**与 1.2.41 的对照范围**　在 M4 上，将同一对 BGRA8 重叠带分别交给本库和原版 Phase 3。使用 1920、3840、6000、7680 四种宽度，按 10∶1 的宽高比测试连续三帧，分别开启和关闭补偿。关闭时所有 RGB 值一致。开启时四种宽度合计有 3 个 RGB 值相差 1 级。另取真实 8K 双目 OSV 的三个连续帧，启用补偿后，53,084,160 个 RGB 值中有 8 个相差 1 级。在 1920×192 测试首帧，两张接缝外逐列 RGB 增益表与原版一致。仓库回归测试保留了原版接缝和增益表的采样值。整幅成片与 Studio 导出尚未做逐像素验证。


### 1.2 输入与资源

| 参数 | 说明 |
| --- | --- |
| `--resources DIR` | 算法数据根目录，必须提供 |
| `--rknn-model FILE` | RK3588 NPU 模型。AI 光流使用 NPU 时必须提供 |
| `--coreml-model DIR` | 覆盖 Core ML 模型包目录（macOS 与 Linux CUDA MIL 后端共用同一份 `.mlmodelc`），默认从 `--resources` 中解析 |

RK3588 上，如果用了 `--ai-flow` 却没有提供 `--rknn-model`，计划会选择 host 上的可移植模型，导出不会报错。所以要检查启动时的后端报告，确认推理 stage 实际落在 NPU 上。

桌面 NVIDIA 上，解码走 NVDEC、编码走 NVENC（HEVC Main10，CBR），拼接 kernel 目前落在
host 实现上；`--ai-flow --seam-width 960` 是已部署的性能配置。后端报告里的
`codec.nvdec` / `codec.nvenc` 说明硬件编解码是否可用。

### 1.3 输出与编码

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--output WxH` | macOS 7680×3840，RK3588 3840×1920 | 输出全景尺寸 |
| `--bitrate BPS` | 60000000 | 平均码率 |
| `--encoder-policy P` | `default` | macOS 支持 `default`、`speed`、`realtime` 和 `speed-realtime`。前两项在 PQ 转 10-bit Rec.709 时采用 Studio 的离线 HEVC 参数，后两项显式启用实时编码 |
| `--allow-software` | 关闭 | 允许使用软件编码器 |
| `--nv12` | 关闭 | 强制 8-bit NV12/Main 出口（诊断用；默认 Main10） |
| `--no-cuda` | 关闭 | 不探测 NVIDIA CUDA/NVDEC/NVENC 后端 |
| `--overwrite` | 关闭 | 覆盖已有的输出文件 |
| `--frames N` | 0（整段） | 只导出前 N 帧 |
| `--progress-every N` | — | 每 N 帧向 stderr 输出一次进度 |

### 色彩管理

默认导出保留源素材的原色、传递函数、YCbCr 矩阵和量化范围。工作台在「调色 → 色彩空间」选择输出，预览窗口以 SDR 显示 HDR 成片的映射效果。HLG 和 PQ 文件使用 10-bit HEVC。

| 参数 | 用途 |
| --- | --- |
| `--color-lut auto` | 根据 DJI 拍摄模式和视频色彩标签还原到 Rec.709。Osmo 360 和 Avata 360 分别使用各自的官方 D-Log M LUT |
| `--color-lut SPEC` | 可选 `none`、`dlog-m`、`dlog`、`dlog-mavic3`、`dlog2`、`hlg`、`pq` 或自定义 `.cube`。自定义 LUT 沿用输入信号描述 |
| `--output-color SPACE` | 可选 `source`、`rec709`、`hlg`、`pq1000`、`pq2000`、`pq4000`。可用 `pq` 选择 Studio 的默认 PQ 工程（4000 nit）。工程视图按信号和解码路径选择转换 |
| `--hdr-style STYLE` | SDR 素材进入 HDR 工程时可选 `bright`（明亮，默认）、`accurate`（准确）或 `professional`（专业）。明亮使用 Apple Silicon 的逐帧神经模型 |
| `--hdr-enhance` | Apple Silicon 上将 Rec.709 SDR 经 Studio 原版 Core ML 模型映射至 BT.2020/PQ。此模式自带输出空间 |
| `--grade EV,C,S,K` | 依次指定曝光、对比度、饱和度、色温。默认值为 `0,0,0,5200`。工作台在加入导出队列时保存四项设置 |

显式选择输出视图或 HDR 增强时，导出会先还原元数据已识别的 Log 素材。曝光等四项调整在输入恢复后、输出显示变换或神经 HDR 之前执行。工作台与 CLI 共用调色表。标准 D-Log 和 D-Log 2 读取 1.2.41 原版资源，在 64³ 工作纹理上采样。`dlog` 会根据机型选取 Mavic 3 系列或 Pocket 4 / Mavic 4 Pro 的标准 LUT。缺少机型信息时默认使用后者，可用 `dlog-mavic3` 强制选择 Mavic 3。Pocket 4P 的标准 D-Log 2 使用独立的 65³ 源 LUT。直接预览使用 `--preview-viewport` 并把输出路径设为 `-`。

Studio 在 macOS 上以不同解码路径处理 `hvc1` 与 `hev1` 的 HDR 素材。macOS 从 BT.2020/PQ 的 `hvc1` 导出 Rec.709 时，用 VideoToolbox 把解码后的 P010 转入 Rec.709 的 RGB 半精度工作空间，再从该空间生成 SDR 成片。单轨 `hvc1` 的标准 Log 导出通过 VideoToolbox 读入 RGB 半精度工作空间，10-bit Rec.709 成片使用同一路径编码回 P010。其他平台和 `hev1` 的 HDR 转 SDR 使用对应的标定 LUT。HDR 转 SDR 的 LUT 使用四面体插值以保留中性灰。PQ 工程写入与 Studio 成片一致的 MaxCLL 1600、MaxFALL 400。HLG 工程在支持的 FFmpeg 版本写入环境光描述；Apple 编码器产生 Dolby Vision 8.4 时，MP4 同时保留其配置记录与逐帧 RPU。项目 LUT 的标定和打包步骤见 `scripts/studio_color_charts.py`。

单轨导出的色彩回归使用 Studio 1.2.41（34717）的 SDR10 成片作为参考。在 macOS 的 `hvc1` 路径上，分别导出 24 色块和两组各 512 个色块的测试片，解码后比较色块中心的 10-bit Y、Cb、Cr。Pocket 系列 D-Log、Mavic 3 D-Log 和 Pocket 4P 标准 D-Log 2 的最大绝对误差为 1 个码值。

PQ 转 Rec.709 的整帧对照使用 Apple M4、1024×512、HEVC Main10 和相同导出帧数。在第一组 512 色块上，送入两边编码器的 P010 完全相同。原先首帧的最大差异出现在亮度坐标 (574, 318)。编码前两边均为 732，解码后本库为 733、Studio 为 723。只开启 VideoToolbox 的速度优先选项，首帧最大误差就从 10 降至 0。

工作台的「速度」与 CLI 默认策略在此路径均使用离线编码、速度优先和 B 帧。关键帧间隔取每秒帧数的整数部分，帧率由输入时间戳给出。原 24 色块中心的 PQ 转 Rec.709 最大误差为 0。两组各 512 色块在 80 Mbps 的等长导出中，完整 Y、Cb、Cr 平面逐帧一致。另用 24、30000/1001、30 fps 运动素材分别验证 52、64、76 帧，80 Mbps 下解码后逐帧一致，30 fps 的 12 Mbps 导出也得到相同结果。

```sh
pano-export input.OSV rec709.mp4 --resources resources/studio --output-color rec709
pano-export sdr.mp4 hdr.mp4 --resources resources/studio --hdr-enhance
```

### 1.4 画质与几何

| 参数 | 说明 |
| --- | --- |
| `--no-color-adjust` | 关闭逐列颜色补偿 |
| `--seam-width N` | AI 重叠带宽度（960、1920、3840、7680），只在 GLES 链上有效，RK3588 默认 960；值越小速度越快，接缝细节也越少，不影响输出尺寸 |
| `--fisheye-size N` | 只用于 GLES 普通链：解码后把每路鱼眼缩放到 N×N 再拼接 |

### 1.4.1 DirectReframe 取景直出（macOS Metal 零拷贝 / 主机参考）

开启 `--reframe`（或任意 `--reframe-*` 参数）后，流水线跳过全幅 8K 等距柱状图渲染，以目标取景像素反向投射射线直接采样鱼眼或接缝，并在导出前做全轨视锥可见性规划：

- **单镜头帧（`SingleEye`）**：整段跳过 `PanoRect`、光流、动态接缝、颜色补偿与 Blend；连续整段闭合 GOP 仅需单眼时自动跳过另一路的 `VideoToolbox` 硬件解码；
- **预热帧（`WarmupSeam`）**：仅推进光流与补偿时域历史，跳过高分辨像素写出；
- **跨接缝帧（`PartialSeam`）**：仅对视锥覆盖的局部经度列弧执行高分辨补偿校正与融合，并与 `VideoToolbox` 原生 P010 零拷贝直连。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--reframe` | 关闭 | 启用 DirectReframe 取景直出（默认输出 `1920×1080`，可用 `--output WxH` 指定如 `3840x2160`） |
| `--reframe-yaw DEG` | `0.0` | 静态视角偏航角（度）；`0°` 指向主目前镜头，`180°` 指向副目后镜头，`±90°` 跨接缝 |
| `--reframe-pitch DEG` | `0.0` | 静态视角俯仰角（度） |
| `--reframe-roll DEG` | `0.0` | 静态视角滚转角（度） |
| `--reframe-fov DEG` | `90.0` | 垂直视场角（度） |
| `--reframe-projection P` | `perspective` | 投影模型：`perspective`（透视）、`equidistant`（等距鱼眼）、`stereographic`（小行星） |
| `--reframe-keyframes SPEC` | 空 | 关键帧轨迹，格式 `"frame:yaw:pitch:roll:fov;..."`（按帧号递增，默认平滑插值） |
| `--no-gop-skip` | 关闭 | 禁用 GOP 级单目解码跳过（诊断对比用） |

Apple Silicon（如 M4）高精度 4K 10-bit HEVC 取景导出的推荐最快组合（全链路 `device=2 domain=metal` 零拷贝 + 三引擎并发，实测 2 分 26 秒 8K30p 素材 1 分 16 秒完结，约 57.7 fps）：

```bash
pano-export <输入.osv> <输出.mp4> \
  --resources <资源根目录> \
  --high-precision \
  --native-metal-post \
  --fuse-metal-post \
  --inference-prefetch \
  --encoder-policy speed \
  --output 3840x2160 \
  --reframe \
  --reframe-projection perspective \
  --reframe-keyframes "0:0:0:0:66;300:90:0:0:75;600:180:0:0:64" \
  --overwrite
```

> 注意：Apple Silicon 上不建议开启 `--flow-resample-gather`，会触发 ANE 编译器回退并显著降速。

### 1.5 执行路径控制

下列参数会改变 stage 的执行位置或提交方式，主要用于性能对比和问题定位，默认都关闭。表中写明了已知会改变输出数值的参数。

| 参数 | 作用 |
| --- | --- |
| `--host-only` | 整条链在主机域执行。结果与 GPU 路径有浮点差异 |
| `--deny-host-transfer` | 禁止经主机内存连接两个资源域，无法直接连接时计划编译失败 |
| `--serial` | 关闭有界解码流水线 |
| `--unbatched-metal` | 全局旋转与 P010 转换分开提交 |
| `--host-ordinary-stages` | 普通 AI 的各 stage 放在 host 执行 |
| `--cpu-ordinary-images` | 普通 NN 图像处理使用主机实现 |
| `--cpu-compensation` | 颜色补偿使用主机实现 |
| `--cpu-compensation-statistics` | 普通链的补偿统计扫描使用 CPU |
| `--cpu-preparation` | 高精度前处理使用主机实现 |
| `--cpu-model-io` | 高精度模型张量转换使用主机实现 |
| `--serial-model-preparation` | 等 NNFlow 完成后再打包下一批输入 |
| `--inference-prefetch` | 跨帧预取预处理与推理，需要同时开启高精度和解码流水线；在 Apple 平台上自动拆分为三引擎异步流水线（`pano-decode` 解码+PanoRect+成对 Prepare → `pano-prefetch` 纯 ANE 推理 → 主线程 GPU 后处理+编码），同时兼容 `--reframe` 单目跳过 |
| `--flow-compute <all\|gpu\|ane\|cpu>` | 高精度 NNFlow 使用的计算单元，默认 `all`。`gpu` 与 ANE 的结果不逐位一致 |
| `--native-metal-post` | 高精度 Warp/Blend 改用原生 Metal 实现。结果与默认路径不同 |
| `--fuse-metal-post` | 把颜色校正与 Blend 合并为单次 Metal 命令缓冲提交，需要 `--native-metal-post` 且开启颜色补偿 |
| `--flow-resample-gather` | 把 NNFlow 中的大批量相关采样改写为有界 gather（Apple Silicon 上会触发 ANE 回退，不推荐） |

### 1.6 诊断

| 参数或变量 | 说明 |
| --- | --- |
| `--no-global-rotation` | 跳过柱面渲染之后的全局旋转 |
| `--dump-inputs DIR` | 把第 0 帧每个 stage 的输入写成 PPM |
| `PANO_PROFILE=1` | 向 stderr 输出分层 TSV 计时。作用域包含子调用，各行不能直接相加 |

## 2. pano-inspect

```
pano-inspect <输入.osv>
```

`pano-inspect` 读取 OSV 的相机标定、IMU 和时序元数据并打印出来。它按以下顺序查找资源目录：

1. 环境变量 `PANOSTITCHKIT_RESOURCE_ROOT`（算法数据）和 `PANOSTITCHKIT_MODEL_ROOT`（Linux 模型）；
2. 可执行文件旁边的安装资源；
3. 构建时的源码资源目录。
