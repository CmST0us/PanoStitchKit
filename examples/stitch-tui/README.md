# TUI 全景拼接示例

入口是 [`stitch.py`](stitch.py)。使用 Python 3 标准库 `curses` 绘制终端界面，
通过子进程调用 macOS 的 [`pano_stitch_dji_osv_main10.mm`](../../tools/pano_stitch_dji_osv_main10.mm)
或 Linux 的 [`pano_stitch_linux.cpp`](../../tools/pano_stitch_linux.cpp)
构建出的原生程序，复用 SDK 的解码、NN 拼接、增稳及编码链。
无需安装 Python 第三方包或 DJI Studio。

## Rock 5B：MPP + RGA + DMA-BUF

板上已部署完整普通 AI 与增稳入口，TUI 在 Linux 自动选择
`build/linux/pano_stitch_linux`。从板上的仓库目录运行：

```sh
python3 examples/stitch-tui/stitch.py ~/test.OSV ~/panorama.mp4 \
  --dma-buf --dma-input nv15 --rknn-model build/ordinary-fp16.rknn --seam-width 960
```

输出默认 3840×1920、原帧率、全帧 HEVC Main 8-bit，并直接保留原始 AAC-LC
单声道/双声道音轨；无需音频转码或额外中间视频。`--no-audio` 可显式导出仅视频。
`--frames N` 保留起始时间早于视频终点的完整 AAC 包，音频尾部可能多出不到
一包（48 kHz 时约 21.3 ms）。当前只接受标准 2-byte AAC-LC 配置，不支持的
音轨会明确报错；需要忽略它时显式使用 `--no-audio`。
`--seam-width 960` 显式降低内部重叠区宽度以加速，成片尺寸不变；
省略则保留源重叠区宽度。精度尚未完成对齐，速度尚未达到实时。
`--high-precision` 和 `--encoder-speed-priority` 是 macOS 选项。

`--dma-input nv15` 将 MPP 紧凑 Main10 缓冲直接导入 GLES，省去输入 RGBA
中间图。输出由 RGA 转为 NV12，交给 MPP 编码。`--dma-input nv12`
先由 RGA 将输入转为 NV12；`rgba`（省略该选项时的默认值）保留 RGA
RGBA 兼容路线。格式不支持时明确失败，不自动降低分辨率或跳帧。

Rock 5B 可显式尝试 `--dma-input afbc`：MPP 输出压缩 Main10 缓冲，GLES
直接导入并处理可见区域裁剪，输出仍经 RGA → MPP 编码。此路线要求驱动支持
YU10 sparse 16×16 AFBC 导入，采样结果与 NV15 有差异，属于速度优先实验。
同一 9.1 秒、455 帧、3840×1920 / 50 fps 素材，FP16 + 快速投影的交错测试
墙钟从 NV15 的 13.39 / 13.54 秒降至 AFBC 的 12.23 / 12.21 秒，尚未达到实时。

```sh
PSK_DMA_DIRECT_MESH=1 python3 examples/stitch-tui/stitch.py ~/test.OSV ~/panorama-afbc.mp4 \
  --dma-buf --dma-input afbc --async-gpu \
  --rknn-model build/ordinary-fp16.rknn --seam-width 960
```

`--dma-buf` 启用 MPP 硬解、RGA 格式转换、GLES 共享纹理、MPP 硬编，
默认以三个固定缓冲槽并行处理解码、拼接和编码。原始鱼眼与最终全景
不经 CPU 像素拷贝，AI 重叠区仍有 GPU/CPU 交换。并行 DMA 入口默认把下一帧
交给 SDK 预取，使下一帧 AI 推理可与当前帧的 GPU 拼接重叠；每一帧的输入槽
保留到该帧拼接返回，最终帧结束预取。帧序、帧数与输出尺寸保持不变。

对照测量可追加 `--no-ai-lookahead`，仅关闭下一帧 AI 预取，保留解码和编码
流水线；追加 `--serial` 则串行运行整条 DMA 链，并关闭 AI 预取。
两项都支持 TUI 和原生 CLI，启动日志的 `ai_lookahead=0/1` 标明实际选择。
`--async-gpu` 是可选的 GPU fence 路线，默认关闭。它让编码线程在 RGA 前
等待最终渲染，拼接线程可以继续提交下一帧。原生 MPP 帧保持引用到 fence
完成，RGA 输入槽在改写前等待；输出槽在编码结束后复用。日志单列
`gpu_wait_seconds`，不计入 RGA 转换时间。它不改变算法、分辨率或帧数。
Rock 5B 可在命令前加 `PSK_DMA_DIRECT_MESH=1` 试用快速投影，通常配合
`--async-gpu`。它直接采样增稳网格，省掉全景中间纹理；输出尺寸和全部帧保留，
采样顺序和细节会变化，尚未完成 1:1 精度验收，默认关闭。9.1 秒素材实测
15.318 秒，仍未达到实时；不要把速度优先实验当作原版算法精度通过。
构建依赖及板上实测见 [Rock 5B 部署记录](../../docs/rock5b-deployment.md)。

NN 默认示例使用板上生成的 RKNN FP16 模型。无 RKNN 的构建可显式改为
`--mnn-model build/ordinary-static-fused.mnn`，继续使用完整普通 AI 图。

## 构建与运行

macOS arm64 的输入为 OQ101/OQ102 双路 3840×3840 Main10 OSV，
输出为 7680×3840 HEVC Main10 MP4，仅视频轨。依赖及验证范围见
[独立 SDK](../../docs/standalone-sdk.md)。从仓库根目录执行：

```sh
cmake -S . -B build/sdk -DCMAKE_BUILD_TYPE=Release -DPANOSTITCHKIT_BUILD_TESTS=OFF
cmake --build build/sdk --target pano_stitch_dji_osv_main10 -j 4
python3 examples/stitch-tui/stitch.py "/path/input.OSV" "/path/panorama.mp4"
```

性能优化及 60 秒导出验收见[拼接性能验证](../../docs/stitch-performance.md)。更新代码后需重新构建原生入口。

不传输入、输出参数时会先提示输入路径，再进入进度界面。
默认处理完整视频，先扫描双路压缩包核对帧数，再开始拼接。
进度显示完成帧数、百分比、处理速度、耗时和预计剩余时间；初始化时不虚构百分比。
帧处理达到 100% 后仍等待编码封装和进程成功退出，才报告完成。

```sh
# 高精度模式，包含增稳
python3 examples/stitch-tui/stitch.py input.OSV panorama.mp4 --high-precision

# 只导出前 16 帧，快速试跑
python3 examples/stitch-tui/stitch.py input.OSV preview.mp4 --frames 16

# 使用其他构建位置或新构建的安装包
python3 examples/stitch-tui/stitch.py input.OSV panorama.mp4 \
  --binary /path/sdk/bin/pano_stitch_dji_osv_main10 \
  --resources /path/sdk/share/PanoStitchKit/1.2.11-build28782
```

原生程序须包含本次新增的 `--all-frames` / `--progress-every` 参数；此前交付的
压缩包不含这些参数，使用前须重新构建。CLI 单独运行时仍保留原来的默认 300 帧，
本示例显式选择完整视频。

按 **q、Esc 或 Ctrl-C** 取消。临时输出位于目标目录下的独立临时文件夹，
取消、SIGTERM 或失败时先终止导出进程组，再清理临时文件；只有成功后才原子发布到目标路径。默认拒绝覆盖，
显式 `--overwrite` 才在成功后替换原文件。输出目录须已存在。
每次运行的详细日志保存在目标目录中，结束时打印路径。
性能测试可使用 [`tools/benchmark_export.py`](../../tools/benchmark_export.py)，自动删除
本次测试成片并保留小体积日志和指标，避免多次测速积累 MP4。

没有交互终端时自动使用文本进度，也可通过 `--no-tui` 指定。
运行中可调整终端尺寸；建议至少 80 列、18 行。

## 验证

```sh
python3 -m unittest discover -s examples/stitch-tui -v
```

示例测试使用模拟子进程检查完成发布、失败保留原文件、取消清理和写入竞争；
算法一致性以 SDK 自身对照证据为准。

### 编码速度选项

```sh
python3 examples/stitch-tui/stitch.py input.OSV panorama.mp4 --encoder-speed-priority
```

显式启用 VideoToolbox 编码速度优先。拼接算法、8K50、Main10、默认 170 Mbps 不变，
但压缩结果和画质可能变化；省略此参数则保留原编码质量策略。
M1 Max 上的 60 秒实测为 58.23 秒，默认策略为 67.93 秒；详见[性能验证](../../docs/stitch-performance.md)。

### 素材兼容性

源码拼接入口支持 `OQ101 / Osmo 360` 和 `OQ102 / Osmo 360 II` 的 3840×3840 双路
Main10 素材。OQ102 使用独立的元数据布局、EIS 标定开关、双目顺序和遮罩，
运行时不需要 DJI Studio 私有动态库。验证范围见[OQ102 适配记录](../../docs/oq102-adaptation.md)。
程序会在初始化前报告文件声明的机型及 proto 文件名；缺失传感器帧率、实际帧率不匹配、
请求范围超过 IMU 数量分别报告，不再合并成“帧数不一致”。

### Rock 5B INT8 实验选项

使用已校准的完整普通网络，可显式选择 `--rknn-int8-model`，与
`--rknn-model`、`--mnn-model`、`--nn-native-float` 互斥：

```sh
PSK_DMA_DIRECT_MESH=1 PSK_RKNN_CORE_MASK=1 \
  python3 examples/stitch-tui/stitch.py input.OSV panorama.mp4 \
  --dma-buf --dma-input nv15 --async-gpu \
  --rknn-int8-model build/ordinary-int8-experimental.rknn --seam-width 960
```

量化改变 NN 数值结果，默认 FP16 选择保持原样。已测 9.1 秒、455 帧、
3840×1920、50 fps 素材约 12.8–12.9 秒完成，仍未实时；不能把独立模型的
加速比例当作整片加速。校准工具会自动清理采集输入和测试视频，步骤及精度边界
见 [RKNN 说明](../../tools/nn/rknn-ordinary.md#explicit-int8-experiment)。
