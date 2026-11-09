# 平台支持

## 1. 能力矩阵

| 能力 | macOS arm64 | Linux RK3588 |
| --- | --- | --- |
| 传统光流（PISFlowAB）、颜色补偿、增稳 | CPU + Metal | CPU + GLES |
| AI 光流 | Core ML + Metal | RKNN FP16 + GLES，时域处理在 CPU 上 |
| 高精度 | 支持 | CLI 不支持 |
| 硬件解码 | VideoToolbox，HEVC Main10 | MPP，HEVC Main10 |
| 编码 | HEVC Main10 | HEVC Main（8-bit） |
| 音频 | 不输出 | 2-byte AAC-LC 配置的单/双声道包直通 |
| 默认输出 | 7680×3840 | 3840×1920 |

在其他平台上可以用 `sdk-only` 构建可移植算法和 API，但不提供视频导出命令。

## 2. 输入

- 机型：DJI OQ101、OQ102。
- 容器：OSV，包含两路 3840×3840 HEVC 视频，以及相机标定和 IMU 元数据。
- 实际能导出哪些格式，还取决于设备的编解码能力。

## 3. 数值一致性

| 比较对象 | 结论 |
| --- | --- |
| 与 DJI Studio 1.2.11 | 算法以其为基准，但不保证所有平台逐像素一致 |
| macOS 与 RK3588 | RKNN、GLES 与 Core ML、Metal 的运算精度不同，输出存在差异 |
| 普通 AI 长序列 | 多次运行之间有少量差异，原因尚未查明 |
| 高精度长序列 | 尚未覆盖所有输入 |

在 RK3588 上，以下七组补偿相关运算与 Apple 参考值存在固定的逐位差异：compensation_alpha、compensation_curve、compensation_frame、compensation_gains、compensation_postprocess、dynamic_seam_1211、edge_compensation。

## 4. 已知限制

- macOS 只支持 Apple Silicon，不支持 Intel 和 Universal 构建。
- RK3588 的 CLI 不支持高精度模式，也不支持 Main10 编码。
- 高精度模式尚未覆盖所有机型和输入。
- 不保证在所有输入上都能实时导出。
- RK3588 默认接缝宽度为 960，这是已部署的性能配置。
- 以下实验路径需要显式开启，默认不启用：AFBC、INT8、GPU 直写 NPU、快速投影。INT8 需要调用方自行提供校准过的模型。
