# 平台支持

## 1. 能力矩阵

| 能力 | macOS arm64 | Linux RK3588 | Linux x86_64 + NVIDIA |
| --- | --- | --- | --- |
| 传统光流（PISFlowAB）、颜色补偿、增稳 | CPU + Metal | CPU + GLES | GLES 几何核 + GLES 多频段融合，光流在 CPU 上 |
| AI 光流 | Core ML + Metal | RKNN FP16 + GLES，时域处理在 CPU 上 | **GLES 跑产品模型本体** + GLES 几何核，时域处理在 CPU 上 |
| 高精度 | 支持 | CLI 不支持 | **支持：同一份 Core ML MIL 模型在 CUDA 上执行** |
| 硬件解码 | VideoToolbox，HEVC Main10 | MPP，HEVC Main10 | NVDEC，HEVC Main10/Main |
| 编码 | HEVC Main10 | HEVC Main（8-bit） | NVENC，HEVC Main10（CBR） |
| 音频 | 不输出 | 2-byte AAC-LC 配置的单/双声道包直通 | 同 RK3588 |
| 默认输出 | 7680×3840 | 3840×1920 | 7680×3840 |

### NVIDIA 路径

- 驱动要求：支持 NVENC API 13.x 的驱动（`libcuda.so.1`、`libnvcuvid.so.1`、
  `libnvidia-encode.so.1` 全部运行时 `dlopen`，不链接）。没有驱动的机器上后端如实报告
  不可用，其余链路不受影响。
- 解码输出与编码输入都在主机域（P010/NV12），与 VideoToolbox 同一形态；CUDA 资源域
  （pitch-linear 设备内存）已注册，供显式传输与后续 CUDA kernel 使用。
- **几何核走 GLES**：PanoRect、Cylinder（含 CPST）、全局旋转、AI 降采样与 motion 图都在
  GPU 上；补偿统计前置也走 GLES（GLSL 5×5 显式核 + GPU 归约），与 RK3588 同一份实现。
  软件光栅化（llvmpipe 等）如实拒绝注册，不会假装成加速后端。
- **AI 模型走 GLES 计算着色器**（`studio1211.gpu.model`）：跑的是 PISFlowAi 固定图本体，
  权重与 host 复刻共用 `data/recipe-studio1211/ai_flow_model_*.bin` 同一份解码结果。
  与解密出的 DJI MNN 模型对拍：相关系数 0.99999996、平均绝对误差 7.8e-4（host 复刻对
  同一个 MNN 参考是 7.7e-4，两者同一量级）。见 §3。
- 仍在 host 上的三步：P010 ↔ RGBA16Float 转换（已按行/块行并行，逐位不变）、AI 合成
  （warp + 时域滤波 + 融合 + 逐列补偿分析，带跨帧状态）。
- `--ai-flow --seam-width 960` 是桌面侧的已部署性能配置。`--no-cuda` 可显式关闭 NVIDIA
  后端；`--host-only` 关掉 GPU 与硬件编解码，整条链回到 CPU。
- NVENC 的 Main10 能力是量出来的（建一个 256×256 会话再销毁），不支持 10 bit 的 GPU
  上 `supports()` 如实拒绝 P010，出口降级为 NV12/Main。

### 高精度路径（Linux x86_64 + NVIDIA）

- **模型与 Mac 完全同源**：`ml_fis.framework/Resources/model` 下的
  `NNBackbone` / `NNFlow` / `PostProcesser+WithoutBlending` / `PostProcesser+OnlyBlending`
  四个 `.mlmodelc` 包，资源指纹校验与 dInfer 解码与 Apple 路径同一份代码
  （`pano-camera-dji::decode_dinfer_resource`）。解出来的 `model.mil`（MIL 文本程序）
  与 `weights/weight.bin` **不做任何转换**，由 `pano-provider-nvidia` 的 MIL 执行器
  逐算子在 CUDA 上执行（`provider-apple-coreml` 的 `cuda` 后端）。
- kernel 库（`crates/provider-nvidia/src/kernels/mil.cu`）离线编到 **PTX**
  （`compute_75`），运行时由驱动 JIT 到本机 SM。DJI 的 `.trt` 引擎只带
  SM80/86/89/90 cubin，在 Turing（SM75）上不可用；PTX 这条路没有那个限制。
  重编 PTX：`nvrtc --gpu-architecture=compute_75 --std=c++14`（需要
  `cuda_fp16.h`，CUDA runtime 头文件即可）。
- 前处理（两级下采样 + area 缩放 + 张量打包）与输出解包走主机并行路径
  （Metal 前处理是 Apple 平台事实，CLI 已按平台自动选择）；几何核与补偿统计
  与普通链共用 GLES 实现。
- 对拍（与 MIL 的 numpy 参考执行逐算子比对，fp16 存储 / float 累加）：
  NNBackbone corr 0.99999998；NNFlow corr 0.999996（fp16 累加序差异）；
  warp 最大绝对误差 9.7e-4；blend 最大绝对误差 1.2e-7。
- CLI：`--high-precision`（输出宽度 3840/6000/7680）。`--cpu-preparation` /
  `--cpu-model-io` 在非 Apple 平台是默认形态；`--native-metal-post` /
  `--fuse-metal-post` 只在 Apple 平台生效。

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
| NVIDIA GLES 模型与 DJI MNN 模型 | 同一份权重、同一张图。960×96 真实输入下相关系数 0.99999996、平均绝对误差 7.8e-4、最大 1.8e-2（流场量级约 3.1）。差异来自 GLSL 允许的驱动重排与 fma，不是模型或图的差异 |
| NVIDIA CUDA MIL 执行器与 MIL 参考执行 | 同一份 model.mil 与 weight.bin。NNBackbone corr 0.99999998、NNFlow corr 0.999996、warp max 9.7e-4、blend max 1.2e-7（fp16 存储 / float 累加，逐算子求值顺序固定，驱动 JIT 调度差异在最低有效位级） |
| NVIDIA GLES 模型与 host 复刻 | 平均绝对误差 1.2e-5、最大 4.6e-4、相关系数 1.00000000 |
| NVIDIA 整链与 host-only 整链 | 8K 三帧 PSNR 约 34 dB。差异集中在 GLES 降采样（整数累加 vs float 双线性 + half 舍入）与补偿统计的滤波器，两者都是**平台事实**，见 `gles_compute` 与 `gles_compensation_statistics` 的模块文档 |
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
