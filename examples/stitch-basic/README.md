# 基础标定拼接（Linux / Rock 5B）

这是独立的基础预览入口：使用素材工厂标定、静态 f-theta 映射和线性融合。
**不包含 ordinary AI 接缝、动态光流、完整补偿或增稳，不属于 DJI 1:1 验收版本。**
不加载 DJI 私有动态库。输入文件保留不变。

支持 OQ101 / OQ102 双路 3840×3840 OSV，默认导出 3840×1920、原帧率的 H.264
8-bit MP4，并复制兼容的原音轨。Main10 输入在基础预览中转换为 8-bit；如果要保留
完整 Main10 / AI / EIS 链，请使用已验证的 macOS ordinary 入口。

```sh
sudo apt-get update
sudo apt-get install --no-install-recommends build-essential cmake ninja-build pkg-config \
  zlib1g-dev ffmpeg libavformat-dev libavcodec-dev libavutil-dev
cmake -S . -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release -DPANOSTITCHKIT_BUILD_TESTS=OFF
cmake --build build/linux --target pano_stitch_basic_stream -j 6
python3 examples/stitch-basic/stitch.py input.OSV output.mp4
```

交互终端显示 TUI，支持 q / Esc / Ctrl-C 取消；重定向或 `--no-tui` 使用文本进度。
运行时明确显示 `BASIC CALIBRATION / AI OFF / STABILIZATION OFF / 8-BIT OUTPUT`。

```sh
# 先预览十帧；全景高度始终是宽度的一半。
python3 examples/stitch-basic/stitch.py input.OSV preview.mp4 --frames 10 --width 1920
# 完整导出，成功后才替换已有文件。
python3 examples/stitch-basic/stitch.py input.OSV output.mp4 --overwrite
```

默认软件模式串联 FFmpeg 解码、SDK 标定拼接和 FFmpeg 编码，关闭未使用的管道端，监测三个
进程的退出状态。输出先写在目标目录的临时文件中，逐帧包数量核验通过后才发布；
失败或取消不覆盖已有成片。详细日志保存在输出目录中。

默认软件模式使用 CPU 解码、CPU 标定拼接与 libx264 编码，不因存在 `/dev/mpp_service`
就宣称已使用 Rockchip 硬件编解码。独立的完整 Linux 移植进度见
[Rock 5B 部署记录](../../docs/rock5b-deployment.md)。

## 显式 MPP 硬件编码

安装 Rockchip MPP 运行库和对应开发头文件后，增加构建编码工具：

```sh
cmake --build build/linux --target pano_stitch_basic_stream pano_mpp_encode_nv12 -j 6
python3 examples/stitch-basic/stitch.py input.OSV output-mpp.mp4 --encoder mpp
```

`--encoder mpp` 使用 SDK 直接调用 MPP，输出 HEVC Main/8-bit MP4；不要求系统
FFmpeg 编译 rkmpp 编码器，没有软件编码回退。可用 `--mpp-binary PATH` 指定
`pano_mpp_encode_nv12`。失败时保留详细日志，不发布部分输出。

该选项仍是基础标定预览，Main10 输入明确转换为 8-bit。FFmpeg 负责软件解码、
全景方向调整和 BT.709 限幅 NV12 转换，SDK CPU 完成标定拼接，MPP 负责视频编码。
完成编码后 FFmpeg 只做流复制以保留兼容音轨。管道各进程和最后的音频封装均
纳入失败/取消清理；完整 NN、OpenGL warp 尚未接入此 example，MPP 解码需另外选择下述选项。

## MPP 解码与 GLES 转换

```sh
cmake --build build/linux --target pano_osv_mpp_bgra_stream pano_stitch_basic_stream pano_mpp_encode_nv12 -j 6
python3 examples/stitch-basic/stitch.py input.OSV output-mpp-gles.mp4 \
  --decoder mpp-gles --encoder mpp
```

`--decoder mpp-gles` 用 SDK 双路 MPP Main10 解码和时间戳配对，随后在 GLES 上
执行 P010→RGBA16F 转换及两眼线性缩放，回读 BGRA 后送入基础标定拼接。
通过恒等网格复用 PanoRect 的两眼纹理路径，**并未运行完整的标定/EIS/AI
PanoRect 流程**。全分辨率半浮点图留在 GPU 内直到缩放完成；仍有 MPP 紧凑
10-bit 到 CPU P010 的展开、GPU 上传和 BGRA 回读，不是 DMA-BUF 零拷贝。

要求硬件 GLES 渲染器，拒绝软件光栅器和隐式软件解码回退；输入必须为
BT.709 limited-range Main10。可用 `--decoder-binary PATH` 指定桥接程序。
线性缩放与默认 FFmpeg 软件缩放的滤波不同，不承诺基础预览逐像素相同。
该选项替换了解码与眼图转换，基础标定拼接和最终方向/格式转换仍使用 CPU。
