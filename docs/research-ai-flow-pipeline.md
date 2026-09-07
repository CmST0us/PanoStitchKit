# 普通 AI Sep 本地后处理连接

`DjiAiFlowPostprocessor`（`pis_flow_ai_pipeline.hpp/.cpp`）将解码后的 480×48
双向模型光流、预处理图像接入本地时序与接缝模块，输出后处理光流、接缝成本图
和渲染行坐标。正式源码不加载 DJI 二进制。模型推理和图像准备仍由已有 API
显式调用，本接口尚未替换完整私有 Host。

## 1.2.11 控制流证据

- `initializeDInfer` 的 `0x47500..0x47518` 将 context +0x4c/+0x50 的
  flow 高/宽除以 +0x64/+0x68 的模型高/宽，反转两个 lane 后存到 +0x70。
  因此 scale_x=flow_width/480，scale_y=flow_height/48。
- `calcFlow` 在 `0x4c9d4..0x4ca4c` 比较两种高度，仅不相等时缩放双向光流。
  本地接口对相同高度但不同宽度的矛盾配置返回错误。
- `0x4ca50..0x4ca64` 顺序为 computeSeam、upscaleSeamToBuffer、fusionMaxFlow。
  接缝必须读取融合前双向流。辅助 alpha 掩码缩放到 flow 网格后传给求解器。
- `0x4ca68..0x4cac0` 首帧复制历史并跳过 EMA，后续帧执行 motion 与 EMA。
  `0x4cac4..0x4cb08` 再做 MPS 等权卷积和环绕边缘处理。

本地实例保留两种历史状态。每个片段串行调用，reset 同时清除时序与接缝历史。
输入检查失败保持状态；时序执行后的设备错误重置全部历史，避免残留半帧状态。
flow 尺寸改变要求先 reset。渲染尺寸暂由调用方显式提供。

## 已验证与未验证

`panostitchkit_ai_pipeline_tests` 覆盖：组合调用中的接缝成本图/坐标仍匹配
1.2.11 原版黄金数据；全零光流保持零；reset 重现首帧；输入错误不推进计数；
601×60 缩放分支可运行；动态加载列表不包含 DJI 私有库。
测试使用不同 motion alpha 和接缝 alpha，防止混用两者。

新增 `research_ai_pipeline_oracle.mm` 按已审计顺序执行原版 resize、fusion、
motion、EMA 内核，再调用原版 `initMps` 和 `edgeProcess` 宿主方法。
每个格式/尺寸实例保留连续帧状态，首帧按原版分支跳过 EMA。
原版路径未调用本地后处理函数来生成预期值。

480×48、601×60、960×96 三个光流网格，RGBA8/BGRA8 两种格式，
各连续四帧，全部 **2,420,160 个最终光流 float 逐位一致**。
`tests/ai_pipeline_golden.hpp` 仅在全量比较通过后写出；离线集成测试
校验 24 帧完整数组哈希、帧计数及无私有库加载。

研究工具共用 `research_ai_temporal_reference.hpp` 与
`research_ai_edge_reference.hpp` 中的原版执行器；之前独立 oracle 也引用
这两个头文件，避免不同对照工具意外使用不同的时序状态更新实现。
工具锁定 DualStitcher 与 metallib 的既有 1.2.11 SHA256。

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude \
  tools/research_ai_pipeline_oracle.mm build/cmake-eis-rotation/libpanostitchkit.a \
  -framework Foundation -framework Metal -framework MetalPerformanceShaders \
  -framework CoreVideo \
  '-Wl,-rpath,/Applications/DJI Studio.app/Contents/Frameworks' \
  -o build/research_ai_pipeline_oracle
./build/research_ai_pipeline_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/DualStitcher' \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib' \
  tests/ai_pipeline_golden.hpp
```

这是从已解码的模型光流与准备好的图像开始的组合验证，输入是确定性夹具；
不包含真实视频的模型输入、模型推理或最终 warp。组合 oracle 校验最终光流，
接缝与接缝放大的原版证据仍来自独立 oracle 及集成测试内的既有黄金数据。
完整普通 NN 宿主、warp/补偿和 HighPrecision 仍需接入；整个 OQ101 入口的
私有依赖尚未消除，不能以本次组合验证代替完整全景 1:1 验收。

## 图像到光流入口

`DjiAiFlowEstimator` 现在组合默认图像预处理、系统 Core ML、half 输出解码、
以及上述后处理。调用方提供已经投影到重叠区域的两路 RGBA8/BGRA8 图像，
不再逐项调用这些子模块。输入尺寸不必是 960×96，内部按原版级联与高斯规则
生成模型、motion 和辅助图像。模型目录使用项目内的数据快照，不要求安装 DJI Studio。

```cpp
panostitchkit::DjiAiFlowEstimator estimator;
auto status = estimator.initialize(
    model_directory, panostitchkit::DjiCoreMlComputeUnits::all,
    480, 48,       // 光流网格
    7680, 768);    // 重叠区域渲染网格；不是整张全景的高度
if (!status) return status;
auto frame = estimator.process(first_overlap, second_overlap);
if (!frame) return frame.status();
// frame.value().flow: 完成时序和边缘处理的位移
// frame.value().render_seam: 每个渲染列的接缝行
// 新片段保留已加载模型，仅清除历史：
estimator.resetTemporalState();
```

渲染和光流尺寸必须来自上层几何配置；示例数值不代替产品配置路由。
同一片段的输入尺寸/格式保持一致，改变前先 resetTemporalState。
重新 initialize 会释放旧模型及状态，失败后不可继续使用旧模型。
reset 释放所有资源，resetTemporalState 则保留模型。

新增 `panostitchkit_ai_estimator_tests` 使用实际项目内模型运行：
1921×385 输入触发默认级联，RGBA8/BGRA8、480×48/601×60 光流网格，
各测试首帧、连续帧、重置后的重放；验证输入不变、资源错误、
尺寸改变不推进历史、无私有库加载。该测试证明连接与生命周期可用，
图像入口整体尚未对真实视频做原版全链数值验收。

该入口输出光流与接缝，尚不输出最终全景。原始鱼眼投影、全景 warp、
曝光/颜色补偿、HighPrecision 及完整 OQ101 对接仍未完成。

## 图像估计到变形的连接

`DjiAiFlowEstimator::processAndWarp` 已将同一帧的图像准备、Core ML、
光流/接缝后处理、逐列 alpha 阈值和变形连接。输入必须匹配 initialize 的
渲染宽高；输出 `DjiAiAlignedFrame` 包含完整估计结果和两张对齐后的图像。
位移比例为 render_width/flow_width、render_height/flow_height，
对应原版 context +0x78/+0x7c。变形失败清空片段历史但保留已加载模型。

普通 AI Sep 构造路径 `0x46928..0x4695c` 默认设置 flow_height=48、
flow_width=floor(render_width*48/render_height)，并写入上述两个浮点比例。
当前本地估计器仍要求显式网格参数；其他纵横比下原版按高度选择模型纹理的
行为仍需核对，不把公式简单套用到所有配置作为已验证的产品路由。

新增实际模型集成测试覆盖 960×96 BGRA8 投影图像→480×48 光流→960×96
对齐双图、输入尺寸错误不推进历史、重置后完整图像可重复，且无 DJI 库加载。
此集成测试没有新增整条图像入口的原版黄金输出；位级证据仍限于此前独立阶段
及后处理组合对照，不能外推为全景验收完成。

后续原版合成分支已定位（DualStitcher 1.2.11）：
`0x5c3d0` 起根据配置进入 NovelLinearBlendShrink；`0x5c474` 调用
NNColorSeamProcessor::runAndBlend；`0x5c4b0` 调用
NovelLinearBlendWithSeam；其他分支在 `0x5c4cc` 调用
ai_compensateWarpedSeams 后另行合成。必须核对实际产品配置，不把其中任一
简单混合分支当作所有 NN/高精度模式的完整实现。

## Ordinary compensated overlap entry (1.2.11)

`DjiAiOverlapStitcher` connects projected RGBA/BGRA8 overlap inputs through the
bundled encrypted model, Core ML inference, flow/seam postprocessing, warp,
mask-boundary scan, stateful ordinary/edge compensation and fused seam blend.
It retains explicit flow/render geometry, renderer device kind and temporal
predecessor. The result exposes estimate, boundaries, compensation diagnostics
and the rendered overlap; raw fisheye projection and panorama assembly are
still outside this entry.

The host ordinary compensated AiStitch branch at 0x59cb0..0x59e80 analyzes
warped images, then calls `updateStickInfoFromSeams` with the float at 0xf8ca4
(0.9900000095367432), then binds the compensation buffers and render seam to
the fused shader. The analysis method returns factors and does not correct the
full-size warp textures. The source scans these same uncorrected warp images;
its CPU analysis reads them immutably, so scanning before that analysis has the
same inputs. This covers the ordinary compensated route, not the distinct
NNColor branch at 0x59c04..0x59cac.

AIR for `updateSelfiStickMaskInfoShader` proves the right boundary can equal
height: scanning from the bottom, an invalid bottom pixel stores y+1. Both
source blend APIs now accept this right-boundary sentinel, while left boundary
and seam still require rows below height. Values above height remain rejected.
The pinned original shader oracle exercises the sentinel with both ordinary
and compensated blend kernels, formats and renderer kinds. All 30,398,000
ordinary blend bytes and 63,417,440 compensated blend bytes match (totals
include existing cases plus sentinel cases). Existing golden headers regenerate
unchanged; warp and threshold comparisons also remain exact.

Clip state advances across flow and compensation together. Input validation
failure preserves prior history; failure after flow advancement resets all
histories while retaining the model/configuration. Reset repeats the complete
rendered first frame. Tests run real bundled-model inference for both formats
and renderer kinds over three frames, reject changed dimensions between frames,
reset/replay complete pixels, and exercise downstream alpha-export failure at
125x12 followed by reinitialization and successful rendering.

These integration tests prove source execution and state lifecycle, not full
original-host image-to-image equivalence. Individual-stage and analyzed-blend
native references remain the pixel-equivalence evidence. The full SDK main
entry, HighPrecision, raw projection/EIS, NNColor/LSC image processing and final
panorama still require integration and original-reference validation.

Final estimator regression passes in 6.41 s, including the downstream failure
case. Image compensation and AI warp regressions also pass. ASan/UBSan with
halt-on-error passes the real-model estimator/overlap tests; estimator,
compensation composition and source Metal host are instrumented, other linked
objects and GPU execution are not. The test process's dyld inventory contains
no DJI private runtime. `git diff --check` passes.

## Projected-eye panorama assembly (1.2.11)

`DjiAiOverlapStitcher::processProjected` accepts equal-size projected upper and
lower eye images. For configured overlap height h and eye height H, it passes
upper rows [H-h,H) and lower rows [0,h) into the existing NN overlap route.
After blending, `assembleDjiAiProjectedPanorama` reproduces the ordinary cropped
AI branch's three copies: upper [0,H-h), blended [0,h), lower [h,H). Output is
width by (2*H-h), with unchanged channel order and raw bytes outside overlap.
Input row strides are honored. The API rejects mismatched formats, excessive
overlap, outputs beyond the supported 16384 dimension, and changes to projected
eye height until clip reset. A downstream failure resets all clip histories.

Native evidence: crop calls at 0x59b50..0x59ba4 select the two overlap strips
when PISFlowAi +0x53f is set. Ordinary AI assembly at 0x5a06c..0x5a0e4 copies
into Stitcher +0x1c8, which is returned at 0x5a1b8..0x5a1e0. This differs from
the separate AIAB branch that flips a texture; no AIAB flip is inserted here.
The copy helper at 0x5a4a8 is a Metal blit with source and destination y offsets,
full source width and requested row count, with no sampling or conversion.

`research_ai_panorama_oracle.mm` pins DualStitcher by SHA-256 and verifies the
filterCurve anchor before calling the original copy helper at its image offset
(the helper itself is not exported). It composes the three original calls into
real Metal textures. Eight RGBA/BGRA cases, padded input strides, overlap-only
geometry and widths through 8192 yield 218,836,856 identical output bytes.
Golden hashes are written only after complete source/native byte comparison.
When the outer row count is zero, the oracle omits the two empty blits; their
empty dispatch behavior is not claimed as verified.

The real-model test compares processProjected's overlap result with an
independent overlap-only instance fed the exact intended crops. It checks
untouched upper/lower regions, full output geometry, two frames in both formats
and renderer kinds, rejected height changes, and full-image reset reproducibility.
This is projected-image integration; raw fisheye projection, calibration/EIS,
HighPrecision, NNColor, high bit depth and complete main-SDK replacement remain
unfinished. Whole native projected-input to output equivalence is not implied
by the native byte-copy comparison and source integration test.

Final estimator/projected-panorama regression passes in 10.69 s. ASan/UBSan
with halt-on-error also passes, instrumenting the changed estimator/assembly,
compensation composition and source Metal host (other linked objects and GPU
kernels are not instrumented). Tests confirm no private DJI library appears in
the source process. The initial region comparison incorrectly included padded
input bytes; it was corrected to compare the active pixels of each row against
the tight output. Native assembly comparisons were already byte-exact.

## Main10 raw-frame source backend (1.2.11)

`DjiOq101Main10AiBackend::source` now connects the source NN/compensation route
to `DjiOq101Main10Stitcher::processFrame`: original-sized RGBA16Float eye images,
metadata-driven 2400-slice rolling mesh, PanoRect, source Core ML/flow/seam,
source CPST payload, half-float Cylinder and global EIS. Both CPU-image rendering
backends remain selectable; the integration probe exercises Metal rendering.
Private Host initialization and dispatch are skipped for this selection, and
private parallel status flags remain zero. Common seam/CPST/flow validation and
main-entry failure state rules remain active.

This backend requires an explicit absolute 1.2.11 snapshot resource_root and
ignores dji_studio_application. The common resource layout reader retains its
historical 1145 name; its explicit-root branch resolves the selected snapshot,
not the compiled old default. Legacy mnn/studio options remain explicit private
routes. Source is now the SDK default. GPU-frame/P010 entries use the bridge
documented below; processFrame accepts CPU-owned half images and may use Metal
for rendering.

Version audit on the installed 1.2.11 app found pano.metallib SHA-256
910f58b8b9c1c207125c2cefd1e845d3f0460eee8f7203647eb7adba1988d25f and eis.metallib
361c7ddddb277a8d251094871a51e75ba3be06ba1dd75112a9d1514101514abe, identical to
the recorded 1.1.45 libraries. Existing source shader work therefore targets
the same binary shader contents. This does not prove every new host route or
its selected parameters is identical. Both 91.8-degree mask PNGs are byte-equal
across snapshots; verified MTK-derived planes were copied into the new data
snapshot with separate provenance and hashes.

`research_oq101_source_pipeline.cpp` uses real metadata from the 8K50p OSV and
synthetic full-sensor half-float input images. It configures a nonexistent DJI
Studio path and checks the complete process dyld inventory before, during and
after rendering. At 960x480, frame hashes were e63b092f50319373 and
be393dac990bd6d3; source cap height was 50 and second-frame global matrix delta
was 0.00116127. These are source integration observations, not native goldens
and not decoded real video pixels. Real OSV decode, whole-native-image parity,
NNColor/HighPrecision and completion of all public/default entry routes remain
outstanding.

The same probe passes at 7680x3840 for two consecutive frames, with source
hashes f07314a8516dadd4 and 6ec5d09c42eba044, cap height 400 and the same
second-frame global delta. No private library is loaded. The source backend
configuration/lifecycle unit tests pass; these do not replace decoded-video
or native output comparison. The source selection currently preserves the
historical explicitly configured 10.1 geometry and ordinary compensation route;
newer product-specific NNColor routing must still be restored separately.

ASan/UBSan with halt-on-error also passes the 960x480 raw-frame probe and
reproduces both source hashes. The changed Main10 orchestration translation
unit is instrumented; other linked algorithm objects and GPU execution are not.
`git diff --check` passes. The initial probe invocation used a relative resource
path and was correctly rejected; all successful runs use the absolute snapshot.

## Source GPU-frame and encoder-P010 bridge

The Main10 source backend now supports `processGpuFrame` and
`processGpuFrameToEncoderP010`. Both reuse the CPU-image route's source seam
processing and validation. PanoRect output textures are read through an explicit
BGRA bridge, processed by source NN/compensation, then uploaded into the third
BGRA pool slot for Cylinder. Original half-float eye inputs and final panorama
or encoder P010 remain GPU surfaces inside the main entry.

`MetalGpuSession::readbackMetalBgra8UnormFrame` and
`uploadMetalBgra8UnormFrame` use cached shared staging textures and exact blits.
The initial bridge assumed shared pool storage and was correctly rejected by
the existing private-storage pool. It was changed to stage through shared
textures; no sampling, conversion or channel swizzle is performed. Reads require
completed producers (the existing PanoRect render waits), and all staging blits
wait before CPU access or consumption. Pool lease and device/format checks are
preserved, as are invalid-input rejection and per-session locking.

The source route enforces exactly two intermediate BGRA readbacks and one seam
upload per successful GPU frame, with zero main-entry full-eye uploads and zero
final full-panorama readbacks. Legacy private routes still enforce zero for all
four counters. `gpu_native_input_output` describes the external surfaces; the
explicit counters describe intermediate transfers. This is not an all-GPU or
zero-copy NN implementation. Removing the intermediate bridge remains work.

`research_oq101_source_gpu_pipeline.cpp` constructs P010 input surfaces from
synthetic full-sensor images, converts them to GPU half-float frames, and feeds
three independently initialized source stitchers the same image values and
real OSV calibration/IMU. It compares CPU-image output against GPU output word
for word, then compares fused encoder-P010 Y/UV planes against conversion of the
CPU-image output. Reference-only readbacks occur outside the main entry and are
not hidden by its counters. The test does not encode a video bitstream.

Two frames at 960x480 match 1,843,200 half words and 691,200 P010 words per frame.
Two frames at 7680x3840 match 117,964,800 half words and 44,236,800 P010 words per
frame. Both cases report the expected two-read/one-upload counts and no private
DJI libraries in the process. These are source-route consistency checks, not
whole native-app golden comparisons or decoded real-video validation.

Metal regression tests cover a padded-stride BGRA round trip, invalid frames,
invalid image input, and exact transfer counters. Existing texture-chain and
Main10 lifecycle tests pass. HighPrecision and whole-native parity remain outstanding. Real media decode/export is covered below.

ASan/UBSan with halt-on-error passes the two-frame 960x480 GPU/P010 comparison.
The changed Metal session and Main10 orchestration translation units are
instrumented; other linked algorithms and GPU kernels are not. Final Metal and
Main10 regression runs pass, and `git diff --check` passes.

## Real OSV source CLI export

`pano_stitch_dji_osv_main10` now defaults to `--backend source` and requires
`--resources` pointing to the explicit 1.2.11-build28782 snapshot. The source
route sets the app path to a nonexistent location and audits loaded images for
DJI private runtimes. The SDK options now also default to source; no resource fallback to the old
compiled snapshot is allowed on this route.

The CLI derives encoder/mux rates and integral frame timestamp steps from the
dual video streams instead of hardcoding 30000/1001. It requires matching
constant rates and time bases and retains per-frame timestamp checks. Sensor
rate validation allows max(0.001 Hz, 100 ppm of nominal video rate); the actual
sensor rate remains unchanged for EIS. This accommodates the measured
49.9985008239746 Hz sensor clock in the 50 fps fixture. CLI regression tests
cover 29.97, 50 and 60 fps, mismatched streams, fractional ticks, insufficient
IMU frames, measured clock drift, excessive drift, NaN and source selection.

The first six frames of `3 8k50p Dlog-M iso max 800.OSV` now pass actual hardware
decode, source NN/compensation/EIS, hardware Main10 encode and MP4 mux with no
private runtime detected. `ffprobe` independently confirms HEVC Main 10,
7680x3840, yuv420p10le, 50/1 fps, time base 1/50000, six decoded frames,
duration 0.120000 seconds and PTS 0,1000,2000,3000,4000,5000. FFmpeg decodes the
entire output with `-v error -xerror` without errors.

The run reports rolling/global changes on all five frame transitions, twelve
GPU input conversions and six fused global-rotation/P010 outputs. Each frame
retains the documented two intermediate BGRA readbacks and one seam upload.
This is a six-frame real-media smoke test, not full-clip validation or a
whole-native pixel comparison. The output is video-only; audio is not muxed.

## SDK default-route verification

`DjiOq101Main10StitcherOptions` and the configuration value defaults now select
source. Legacy backend enum numbers remain unchanged and explicit mnn/studio
callers retain their existing selection. Missing resources fail before any
fallback; the source backend still requires a caller-supplied absolute snapshot.

The raw-half integration probe now leaves ai_backend untouched and clears the
app path. With real OSV metadata, synthetic sensor images and 960x480 output,
both frames pass initialization, source NN/CPST/EIS and dyld private-runtime
checks. Hashes remain e63b092f50319373 and be393dac990bd6d3, matching the prior
explicit-source run. Frame 1 global delta is 0.00116127. The default-selection,
Main10 lifecycle and OSV CLI regressions pass. This verifies a default SDK
execution with no app path or private library loaded; it does not claim that
the installed application was removed or that full native parity is established.
