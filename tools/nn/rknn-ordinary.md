# Ordinary model on RK3588

These tools convert the model that is already present on the target machine.
They preserve the complete ordinary 1.2.11 graph (77 convolutions and four
bilinear upsampling nodes), and default to native FP16 arithmetic without calibration.
An explicit calibrated INT8 experiment is documented below.
They do not establish bit-exact equivalence with Core ML.

The Linux DMA exporter now keeps inference on one stable worker and overlaps
frame N+1 with frame N rendering. Prepared images own their storage; model and
temporal updates remain serial, while compensation advances on the caller.
`--no-ai-lookahead` disables this scheduling change.
PanoRect and the blended seam now stay in the caller’s GLES session, while
prepared NN images and statistics still cross the CPU boundary. This is still
below real time. Details and limitations are in the
[Rock 5B deployment record](../../docs/rock5b-deployment.md).

Use a separate Python environment: RKNN-Toolkit2 2.3.2 requires NumPy <= 1.26.4,
which conflicts with the existing MNN research environment. Rockchip provides an
[ARM64 Python 3.12 wheel and dependency list](https://github.com/airockchip/rknn-toolkit2/tree/master/rknn-toolkit2/packages/arm64).
The C++ helper uses the [public RKNN runtime API](https://github.com/airockchip/rknn-toolkit2/blob/master/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h).
Install the runtime and headers in an isolated build directory, without replacing
system libraries.

From the repository on the board, with the separate environment installed:

```sh
build/rknn-venv/bin/python tools/nn/export_ordinary_onnx.py \
  resources/dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc \
  build/ordinary-fp16.onnx
build/rknn-venv/bin/python tools/nn/rknn_build_ordinary.py \
  build/ordinary-fp16.onnx build/ordinary-fp16.rknn
```

Both commands refuse to overwrite an existing model. The ONNX exporter checks
the complete static graph before writing it. Normalization remains in the graph;
RKNN mean/std preprocessing must not apply it a second time.

The [RKNN API reference](https://github.com/airockchip/rknn-toolkit2/blob/master/doc/03_Rockchip_RKNPU_API_Reference_RKNN_Toolkit2_V2.3.2_EN.pdf)
documents `float_dtype='float16'` for non-quantized compilation. The
[RK3588 operator specification](https://github.com/airockchip/rknn-toolkit2/blob/master/doc/05_RKNN_Compiler_Support_Operator_List_V2.3.2.pdf)
section 3.2.54 supports FP16 Resize with linear interpolation, half-pixel or
align-corners coordinates, and integer scale factors 2–8. Actual device placement
must still be inspected using a runtime profile.

Build and run the standalone synthetic benchmark during an otherwise idle
board interval:

```sh
c++ -O2 -std=c++17 -Ibuild/rknn-runtime tools/nn/rknn_benchmark_ordinary.cpp \
  -Lbuild/rknn-runtime -Wl,-rpath,"$PWD/build/rknn-runtime" -lrknnrt \
  -o build/rknn_benchmark_ordinary
build/rknn_benchmark_ordinary build/ordinary-fp16.rknn 10 7 0
build/rknn_benchmark_ordinary build/ordinary-fp16.rknn 1 7 1
```

The last argument enables runtime profiling, which changes latency. Use the
first run to measure speed and the second to inspect operator placement. This
helper generates its own two RGB inputs, checks output sizes and finite range,
and prints latency including input/output transfers. It does not use private
reference captures or copy models off the board.

## Verified board result (2026-09-09)

The resident model compiled successfully with Toolkit2 2.3.2. Runtime 2.3.2 and
RKNPU driver 0.9.8 produced finite, nonzero outputs without runtime errors. Ten
hot synthetic iterations averaged **12.797 ms**, including `inputs_set`, `run`,
and `outputs_get`; this starts from prepared NHWC buffers. This is neural-network
latency, not full-video export latency. The separate profile reported 9.155 ms
on the NPU and four CPU Resize operations totaling 0.053 ms.

The actual compiled contract is:

| Tensor | Format / dimensions | Type | Logical bytes | Bytes with stride |
| --- | --- | --- | --- | --- |
| `in0`, `in1` | NHWC `[1,96,960,3]` | FP16 | 552960 | 552960 |
| `out0`, `out1` | NCHW `[1,2,48,480]` | FP16 | 92160 | 368640 |

The regular input API accepts FLOAT32/NHWC
inputs through `rknn_inputs_set`; the SDK must explicitly repack its CHW input. Passing
NCHW produces a normalization error in the runtime log even though the call
returns success, so checking return codes alone is insufficient. All four tensor
attributes report `AFFINE`, `zp=0`, and `scale=1` despite non-quantized FP16
compilation. Requesting FLOAT32 outputs through `rknn_outputs_get` with reusable
184320-byte host buffers per output was verified.

The later `rknn_probe_half_output.cpp` probe verified that regular
`rknn_outputs_get(want_float=0)` returns **92160 logical bytes** per output,
independent of the larger native stride size. Five generated input pairs
(zero, opposite constant eyes, integer pattern, gradient, fractional random)
matched the previous FLOAT32-to-half result bit for bit, covering 460800 half
elements. Twenty interleaved hot iterations measured 13.4538 ms for the float
round trip and 13.0710 ms for direct half outputs, including input transfer,
inference, output transfer, result allocation, and finite-value checks.

The SDK now requests FP16 directly into its half result vectors, preserving
logical output order, buffer size checks, and output release on failures. This
saves conversions; it is not a claim of native DMA-BUF output tensors.

## Input transfer probe

`rknn_probe_input.cpp` compares regular FP32/UINT8/FP16 input APIs and persistent
UINT8/FP32 input memory with `pass_through=0`. Eight generated image pairs cover
RGBA/BGRA, row padding, and alpha-mask thresholds. All modes matched the regular
FP32 output bit for bit on the resident model. Twenty rotating hot iterations
measured 13.470, 13.636, 14.941, 13.596, and 13.467 ms respectively, including
packing and output checks. Persistent binding moves input-conversion time into
`rknn_run`; it does not remove it. The SDK keeps its existing FP32 path.

```sh
c++ -O2 -std=c++17 -Iinclude -Ibuild/rknn-runtime \
  tools/nn/rknn_probe_input.cpp build/linux/libpanostitchkit.a \
  -Lbuild/rknn-runtime -lrknnrt -Wl,-rpath,"$PWD/build/rknn-runtime" \
  -pthread -ldl -o build/rknn_probe_input
build/rknn_probe_input build/ordinary-fp16.rknn
```

The extended probe also tests dense native NHWC FP16 buffers with
`pass_through=1`. **Raw [0,255] half values match all eight reference outputs**;
manually applying normalization first does not. The compiled graph retains that
operation. Native raw input averaged 8.479 ms versus 13.885 ms for regular FP32
in the same probe, but full export did not improve: 18.670 s versus 18.062 s.

`PSK_RKNN_NATIVE_INPUT=1` enables this optional SDK image path, captured at model
initialization. It validates dense native layout and quantization, keeps two
input buffers, explicitly synchronizes CPU writes, and rebinds them on each
image prediction. The generic float API remains unchanged; a mixed API test
checks fractional inputs, alpha masking, padding, rejected inputs and reset.
There is still a GPU model-image readback. The feature remains disabled by
default, and must be checked against the intended ordinary model before use.

```sh
cmake --build build/linux --target pano_probe_rknn_input pano_test_rknn_native_input
build/linux/pano_test_rknn_native_input build/ordinary-fp16.rknn
```

## GLES writes to native RKNN input memory (manual probe)

`pano_probe_rknn_gles_input` validates GPU-to-NPU input sharing on the Rock 5B.
It imports each RKNN-owned 552,960-byte DMA allocation into GLES as a linear
1440×96 RGBA8 texture (pitch 5,760). A compute shader packs two raw `[0,255]`
FP16 values into each four-byte texel with `packHalf2x16`; those bytes are the
model's unchanged dense 960×96×3 NHWC input. This avoids requiring a floating
point DMA texture format. It does not normalize the graph input in advance.

On Mesa 25.2.8 / RKNN 2.3.2, eight generated image pairs passed input-bit and
model-output comparisons against the existing CPU-input runtime. Inputs cover
RGBA/BGRA, row padding, all-zero/all-255/ramp/random colors, and alpha 0/127/128/255.
A second pass recreates EGL, reimports the same NPU allocations, and compares
eight changed input pairs without any CPU input read or cache invalidation
between GPU completion and inference. All 16 model outputs are bitwise equal.
An INT8 model is explicitly rejected by this FP16-only probe.

```sh
cmake --build build/linux --target pano_probe_rknn_gles_input
PSK_RKNN_NATIVE_INPUT=0 PSK_RKNN_CORE_MASK=7 \
  build/linux/pano_probe_rknn_gles_input build/ordinary-fp16.rknn
```

The target is excluded from ordinary builds and requires RKNN, EGL/GLES and
libdrm development headers. It writes no images, video, models or tensor dumps.
Keep its small log; the executable and object file can be removed after use.
This is an interop/parity result, **not an integrated exporter or a speed gain**.
The probe uploads synthetic source images and uses `glFinish` to order GPU and
NPU work. The separate optional SDK integration below uses resident textures
and native fences instead of this probe's per-frame `glFinish`.

## Optional resident GLES → RKNN input

`PSK_RKNN_GPU_INPUT=1` enables the SDK's GPU-written input route. It requires
ordinary source AI, resident GLES images, RKNN FP16 and the DMA exporter;
`PSK_RKNN_NATIVE_INPUT` must remain unset or `0`. INT8 and incompatible renderer
configurations return an error. The mode is captured at initialization and is
**disabled by default**. This removes model-input CPU transfers but has not
improved complete export time in the measured configuration.

The existing 960×96 RGBA8 model textures retain their quantization, alpha test
and orientation. GLES packs raw RGB FP16 into RKNN-owned DMA buffers; the model
keeps its own normalization. The runtime allocates three input pairs (3,317,760
bytes) once, without host model-input image/tensor buffers in this mode. Preparation
still returns seam and motion images for the existing CPU temporal algorithm.

`acquireDmaInput()` returns an opaque single-use lease. Pass it to
`GpuComputeSession::prepareAiImages`, then consume the returned `native_model`
with `predictDmaInput()` or `DjiAiOverlapStitcher::estimatePrepared`. Acquisition
may overlap one inference call. Other model calls, initialize, reset and
destruction remain serialized. Copies retain the same reservation; pool
exhaustion, repeated preparation/consumption and foreign or reset-model inputs
are rejected. Host `predict`/`predictImages` calls are unsupported in this mode;
use a separate model for CPU reference comparisons.

A native fence follows GPU writes and retains allocation owners until completion.
The inference thread waits on that fence without calling EGL. Input leases also
retain the originating RKNN context across reset or abandoned preparation.
The EGL import cache retains allocation fds independently of reservation owners,
including when the video allocation cache is disabled, so it cannot exhaust the
model's three-slot pool by retaining old frame reservations.
Dropping the last input copy waits for its fence, releasing the reservation even
if a GLES submission queue still owns the completion object.

On Rock 5B, 32 generated resident input pairs matched the regular FP16 output
bit for bit; seam/motion pixels also matched. Tests cover packed/unpacked small
image readback, unusual motion grids, video allocation cache on/off, copied
leases, pool exhaustion/recovery, duplicate operations, foreign models and reset.
The actual 455-frame AFBC export retained the previous output hash. Interleaved
full exports averaged **10.922 seconds** with regular input and **11.078 seconds**
with GPU-written input; the 9.1-second source is still slower than realtime.

Those measurements used one-frame lookahead. Optional
`PSK_DMA_AI_LOOKAHEAD=2` prepares N+2 during N's CPU compensation while retaining
the existing three input slots and ordered inference. With GPU input and
`PSK_CPST_BIG_CPU=1`, a later interleaved full-export comparison averaged
**10.672 seconds** versus **10.911 seconds** for the original configuration;
the TUI took **10.908 seconds**, with identical output hashes. Realtime is still
unmet. Two-frame lookahead with regular input was slower, so it remains opt-in.
The optional CPU preference selects the highest reported `cpu_capacity` only
within the worker's existing allowed mask, restores that mask afterward and
falls back unchanged when topology/affinity is unavailable. Its independent
whole-export benefit is not established; it defaults off.

```sh
PSK_RKNN_GPU_INPUT=1 PSK_RKNN_NATIVE_INPUT=0 \
  PSK_DMA_AI_LOOKAHEAD=2 PSK_CPST_BIG_CPU=1 \
  PSK_DMA_DIRECT_MESH=1 PSK_GLES_EDGE_STATISTICS=1 PSK_GLES_ORDINARY_STATISTICS=1 \
  python3 examples/stitch-tui/stitch.py /home/flange/test.OSV output.mp4 \
  --dma-buf --dma-input afbc --async-gpu \
  --rknn-model build/ordinary-fp16.rknn --seam-width 960

build/linux/pano_test_gles_resident_images \
  --native-input-only --rknn-model build/ordinary-fp16.rknn
```

Use `tools/benchmark_export.py` for repeated measurements so temporary videos
are deleted after hash/metadata checks. Logs and metrics are retained under
`build/benchmarks/*-rknn-dma-sdk-*`; this is not an original-algorithm precision,
Main10 output or audio acceptance result.

## Optional core selection

`PSK_RKNN_CORE_MASK` is read at model initialization: `1` selects core 0,
`3` selects cores 0/1, and `7` selects cores 0/1/2. Unset keeps the existing
three-core default. Other values fail before allocating the model context.
The selected cores appear in the runtime log. This does not quantize the model,
change its graph, or alter the input/output tensor contracts.

On the same 455-frame 4K50 clip with asynchronous DMA and direct mesh projection,
two-core runs took 13.042 and 13.072 seconds; the interleaved three-core run took
13.257 seconds. All encoded files matched the existing fast-path SHA-256.
Two cores plus native FP16 inputs took 13.041 seconds, with no further confirmed
benefit. This small workload-specific difference is not a real-time result;
three cores remain the default. The native-input and actual MPP/DMA lookahead
lifecycle checks also passed with two cores.

```sh
PSK_RKNN_CORE_MASK=3 PSK_DMA_DIRECT_MESH=1 \
  python3 examples/stitch-tui/stitch.py /home/flange/test.OSV output.mp4 \
  --dma-buf --dma-input nv15 --async-gpu \
  --rknn-model build/ordinary-fp16.rknn --seam-width 960
```

See the [performance handoff](../../docs/rock5b-performance-handoff.md) for
per-run logs and temporary-output cleanup. The standalone
`rknn_benchmark_ordinary` also accepts mask `3`; its existing automatic mask `0`
remains a diagnostic option of that tool only.

## Explicit INT8 experiment

The default model remains unquantized FP16. The Linux SDK also exposes
`DjiAiInferenceBackend::rknn_int8` / `initializeRknnInt8()` and the exporter/TUI
option `--rknn-int8-model`. This keeps the entire graph and frame sequence but
changes numerical precision. It is not a 1:1 reference result. FP16 and INT8
initializers reject each other's model I/O types; INT8 requires finite affine
INT8 tensors with the ordinary names and dimensions. Images use UINT8 pixel
input (including alpha masking); the generic float API retains fractional pixels.
The runtime dequantizes the logical NCHW output to float, which the SDK rounds
into its half flow storage. `PSK_RKNN_NATIVE_INPUT=1` is a separate FP16-only
experiment and is rejected in INT8 mode.

Build and calibrate on the board, using the SDK's actual prepared inputs:

```sh
build/rknn-venv/bin/python tools/nn/calibrate_ordinary_int8.py \
  /home/flange/test.OSV build/ordinary-int8-experimental.rknn
```

The tool defaults to the existing `build/ordinary-fp16.onnx`,
`build/ordinary-fp16.rknn`, `build/linux/pano_stitch_linux`, resource snapshot and
`build/rknn-runtime/rknn_api.h`; all paths have explicit override options.
It preloads `rknn_capture_inputs.cpp` **only into this SDK export**, observing
its public `rknn_inputs_set` calls without modifying pixels. It samples every
30 frames, up to 16 pairs, saves RGB NCHW `[1,3,96,960]` raw pixel values, and
compiles channel-wise `w8a8` with the graph's existing normalization. This uses
Rockchip's [multi-input calibration API](https://github.com/airockchip/rknn-toolkit2/blob/master/rknn-toolkit2/examples/functions/multi_input/test.py).
The supplied 455-frame clip yielded 16 pairs. This single-clip calibration is
an experiment, not a representative calibration corpus for all scenes.

Video, input tensors, NPY copies, helper library and compiler scratch data use
temporary directories and are removed after success or failure. Retained evidence
under `build/benchmarks/int8-calibration-*/` includes source hashes, input sample
hashes, nested export validation and compilation logs. The model is published
without overwriting an existing file. `--expected-fp16-sha256` optionally verifies
that capture leaves a known baseline export unchanged. Hard process termination
or power loss can still leave a temporary directory; inspect running processes
before deleting any such directory.

For a separately prepared, broader calibration corpus, use:

```sh
build/rknn-venv/bin/python tools/nn/rknn_build_ordinary.py \
  build/ordinary-fp16.onnx calibrated-int8.rknn --quantization-dataset dataset.txt
```

Each nonempty row names two existing prepared NCHW `.npy` files, with relative
paths resolved against the dataset file's parent. Whitespace in paths is not
supported. Omitting this option preserves FP16 compilation. Compiler scratch
files are isolated in both modes and final publication is atomic.

```sh
PSK_DMA_DIRECT_MESH=1 PSK_RKNN_CORE_MASK=1 \
  python3 examples/stitch-tui/stitch.py /home/flange/test.OSV panorama.mp4 \
  --dma-buf --dma-input nv15 --async-gpu \
  --rknn-int8-model build/ordinary-int8-experimental.rknn --seam-width 960
```

On this full 3840×1920, 50 fps, 455-frame clip, single-core INT8 took
12.822 / 12.901 seconds versus a same-round three-core FP16 control of
13.338 seconds. Earlier two-core FP16 runs were already 13.042 / 13.072 seconds,
so the overall gain is modest. The single-model synthetic benchmark's roughly
2× improvement does **not** translate to a 2× export improvement. NN inference
was largely hidden by lookahead; measured GPU preparation/statistics and CPU
compensation remain on the critical path. No real-time claim is made.

A complete decode verified all 455 frames. PSNR against the existing FP16 fast
export was 44.07 dB average (38.08 dB minimum frame), and a frame at index 230
was inspected for orientation and colors. This is limited comparison with our
FP16 path, not broad scene coverage or DJI Studio fidelity acceptance.

The input transport benchmark additionally accepts `fp32`, `uint8` or
`native_int8` after its existing arguments. It validates alternative transport
against that same model's FP32 API before reporting timing. Native INT8 did not
outperform regular UINT8 input in the synthetic measurement, so SDK INT8 uses
regular UINT8. Its timing includes input/run/output, but excludes initial packing.

```sh
build/linux/pano_test_rknn_native_input build/ordinary-int8-experimental.rknn --int8
PSK_DMA_DIRECT_MESH=1 build/linux/pano_test_dma_lookahead /home/flange/test.OSV \
  --resources resources/dji-studio/1.2.11-build28782 \
  --rknn-model build/ordinary-int8-experimental.rknn --int8 --async-gpu
```

These manual tests cover precision rejection, image/float API alternation,
RGBA/BGRA, padding and alpha thresholds, invalid-input recovery, reset/replay,
and actual MPP/GLES asynchronous lookahead lifetime. They create no videos.
