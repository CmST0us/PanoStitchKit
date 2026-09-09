# Ordinary model on RK3588

These tools convert the model that is already present on the target machine.
They preserve the complete ordinary 1.2.11 graph (77 convolutions and four
bilinear upsampling nodes), and use native FP16 arithmetic without calibration.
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
