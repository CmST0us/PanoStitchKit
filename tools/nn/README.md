# Ordinary 1.2.11 model portability research

## Current production performance path (2026-09-09)

The complete ordinary graph now runs in the Linux C++ stitcher through MNN
3.6.1, with native CPU ARM82 arithmetic. `export_ordinary_mnn.py` builds a
serialized model from resources already resident on the conversion machine;
the SDK runtime uses C++ only. `--packed-convolutions` preserves NC4HW4
activations, and `--native-interp-helper` uses the compiled
`optimize_mnn_interpolation.cpp` helper for half-pixel bilinear nodes.

On Rock 5B, `benchmark_mnn.cpp` measured 50.98 ms for the expanded graph and
42.34 ms for the packed graph (4 threads, generated inputs). The latter also
completed a 455-frame MPP/RGA/GLES/AI/EIS export. This is a performance path,
not a bit-exact Core ML claim. Build commands and full export measurements
are in [the deployment record](../../docs/rock5b-deployment.md).

The sections below retain earlier research results; statements about pending
full-graph integration describe those earlier stages.

`ordinary_mil.py` decodes fingerprint-locked graph/weights from the checked-in
1.2.11 resources and executes the graph with NumPy. It loads no DJI runtime and
requires no Core ML. This is a research backend, not the production model API.

The graph contains 558 constants and 154 operations: 77 convolutions, 49 ReLUs,
11 additions, 5 concatenations, 4 multiplications, 4 bilinear upsamplings,
2 casts and 2 subtractions. Weight record metadata and declared shapes are checked.
Every output is converted to its MIL dtype. Convolution currently accumulates in
FP32, with FP16 stored between operations; this is a candidate policy, not a
reconstruction of the system Core ML accumulation order.

With Python and NumPy installed:

```sh
python3 tools/nn/ordinary_mil.py \
  resources/dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc \
  --zero-output build/ordinary-zero.npz
python3 tools/nn/compare_ordinary.py \
  resources/dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc
```

The comparison implements the first three existing native input fixtures and
reads the unchanged native hashes. Exit 1 means numerical mismatch, not success.
On 2026-09-09 macOS NumPy execution completed all three pairs, but all six output
hashes differed. Zero input also produced finite tensors of the declared shapes.
No tolerance was substituted for the half-bit requirement. Full MNN graph conversion remains unverified; the later section records Linux
execution of the research MNN convolution backend.

Next use this reader to construct an equivalent MNN graph, and compare intermediate
convolution and interpolation results with system Core ML before connecting a
candidate to the production stitcher. The legacy portable MNN model is a different
graph and cannot stand in for this one.

## Native raw output and MNN convolution comparison

Build the research dumper against an existing macOS SDK build:

```sh
c++ -std=c++17 -O2 -Iinclude tools/nn/dump_coreml_reference.cpp \
  build/sdk/libpanostitchkit.a -framework CoreML -framework Foundation \
  -framework Metal -framework MetalPerformanceShaders -lz -o build/dump_coreml_reference
build/dump_coreml_reference MODEL_DIRECTORY build/ordinary-reference-all-native all
python3 tools/nn/compare_ordinary.py MODEL_DIRECTORY \
  --reference build/ordinary-reference-all-native
```

The output directory must not exist. `--reference` verifies all six files against
the original hashes **before inference**, then reports half-bit mismatch count,
maximum/mean absolute error and RMSE. A different Core ML policy or restricted
hardware/cache access may produce different outputs: the local sandbox run did
so, while unrestricted `all` matched all six native hashes. Never replace the
native goldens with such output or use it as an accepted reference.

`mnn_convolution.py` runs all 77 convolutions through open-source MNN CPU; other
operators and explicit FP16 boundaries remain in the research executor. This
isolates convolution arithmetic and does not serialize an entire MNN graph.
Each convolution currently uploads and reads CPU arrays, so timings are not a
production inference benchmark. Install dependencies in a project venv:

```sh
python3 -m venv build/nn-port-venv
build/nn-port-venv/bin/python -m pip install MNN==3.6.1 numpy
build/nn-port-venv/bin/python tools/nn/compare_ordinary.py MODEL_DIRECTORY \
  --reference build/ordinary-reference-all-native --convolution mnn-high
# Separate process to compare FP16-capable low precision policy:
build/nn-port-venv/bin/python tools/nn/compare_ordinary.py MODEL_DIRECTORY \
  --reference build/ordinary-reference-all-native --convolution mnn-low
```

The backend uses explicit CPU precision configuration and CAFFE explicit padding,
with NCHW/NC4HW4 conversions, following the [MNN Expr API](https://mnn-docs.readthedocs.io/en/2.9.6/pymnn/expr.html).
Local comparison across 276,480 output values on 2026-09-09:

| Convolution | Half mismatches | Maximum absolute error | Mean absolute error |
|---|---:|---:|---:|
| NumPy FP32 | 256,292 | 0.125 | 0.002710 |
| MNN 3.6.1 CPU high | 253,553 | 0.121094 | 0.002390 |
| MNN 3.6.1 CPU low | 269,227 | 0.34375 | 0.008832 |

All comparisons failed the exactness gate. These errors are raw model-flow units,
not final panorama pixel errors. Low precision is not a fidelity fix; high
precision alone is insufficient. Intermediate layer alignment is still required.


## Rock 5B verification

The board now has `python3.12-venv` and an isolated `build/nn-port-venv` with
MNN 3.6.1 / NumPy 2.5.3. `test_mnn_convolution.py` passes exact small-integer
layout checks for dense/depthwise convolution with stride and padding in both
precision modes; unsupported non-depthwise grouped convolution is rejected.
The locked graph only uses dense/depthwise convolutions.

The adapter retains both NumPy buffers and MNN expression variables until output
readback. Temporary expression lifetime broke the small low-precision tests
before this fix; the full model comparisons were rerun after the fix.

On Rock 5B, all three full model input pairs completed with MNN CPU high precision.
All six output hashes match the macOS MNN high-precision run, while all still fail
the native golden gate. Per-pair research inference was 0.8396, 0.7579 and 0.7563
seconds, including per-layer CPU transfers and other NumPy operators. This is not
a full stitched-video or serialized-MNN performance result. Board log:
`build/ordinary-mnn-high-errors.log`; local copy `build/ordinary-mnn-high-rock5b.log`.

Remaining work includes intermediate native layer comparisons, exact arithmetic,
full graph execution without layer readbacks, and connection to GPU seam stages.

## Rebuilt Core ML graph and first numerical divergence

`rebuild_coreml.py` uses public coremltools 9.0 to rebuild the parsed graph with
its exact constants, tensor shapes and dtypes. On the current Mac, its six final
output hashes match the unchanged native goldens. This independently validates
the reader/weight interpretation for these fixtures. The rebuilt model remains
an Apple research oracle, not a Linux runtime dependency.

```sh
build/nn-port-venv/bin/python -m pip install coremltools==9.0
build/nn-port-venv/bin/python tools/nn/rebuild_coreml.py MODEL_DIRECTORY \
  build/ordinary-rebuilt-taps --tap input_4_cast_fp16 \
  --tap var_70_cast_fp16 --tap var_86_cast_fp16
build/nn-port-venv/bin/python tools/nn/compare_taps.py MODEL_DIRECTORY \
  build/ordinary-rebuilt-taps --convolution mnn-high --half-rounding normalization-away
```

Adding these three intermediate outputs still preserves all six final native
hashes. Every generated experiment includes `validation.json`; intermediate
comparison rejects experiments whose final outputs do not match. It also hashes
the saved final tensor bytes itself, rather than trusting the flag alone.
Coremltools' Python proxy returns FLOAT16 output as float32: the tool checks the
model's FLOAT16 declaration and exact half representability before recovering bits.

For all three fixture pairs, the first concatenated normalized input has 34,560
mismatches out of 552,960 values under default ties-to-even half rounding. Both the
multiply and subtract match exactly when their halfway values round away from
zero. The fixture inputs collectively cover every integer pixel code 0..255;
this does not prove the policy for arbitrary fractional inputs or other layers.
`test_half_rounding.py` separately verifies every adjacent finite positive half
midpoint and its negative mirror, both sides of each midpoint, and all exact
finite half values including signed zero. It passes on Mac and Rock 5B.

The research executor now has explicit `even`, `away`, and `normalization-away`
policies; the last applies the candidate only before the first convolution.
The default is unchanged. Applying ties-away everywhere did not solve the model.
With normalization-only adjustment, MNN high still mismatches 250,920 of 276,480
final half values; maximum absolute model-flow error is 0.11328125, mean 0.002621.
The first convolution/ReLU also still differs. These results narrow the next work
to convolution arithmetic; they do not justify connecting this candidate to the
production 1:1 API. Local records are in `build/ordinary-rebuilt-taps`,
`build/ordinary-mnn-away-taps.log` and `build/ordinary-mnn-normalization-away.log`.

## First-convolution arithmetic isolation

`probe_conv_arithmetic.py` consumes the already validated normalized-input tap,
so normalization error cannot contaminate this experiment. It checks native
final hashes in every reference archive and validates first-layer shapes before
comparing complete first convolution/ReLU outputs (737,280 half values per trial).

```sh
OPENBLAS_NUM_THREADS=4 build/nn-port-venv/bin/python \
  tools/nn/probe_conv_arithmetic.py MODEL_DIRECTORY build/ordinary-rebuilt-taps \
  > build/ordinary-first-conv-arithmetic.json
```

On the three existing fixtures, 2026-09-09:

| Arithmetic candidate | Trial 0 mismatches | Trial 1 | Trial 2 |
|---|---:|---:|---:|
| FP64 sum and bias, half ties-even | 62,358 | 56,412 | 64,096 |
| Products/bias rounded to 2^-15, half ties-away | 95,434 | 92,780 | 96,219 |
| Products/bias rounded to 2^-16, half ties-away | 2,281 | 3,026 | 3,614 |
| Products/bias rounded to 2^-17, half ties-away | 68,675 | 65,059 | 69,836 |

The fixed-step candidate rounds each product and the bias to a signed integer
with the stated fractional bits, ties away from zero, then accumulates exactly
in int64 and converts back to half. This is an arithmetic hypothesis, not a
claim that ANE uses this hardware implementation. The 2^-16 candidate reduces
mismatches from 182,866 to 8,921 across 2,211,840 first-layer values, with maximum
absolute error 0.0009765625. **It still fails strict equality.** No candidate was
selected automatically or connected to the production SDK. A first-layer match
would not prove that the same step applies to other layer ranges.

Exploratory accumulator-order, reduced-mantissa, product-half-rounding and weight
flush candidates did not yield exact results. The reproducible tool retains the
full first-layer comparisons above rather than selecting a subset that looks best.

Rock 5B reference-data transfer for this new experiment was rejected by automatic
approval review pending authorization for the derived intermediate tensors.
The prepared local archive directory is `build/ordinary-conv-taps-compressed`
(715,819 bytes, deterministic synthetic fixture inputs, not captured video).
This arithmetic experiment is verified locally only; do not count it as a board
comparison until the reference transfer is authorized and the test actually runs.

## First-convolution exponent boundary resolved (local)

The standalone convolution is not interchangeable with the same operation inside
the full graph: passing the normalized feature as a model input produced 572,510,
583,515 and 580,127 preactivation mismatches. Retaining the **original normalization
prefix** before that convolution instead matched every preactivation half value
for all three existing fixtures (2,211,840 values). The compiler's range analysis
or backend selection is a possible explanation; this experiment does not prove
which compiler decision caused the change.

```sh
build/nn-port-venv/bin/python tools/nn/rebuild_coreml.py MODEL_DIRECTORY \
  build/ordinary-first-conv-preactivation --tap input_4_cast_fp16 \
  --tap input_61_cast_fp16 --tap var_70_cast_fp16
build/nn-port-venv/bin/python tools/nn/isolate_first_conv.py MODEL_DIRECTORY \
  build/ordinary-first-conv-preactivation --preserve-normalization --impulses
OPENBLAS_NUM_THREADS=4 build/nn-port-venv/bin/python \
  tools/nn/probe_conv_arithmetic.py MODEL_DIRECTORY \
  build/ordinary-first-conv-preactivation --preactivation
```

The first command still matches all six native final hashes. The isolation tool
checks the prefix against those validated taps before running impulses. Impulse
inputs place one integer code at a time into otherwise 127.5-valued raw input
(which normalizes to zero); sampled receptive fields do not overlap. They cover
all 54 input-channel/kernel-position combinations, 256 codes and 32 outputs.

The matching first-layer candidate now does:

1. Read each operand's half exponent field, clamp that field to at least 1,
   then subtract 15. A subnormal therefore uses effective exponent -14 without
   renormalizing its mantissa. This was refined by the second-layer test below.
2. Zero the product if the sum of these exponents is below -16.
3. Otherwise round the exact product to a 2^-16 step, nearest ties away from zero.
4. Round the bias to the same step, accumulate exactly, then round output to half
   with ties away from zero.

`fixed_product_sum(..., fractional_bits=16, flush_exponent_below=-16)` implements
this research rule. Using actual product magnitude as an underflow threshold or
normalizing subnormal exponents gave incorrect results. Without the exponent
gate, impulse comparison had 262 mismatches; with it **all 442,368 contributions
match**, and all three complete signed first-layer outputs also match exactly.
ReLU output matches independently. This remains evidence for this locked first
layer and these inputs, not for every layer or all possible inputs.

Records: `build/ordinary-prefix-first-conv.json`,
`build/ordinary-first-conv-signed-gate.json`, and
`build/ordinary-first-conv-impulses-gate.json`. The arithmetic sweep intentionally
returns 1 while any compared policy fails; inspect the named exponent-gate/away
rows, not the process exit code as an all-policies success claim. The impulse
verification exits 0 only after its baseline and all contributions match.

All new tensor reference work remains local. The previously rejected transfer to
Rock 5B has not been retried or worked around; authorization is still pending.

## C++ first-layer kernel

`src/pis_flow_ai_fixed16.cpp` is now compiled into the SDK, behind the internal
`ordinaryFirstConvFixed16` entry. It consumes normalized half NCHW input and the
first layer's half weights/bias, returning signed half output. It does not replace
the public full-model API. The fixed geometry is [1,6,96,960] -> [1,32,48,480],
3x3 kernel, stride 2, zero padding 1. Shape, finite values, normalized input range
and finite output are checked. Input storage is unchanged.

The integer product and half-output helpers in `src/internal/nn_fixed16.hpp`
implement the verified first-layer arithmetic without platform float rounding.
The convolution uses the existing row parallelism. `panostitchkit_nn_fixed16_tests`
checks 1,079,296 finite operand combinations against an independent exact double
reference, plus fixed-point/half midpoints, subnormal results and overflow.

```sh
cmake -S . -B build/sdk
cmake --build build/sdk --target pano_verify_first_conv panostitchkit_nn_fixed16_tests -j6
ctest --test-dir build/sdk -R '^panostitchkit_nn_fixed16_tests$' --output-on-failure
build/nn-port-venv/bin/python tools/nn/export_first_conv_fixture.py MODEL_DIRECTORY \
  build/ordinary-first-conv-preactivation build/ordinary-first-conv-cpp-fixture
build/sdk/pano_verify_first_conv build/ordinary-first-conv-cpp-fixture
```

The exporter refuses existing output and validates final native hashes before
writing any fixture. This locally generated data has not been transferred to the
board. The C++ verifier compares all 2,211,840 signed output halves directly and
also tests invalid/nonfinite/out-of-range input rejection. All three trials passed
locally. First-layer timings were 0.0170, 0.0166 and 0.0160 seconds on the current
Mac, not a whole-model or video-export benchmark. Subsequent layers and the full
Linux model API still require implementation and validation.


## Second and third convolutions (local)

`probe_conv_arithmetic.py --conv-index N --fractional-bits 16 --preactivation`
now selects a dense convolution from the locked graph (index 0 is the first).
The added second/third preactivation taps preserve all six final native hashes.
The third layer's 1x1 convolution matched the original arithmetic on all fixtures.
The second layer's 3x3/stride-1 output initially retained 180 negative mismatches
in trial 2, while all ReLU outputs matched. This was not accepted as signed parity.

That discrepancy disambiguated half subnormal exponent handling: using stored
field 0 minus 15 had happened to pass the first-layer tests; the correct matching
candidate uses `max(field,1)-15`, giving -14 for subnormals without renormalizing
their mantissa. The C++ helper and Python diagnostic now use this rule. A specific
regression checks `0x03ff * 0x3400` quantizes to +1 fixed unit and the signed mirror
to -1; the old rule returned zero. The million-product test and first-layer signed
reference comparisons were rerun and passed after the correction.

The SDK now also provides internal `ordinarySecondConvFixed16` and
`ordinaryThirdConvFixed16`, with fixed audited geometry and nonnegative ReLU input
validation. All three layers return signed preactivations. Their shared integer
kernel is not installed as a complete model executor and makes no claim about the
remaining 74 convolutions.

```sh
# Generate the reference once; this uses local Core ML only.
build/nn-port-venv/bin/python tools/nn/rebuild_coreml.py MODEL_DIRECTORY \
  build/ordinary-conv2-conv3-taps --tap var_70_cast_fp16 \
  --tap input_23_cast_fp16 --tap var_86_cast_fp16 \
  --tap input_25_cast_fp16 --tap var_100_cast_fp16
# Export each layer only after native final hash checks pass.
build/nn-port-venv/bin/python tools/nn/export_first_conv_fixture.py MODEL_DIRECTORY \
  build/ordinary-conv2-conv3-taps build/ordinary-second-conv-cpp-fixture --conv-index 1
build/nn-port-venv/bin/python tools/nn/export_first_conv_fixture.py MODEL_DIRECTORY \
  build/ordinary-conv2-conv3-taps build/ordinary-third-conv-cpp-fixture --conv-index 2
build/sdk/pano_verify_first_conv build/ordinary-second-conv-cpp-fixture 1
build/sdk/pano_verify_first_conv build/ordinary-third-conv-cpp-fixture 2
```

The verifier retains its original target name for compatibility and accepts layer
index 0, 1 or 2. Across the three fixtures, the three C++ stages matched **6,635,520
signed half values**, with no mismatches. The shared-kernel timings on the current
Mac were approximately 19–20 ms / 106–108 ms / 16–17 ms for layers 1/2/3. These are
individual CPU stages, not full model or panorama throughput. Logs/records:
`build/ordinary-second-conv-effective-exponent.json`,
`build/ordinary-third-conv-effective-exponent.json`, and `build/nn-prefix-build.log`.
No newly generated tensor fixtures were transmitted to Rock 5B.
# 全图 C++ 卷积与上采样定位

**Linux 公共模型入口和板上验证：** `pis_flow_ai_coreml_portable.cpp` 已替换非 Apple
ordinary stub，仅实现锁定的 `all` 参考策略。其他策略拒绝而不近似替代。
`pano_verify_ordinary_cpp` 现覆盖五组样例（加入 RGBA/BGRA portable packing），
十个原版最终哈希在 Rock 5B 均通过。前三组板上耗时 7.46–7.52 秒/对，尚未实时。
源码已部署，板上使用原先已有模型资源，没有新增中间参考张量传输。
`panostitchkit_ordinary_portable_tests` 验证公共入口、非法输入、策略、reset/reinit；
Apple 上显式编译 portable 类实现，以便与 Linux 使用相同代码。

**独立 C++ 图执行已可验证：**

```sh
cmake -S . -B build/sdk
cmake --build build/sdk --target pano_verify_ordinary_cpp -j 4
build/sdk/pano_verify_ordinary_cpp \
  resources/dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc
```

内部 `OrdinaryModel` 直接校验/解码锁定的 MIL 与权重资源，C++ 调度全部 154 个算子，
最后使用后释放中间张量。运行时无需 Python、Core ML、MNN 或 DJI 私有库。
前三组输入六个原版最终哈希均匹配；记录 `build/ordinary-standalone-cpp.log`。
该测试不覆盖其余图像打包样例、任意输入或 Rock 5B 性能，尚未替换 Linux 产品入口。

`generate_ordinary_graph.py` 仅在开发时生成 `src/internal/ordinary_graph.inc`，
解析过程先校验锁定指纹；输出结构、常量位置和 MIL 字面常量，权重 blob 保持外置。
生成结果已做再生成一致性检查；运行时同样校验两个原始资源的 SHA-256，拒绝错版。
本机独立验证约 1.57–1.59 秒/输入对，不代表板上拼接性能。以下为此前逐步移植记录。

**当前 C++ 算子覆盖：** 研究执行命令同时传入 `--convolution cpp-fixed16`
`--upsampling cpp-fixed16 --elementwise cpp --half-rounding away` 后，全部计算算子
均调用内部 C++ 内核，六个最终原版哈希仍匹配。记录
`build/ordinary-all-cpp-operators.json`。Python 仍负责模型解析、图调度、缓冲和类型
检查；这不是独立 C++ SDK 模型入口。新增 elementwise 内核覆盖当前图实际使用的
右侧 scalar/equal-shape 运算及 batch-one NCHW 通道连接，其他广播不在接口范围内。

上采样现也可使用 SDK 内部 C++ 内核：将下面最终校验命令的
`--upsampling fixed16` 换成 `--upsampling cpp-fixed16`。记录
`build/ordinary-cpp-conv-upsample.json` 的六个原版输出哈希全部匹配。
`ordinaryUpsampleFixed16` 检查有限输入、NCHW batch-one、2 倍尺寸及分配上限；
其他逐元素算子和图执行器仍是 Python。

跨语言边界回归：
`build/nn-port-venv/bin/python tools/nn/test_cpp_upsampling.py build/libpano_fixed16_research.dylib`。
该测试覆盖 157,744 个有符号 normal/subnormal 值和不同尺寸，只验证 C++ 与已对齐
的 Python 算术规则一致，不能替代完整原版哈希验收。

**最新结果：** 定点上采样候选接入研究执行器后，前三组输入的六个最终原版哈希
全部匹配，276,480 个 half 值零差异。卷积使用 C++ 内核，上采样及其他运算仍为
Python/NumPy；尚非完整 C++ SDK，也未证明任意输入或板上性能。

规则是 float32 align-corners 坐标、half 偶数舍入的插值比例及其补数、
带有效指数下溢判定的 `2^-16` 乘积量化，先水平后垂直两步插值，
两步累加结果均以中点远离零方式转 half。系数舍入与累加结果舍入不能混用。
`--split-fixed-rounding` 的 32 个候选中仅
`float/half/fixed16-gate/even:away:away` 匹配所有 345,600 个插值参考值。
以下命令验证最终输出，不依赖中间参考或 Core ML 运行时：

```sh
build/nn-port-venv/bin/python tools/nn/compare_ordinary.py \
  resources/dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc \
  --reference build/ordinary-reference-all-native --convolution cpp-fixed16 \
  --cpp-library build/libpano_fixed16_research.dylib --half-rounding away --upsampling fixed16
```

记录：`build/ordinary-cpp-fixed16-upsampling.json`，本机 1.88–2.02 秒/输入对。
下面保留此前未启用定点上采样时的失败数据，方便区分实验配置。

研究桥接库可在 macOS 构建（Linux 使用 `-shared -fPIC -pthread` 替换 `-dynamiclib`）：

```sh
c++ -std=c++17 -O3 -dynamiclib -Iinclude tools/nn/fixed16_bridge.cpp \
  src/pis_flow_ai_fixed16.cpp -o build/libpano_fixed16_research.dylib
```

`compare_ordinary.py` 和 `compare_taps.py` 支持
`--convolution cpp-fixed16 --cpp-library build/libpano_fixed16_research.dylib --half-rounding away`。
全部 77 个卷积已使用 SDK 内部 C++ 内核执行，其他算子仍是 NumPy。
三组最终输出 196,939 / 276,480 half 位模式不匹配，最大绝对误差 0.02734375。
本机耗时约 1.97–2.01 秒/对；不是 Rock 5B 或整段导出的性能数据。

`build/ordinary-upsampling-checkpoints` 保存四处上采样的输入和输出参考，
重建图的六个最终哈希通过原版校验。两路第一处上采样输入在三个样本中均匹配，
输出存在差异。后两处输入已包含传播误差，故单独从参考输入运行插值：

```sh
build/nn-port-venv/bin/python tools/nn/probe_upsample_arithmetic.py \
  resources/dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc \
  build/ordinary-upsampling-checkpoints > build/ordinary-upsampling-arithmetic.json
```

该诊断比较 336 个候选（四种坐标策略、六种权重策略、七种运算次序、两种舍入）。
每个候选检查 345,600 个 half 值。当前最佳仍有 114,305 个位模式不匹配，
最大绝对误差 0.00390625；退出码 1 表示没有全匹配候选。不会自动选用最佳近似。
这些参考和中间张量仅在本机使用，未向开发板传输。
