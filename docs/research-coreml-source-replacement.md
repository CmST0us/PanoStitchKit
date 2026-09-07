# Source replacement of ordinary NN model execution

## Target and current result

The user selected DJI Studio **1.2.11, build 28782** on 2026-09-06. The installed
1.2.11 private binaries differ from the old 1.1.45 fingerprints. The new resource
snapshot and source fingerprints are in `resources/dji-studio/1.2.11-build28782`.
Historical 1.1.45 Host APIs remain historical; their fingerprints were not relaxed.

`DjiPisFlowAiCoreMlModel` now runs the locked ordinary model through system Core ML,
without loading dInfer, MNN, DualStitcher, ml_fis, or private Metal code. Input is
post-resize NCHW float pixels; output is the two model tensors' original half bits.
The model graph and weights are data. Application-specific resource decoding,
feature construction, model loading, validation and output packing are SDK source.
This is a model stage, not a finished seam stitcher.

On macOS arm64 / Apple M4, system Core ML configured with MLComputeUnitsAll matches
the original 1.2.11 dInfer executor bit-for-bit for five deterministic input pairs (three tensors and two image pairs): **460,800 half values, zero mismatches**. Resource decoding matches
1,564,162 native output bytes including 65 SIMD/tail lengths. Tests run without
any private loaded images and cover reset/reinitialize, altered model data,
missing resources, nonfinite pixels, out-of-range pixels and wrong tensor sizes.
These results are not a promise that different Core ML versions/devices produce
identical bits. Compute policy is explicit because it can change numerical results.

## Native evidence

Reference `libdInfer.dylib` SHA-256:
`41803ee482109bd3c11f4aabc31ce939607a9edf66cc50387331885d455381d3`.
Native arm64 addresses in that exact image:

- `dInfer::DecryptBuffer` at `0x8300`: subtract repeating key bytes modulo 256,
  16-byte NEON groups and scalar tail; the model caller's key is exactly 16 bytes.
- `CoremlExecutorWrapper::LoadEncryptModel` at `0x288d8`, fixed key loaded at
  `0x28f90..0x28fa8` from literal `0x36c95`.
- `dInferCoreMLExecutor LoadModel:...` at `0x2ba60`: MLModelConfiguration's
  computeUnits set directly from the 0..3 BackendIp, then system MLModel loading.
- `Invoke:outputs:` at `0x2dcec`: creates the feature provider, calls synchronous
  `predictionFromFeatures:error:`, stores the returned feature provider.
- `featureValueForName:` at `0x2b384`: CoremlTensorParam ndim at `+0x100`, dims at
  `+0x104`, dtype at `+0x12c`, buffer pointer at `+0x130`; dtype 7 is float32 and
  dtype 4 is float16. The oracle's synthetic input records set only these audited
  fields and pass no output ABI buffers; results are read as public MLMultiArrays.

The source loader validates all five encrypted resource SHA-256 values, decodes
into a unique owned temporary model directory, loads it, and deletes its own files
when reset/destroyed. It does not modify the installed application or source data.
The model contract is fixed: in0/in1 `[1,3,96,960]` float32, out0/out1
`[1,2,48,480]` float16. The graph performs pixel normalization internally and uses
77 convolution operations. This is distinct from the old portable MNN graph;
substituting that graph's approximate float outputs would not satisfy this evidence.

The direct model stage has no temporal inputs. The temporal state in AI Sep is
outside this model and remains a required source replacement, along with product
resize, HWC/CHW conversion, flow postprocessing, CPST and final fusion. The existing
main stitcher still calls a private AI Sep Host and is not yet standalone.

## Reproduce

Offline model test (only system libraries and versioned data):

```sh
make CXX=/usr/bin/clang++ build/panostitchkit_coreml_model_tests build/panostitchkit_model_resource_tests
./build/panostitchkit_coreml_model_tests
./build/panostitchkit_model_resource_tests
```

Oracle runs explicitly against the fingerprint-checked 1.2.11 dInfer library.
No oracle enters the default SDK build:

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude tools/research_coreml_model_oracle.mm \
  src/dji_model_resource.cpp src/pis_flow_ai_coreml.mm \
  -framework Foundation -framework CoreML -framework Metal -framework MetalPerformanceShaders -o build/research_coreml_model_oracle
./build/research_coreml_model_oracle /absolute/path/to/libdInfer.dylib \
  resources/dji-studio/1.2.11-build28782/Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc \
  build/pis_flow_ai_coreml_golden.hpp > build/coreml-model-oracle.log
```

The fixture is written only after full native byte/half comparisons pass. Offline
output fixtures store a hash of every half bit in fixed little-endian order;
resource fixtures store native decoded bytes. Input generation contains no expected
model computation. `tests/test_pis_flow_ai_coreml.cpp` rejects private loaded images
both before and after inference.

## Image input packing (1.2.11)

`packDjiAiCoreMlInput` implements `hwc2chw_compute` from local Metal source,
for already resized 960×96 RGBA8/BGRA8 images. It uses float UNORM texture reads,
tests alpha strictly above 0.5, and multiplies logical RGB by 255 into planar
floats. Alpha byte 128 is valid. Directly casting RGB bytes to float omits the
native UNORM round trip. The original `is_bgr` buffer is unused in this kernel;
texture pixel format supplies the channel mapping.

The fingerprint-locked `tools/research_ai_pack_oracle.mm` compares both formats,
both eyes, and both values of the unused format flag: **2,211,840 floats, zero
bit mismatches**. Fixtures include every 8-bit color/alpha combination, so the
127/128 boundary and all channel values are covered. Offline hashes are in
`tests/ai_pack_golden.hpp`; the SDK never loads the reference metallib.

`DjiPisFlowAiCoreMlModel::predictImages` connects this packing to the system
Core ML model. The model oracle now covers the original three tensor fixtures
and two RGBA/BGRA image pairs. Their input packing is independently checked by
the native Metal oracle above; native dInfer and the local image-to-model path
produce identical half outputs. The five fixtures total 460,800 half values.
No upstream resizing/Gaussian processing or final panorama rendering is implied
by `predictImages`.

```sh
xcrun clang++ -O2 -std=c++17 -Iinclude tools/research_ai_pack_oracle.mm \
  build/libpanostitchkit.a -framework Foundation -framework Metal \
  -framework MetalPerformanceShaders -lz -o build/research_ai_pack_oracle
./build/research_ai_pack_oracle \
  '/Applications/DJI Studio.app/Contents/Frameworks/DualStitcher.framework/Versions/A/Resources/default.metallib' \
  build/ai_pack_golden.hpp
```
