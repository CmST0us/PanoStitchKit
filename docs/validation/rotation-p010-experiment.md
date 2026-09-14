# Rotation → P010 fusion experiment (2026-09-15)

Experimental branch only; **not enabled in the product**. This implements a
standalone Metal provider prototype and an optimized numerical/throughput test.
It does not implement deferred graph output materialization or a production
coordinate-cache lifetime policy.

The existing AIR fragment is linked as a callable sampling helper, retaining its
original operation order. A one-time render using the original 240×120 mesh
captures raster-interpolated coordinates into RG32Float. A compute shader reads
these coordinates, samples using that helper, then executes the existing P010
conversion, generated from the provider-owned shader source. No host/contract
module depends on Metal. Offline compilation stays in the Apple provider build;
it resolves `metal` beside the configured `air-as` executable.

Validation on M1 Max, `macos-dev` Release (`-O3 -DNDEBUG`):

- 256×128, yaw 0 and 0.31; 1024×512, yaw 0.62; 1024×384, yaw 0.93:
  all P010 Y/CbCr words equal, deterministic randomized finite half inputs.
- 7680×3840, yaw 0 and 0.62: all 44,236,800 P010 words equal.
- Boundary checks `no-vendor-headers` and `platform-stub-parity` pass.
- Throughput test alternates the original single-command rotation+packing path
  and fused path. Input/output allocations, coordinate-map creation, upload,
  pipeline warmup, and readback excluded. Commands submit/wait each iteration.
  No parallel builds, exports or tests during measured runs.

| 8K yaw 0.62, 100 iterations per pass | Original ms/frame | Fused ms/frame |
| --- | ---: | ---: |
| pass 1 | 3.022 | 3.084 |
| pass 2 | 2.890 | 3.084 |
| pass 3 | 2.894 | 3.110 |

At yaw zero an initial 30-iteration run gave 2.876 vs 2.842 ms after warmup;
that small gain did not survive nonzero rotation. The coordinate map adds
235,929,600 bytes at 8K. Therefore this route is rejected for the default export
pipeline. Fusion reduces intermediate image traffic but does not guarantee lower
GPU execution time; full-pipeline speedup is **not claimed**. This prototype
remains available for research on a smaller coordinate representation or other
GPU architectures. No 1:1 export claim follows from these tests.

Reproduce:

```sh
cmake --preset macos-dev
cmake --build --preset macos-dev
ctest --preset macos-dev -R '^provider.metal.rotation_p010$' --output-on-failure
build/macos-dev/bin/modules/pano_test_rotation_p010 benchmark
```
