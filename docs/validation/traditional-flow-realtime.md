# Ordinary PISFlowAB: M1 Max real-time target

Real-time means export wall time divided by video duration equals 1. For this
50 fps source the budget is 20 ms per output frame, including decode, stitching,
rotation, and encoding. Report 4K and 8K output separately.

## Measurement

Machine: Apple M1 Max. Build: `macos-dev`, Release (`-O3 -DNDEBUG`).
Input: local `3 8k50p Dlog-M iso max 800.OSV`, two 3840x3840 streams at 50 fps.
Export: first 100 frames, ordinary non-AI flow, default HEVC/Main10 settings.
FFprobe confirms the 4K output contains 100 frames and has a 2.000000 s duration.

```sh
/usr/bin/time -p build/macos-dev/bin/pano-export "$INPUT" "$OUTPUT" \
  --resources /Users/eki/Project/AI/PanoStitchKit/resources/dji-studio/1.2.11-build28782 \
  --output 3840x1920 --frames 100 --overwrite
```

| 4K output version | Wall seconds | Frames/s | Export time / video time |
| --- | ---: | ---: | ---: |
| `4b50a85`, before this round | 77.04 | 1.30 | 38.52 |
| Metal Cylinder, grid-only flow, parallel warp | 48.34 | 2.07 | 24.17 |
| Plus exposure lookup/column statistics and parallel low-image preparation | 21.24 | 4.71 | 10.62 |

One run per version, including startup; the intermediate run was also sampled
for five seconds to locate the remaining bottleneck. This is not a repeated
steady-state throughput benchmark. The final 4K run is 3.63x faster than the
baseline, but is still 10.62x slower than the 1:1 target.

With the same final code and `--output 7680x3840`, 100 frames took **21.85 s**
(4.58 fps, export/video ratio **10.93**). This is a separate 8K-output run, not
an 8K before/after comparison. The final configuration keeps the input-derived
seam geometry fixed for both output sizes.

## Implemented changes

- Independent Metal ordinary Cylinder fragment with three input textures.
  Shares mesh caching and command batching with CPST, but has no CPST table
  bindings or color-correction operations. The plan's host-mediated connections
  fall from 168,591,360 to 53,821,440 bytes/frame for the 4K configuration.
- Product flow no longer creates three full-resolution diagnostic fields.
  Warp continues to sample the same alignment grid with the same scale factors.
  Public diagnostic APIs retain their default full-field behavior.
- Parallel image warp and low-image preparation, preserving per-pixel sampling,
  rounding, Gaussian accumulation, and error handling.
- Parallel independent exposure-statistics columns, with validation before
  dispatch and unchanged row-order half accumulation within each column.
- Exact 256-entry lookup for repeated UNorm8-to-half normalization, generated
  using the original conversion function.

## Correctness and limits

The ordinary Metal fragment matches the established CPST Metal sampling path
bit-for-bit on the test fixture with correction regions disabled. The ordinary
submission receives only three textures; the CPST shader is used only as a test
reference. Existing CPST adapter tests continue to pass.

CPU/GPU Cylinder outputs are **not** bit-identical. On the initial five-frame
encoded smoke comparison, decoded PSNR was 40.77 dB against the previous CPU
Cylinder output. This includes lossy encoding and is not a raw-render error
bound or proof of equivalence to DJI's native ordinary fragment. Native-oracle
and broader visual validation remain necessary for that claim.

For the subsequent CPU-only optimizations, decoded `framemd5` matches on all
100 frames between `metal-grid-100.mp4` and `optimized-100.mp4`. The automated
traditional seam test also compares three changing frames with independent
temporal states, normal parallel execution versus nested-worker serial
execution, and full diagnostic fields versus grid-only output. Seam bytes,
alignment-grid bytes, and coverage boundaries match.

Validation: Release build and 110 selected regression tests completed without
failure (12 platform-dependent skips). The previously hanging, unrelated
`recipe.highprecision.post_processing` test was excluded explicitly.

## Remaining work toward 1:1

The seam kernel is still a host provider. Its full-resolution warp, exposure,
and multiband passes still traverse host image buffers; PanoRect seams must be
read back and the composed seam uploaded. Reaching 20 ms/frame will require
moving those image passes to Metal, keeping full-resolution seam pixels on the
GPU, and transferring only the small flow grid and compensation statistics
needed by host solvers. Reprofile after each step, and validate numerical
behavior before accepting speed gains. These changes do not claim 1:1 export.
