# Ordinary PISFlowAB: M1 Max real-time target

Real-time means export wall time divided by video duration equals 1. For this
50 fps source the budget is 20 ms per output frame, including decode, stitching,
rotation, and encoding. Report 4K and 8K output separately.

Latest 8K input-wakeup evaluation: **1.005:1** averaged over two 1500-frame/
30-second speed-policy exports (30.31 and 30.00 seconds), including startup and
finalization. The matched old-code mean is 30.805 seconds; baseline variability
exceeds the mean improvement, so stable 1:1 is still unproven. Before this change,
a 6000-frame/120-second speed export took 132.39 seconds (**1.103:1**); no new
120-second comparison is claimed. The default encoding policy remains unchanged.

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

## Metal seam composition follow-up

The next implementation keeps the PIS solver and gain-field solver unchanged,
but runs exposure application, dynamic coverage scanning, both 25-tap Gaussian
passes and low/high blending in one Metal command buffer. It uses reusable
buffers, an exact 256-entry binary32 UNorm8 normalization table and 8-bit
Gaussian intermediates (the reference already quantizes at this boundary).
It does not reduce flow resolution, iterations, or multiband quality.

Same machine, source, Release build, and 100-frame/2-second export:

| Configuration | Wall seconds | Frames/s | Export time / video time |
| --- | ---: | ---: | ---: |
| This round's baseline, 8K (`3d9f1f6`, sampled) | 23.74 | 4.21 | 11.87 |
| Metal multiband alone, before precise-division removal | 25.34 | 3.95 | 12.67 |
| Fused Metal composition + normalization lookup, 8K | 10.97 | 9.12 | 5.49 |
| Plus compact Gaussian buffers, 8K | 10.76 | 9.29 | 5.38 |
| Same compact implementation, 4K | 10.56 | 9.47 | 5.28 |

These are individual end-to-end runs including startup. The baseline was sampled
for five seconds; the optimized runs above were not sampled. Relative to the
previous unsampled 8K measurement (21.85 s), the final run is 2.03x faster; relative
to this round's sampled baseline it is 2.21x faster. A multiband-only GPU port was
slower and was not accepted as the final implementation.

A longer 8K run of **500 frames / 10 seconds** took **47.85 seconds**
(10.45 fps, export/video ratio **4.79**). It includes startup and finalization,
but amortizes them across five times as many frames. This is a throughput check,
not a directly paired 500-frame before/after benchmark.

Validation against the current CPU reference:

- 36 exact multiband comparisons: RGBA/BGRA, padded input rows, six sizes from
  1x1 through 7680x584, three band steps, invalid/degenerate coverage intervals.
- 160 fused composition comparisons: arbitrary per-column exposure gains,
  optional per-row alpha curves, device alpha gating and four coverage thresholds.
  Seam bytes and both boundary arrays match exactly.
- Three changing frames with independent temporal states; eight routing cases
  covering compensation on/off, static/dynamic coverage, and non-unit scalar
  gains (which retain the CPU path). Exact seam/boundary comparisons.
- All 100 decoded 8K frame hashes match the baseline export (`next-baseline-100`
  versus `metal-compact-100`). This validates this optimization, not native DJI
  equivalence; the earlier Cylinder caveat still applies.
- 111 selected regression tests completed without failure, with 12 platform
  skips; the same previously hanging `recipe.highprecision.post_processing`
  test remains explicitly excluded.

The ordinary assembly enables this helper when Metal initializes successfully;
otherwise it retains CPU composition. The helper serializes its reusable device
buffers, returns owning images and does not own cross-frame solver state. The
public host-only recipe remains usable without this optional Metal target.

## Exact host exposure follow-up

Two CPU changes target the remaining histogram/statistics cost:

- A normal-range binary16 round-trip shortcut operates directly on binary32
  mantissa bits with a ties-to-even bias. It preserves overflow-to-infinity and
  leaves small/subnormal, large and NaN inputs on the existing software path.
  It neither changes FPCR nor depends on native half support.
- Histogram preprocessing scans eight neighboring columns together to reuse
  pixel cache lines. Each column still accumulates rows in increasing order;
  histogram bins, thresholds, overlap rules and solver parameters are unchanged.

Background desktop load changed during this round, so comparisons use alternating
executables on the same machine rather than only comparing with the earlier
10.76-second result. The baseline executable was rebuilt from the `e14d400`
exposure implementation; the other uses both changes. Neither was sampled.

| Run order, 8K / 100 frames | Wall seconds | User CPU seconds |
| --- | ---: | ---: |
| Baseline A1 | 12.75 | 47.45 |
| Optimized B1 | 10.30 | 36.29 |
| Optimized B2 | 9.90 | 36.29 |
| Baseline A2 | 11.51 | 47.57 |

Mean wall time drops from 12.13 to 10.10 seconds (16.7%, 1.20x throughput).
Mean user CPU time drops 23.6%. These short runs include startup and encode
finalization; two runs per executable are not a broad statistical benchmark.

Validation adds 713,687 exact normal-range rounding comparisons, covering every
finite half value, both signs, all adjacent half-bin boundaries and four million
random binary32 bit patterns (only normal-range inputs take the shortcut).
Special-value fallback routing is checked separately. Histogram tests compare
full tiled output to independent one-column scans across RGB/RGBA/BGRA, padded
rows, partial tiles, alpha boundary values and three difference thresholds.
All 100 decoded frames in B1 match the previous Metal-composition baseline.
The final 500-frame/10-second 8K run took 45.37 seconds (11.02 fps, ratio 4.54),
with 182.89 user CPU seconds. Unlike the alternating short runs, this is not a
paired long-run comparison under identical background load. All 112 selected
regression tests completed without failure (12 skips), with the same unrelated
post-processing test explicitly excluded.

## Warp coordinate reuse

The host warp now computes normalized X coordinates, flow-grid column indices
and horizontal interpolation fractions once per output column. Grid row indices
and vertical fractions are computed once per output row. The per-pixel flow and
image interpolation arithmetic, one-wrap behavior, vertical rejection and byte
rounding remain unchanged. No lower-resolution warp or flow approximation is used.

Alternating 8K/100-frame runs against the exposure-optimized `1bf820d` executable:

| Run order | Wall seconds | User CPU seconds |
| --- | ---: | ---: |
| Exposure-only A1 | 10.53 | 36.66 |
| Cached coordinates B1 | 9.06 | 33.17 |
| Cached coordinates B2 | 8.91 | 33.48 |
| Exposure-only A2 | 9.31 | 36.27 |

Mean wall time drops from 9.92 to 8.985 seconds (9.4%). This is a separate paired
comparison; do not combine it with earlier measurements as a controlled cumulative
speedup. The background desktop load is not fixed.

135 independent scalar-reference cases cover RGB/RGBA/BGRA, padded image and
flow rows, one-pixel and odd image sizes, three flow grids and three scale pairs.
They match both warped images byte-for-byte, with non-finite sampled flow still
rejected. All 100 decoded B1 frames also match the pre-exposure-optimization
Metal-composition baseline.

The final 8K/500-frame export took **43.60 seconds** for **10 seconds of video**
(11.47 fps, export/video ratio **4.36**, user CPU time 167.31 seconds). As above,
the long-run measurement is not an alternating controlled baseline comparison.
All 113 selected regression tests completed without failure (12 platform skips),
excluding the same pre-existing post-processing hang.
All 500 decoded frame hashes also match the previous `metal-compact-8k500`
export, validating the complete 10-second sequence across both CPU optimizations.

## Metal exposure statistics

The ordinary Metal helper now implements the two image-statistics passes used
by `computeExposureGainField`: histogram preprocessing (including comparison
mask generation), then Y/Cr/Cb column statistics. Block analysis, block
aggregation, gain solving, temporal history and gain post-processing continue
to use the existing CPU code. A borrowed optional `ExposureStatisticsComputing`
interface connects these passes; null preserves the original host path.

Both kernels assign a column to a GPU thread and preserve increasing row order.
The shader uses explicit binary16 rounding at the reference's conversion and
accumulation points, precise division where required, and the same float FMA
order. It does not replace float-add-then-half-round with half-precision addition
of an already-rounded operand. Histogram override decisions use the unchanged
host formula. RGB inputs and invalid/unsupported requests retain host validation
and fallback behavior. The helper remains synchronized and returns owning copies;
neither solver history nor caller-owned inputs live in its reusable buffers.

Alternating 8K/100-frame runs against `874c622` (same settings, no profiling):

| Run order | Wall seconds | User CPU seconds |
| --- | ---: | ---: |
| CPU statistics A1 | 9.72 | 33.01 |
| Metal statistics B1 | 8.30 | 20.41 |
| Metal statistics B2 | 6.86 | 20.41 |
| CPU statistics A2 | 8.67 | 33.01 |

Mean wall time drops from 9.195 to 7.58 seconds (17.6%, 1.21x throughput);
user CPU time drops 38.2%. Background desktop load is not fixed and two runs per
version are not a broad statistical benchmark. The earlier histogram-only
experiment also improved throughput, but the final implementation includes both
passes and is measured independently here.

In consecutive 8K/500-frame runs, CPU statistics took **40.93 s** (user CPU
162.33 s) and Metal statistics took **34.41 s** (user CPU 100.84 s). Both outputs
represent 10 seconds of 50 fps video. The new export/video ratio is **3.44**
(14.53 fps); this paired long run reduces wall time by 15.9%, but still does not
achieve the 1:1 target.

Validation adds 108 exact histogram comparisons and 324 exact color-statistics
comparisons, from 1x1 through 7680x584. Coverage includes RGBA/BGRA, padded rows,
black/white/random colors, full/partial coverage, alpha threshold bytes, three
difference thresholds, histogram override enabled/disabled/rejected, and padded
comparison masks with 127/128 selection boundaries. Counts, bins, float sums and
mask bytes match the CPU implementation. The integrated three-frame test also
uses independent exposure temporal states. All 100 decoded B1 frame hashes match
the established Metal-composition baseline.
The complete 500-frame Metal-statistics export also matches all decoded hashes
from the established `metal-compact-8k500` baseline. All 113 selected regression
tests completed without failure (12 platform skips); the same pre-existing
`recipe.highprecision.post_processing` hang remains explicitly excluded.

## Metal full-resolution warp

The ordinary helper now warps both seam images on Metal using the existing
non-AI flow grid. Grid interpolation, image sampling, single horizontal wrap,
vertical rejection and byte rounding retain the host reference behavior.
Normalized axes are computed on CPU to retain its division results; explicit
shader FMA order matches the current macOS Release host implementation. Direct
testing caught and corrected a one-byte difference caused by contracting the
wrong multiply/add pair in the output coordinates. RGB, unsupported requests,
non-finite grids and extreme finite displacement values retain the CPU fallback.
The optional helper's default warp method remains the original CPU implementation.

Alternating 8K/100-frame runs against `84c4e8d` behavior:

| Run order | Wall seconds | User CPU seconds |
| --- | ---: | ---: |
| CPU warp A1 | 8.56 | 19.99 |
| Metal warp B1 | 7.43 | 12.59 |
| Metal warp B2 | 6.16 | 12.57 |
| CPU warp A2 | 7.31 | 20.04 |

Mean wall time drops from 7.935 to 6.795 seconds (14.4%); mean user CPU time
drops 37.1%. Desktop load varies; these are paired measurements, not a controlled
comparison with earlier historical timings.

The final consecutive 8K/500-frame comparison takes **33.93 s** with CPU warp
(user CPU 100.02 s) and **29.55 s** with Metal warp (user CPU 62.48 s). For this
10-second 50 fps clip, wall time drops 12.9%, user CPU time drops 37.5%, and the
export/video ratio is **2.96** (16.92 fps). This is still short of 1:1. Neither
tests nor frame-hash decoding ran concurrently with these timed exports.

The dedicated Metal test repeats all 135 scalar-reference warp cases, including
RGB fallback, padded image/flow rows, odd sizes, three grids and three scale
pairs. Non-finite and extreme finite values also check fallback behavior.
The seam helper test adds 12 direct CPU/Metal warp comparisons through 7680x584
in RGBA/BGRA. All 100 decoded B1 frames match the established reference export.
All 500 decoded frames of the final long export also match the established
`metal-compact-8k500` reference byte-for-byte by frame hash. FFprobe confirms
7680x3840, 500 frames and 10.000000 seconds. The final 114 selected regression
tests complete without failure (12 platform skips), excluding the same known
`recipe.highprecision.post_processing` hang.

## Low-image preparation conversion cache

The CPU low-image preparation now borrows the source for its first read-only
resize instead of allocating and copying both full-resolution seam images.
Intermediate images and returned images remain owned; caller input is unchanged.
For the 7680x584 seam pair this avoids 35,880,960 copied image bytes per frame
(not a reduction in the plan's host-domain transfer count).

The sampler already returns an exact 8.4 fixed-point value, so the complete
conversion domain is only 4,081 entries. A shared immutable table evaluates the
original normalization and half-round-to-byte formulas once; subsequent resize
and Gaussian passes reuse these exact values. Sampling coordinates, 5x5 tap
order, weights, accumulation, half-rounding points and image sizes are unchanged.
This is not a lower-precision approximation or a different low-image algorithm.

Alternating 8K/100-frame runs against `920eae3`:

| Run order | Wall seconds | User CPU seconds |
| --- | ---: | ---: |
| Original preparation A1 | 8.11 | 12.52 |
| Cached conversions B1 | 5.94 | 5.43 |
| Cached conversions B2 | 5.28 | 5.39 |
| Original preparation A2 | 6.21 | 12.50 |

Mean wall time drops from 7.16 to 5.61 seconds (21.6%); mean user CPU time
drops 56.8%. Desktop load and startup remain variable; the comparison includes
both runs of each version, not just the best timings.

Consecutive 8K/500-frame runs take **28.84 s** for the original preparation
(user CPU 62.59 s) and **23.16 s** for cached conversions (user CPU 26.43 s).
Wall time drops 19.7% and user CPU time drops 57.8%. The output is 10 seconds of
50 fps video: export/video ratio **2.32**, throughput **21.59 fps**. These runs
exclude concurrent regression tests and hash decoding; 1:1 is not yet achieved.

A frozen pre-optimization reference independently checks both output low images
in 120 cases: random/black/white pixels, RGBA/BGRA, padded rows, both scales,
one-pixel/odd dimensions, either side of half-resolution allocation thresholds,
and full 7680x584 seams. The test also checks that input storage is unchanged.
The final 500 decoded frame hashes all match the established
`metal-compact-8k500` reference. FFprobe confirms 7680x3840, 500 frames and
10.000000 seconds. All 115 selected regression tests complete without failure
(12 platform skips); the known `recipe.highprecision.post_processing` hang
remains excluded.

## Scoped exposure/composition staging

The dynamic-boundary, unit-gain multiband path now groups exposure estimation
and composition in a synchronous helper transaction. Metal uploads the warped
image pair once, reuses it read-only for histogram and column statistics, then
applies compensation and composition to the staging buffers. Caller inputs are
never modified. The host exposure solver and its temporal update order remain
unchanged. Other accelerators inherit the original split implementation.

An outer recursive lock covers the entire transaction and its existing image
passes. Borrowed-input identities are scoped to that call and cleared on success
or error, not cached across frames. External statistics callbacks use the split
path without a staging transaction, allowing re-entry. Static boundaries,
explicit gains, disabled compensation and non-unit blend gains retain their
existing routes.

For a 7680x584 seam pair this removes two repeated pair uploads: **71,761,920
copied bytes/frame**. It does not eliminate warp readback, the first pair upload,
mask copies, or the plan's domain crossings; this is not a zero-copy pipeline.

Alternating 8K/100-frame runs against `37a11a7`:

| Run order | Wall seconds | User CPU seconds |
| --- | ---: | ---: |
| Split staging A1 | 6.64 | 5.39 |
| Scoped staging B1 | 5.50 | 5.32 |
| Scoped staging B2 | 5.32 | 5.29 |
| Split staging A2 | 5.07 | 5.40 |

The mean is 5.855 vs 5.41 seconds (7.6% lower), but the first-run/startup and
desktop variation are large relative to this change; longer paired runs are
needed before interpreting this as an end-to-end speedup.

The 8K/500-frame ABBA sequence, with no concurrent tests or decoding checks:

| Run order | Wall seconds | User CPU seconds |
| --- | ---: | ---: |
| Split staging A1 | 23.17 | 26.43 |
| Scoped staging B1 | 22.58 | 26.11 |
| Scoped staging B2 | 22.58 | 26.04 |
| Split staging A2 | 23.13 | 26.44 |

The mean drops from **23.15 to 22.58 seconds (2.5%)**; this is a small
end-to-end improvement, not the 7.6% suggested by the noisier short runs.
For 10 seconds of 50 fps video, the new export/video ratio is **2.26**
(22.14 fps). The removed copies do not dominate the remaining critical path.

Direct tests compare 12 scoped compositions against separate statistics and
composition calls, covering RGBA/BGRA, padded rows, 256x64, 1537x117 and 7680x584.
Each runs after an intentional error and is repeated with changed pixels at the
same addresses. Inputs must remain unchanged. Additional 256x64 cases cover an
external callback that re-enters the helper and concurrent calls sharing one
helper. The existing integrated temporal test continues to compare against CPU.
All 115 selected regression tests complete without failure (12 platform skips),
with the same known `recipe.highprecision.post_processing` hang excluded.
All 500 decoded B1 frame hashes match the established `metal-compact-8k500`
reference. FFprobe confirms 7680x3840, 500 frames and 10.000000 seconds.

## Cached byte-domain gray pyramid

A five-second steady-state CPU sample of `4d72d46` identified substantial patch
search work as well as Metal waits; CPU wait stacks alone do not measure individual
GPU kernel duration. An experiment bounding single-row compute threadgroup height
to one gave 100-frame ABBA means of 5.595 s (original) and 5.545 s (experiment),
within the observed run variation. That dispatch change was discarded.

Patch evaluation and Sobel gradients repeatedly convert the same normalized
pyramid samples using `grayByte` (clamp, multiply, lround, clamp). Each finalized
pyramid layer now owns a float plane holding those exact integer-valued results.
Both flow directions reuse these values. The original normalized gray and mask
planes remain unchanged for pyramid construction and densification; search order,
interpolation, gradient arithmetic and temporal filtering are unchanged. The
additional storage is four bytes per low-resolution pyramid pixel per eye.

A test-only reference solver is compiled from the same source with per-read
`grayByte` conversions enabled. Two executables emit every float's hexadecimal
bit pattern, and CTest compares their complete outputs (not rounded decimal values
or only a checksum). All 72 cases match: three image geometries including padded
odd widths, RGBA/BGRA, scales 1/2, direct/prepared-low entry points and three frames
of temporal state. Coverage also toggles diagnostic materialization, product
filtering and alpha-mask use. The test-only macro is absent from production builds.

8K/500-frame ABBA runs against `4d72d46`, without concurrent tests or hash decoding:

| Run order | Wall seconds | User CPU seconds |
| --- | ---: | ---: |
| Per-read conversion A1 | 23.26 | 25.88 |
| Cached gray B1 | 20.42 | 23.57 |
| Cached gray B2 | 19.80 | 23.51 |
| Per-read conversion A2 | 22.57 | 25.89 |

Mean wall time drops from **22.915 to 20.11 seconds (12.2%)**; mean user CPU
time drops 9.1%. For this 10-second clip, the mean export/video ratio is **2.01**
(24.86 fps). Individual new runs span 1.98–2.04, so the best run is not used as
the headline result. Desktop load remains uncontrolled; 1:1 is not yet achieved.
All 500 decoded B1 frame hashes match the established `metal-compact-8k500`
reference. FFprobe confirms 7680x3840, 500 frames and 10.000000 seconds.
All 116 selected regression tests complete without failure (12 platform skips),
excluding the same known `recipe.highprecision.post_processing` hang.

## Shared seams, exact Metal low images, and parallel flow directions

The ordinary path now accepts BGRA directly, without swapping both inputs to
RGBA and swapping the result back. Skipped SunGlare rendering explicitly borrows
the caller's full images instead of copying them; the public default still
returns owning images. Low images are prepared on Metal with the original
fixed-point bilinear sampling, half rounding, Gaussian coefficients and CPU-built
coordinate axes. Both eyes and all low-image levels share one command buffer.
Forward and backward CPU flow solves run concurrently over immutable pyramids;
their dependency-ordered patch propagation and subsequent temporal update are
unchanged. No model, lower flow resolution, fewer iterations, or weaker blend
mode is introduced.

Ordinary registration opts BGRA textures up to 16384x4096 into shared
buffer-backed Metal storage. A Metal-domain provider maps those seams only after
producer completion. The host provider remains available for unsupported formats
or dimensions. The 8K product plan no longer inserts the three host-mediated
domain crossings (previously 53,821,440 bytes/frame). This is a resource-domain
change, **not** proof that the CPU solver or all host copies have disappeared.

A synchronous warp/exposure/composition transaction also keeps private warped
buffers under the helper's cache lock until the owning final seam is ready.
Statistics and blending reuse them, avoiding an owning host pair and its upload.
Public standalone warp still returns owning images; external statistics callbacks
take the independent-image path. Error exits restore the borrowed-buffer scope.

Same M1 Max, Release configuration, 7680x3840, 50 fps source and default HEVC
settings. ABBA sequence against the saved `352c2f8` executable, with no concurrent
tests, builds, or hash decoding:

| Run order, 500 frames / 10 seconds | Wall seconds | User CPU seconds |
| --- | ---: | ---: |
| Previous A1 | 20.50 | 23.66 |
| New B1 | 12.73 | 7.57 |
| New B2 | 12.08 | 7.49 |
| Previous A2 | 19.67 | 23.55 |

Mean wall time falls from **20.085 to 12.405 seconds (38.2%)**. At this fixed
10-second length the export/video ratio is **1.24**, or **40.31 fps**. An earlier
single 12.54-second shared-seam run was exploratory, not the headline mean.

To amortize initialization/finalization, two additional exports use `--frames
1500` (30 seconds) with otherwise identical settings:

| 1500-frame run | Wall seconds | User CPU seconds | Export / video |
| --- | ---: | ---: | ---: |
| 1 | 33.77 | 22.00 | 1.126 |
| 2 | 34.27 | 22.03 | 1.142 |

Mean: **34.02 seconds**, **44.09 fps**, **1.134:1** end-to-end. These are actual
timed exports, not a startup-subtracted estimate. There is no paired old-version
1500-frame benchmark, so the 38.2% improvement above applies only to 500 frames.
Desktop load and thermal state remain uncontrolled. This result is close to
real-time on this fixture, not a guarantee for every clip or a claim of 1:1.

Regression coverage adds 120 frozen CPU-reference low-image cases on Metal,
including odd/padded sizes, RGBA/BGRA, scales 1/2 and extreme/random pixels;
each also checks the explicit no-full-copy option. The 72-case float-bit flow
comparison now uses serial directions in the reference executable. Integration
covers changing temporal state, BGRA equivalence, private-buffer cleanup after
errors, shared-helper concurrency, external reentrant callbacks and unchanged
caller inputs. Resource-pool tests cover opt-in BGRA mapping, shared backing,
lease pinning, stale generations, failed completions and oversize rejection.

All 117 selected CTests complete without failure (12 platform skips), excluding
the same previously hanging `recipe.highprecision.post_processing` test.
All 500 decoded B1 frame hashes exactly match the established
`metal-compact-8k500` reference. FFprobe confirms the short export is 7680x3840,
500 frames / 10.000000 s, and the second long export is 7680x3840, 1500 frames /
30.000000 s. Hash equality is against this repository's existing output, not a
new independent DJI-native equivalence claim. Raw artifacts and timing logs for
this round are under `/tmp/pano-target-profile.TD3AZc/` (temporary, not committed).

## Read-only native inputs and exact patch-mask shortcuts

The next round removes the helper's two full input-pair staging copies for
contiguous native seams: low preparation and warp borrow the pool's actual
shared Metal buffers. The native entry checks producer completion and resolves
each lease through the generation-checked pool API, never by guessing a buffer
from a host address. Inputs remain pinned for the synchronous call. Borrowing
requires matching descriptors, tightly packed rows and the helper's Metal device;
padded rows and ordinary host inputs retain staging. Exposure compensation still
mutates only private warp buffers. For 7680x584 this avoids **71,761,920 copied
bytes/frame**, but it does not remove the owning final seam or output publication
copy. The native transaction serializes calls sharing the helper.

Warp and its first histogram dispatch now share one command buffer and wait.
Standalone warp, external statistics callbacks and unsupported prepass options
keep the independently completed path. Borrowed input and pending-command scopes
are restored on every return path.

Each CPU pyramid level also caches integral counts of invalid mask pixels.
Patch evaluation may skip mask loads only when both complete rectangles contain
zero invalid pixels. Mixed/edge masks retain the original checks, and pixel
interpolation and accumulation order are unchanged. The serial reference still
uses per-pixel checks. Coverage grows from 72 to **216 float-bit comparisons**,
adding interior holes and alpha values 199/200/201 around the mask threshold.

Two experiments were discarded: row-parallel densification did not show a useful
end-to-end gain, and spawning both directions on foreground-priority threads did
not show a reliable improvement over one worker plus the calling thread.

Final 500-frame ABBA comparison against `86f33d7`, without concurrent tests,
builds or hash decoding:

| Run order | Wall seconds | User CPU seconds |
| --- | ---: | ---: |
| Previous A1 | 12.03 | 7.44 |
| New B1 | 12.36 | 6.74 |
| New B2 | 11.79 | 6.85 |
| Previous A2 | 12.05 | 7.49 |

Mean user CPU time drops **9.0%** (7.465 to 6.795 s), but mean wall time is
**12.040 vs 12.075 s**: **no demonstrated end-to-end speedup**. The new 10-second
export/video ratio is **1.208**, not 1:1. A preliminary 1500-frame native-input
run took 33.90 s (19.83 s user CPU); it is a single run, not a repeated mean.
Earlier measurements during changing desktop load were substantially slower
even for the saved baseline and are not used as improvement evidence. GPU
postprocessing and scheduling/wait costs now require the next investigation;
reduced memory traffic alone does not establish completion of the real-time goal.

Validation: all 117 selected CTests complete without failure (12 platform skips;
the same known high-precision hang excluded). The native entry adds CPU-reference
comparisons for contiguous/padded shared textures over three temporal frames,
plus concurrent calls, failed producer completion and unchanged input bytes.
All 500 decoded `native-B1` hashes match the established 8K reference exactly.

## Fused blur/blend and the encoding bottleneck

Multiband now computes Gaussian values inside the final blend kernel, retaining
the exact 25-tap order and explicit UNorm8 rounding/normalization boundary.
A Gaussian is omitted only when both low/high weights for that eye are zero.
This removes two 17,940,480-byte intermediate images at 7680x584 and their
write/read traffic (71,761,920 logical bytes/frame). The final owning seam and
publication copy remain. This is neither a separable blur approximation nor a
reduction in the taps of any contributing Gaussian.

The transport also distinguishes completed frames from emitted codec samples:
an asynchronous encoder may have accepted a newly stitched frame without yet
returning a sample. The loop no longer adds a 1 ms idle sleep in that case.
Genuine no-progress polling and the existing input backpressure/stall limit are
unchanged. Ports that do not expose a progress count keep the previous behavior.

Two 100-frame diagnostic profiles against `2d64ad5` show the multiband GPU batch
at 3.107 ms before versus 1.954 ms after. Other GPU stages varied too (postprocess
4.984 vs 4.659 ms), so this is hotspot evidence, not an isolated or repeated
end-to-end speedup claim. Single 1500-frame runs were 33.58 s with fused blending
and 33.70 s with progress-aware polling; neither reaches the 30-second target.
The final 500-frame validation export took 14.10 s under varying desktop load;
it is not used as an improvement headline.

Validation: all 117 selected CTests complete without failure (12 platform skips;
the same known high-precision hang excluded). All 500 decoded final-export frame
hashes match the established 8K reference exactly. Transport coverage includes
committed-frame progress before an asynchronous sample becomes available.

The next diagnostic isolates encoding entirely from stitching. Four frames were
decoded from the established 8K export into packed P010 and cycled through the
existing `pano-bench-apple-codec` tool for 500 frames. All runs use 7680x3840,
HEVC Main10, 50 fps timestamps, 60 Mbps and BT.709 limited range:

| Encoding-only experiment | Seconds | Frames/s |
| --- | ---: | ---: |
| Default policy, 16 pending frames | 10.79494 | 46.318 |
| Default policy, 32 pending frames | 10.94901 | 45.666 |
| Default policy, foreground-priority submission worker | 10.80756 | 46.264 |
| Speed-priority policy (diagnostic tool only) | 9.72068 | 51.437 |

The default gradient-fixture benchmark was also below 50 fps (47.738 fps).
A subsequent 1500-frame default-policy run of the same real P010 loop took
32.206259 s (46.574798 fps, 227,875,315 compressed bytes), confirming that the
sub-50-fps result persists over 30 seconds of source timestamps rather than
being only a 500-frame startup effect. Log: `/tmp/pano-codec-default-1500.log`.
These are sampled workloads, not a proof of an absolute hardware ceiling, but
they show why reducing stitching work alone has not delivered 1:1 with the
current default encoding path. Queue growth and thread-priority experiments were
reverted. A private-RGBA16 texture experiment had noisy 500-frame ABBA means of
12.585 vs 12.320 s (new runs spanned 11.94–12.70 s) and was also reverted.

**Production encoding settings remain unchanged.** Speed priority may change
compressed image quality; a throughput result or similar output byte count is
not quality validation. User direction is required before treating a different
encoding policy as the product solution. The 1:1 goal remains unmet.

Artifacts: `/tmp/pano-target-profile.TD3AZc/` (`fusion-profile-*`,
`fusion-final-500.*`, `codec-four.p010`) and `/tmp/pano-codec-real-default.log`,
`/tmp/pano-codec-real-speed.log`, `/tmp/pano-codec-depth32.log`,
`/tmp/pano-codec-qos.log`. These temporary files are not committed.

## Approved speed-policy evaluation

The user approved evaluating speed priority, not changing the default. The
existing `--encoder-policy speed` option is used explicitly; production defaults,
ordinary non-AI flow, 7680x3840/50 fps, Main10 and the 60 Mbps target remain
unchanged. Current source sets RealTime for both policies; the evaluated
difference is `prioritizeSpeedOverQuality`.

Codec-only 500-frame runs with saved output reproduced 10.858262 s / 46.047883 fps
for default versus 9.722569 s / 51.426736 fps for speed. Saved compressed payloads
were 77,532,443 and 77,544,949 bytes respectively. Muxing occurs after this timer;
these numbers must not be reported as end-to-end export throughput.

For a first fidelity check, decode each saved output to planar 10-bit YUV and
compare with its exact pre-encode P010 input, cycling the four immutable frames
at 50 fps. FFmpeg's two-filter graph processes 101 comparison frames when its
output is capped at 100; both policy logs contain the same 101 comparisons.

| Policy | PSNR average (dB) | PSNR Y (dB) | SSIM all | SSIM Y |
| --- | ---: | ---: | ---: | ---: |
| Default | 41.101774 | 39.674759 | 0.990662 | 0.987875 |
| Speed | 41.138264 | 39.715388 | 0.990695 | 0.987941 |

No regression is measured on this limited fixture, but the small difference is
not evidence of a general quality improvement. The P010 fixture was itself
decoded from an earlier export, and a four-frame loop does not cover realistic
long motion, scene changes, fine texture or difficult seam content. This is
additional compression error against those inputs, not fidelity to camera raw
data or a comprehensive visual acceptance gate.

Sequential ABBA full-export runs on the actual OSV (1500 frames / 30 seconds):

| Trial | Policy | Wall seconds | User CPU seconds |
| --- | --- | ---: | ---: |
| A1 | Default | 35.70 | 20.35 |
| B1 | Speed | 29.72 | 19.85 |
| B2 | Speed | 37.84 | 20.32 |
| A2 | Default | 33.21 | 20.28 |

The means are 34.455 s default and 33.780 s speed (1.1485 and 1.1260 export/video
ratios). The single 29.72 s result is below real-time, but **repeated 1:1 is not
established**. Other desktop applications were active; their contribution is not
isolated, and they were not stopped. No thermal/performance warning was reported
by `pmset -g therm`. Do not discard B2 or attribute its entire slowdown to another
application without evidence. FFprobe confirms both speed exports have 1500
frames, 30.000000 s, Main10, 7680x3840, 50/1 fps and 60,267,060 bps video bitrate.

A follow-up speed-policy run of 6000 frames takes 132.39 s wall (82.33 s user,
11.26 s system), or 45.3206 fps and a 1.10325 export/video ratio. FFprobe confirms
6000 frames, 120.000000 s and 60,213,662 bps. This single longer run also does
not establish 1:1 and is not a matched long-clip default/speed comparison.

Two actual-motion comparisons decode ten frames starting at 5 s and 20 s from
the default-A1 and speed-B1 exports. Inter-policy PSNR/SSIM are 36.540668 dB /
0.961060 and 35.842393 dB / 0.951399 respectively. These measure **differences
between two lossy encodes**, not loss against a raw reference or proof that one
policy is better. A native-resolution 768x512 foliage crop at 5 s shows similar
overall detail with local compression differences; still-image inspection does
not evaluate temporal artifacts. The policies are not pixel-identical, and the
limited four-frame quality result must not be generalized to the entire clip.

Reproduce end-to-end timing (replace OUTPUT with a fresh path for each run):

```sh
/usr/bin/time -p build/macos-dev/bin/pano-export "$INPUT" "$OUTPUT" \
  --resources /Users/eki/Project/AI/PanoStitchKit/resources/dji-studio/1.2.11-build28782 \
  --output 7680x3840 --frames 1500 --encoder-policy speed --overwrite
```

Use `--encoder-policy default` for the control and `--frames 6000` for the long
run. No other export, codec benchmark, compilation or quality decoding ran
concurrently with these timed exports. Default selection has not been changed;
speed priority remains an explicit evaluation option rather than a validated
replacement for the current default.

Artifacts: `/tmp/pano-target-profile.TD3AZc/quality-{default,speed}.mp4`,
`policy-{default-A1,speed-B1,speed-B2,default-A2}-1500.{mp4,log}`;
`/tmp/pano-quality-{default,speed}.log`,
`/tmp/pano-quality-{default,speed}-{metrics,psnr,ssim}.log`.
The long export is `policy-speed-6000.{mp4,log}` in the same artifact directory;
actual-motion metric logs are `/tmp/pano-real-policy-difference-{5,20}s.log` and
the visual crop is `policy-foliage-default-left-speed-right.png` (default left,
speed right). Artifacts remain local and are not committed.

## Progress-triggered input wakeup

The input producer previously slept for a fixed 10 ms after every rejected
submission, even if the consumer immediately completed another frame. It now
waits on a condition variable with the same 10 ms fallback timeout. A completed
frame or emitted sample advances a generation counter and wakes the producer;
unknown ports can still signal progress through produced samples. Decode-only
progress that does not reach the consumer is covered by the timeout.

The generation is sampled before submitting and checked under the same mutex
as consumer publication, avoiding a lost wakeup between rejection and waiting.
No session method is called with that mutex held. Shutdown also wakes the
producer before joining it. Queue limits, stall-round limits, codec settings,
frame order and all pixel computations remain unchanged. Backpressure retry
counts can increase because useful progress permits earlier retries; they are
not elapsed-time or CPU-time measurements.

Sequential ABBA, same 8K50p source and explicit `--encoder-policy speed`, first
1500 frames, 30 seconds of video (baseline binary from `4d6df59`):

| Trial | Input waiting | Wall seconds | User CPU seconds | Backpressure rounds |
| --- | --- | ---: | ---: | ---: |
| A1 | Fixed timeout | 31.82 | 20.14 | 2380 |
| B1 | Progress wakeup | 30.31 | 20.07 | 3838 |
| B2 | Progress wakeup | 30.00 | 20.61 | 3325 |
| A2 | Fixed timeout | 29.79 | 20.40 | 2334 |

Means: **30.805 versus 30.155 seconds**, a sampled reduction of 0.650 seconds
(2.11%). The new export/video ratio is **1.00517**, or 49.742995 fps. The old
runs span 2.03 seconds, larger than the mean difference; do not describe this as
a proven stable 2.11% end-to-end gain or round it down to achieved 1:1. User CPU
means are 20.27 versus 20.34 seconds, with no demonstrated CPU saving.

Validation: all 117 selected CTests complete without failure (12 platform skips;
the same known high-precision hang excluded). The transport test additionally
passes 20 consecutive runs. Coverage includes a one-slot producer queue,
progress before encoded output, source/sink errors and persistent backpressure.
The concurrent delayed-output fixture now counts only polls with pending output
so empty-poll scheduling cannot accidentally skip its progress assertion.

All four exports contain 1500 video packets. Packet timestamps, durations and
sizes agree; payload hashes for packets 2 through 1500 agree exactly. Packet 1's
encoded hash varies even between two baseline runs; its decoded frame hash
matches across all four runs. This is packet-level plus first-frame validation,
not a claim that all 1500 decoded frame hashes were separately computed.

Artifacts: `/tmp/pano-input-wakeup.yC9rld/{A1,B1,B2,A2}.{mp4,log,packets}` and
`*-first.framemd5`; test logs `/tmp/pano-input-wakeup-{test,regression}.log`.
No build, regression suite or quality decode ran during the timed exports.

## Remaining work toward 1:1

The non-AI patch solver and exposure gain solver still run on CPU. Contiguous
native input buffers are now borrowed by low preparation and warp; host or padded
inputs still need staging. Small low images, masks and column records return to CPU, and the final
owning seam is copied into its shared output texture. The graph has no host-domain
crossings for this fixture, but the implementation is not zero-copy or all-GPU.
The current priority is the default encoder's measured sub-50-fps throughput.
Any approved encoding-policy alternative needs image-quality comparisons and
full end-to-end measurements; a codec-only speed result is insufficient.
GPU postprocessing, final-seam materialization and command waits remain useful
optimization targets but cannot by themselves establish 1:1 while encoding is
slower than the source frame rate. More scenes and repeated longer exports are
still needed. The verified repeated 30-second baseline exceeds real-time by
4.02 seconds; 1:1 remains unproven.
