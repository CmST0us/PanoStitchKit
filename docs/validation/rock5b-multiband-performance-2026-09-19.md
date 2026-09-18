# ROCK 5B ordinary multiband CPU optimization

The user cancelled the full-length review export. Its process was terminated
(exit 143), its log/partial output retained under
`/home/flange/psk-1736afd/full-review.jNYPiP`, and its follow-up automation paused.
Only short performance/validation exports were run afterward.

## Change

- Instrument the ordinary CPU exposure statistics, exposure application, boundary
  scan and blend separately using the existing opt-in `PANO_PROFILE=1` scopes.
- Specialize the multiband 5x5 Gaussian for 1/3/4 channels and keep accumulators
  local, enabling the compiler to optimize independent channels. Spatial taps,
  normalization, coefficients and rounding remain unchanged; no separable
  approximation or fast-math is introduced.
- Parallelize independent rows of the low/high-frequency blend using the existing
  dynamic host worker pool. No resolution, seam width, flow settings, codec,
  bitrate, driver, clock or global system setting changed.

## Profile

Same 8K50 OSV as the GBM validation, default full-width ordinary PISFlowAB,
7680x3840 output, no AI models. Twelve-frame sequential measurements, inclusive
scope averages in milliseconds (nested scopes must not be added together):

| Scope | Before | After |
| --- | ---: | ---: |
| Ordinary PISFlowAB stage | 789.09 | 621.03 |
| Stitch total | 740.83 | 574.53 |
| Multiband blend | 383.50 | 213.97 |
| Exposure statistics | 108.12 | 110.51 |
| Exposure application | 96.89 | 97.08 |
| Warp | 63.45 | 64.25 |
| Flow solver | 44.84 | 45.26 |

The flow solver itself is not the dominant cost. CPU blend and exposure remain
substantial targets; this change does not establish real-time performance.

## End-to-end export

Sequential, unprofiled 60-frame exports, including startup and finalization.
The old multiband source was rebuilt for the fresh baseline; afterward the
optimized source was restored and rebuilt. No other board build/test/export
ran during these measurements.

| Implementation | Wall seconds | Frames/s | Export/video duration |
| --- | ---: | ---: | ---: |
| Fresh old-source baseline | 58.11 | 1.033 | 48.43 |
| Optimized run 1 | 47.71 | 1.258 | 39.76 |
| Optimized run 2 | 48.36 | 1.241 | 40.30 |

Observed elapsed-time reduction: 16.8–17.9%; throughput increase: 20.2–21.8%.
These short runs are not a sustained full-clip thermal benchmark, and remain
far from 1:1 at source 50 fps. All outputs use the same 60 Mbps HEVC Main 8-bit
hardware encoder settings.

## Numerical validation

Added a scalar 25-tap/low-high blend oracle, checking every output byte for
R/RGB/RGBA/BGRA, padded input rows, 1x1, 2x3, 37x19 and 129x65 images, with and
without an explicit seam (32 combinations). It passes on native aarch64 GCC
and macOS Clang. No tolerance was relaxed.

Before/after twelve-frame real 8K exports decode to identical raw-video SHA-256:
`fecea92f2705881e2d83de00a3590d561fd2e26e7c70961cbadc38f86f101afe`.
This verifies this sample, not universal scene or cross-platform equivalence.

The 60-frame before/after exports also decode byte-identically, raw-video SHA-256
`8c5747f4ce77f7519caaa723015623a20b3a60be711256b7f007d3c109e14aca`.
FFprobe confirms 7680x3840, 50/1 fps, 60 frames and 1.200000 seconds.

macOS regression: 117 scheduled, 105 passed and 12 platform skips, no failures.
The pre-existing unrelated `recipe.highprecision.post_processing` hang was
excluded, as in the prior GBM validation.

ROCK 5B full regression: 120 scheduled, 104 passed, 14 skipped, and only the
same two previously known AI failures (`recipe.studio1211.gles_compensation_statistics`
and `sdk.gles_host_parity`), 125.69 seconds. Final deployed source/test SHA-256
values were matched against the local files before commit.

Logs and videos on the board use `/tmp/rock-perf-*`; local test evidence uses
`/tmp/pano-rock-opt-*`. The two known AI GLES numerical failures documented in
the GBM report are outside this optimization and are not claimed fixed.
