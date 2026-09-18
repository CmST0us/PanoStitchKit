# ROCK 5B exposure pixel-layout specialization

Continues `bac3004` on the ordinary non-AI path. This is CPU exposure application
optimization, not GPU seam integration. Input/output dimensions, flow, exposure
formula, half-rounding positions and encoder settings are unchanged.

## Changes

- Resolve RGB/RGBA/BGRA once per image pair, using layout-specialized pixel loops.
- Obtain the existing exact UNorm8-to-half table once before row dispatch, rather
  than repeatedly resolving its initialization and channel layout per sample.
- Pass pixel addresses directly rather than rebuilding them through image spans
  for each channel. Keep the public color transforms and arithmetic order.
- Test `device_type` before computing the optional alpha mask. For retained
  four-channel pixels, copy alpha directly: all 256 UNorm8 values survive the
  original byte/half/byte round-trip unchanged.

## Numerical validation

Added an independent scalar exposure-application oracle with per-pixel
normalization, public color transforms, half conversion and byte quantization.
It checks both eyes, RGB/RGBA/BGRA, padded strides, heights 1/7/19 (serial and
parallel execution), varying per-column gains, optional vertical curves and
both device types (36 pair cases). The lower-eye curve retains its extra half
rounding. All 256 alpha byte round-trips are checked separately.

The pixel tests pass on both native aarch64 GCC and macOS Clang, alongside the
existing 713,687 exact normal-half conversion checks. No tolerance was relaxed.
The existing AI GLES numerical failures are unrelated and not claimed fixed.

The 60-frame real 8K export decodes to exactly the same raw-video SHA-256 as
the preceding implementation:
`8c5747f4ce77f7519caaa723015623a20b3a60be711256b7f007d3c109e14aca`.
FFprobe confirms 7680x3840, 50/1 fps, 60 frames and 1.200000 seconds.

## Board measurements

Same source OSV and default full-width ordinary seam, no AI model, unchanged
60 Mbps HEVC Main hardware encoder. Sequential 60-frame process runs, including
startup/finalization. The old executable was preserved before rebuilding.
Both rows below use `PANO_PROFILE=1`; no board build/test/export ran concurrently.

| Implementation | Wall seconds | Exposure apply ms/frame | Ordinary stage ms/frame |
| --- | ---: | ---: | ---: |
| Fresh bac3004 baseline | 42.41 | 96.81 | 511.24 |
| Layout-specialized + alpha copy | 40.49 | 69.07 | 473.67 |

Exposure application is 28.7% faster; end-to-end elapsed time drops 4.5%.
Inclusive scopes must not be added together. These short runs do not establish
full-clip thermal stability or real-time performance.

Final unprofiled repeat: 40.27 seconds, 1.490 frames/s, export/video ratio 33.56.
Observed elapsed-time reduction versus the fresh baseline is approximately
4.5–5.0%. GPU seam integration remains unimplemented in this change.

macOS selected full regression: 105 passed, 12 platform skips, no failures out
of 117 scheduled. The same known high-precision post-processing hang remains
excluded. Evidence logs use `/tmp/rock-exposure-*` on the Mac and board.

ROCK 5B full regression: 120 scheduled, 104 passed, 14 skipped, and only the
same two known AI failures (`recipe.studio1211.gles_compensation_statistics`
and `sdk.gles_host_parity`), 125.41 seconds. Final source/test SHA-256 values
were matched between local files and the deployed tree.
