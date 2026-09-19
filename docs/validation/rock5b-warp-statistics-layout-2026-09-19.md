# ROCK 5B warp and exposure statistics layout

Continues `30943db`. Ordinary PISFlowAB remains model-free; the existing
Mali-G610 GLES multiband selection remains enabled.

## Changes

- Resolve RGB versus four-channel warp layout once per call. Preserve scalar
  coordinate arithmetic, clamp/wrap behavior, FMA ordering and rounding.
- On little-endian AArch64, evaluate the four independent physical RGBA/BGRA
  channels together with NEON FMA. Four-byte memcpy loads/stores permit unaligned
  padded input without overreading. FCVTAU implements the existing positive
  `lround` tie rule. Other layouts/platforms retain scalar interpolation.
- Exposure histogram and color statistics resolve validated RGB8/RGBA8/BGRA8
  offsets directly instead of calling general format helpers per sample.
  Existing normalized-half lookup, accumulation order and thresholds are unchanged.

## Checks

- Expanded warp scalar-reference cases with a 513x129 padded-row image, across
  RGB/RGBA/BGRA, three flow grids and three scale pairs, plus invalid-flow checks.
- Exposure tests compare identical logical pixels across RGB/RGBA/BGRA layouts,
  padded rows, opaque alpha and values around the alpha threshold. Compare
  histogram masks, every histogram/count field, and all column color statistics.
- macOS scalar-reference and Metal warp comparisons pass with the NEON path.

## Sequential 8K60 export measurements

Same 8K50 OSV and default 60 Mbps HEVC Main encoding as the previous report.
60 frames represent 1.2 seconds of video. No concurrent board build/test/export
work during measurements; times include startup and finalization.

| Implementation | Wall seconds | CPU user seconds |
| --- | ---: | ---: |
| Fresh `30943db` control | 37.26 | 120.27 |
| Fixed channel count only | 37.11 | 120.86 |
| Plus direct exposure-statistics addressing, run 1 | 36.99 | 115.77 |
| Same, run 2 | 36.61 | 115.12 |
| Plus four-channel NEON interpolation, run 1 | 35.84 | 107.53 |
| Final NEON implementation, run 2 | 35.68 | 108.44 |

The fixed-channel-only difference is too small to establish a stable win.
The exposure change reduces CPU work, with modest end-to-end improvement.
The final two runs reduce elapsed time by 3.81–4.24% and CPU user time by
9.84–10.59% against the fresh control. Throughput is 1.67–1.68 fps, roughly
29.7–29.9 seconds of export per second of source video, not real time.
These are short-run measurements, not a full-clip thermal characterization.

The fresh baseline, pre-NEON optimized export and final NEON export decode to SHA-256
`8c5747f4ce77f7519caaa723015623a20b3a60be711256b7f007d3c109e14aca`.
This is tested-sample equality, not a universal vendor-parity claim. No numerical
tolerances were relaxed. Full review export remains cancelled; its automation
remains paused.

## Regression

Final ROCK 5B full suite: 121 scheduled, 105 passed, 14 platform skips and the
same two known AI numerical failures (128.19 seconds):
`recipe.studio1211.gles_compensation_statistics` and `sdk.gles_host_parity`.
No new failures; neither existing AI issue is claimed fixed.

Final macOS suite: 118 scheduled, 105 passed, 13 platform skips, no failures
(73.10 seconds). As before, the unrelated known high-precision post-processing
hang is excluded. The scalar-reference and Metal warp checks are both included.
