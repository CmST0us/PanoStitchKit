# ROCK 5B GLES ordinary multiband

Continues `fb52456`. The ordinary non-AI multiband image stage now has a GLES
implementation. CPU PISFlowAB, exposure statistics/application and boundary
scanning remain unchanged. This is not a fully GPU-resident seam pipeline.

## Implementation and selection

- A single compute dispatch evaluates the original 25-tap Gaussian for each eye
  and performs low/high-frequency blending. Input and output use cached RGBA8
  textures; physical BGRA/RGBA byte order is preserved, with no row flipping.
  Tightly packed host inputs upload directly; padded rows use explicit packing.
- Normalization after Gaussian quantization uses a corrected reciprocal/FMA
  sequence. Quantization compares the fractional part against 0.5 rather than
  using `floor(x + 0.5)`: the latter double-rounded a near-half value and caused
  one erroneous output byte in the padded 8K randomized test.
- The helper serializes access, saves/restores the caller's EGL context and
  surfaces, and releases ownership when entered from a thread with no context.
  Context restoration also covers construction/destruction. No driver or clock
  settings are changed.
- Automatic selection is limited to the tested `Mali-G610` renderer. Other GPUs
  keep the existing route. Initialization failure falls back to CPU in automatic
  mode; runtime errors are reported, not silently retried after state advances.
- `PANO_TRADITIONAL_GLES_BLEND=0` forces the previous CPU multiband control.
  `PANO_TRADITIONAL_GLES_BLEND=1` explicitly requests the diagnostic GLES route;
  initialization failure is then an error. Host-only mode remains host-only.
- Metal selection and its shared-surface provider remain separate.

## Why earlier prototypes were rejected

SSBO input plus per-tap normalization lookup took roughly 1.3 seconds for the
7680x584 random seam. Replacing lookup with corrected arithmetic reduced this
to about 0.24 seconds. Workgroup-shared tiling did not materially help. Texture
fetches and direct framebuffer readback reduced the random-image case further.
These temporary implementations were replaced, not enabled in production.

Random-noise microbenchmarks are not representative of the actual clip: input
content affects both CPU cache behavior and the hardware texture path. Selection
therefore required real-export timing as well as numerical comparison.

## Numerical checks

The new `recipe.traditional.gles_blend` test compares every output byte with the
CPU reference at 1x1, 7x3, 33x17, 256x64, 1537x117 and 7680x584, both RGBA and
BGRA, with padded input rows and inverted/degenerate boundary intervals. It also
checks band steps 1/2/7, optional exposure composition, both coverage thresholds,
invalid arguments, concurrent calls, and preservation of another live EGL
context across construction, dispatch and destruction. Unsupported hardware is
a skip; shader compilation failure on available hardware is a failure.

The corrected 60-frame real 8K export fully decodes to the unchanged raw-video
SHA-256:
`8c5747f4ce77f7519caaa723015623a20b3a60be711256b7f007d3c109e14aca`.
This establishes equality on the tested samples, not universal vendor parity.
No tolerance was relaxed. The two pre-existing AI GLES numerical failures are
not part of this ordinary, model-free path and are not claimed fixed.

## End-to-end measurement

Same 8K50 OSV, full-width ordinary seam, 7680x3840 output and default 60 Mbps
HEVC Main hardware encoding. Sequential 60-frame exports (1.2 seconds of video),
including startup/finalization, without concurrent board builds/tests/exports.

| Route | Wall seconds |
| --- | ---: |
| Fresh forced CPU control | 40.50 |
| Corrected GLES, profiling enabled | 38.44 |
| Default-selected GLES, profiling disabled, before tight-input copy bypass | 38.13 |
| Final default GLES, tight-input direct upload | 37.84 |

The final run reduces wall time by 6.57% (throughput +7.03%) versus the fresh
CPU control: 1.586 fps, export/video ratio 31.53. The 0.29-second difference
between the two default runs is not isolated from run-to-run variation.
No AI model is involved. The final export also matches the decoded SHA-256 above.

The initial real GLES prototype was 38.49 seconds; its rounding edge case was
fixed before selection. The real GLES multiband scope averaged about 75 ms/frame
versus about 115 ms/frame for CPU. Overall improvement is much smaller because
warp, exposure, staging and final projection remain. These are short runs, not
a full-clip thermal or real-time claim. Full review export remains cancelled.

Evidence logs/videos use `/tmp/rock-gles-*` on the board and Mac.

## Regression

ROCK 5B full suite with automatic GLES selection: 121 scheduled, 105 passed,
14 skipped, and the same two known AI failures, 127.09 seconds. macOS selected
suite: 118 scheduled, 105 passed and 13 platform skips, no failures; the known
unrelated high-precision post-processing hang is still excluded. The final
tight-input copy bypass was then checked with the expanded standalone pixel/
composition/context suite and a fresh real 60-frame export.
