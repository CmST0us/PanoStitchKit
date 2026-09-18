# ROCK 5B compact multiband follow-up

Continues `d4a1307` without changing image quality settings or introducing an AI
model. This iteration improves the existing CPU fallback; it does not claim a
GLES seam implementation. Full-clip export and its automation remain stopped.

## Changes

- Store the already-quantized Gaussian low-frequency images as UNorm8 bytes,
  rather than normalized floats. Consumers perform the same float division by
  255. No rounding step is removed or moved across a filtering operation.
- Precompute clamped column tap offsets and row pointers instead of repeating
  address/clamp calculations per pixel and channel.
- Build a 256-entry exact `float(byte) / 255.0F` table per blur invocation and
  reuse it for all taps. No approximate reciprocal or fast-math flags are used.
- Retain the original 25-tap spatial accumulation order and the original blend
  equations, including the shared AI-color consumer of the low-frequency images.

For the actual 8K seam (4,485,120 four-channel pixels), the two low images drop
from 143,523,840 to 35,880,960 bytes: 107,642,880 bytes (102.66 MiB) less buffer
payload. This is a calculated buffer reduction, not a process peak-RSS claim.
The small offset table is additional scratch storage.

## Sequential 8K60 measurements

Same source OSV, 7680x3840 output, 50 fps, ordinary full-width seam and default
60 Mbps HEVC Main hardware encoding. Each run covers 60 frames (1.2 seconds of
video), including startup/finalization, with `PANO_PROFILE=1`. The pre-change
executable was retained before rebuilding; no board build/test/export ran
concurrently with any measurement.

| Implementation | Wall seconds | Blend ms/frame | Ordinary stage ms/frame |
| --- | ---: | ---: | ---: |
| Fresh d4a1307 baseline | 48.11 | 213.08 | 605.67 |
| Compact UNorm8 only | 45.57 | 169.21 | 560.88 |
| Plus address hoisting | 45.07 | 161.73 | 553.43 |
| Plus normalization table | 42.63 | 115.99 | 511.96 |

Final versus baseline: 11.4% less wall time, 12.9% higher throughput; blend scope
45.6% faster. Inclusive scopes must not be summed. These are short sequential
runs, not a full-clip thermal/steady-state claim; real-time 50 fps is not reached.

Final unprofiled repeat: 42.23 seconds, 1.421 frames/s, export/video ratio 35.19.
The short-run improvement is approximately 11–12% relative to this iteration's
fresh baseline. GPU seam acceleration is still future work.

## Numerical checks

The independent scalar 25-tap and low/high blend oracle now covers deterministic
noise, byte ramps and black/white extremes: 96 combinations of image pattern,
R/RGB/RGBA/BGRA, padded row strides, tiny/odd geometries and explicit/no seam.
It checks every output byte with zero tolerance on both native aarch64 GCC and
macOS Clang. The oracle still computes normalization per sample and uses float
low-frequency values, independently of the compact production representation.

Both compact+address-hoist and final lookup 60-frame 8K exports decode to the same raw-video SHA-256
as the preceding implementation:
`8c5747f4ce77f7519caaa723015623a20b3a60be711256b7f007d3c109e14aca`.

macOS full selected regression: 117 scheduled, 105 passed, 12 platform skips,
no failures. As before, the known unrelated high-precision post-processing hang
was excluded. Logs use `/tmp/rock-compact-*` locally and on the board.

ROCK 5B full regression: 104 passed, 14 skipped, 2 known AI failures out of
120 scheduled, 125.24 seconds. The failures remain
`recipe.studio1211.gles_compensation_statistics` and `sdk.gles_host_parity`.
Final source/test files were SHA-256 matched between local and deployed copies.

The two existing AI GLES numerical failures remain out of scope. No test
tolerances, driver configuration or clock settings have been changed.
