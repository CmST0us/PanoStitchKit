# PISFlowAB CPU parallelization

Baseline: `0b4c900` (ordinary stitching defaults to non-AI PISFlowAB).
Machine: Apple M1 Max, `macos-dev` preset.

## Evidence and change

A five-second macOS `sample` capture during a 15-frame ordinary export found
the dominant traditional seam costs in exposure histogram preparation,
exposure application, and the two multiband Gaussian convolutions. The
convolutions accounted for 854 of 902 samples beneath multiband blending.

Use the existing host worker pool for:

- Independent exposure histogram columns. Each column still accumulates rows
  in the original order, including all half-precision rounding operations.
- Independent rows when applying exposure compensation.
- Independent rows of the multiband 5x5 Gaussian convolution. Preserve the
  original 25-tap accumulation order and UNorm quantization.

No changes to flow search, temporal filtering, Gaussian coefficients,
compensation thresholds, fusion weights, or provider selection.

## End-to-end smoke measurement

Input: local `3 8k50p Dlog-M iso max 800.OSV`.

```sh
/usr/bin/time -p build/macos-dev/bin/pano-export "$INPUT" "$OUTPUT" \
  --resources /Users/eki/Project/AI/PanoStitchKit/resources/dji-studio/1.2.11-build28782 \
  --output 3840x1920 --frames 5 --overwrite
```

| Version | Wall time | User CPU | System CPU |
| --- | ---: | ---: | ---: |
| Baseline | 10.75 s | 13.54 s | 0.48 s |
| Parallel kernels | 5.32 s | 13.12 s | 0.36 s |

This is one short run per version including startup, not a sustained FPS
benchmark or a claim about RK3588 performance. Observed wall-time reduction:
50.5% (2.02x speedup).

FFmpeg `framemd5` of the decoded baseline and optimized exports matched for
all five frames. The traditional seam regression additionally compares normal
parallel execution against nested-worker serial execution across three frames
with changing input pixels and independent temporal states. Seam bytes,
alignment flow bytes, and coverage boundaries must match exactly.

Focused checks: traditional seam, traditional assembly, multiband, compensated
OQ101 chain, and compensation validation.

## Remaining cost

The traditional seam and ordinary Cylinder still execute on the host. The plan
reports 168,591,360 bytes/frame of host-mediated connections for this input and
configuration. This change does not eliminate those transfers. Ordinary
Cylinder requires its own validated Metal implementation; the existing Metal
Cylinder provider only implements the CPST variant.
