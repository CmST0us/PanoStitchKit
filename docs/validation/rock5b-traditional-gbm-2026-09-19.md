# ROCK 5B ordinary flow: GBM follow-up

This fixes the ordinary-export blockers from
[the initial deployment](rock5b-traditional-2026-09-19.md). The existing
`/home/flange/psk-1736afd` deployment was updated with this change; its directory
name denotes the original snapshot, not the updated binary revision. The older
`/home/flange/psk` remains untouched. No system packages, drivers, clocks or global
environment settings were changed.

## Implemented

- Optional Linux GBM fallback after the existing EGL display candidates fail.
  Each context owns its native GBM device and DRM fd. EGL termination precedes
  GBM/device/library release. Tests cover resetting one live context without
  invalidating another, and subsequent reinitialization.
- RGBA DMA-BUF import uses `GL_EXT_EGL_image_storage` when advertised, creating
  immutable storage that proprietary Mali accepts for `imageStore`. External
  YUV input remains on its existing OES path. GL extension discovery occurs only
  after making the owning context current. The RGA-output test now passes.
- GLES accepts ordinary three-input Cylinder, including native decoded eyes.
  It reuses rasterization with both CPST correction regions disabled and complete
  placeholder sampler bindings; no AI tables or models are supplied by callers.
  The new test compares every output byte with CPST rendering with correction
  disabled, and checks negative effect-height rejection.
- Warp sampling and coordinate math explicitly express the FMA ordering already
  used by the Metal oracle. This removes compiler-dependent contraction choices
  without changing test tolerances. The ARM scalar-reference test and the macOS
  CPU/Metal comparisons both pass.
- CLI native DMA-BUF decode selection now requires a working GLES backend.
  With `--host-only`, MPP emits host-domain input instead of an unmappable native
  resource. A real one-frame CPU fallback export succeeds.

## Verification

ROCK 5B: ARM Mali-G610, proprietary `g24p0-00eac0`, Linux aarch64, native Release
build with six jobs. Full CTest: **104 passed, 14 skipped, 2 failed** out of 120,
65.17 seconds. Following the final formatting-only update, the four targeted
GLES context, ordinary Cylinder, flow-coordinate and RGA-output tests pass again.

The remaining failures are newly exposed by enabling hardware GLES, rather than
silently skipped as before:

- `recipe.studio1211.gles_compensation_statistics`: existing host/GPU numerical
  differences on proprietary Mali (for example color Y 49.5 versus 49.45551682).
- `sdk.gles_host_parity`: existing cascaded AI preparation/motion resampling
  exceeds the test's proportion-of-one-step-differences threshold (up to 1.77%).

No tolerances were relaxed. Ordinary PISFlowAB uses neither of these AI GPU
stages; its CPU compensation is selected inside the traditional seam operation.
This is **not** full AI/high-precision backend certification.

macOS: all 117 selected tests complete without failure, with 12 platform skips
and the previously known unrelated high-precision post-processing hang excluded.
The explicit FMA change retains the existing CPU/Metal warp reference assertions.

## Real exports

Input: `/home/flange/3 8k50p Dlog-M iso max 800.OSV`. Default full-width ordinary
seam, no AI flags or models, 60 Mbps target. Timings include process startup and
finalization. Exports were sequential, with no board build/test/analysis running
at the same time. These are single short-clip measurements, not steady-state or
repeated benchmark claims.

| Output | Frames / video duration | Export seconds | Frames/s | Export/video |
| --- | --- | ---: | ---: | ---: |
| 3840x1920 | 60 / 1.2 s | 52.71 | 1.1383 | 43.925 |
| 7680x3840 | 60 / 1.2 s | 59.88 | 1.0020 | 49.900 |
| 3840x1920, host-only smoke | 1 / 0.02 s | 4.02 | — | — |

FFprobe confirms 60 frames in each GPU-path output, 50/1 fps, HEVC Main,
`yuv420p` (8-bit), and 1.200000 s duration. All 121 frames across these three
outputs decode without error on the Mac. An additional six-frame 4K smoke also
passed. A reduced first-frame preview is nonblank with coherent panorama
orientation; no full-scene perceptual or Mac-versus-board quality equivalence
claim is made.

Selected path: MPP native decode → GLES PanoRect → **host PISFlowAB and seam
image passes** → GLES ordinary Cylinder/rotation → GPU RGBA8 → RGA NV12 → MPP
encode. The plan estimates 53,821,440 host-transfer bytes/frame. The CLI's generic
“software substitute” suffix on MPP is not evidence of software encoding.
Unlike macOS, this board does not yet accelerate the traditional seam image
passes. Functional deployment is established; real-time performance is not.

## Run on the board

```sh
cd /home/flange/psk-1736afd
build/linux-rk3588-dev/bin/pano-export \
  '/home/flange/3 8k50p Dlog-M iso max 800.OSV' /tmp/ordinary-test.mp4 \
  --resources /home/flange/psk-1736afd/resources/dji-studio/1.2.11-build28782 \
  --output 7680x3840 --frames 60 --progress-every 10
```

Videos and logs are retained in `validation-20260919/` under the deployment.
Local copies and preview: `/tmp/pano-rock5b-fixed.iXMqSx/`. Full test evidence:
`/tmp/pano-rock5b-final-tests.log`, `/tmp/pano-gbm-final-confirm.log`, and
`/tmp/pano-gbm-final-mac-tests.log` (also copied to the board).
