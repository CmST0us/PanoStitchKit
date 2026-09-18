# ROCK 5B ordinary non-AI deployment — 2026-09-19

Follow-up: [GBM and ordinary-export fixes](rock5b-traditional-gbm-2026-09-19.md)
now enable 4K/8K exports. The initial failures below are retained as historical
evidence; two unrelated AI-path numerical gates remain unresolved.

Tested source: `1736afd`. Host: `flange@172.17.10.177`, Radxa ROCK 5B,
aarch64, Ubuntu 24.04.4, kernel `6.1.115-g847bc9cd7ecd`, 16 GB RAM.
The current board uses ARM's proprietary Mali-G610 driver, **not** the Panfrost
environment in the September 15 reports. No drivers, packages, clocks or global
configuration were changed.

## Deployment

The existing `/home/flange/psk` is a source snapshot without Git metadata and was
left untouched. A `git archive` of the tested commit was transferred to the new
directory `/home/flange/psk-1736afd`. Native Release configuration and all 480
build steps succeeded with six jobs; runtime resource integrity checks passed.
FFmpeg, GLES, MPP, RGA and RKNN were enabled at build time.

```sh
cd /home/flange/psk-1736afd
cmake --preset linux-rk3588-dev \
  -DPANOSTITCHKIT_OSV_TEST_MATERIAL='/home/flange/3 8k50p Dlog-M iso max 800.OSV'
cmake --build --preset linux-rk3588-dev --parallel 6
ctest --preset linux-rk3588-dev -j2 --timeout 90 --output-on-failure
```

CLI: `/home/flange/psk-1736afd/build/linux-rk3588-dev/bin/pano-export`.
Resources: `/home/flange/psk-1736afd/resources/dji-studio/1.2.11-build28782`.
The existing source video is 2,857,846,187 bytes, matching the size of the local
M1 Max fixture; a cross-machine content hash was not computed.

## Regression results

120 tests scheduled: **94 passed, 25 skipped, 1 failed**, 64.77 seconds.
The failure reproduces in isolation:

```text
recipe.studio1211.flow_warp_coordinates
Warp mismatch size=37x19 grid=17x13 at 35,4 eye=0
```

The numerical cause has not yet been established. Do not weaken the exact
reference assertion or claim ARM equivalence based on the other passing tests.
Skips include expected Metal/CoreML exclusions and the absent external NNFlow
chain, but also GLES, GLES/DMA-BUF and RGA-output integration. Those GPU skips
are a deployment defect, not successful GPU validation.

## Runtime blockers

`eglinfo -B` successfully creates a **GBM** hardware context: vendor ARM, renderer
Mali-G610, OpenGL ES 3.2, driver `g24p0-00eac0`. Its Wayland and X11 attempts fail.
The current `GlesContext::initialize` tries Mesa surfaceless, EGL device and
default display, but no explicit GBM native-display path. Its context test skips
with `没有可用的 EGL display`. Setting `EGL_PLATFORM=gbm` alone does not fix it.

A six-frame 3840x1920 ordinary export, without any AI flag or model argument,
fails before producing a video:

```text
pano.platform/unsupported: 该资源没有声明 hostMappable [stage=OQ101 PanoRect]
```

The runtime explicitly reports no inference model, selects host PISFlowAB,
MPP decode/encode, and host geometry/output conversion after GLES initialization
fails. Native DMA-BUF decoding remains selected, but that resource cannot be
mapped by the host PanoRect fallback. MPP rejects P010 input for encoding and the
planned output falls back to NV12/Main 8-bit. No software encoder was enabled.

The failed command took 6.59 seconds; **this is not export throughput**. No valid
MP4 was produced, so no frame-count, visual-quality, 4K/8K speed or real-time
claim is possible. No 8K timing was attempted after this failure.

Next work: add and validate a correctly owned GBM/EGL initialization path for the
installed Mali driver; investigate the ARM coordinate-reference mismatch; verify
the host fallback's native-decode negotiation separately. Then rerun regression
and real video exports before reporting performance.

Logs are retained under `/home/flange/psk-1736afd/validation-20260919` and locally
as `/tmp/pano-rock5b-1736afd-{build,tests}.log`. Existing code snapshots and videos
were preserved. No export, build or test process remains running.
