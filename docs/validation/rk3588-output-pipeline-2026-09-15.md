# RK3588 bounded encoding and asynchronous output — 2026-09-15

Code commits: `12da0af` (MPP / DMA pool), `507e34b` (GLES / RGA).

## Complete export

Rock5B RK3588 / Mali-G610 (Panfrost), `/home/flange/test.OSV`, 455 frames at 50 fps. Native 3840×3840 eyes, 3840×1920 output, seam width 960, explicit ordinary FP16 RKNN model. Release `-O3 -DNDEBUG`. No input downscaling, model changes, inference prefetch, clock changes or encoder quality changes.

| Path | Complete elapsed | Throughput |
|---|---:|---:|
| Previous SDK `3ec8fef` | 38.9846 s | 11.671 fps |
| Bounded MPP worker `12da0af` | 32.5955 s | 13.959 fps |
| MPP worker + GLES fence / RGA worker | 29.1074 s | 15.632 fps |

Together these changes increase throughput **33.9%** and reduce elapsed time **25.3%**. The second change improves throughput another **12.0%** over asynchronous encoding alone. This is still below the fixture's 50 fps real-time export target.

Runs were sequential and did not overlap board builds, tests or video analysis. Python monotonic wall time includes startup, processing and final drain. These are single complete-clip runs, not a confidence interval. [Raw measurements and verification](rk3588-output-pipeline-2026-09-15.json).

## Implementation

- MPP `submit()` queues a retained `TimedPicture`; one worker performs the existing synchronous FIXQP encode operation. The three-item bound includes queued inputs, the active frame and encoded samples waiting to be received. A full receive queue waits for progress instead of exhausting the session's bounded drain retry budget. Drain waits for all accepted frames; destruction joins the active operation before destroying MPP. DTS remains PTS and no B frames are introduced.
- DMA pool allocation, lookup, counters and retirement now use a mutex because the producer and encoder worker access the pool concurrently. No vendor headers enter neutral runtime modules.
- Native NV12 output uses two RGBA scratch slots. The same GLES context submits quantization after its source rendering, then publishes a native fence. A dedicated worker waits for GPU completion and runs the existing synchronous RGA conversion. The main processing thread can proceed to the next frame. This uses worker-side synchronization, **not** direct `IM_ASYNC` acquire/release-fence submission to librga.
- Each scratch slot waits for its previous conversion before reuse. Source GLES leases remain in slots and retire on the context thread, because the GLES pool is context-thread owned. Output leases remain retained until device work completes. Consumers receive a pending completion, which becomes ready only after RGA succeeds; errors propagate through it. Shutdown joins the conversion worker before releasing slots/imports.
- If native GLES fence entry points are unavailable, the existing fence helper falls back to `glFinish`. Fence publication failures finish submitted GPU work before releasing resources and report an error.

## Where the waiting moved

Separate 60-frame profiling, means over frames 5–54:

| Scope | Mean |
|---|---:|
| Main-thread native output stage | 0.331 ms |
| Scratch-slot reuse wait | 0.001 ms |
| Quantization / fence submission | 0.268 ms |
| Worker GPU completion wait | 17.418 ms |
| Worker RGA conversion | 4.792 ms |
| PanoRect | 13.134 ms |
| Ordinary NN inference | 18.624 ms |
| AI composition | 21.613 ms |

The previous output stage was about 19.7 ms. Moving its wait off the main thread does not eliminate the GPU work: PanoRect was about 7.2 ms in the encoder-only profile and increases with overlapping work. Inclusive CPU wall scopes contain waits and must not be added as independent savings. Complete-export timing is the performance result.

## Validation

All three complete output MP4 files have the same SHA-256:

`113e0646725d7ab1f9c11b0f50e9a32a66bef70e31eb4cf31c8053fc68fb7b6c`

Full decode/probe: 455 HEVC frames, 3840×1920, yuv420p, 50 fps, no B frames; 427 AAC frames. There is no numerical image change on this fixture.

New hardware coverage includes blocked input completions, three-frame backpressure, lease retention, drain/order/timestamps, four concurrent DMA allocation/lookup/retirement workers, and GLES fence waiting followed by RGA conversion on a thread without a GL context. The latter checks channel values, orientation, quantization, range and reuse. Full regression and installed SDK results are recorded in the accompanying JSON.

- Board full CTest: **102 passed, 10 platform skips, 0 failures**, 82.35 seconds.
- macOS Release build succeeded; targeted tests had three passes and three unavailable-platform skips. Vendor-header and platform-stub-parity checks passed.
- Installed SDK: `/home/flange/psk-sdk-507e34b`. Its CLI exported six 4K frames using its own installed resources/model, and the result decoded successfully.
- Code and this report are pushed to GitHub and GitLab. Temporary videos, logs and measurement scripts are removed; intentional SDK installations remain available.
