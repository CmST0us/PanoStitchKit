# Native-eye 4K rollback and prefetch contention audit — 2026-09-15

At the user's request, commit `254fef8` reverses the 2K working-eye implementation from `81ccc65`. Original 3840×3840 eyes feed PanoRect and Cylinder; seam resolution is 7680×768, and only final rotation/P010/encoding output is 3840×1920. Source code again matches `8248913`. The half-eye experiment report remains as history and is explicitly marked reverted.

## Reproducing the slowdown

Five consecutive runs used the same first 1200 source frames, ordinary NN, Speed/RealTime and 60 Mbps target. The first three changed only output resolution (8K→4K→8K), with inference prefetch enabled. Then 4K prefetch was turned off and on again. Trace summaries select frames 50–1149. All builds/tests finished before timing; no other build, test or video analysis ran during each export. Background user applications were left running, with broadly similar high CPU-load snapshots; they were not controlled.

| Run | Output | Prefetch | Total elapsed | End-to-end fps |
|---|---|---|---:|---:|
| A | 8K | on | 24.204 s | 49.58 |
| B | 4K | on | 29.835 s | 40.22 |
| C | 8K | on | 24.849 s | 48.29 |
| D | 4K | off | 25.248 s | 47.53 |
| E | 4K | on | 28.455 s | 42.17 |

The 4K slowdown recurred between two faster 8K runs. It is in ongoing processing, not primarily process startup. The encoder and final postprocess actually became faster at 4K. Earlier benchmark commands carried the explicit `--inference-prefetch` option from 8K into 4K without validating its benefit for the new output geometry; that assumption was incorrect for these runs.

## Where time went

Mean milliseconds, 1100 selected frames:

| Measurement | 8K A / C, prefetch on | 4K B / E, prefetch on | 4K D, prefetch off |
|---|---:|---:|---:|
| Decode-conversion + PanoRect GPU command duration | 3.844 / 3.750 | 4.682 / 4.690 | 1.926 |
| Ordinary preprocessing GPU command duration | 1.811 / 1.806 | 2.196 / 2.150 | 1.345 |
| Warp + compensation statistics GPU command duration | 4.778 / 4.680 | 6.032 / 5.970 | 2.463 |
| Final postprocess GPU command duration | 4.692 / 4.654 | 2.976 / 2.959 | 1.995 |
| VideoToolbox encode call, CPU wall time | 11.959 / 8.050 | 0.484 / 0.463 | 0.256 |

The actionable bottleneck is cross-frame prefetch contention: the producer prepares a later frame on the GPU while the consumer warps/composes the current frame. Disabling that overlap significantly reduces durations of the same GPU work and improves overall throughput, despite losing pipeline overlap. In the 4K B/E runs, 1084/1092 of 1100 warp submit/wait CPU scopes overlapped the other thread's decode/PanoRect submit/wait scope; with prefetch off, zero did. CPU scope overlap is not an exact GPU execution timeline. Hardware counters were not collected, so this does not distinguish memory-bandwidth contention, GPU scheduling/preemption or clock behavior. The precise reason the prefetched 4K case loses more than the prefetched 8K case remains below this level of measurement; encoder backpressure and scheduling differ, but no particular driver mechanism is claimed.

GPU durations must not be summed as a utilization measure when work overlaps. CPU spans are inclusive and include waiting. `frame.execute` covers a different subset of work with prefetch on versus off, so its isolated duration is not a like-for-like speed comparison.

## Production full-clip verification

A final 6606-frame run disabled timeline/profiling and omitted `--inference-prefetch`; all other encoder and image settings stayed the same.

- Video duration: 132.12 s.
- Complete export including startup/teardown: **131.080249 s**.
- Complete average: **50.396609 fps**, or **1.007932× real-time speed**.
- This single run is 1.039751 s faster than 1:1. It is not a guarantee for every future run.
- Output: 3840×1920, 50 fps, 6606 frames, no B frames.
- All 6606 SEI-stripped picture-packet checksums exactly match the earlier native-eye 4K export: `3129d6387ac1c37082e947c602e994c5b14f620941939a916ae66b106d40d0a4`.
- All 1200-frame 4K prefetch on/off/on runs match each other: `5fa79377ceff2b00177cef6d9c7cf7a280f37be8aab891a1d9751adb0e805067`.

The CLI already defaults inference prefetch to off (`apps/cli/export.cpp`). No global scheduling policy was changed in this audit; the recommended 4K command uses that existing default. Native decoding remains pipelined and the asynchronous hardware encoder remains enabled. Turning inference prefetch off does not mean switching to `--serial` or CPU stitching.

Release macos-dev, modules and sdk-only builds and vendor-header/platform-stub boundary checks passed. Four targeted tests passed: Metal compute, OQ101 configuration limits, assembly bindings and geometry. Generated videos were deleted after each validation; raw traces, process snapshots, scripts and build logs were removed after retaining these summaries.
