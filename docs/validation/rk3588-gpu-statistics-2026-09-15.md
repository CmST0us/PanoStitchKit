# RK3588 GPU compensation statistics — 2026-09-15

Code: `aba45ca`. Baseline: SDK `507e34b`, including asynchronous MPP encoding and fenced GLES/RGA output. [Raw measurements and verification](rk3588-gpu-statistics-2026-09-15.json).

## Complete export

Rock5B RK3588, Mali-G610/Panfrost. `/home/flange/test.OSV`: 455 frames at 50 fps, native 3840×3840 eyes, 3840×1920 output, seam width 960. Release `-O3 -DNDEBUG`, explicit ordinary FP16 RKNN. No quality, input resolution, encoder or clock changes.

| Path | Elapsed | Throughput |
|---|---:|---:|
| CPU statistics, SDK `507e34b` | 29.1736 s | 15.596 fps |
| Resident GPU statistics | 28.1263 s | 16.177 fps |

Throughput increases **3.7%**, with **3.6%** less elapsed time. This is a modest improvement, still below the 50 fps required for 1:1 export. Full-clip runs were sequential without overlapping board builds, tests or video analysis. Shader caches were warmed by validation; process startup and final drain are included. This is one full-clip A/B, not a confidence interval.

## Implementation

Production `prepareAnalysis` retains the two cropped/blurred textures and the histogram comparison mask on GLES. It reads histogram, edge and color summary arrays instead of materializing pixel images. CPU boundary solving supplies column geometry through an owning `collectColor` callback; the CPU solvers and temporal state remain unchanged. CPU also retains the small integer merge of edge column bins into block bins.

Each column keeps its original row order, explicit half rounding and fused arithmetic. A naive GPU port with large per-thread arrays took about 18.2 ms for reduction and was rejected. The final shader uses separate specialized kernels for histogram, edge counts, edge regions, edge curves/bins and color. Edge region work is parallel across eyes and regions, reducing per-thread temporary state without reordering a sum.

GPU inputs are owned by a retained frame object. If another analysis is prepared while an earlier callback remains alive, it receives separate scratch resources. No fabricated host pixel pointers are used: resident prepared views carry geometry only, with pixel work explicitly supplied by the callback. Diagnostic `prepare`, `prepareViews` and direct host collectors keep their original contracts.

GLES buffer mapping is an explicit summary readback on the context thread. Resource leases remain non-host-mappable. New entry-point signatures are checked against Khronos declarations on supported builds, and no vendor headers or architecture compiler flags enter neutral modules.

## Stage evidence

Separate 60-frame profile, frames 5–54; inclusive CPU wall times contain GPU waits and cannot be added as independent savings:

| Scope | Mean |
|---|---:|
| GLES preparation submission | 1.11 ms |
| Histogram and edge reduction, including completion/readback | 4.71 ms |
| Color collection, including readback | 0.73 ms |
| Complete compensation analysis | 8.12 ms |
| AI composition | 19.34 ms |

The preceding validated pipeline profile had compensation analysis at 10.37 ms and AI composition at 21.61 ms. These stage comparisons provide context; the fresh complete-export A/B above is the performance result.

## Correctness and delivery

Both complete MP4 files are byte-identical, SHA-256:

`113e0646725d7ab1f9c11b0f50e9a32a66bef70e31eb4cf31c8053fc68fb7b6c`

This is also the fully decoded/probed file from the preceding validation: 455 HEVC frames, 3840×1920, yuv420p, 50 fps, no B frames and 427 AAC frames.

- GPU vs portable CPU tests compare every histogram count, gray sum, edge count/curve/light statistic, and color count/Y/Cr/Cb sum bit-for-bit. Fixtures cover RGBA/BGRA, 193/960/1920 columns, 96/384 statistics rows, alpha boundaries, trusted/untrusted blocks and retained callbacks across another preparation. Invalid geometry is rejected.
- Board full CTest: **102 passed, 10 platform skips, 0 failures**, 83.40 seconds.
- macOS Release build and targeted tests: **5 passed, 2 platform skips**. Vendor-header and platform-stub-parity checks passed.
- Installed SDK: `/home/flange/psk-sdk-aba45ca`. It exported six 4K frames using its own installed model/resources; the result decoded successfully.
- Code and report are pushed to GitHub and GitLab. Scratch outputs, logs and measurement scripts are cleaned; SDK installations remain available.
