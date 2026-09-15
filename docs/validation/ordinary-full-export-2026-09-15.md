# Ordinary NN full-clip export retest — 2026-09-15

Measured code: `1ddb52f3959597314975d93df6413fbcc099f29c`, branch `realtime`, macOS Apple M1 Max, Release (`-O3 -DNDEBUG`).

The complete input clip was exported with ordinary NN, 7680×3840 output, Speed policy (RealTime, no B frames), inference prefetch enabled, default CoreML compute units and 60 Mbps target. `--frames 0` exported all 6606 frames. Timeline/profiling were disabled. The JSON contains the exact command and timing observations.

| Metric | Result |
|---|---:|
| Video duration | 132.12 s |
| Frames | 6606 |
| End-to-end elapsed, including process startup and teardown | 136.272912 s |
| End-to-end throughput | 48.476252 fps |
| Video duration / elapsed | 0.969525× |
| Excess time over 1:1 | 4.152912 s |
| Output frame rate | 50 fps |
| B frames (ffprobe has_b_frames) | 0 |

This single full-clip run is slightly below the 50 fps needed for 1:1 on this input. It does not establish a multi-run mean or a 60 fps result. Other user applications were active; their processes were left untouched. No build or test ran concurrently with the export, and the benchmark test-process preflight passed.

Validation: ffprobe confirmed 7680×3840, 6606 frames, 50 fps and no B frames. All 6606 encoded video packets were processed by ffmpeg after removing SEI NAL units. The first 3000 packet checksums exactly matched the existing reference SHA-256 `d9612dcc0743a3bd6b4b6e4283e0f5895bca240b33464b93533e7af1b56e166a`. The remaining frames have no prior reference; the full-clip checksum in JSON is a new baseline, not a claim of reference equality for those frames.

Cleanup: removed the prior Pano test sample log and generated Python caches before measuring. No prior MP4/PPM/sample output was found under build/. Retained the Release executable and required resources. The 999872577-byte output video was deleted after successful validation; only this report and its JSON are retained, and the temporary run directory is removed. No SDK code changed.
