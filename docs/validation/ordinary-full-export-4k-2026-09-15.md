# Ordinary NN full-clip 4K export — 2026-09-15

Code revision: `adf91e91731dc5909b7e6fdf0428f806aff6aad3` (SDK code unchanged from the preceding 8K run). Release binary, macOS Apple M1 Max. Only the output size changed to 3840×1920; ordinary NN, inference prefetch, Speed/RealTime, 60 Mbps target, complete 6606-frame input and disabled profiling/timeline match the preceding run. Exact command and progress timestamps are in JSON.

| Metric | Previous 8K | Current 4K |
|---|---:|---:|
| Output size | 7680×3840 | 3840×1920 |
| Input video duration | 132.12 s | 132.12 s |
| End-to-end elapsed | 136.272912 s | 157.477395 s |
| End-to-end fps | 48.476252 | 41.948878 |
| Video duration / elapsed | 0.969525× | 0.838978× |
| Output frames | 6606 | 6606 |
| B frames | 0 | 0 |

The 4K run took 21.204483 seconds longer (15.56% more elapsed time). These are single runs with uncontrolled background application load, not a repeated controlled A/B experiment. The result does not demonstrate a speed benefit from lowering output resolution and does not establish the cause of the slowdown. No builds or tests ran concurrently; the benchmark test-process preflight passed.

ffprobe confirmed 3840×1920, 50 fps, 6606 frames and has_b_frames=0. ffmpeg processed all 6606 encoded video packets after removing SEI NAL units. The full-clip packet checksum is retained as a new 4K baseline; there is no previous 4K picture reference, and no picture-equivalence claim is made against the 8K export. The 999269651-byte video was deleted after validation. The scratch directory was removed; only this report and JSON are retained.
