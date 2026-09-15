# 4K export with 2K working eyes — 2026-09-15

Historical experiment: reverted at the user’s request. The current CLI again stitches native 3840×3840 eyes and only changes the final output viewport to 4K.

Ordinary Metal 4K exports from 3840×3840 eyes now reduce each eye to 1920×1920 before stitching. The CLI selects `inputScale=2` for this case. The SDK exposes that setting explicitly, defaulting to native input size. Other configurations retain their existing behavior; unsupported half-size CPU/GLES/high-precision requests fail rather than silently producing a different pipeline.

The new Metal P010 conversion kernel performs decoded-RGB 2×2 box filtering in the existing decode/PanoRect command batch. It writes only the reduced RGBA textures. Both PanoRect and Cylinder consume those textures. Seam geometry follows the working width: 3840×384 instead of 7680×768. Cylinder remains 3840×2160. HEVC decoding still produces native P010; this is not decoder-side reduced-resolution decoding. Sensor dimensions, calibration and IMU readout timing remain original, while normalized texture coordinates apply to the reduced eyes. Compensation uses the actual working eye height.

## Full-clip result

Same 6606-frame 132.12-second input, ordinary NN, inference prefetch, Speed/RealTime, no B frames, 3840×1920 output and 60 Mbps target. Release build; profiling/timeline disabled. No concurrent builds/tests. Exact command and progress timestamps are in JSON.

| Mode | End-to-end elapsed | Average fps |
|---|---:|---:|
| Previous 4K output with native eyes | 157.477395 s | 41.948878 |
| 4K output with half-size eyes | 134.411699 s | 49.147508 |

Elapsed time decreased by 23.065697 seconds (14.65%). This run was 2.291699 seconds slower than 1:1 (0.982950× real-time speed). These are sequential single runs with uncontrolled background application load, so the difference is an observed result, not a guaranteed speedup.

## Verification

- Release macos-dev, modules and sdk-only builds passed. Vendor-header and platform-stub boundary checks passed; no vendor headers introduced into neutral modules.
- Metal conversion tests compare both reduced eyes against independent CPU P010 decode plus double-precision box filtering, including edges. Native decode oracle tests remain passing. Unsupported host capability is rejected.
- Configuration tests verify native decoded size, reduced RGBA and seam sizes, and invalid/unsupported scale rejection. Assembly tests preserve the real sensor calibration dimensions and readout timing; binding tests passed.
- Full export: ffprobe confirms 6606 frames, 3840×1920, 50 fps and has_b_frames=0. ffmpeg processed every encoded picture packet; its SEI-stripped checksum is a new baseline because the new filtering and seam resolution intentionally change picture output.
- Visual spot checks at 0, 60 and 120 seconds showed no obvious global orientation or seam discontinuity. They are not exhaustive image-quality validation.
- Native 8K regression: 600 frames exactly match the existing SEI-stripped picture-packet SHA-256 `3b30dcf6810a3cc020afd405cd5fb70fb23b6c0e1b0b6cb1f67c3dcd210ef8d5`.
- Following the full run, compensation height selection moved from the CLI to the binding, using the same 1920 value. The final 60-frame 4K smoke passed and its first-frame preview exactly matched the full run.

All generated videos were removed after verification (including the 998395166-byte full export). Scratch logs, previews and build logs were removed after recording results. Only this report and JSON are retained.
