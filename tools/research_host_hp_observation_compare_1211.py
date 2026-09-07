#!/usr/bin/env python3
"""Report the observed native HP boundary; never treats differences as parity."""
import json
import pathlib
import sys
import numpy as np

prefix = sys.argv[1]
root = pathlib.Path("build")
pairs = []
for eye in range(2):
    before = prefix + f".hp-before{eye}.bgra"
    after = prefix + f".hp-after{eye}.bgra"
    pairs += [
        (f"eye{eye}_before_vs_png", before, root / f"real_projected_png_mask_1211/0-eye{eye}.bgra"),
        (f"eye{eye}_before_vs_srgb", before, root / f"real_projected_srgb_recheck_1211/0-eye{eye}.bgra"),
        (f"eye{eye}_before_vs_after", before, after),
        (f"eye{eye}_after_vs_final_stage", after, prefix + f".stage{eye}"),
    ]
pairs += [("hp_result_vs_composed_reference", prefix + ".hp-result.bgra",
           root / "hp_rolling_fixed_8k_capture/0-seam.bgra")]
rows = []
for label, a, b in pairs:
    a, b = pathlib.Path(a), pathlib.Path(b)
    if not a.is_file() or not b.is_file():
        rows.append(dict(comparison=label, error="missing capture"))
        continue
    if a.stat().st_size != b.stat().st_size:
        rows.append(dict(comparison=label, error="size mismatch",
                         actual_bytes=a.stat().st_size, reference_bytes=b.stat().st_size))
        continue
    x = np.memmap(a, mode="r", dtype="uint8").reshape(-1, 4)
    y = np.memmap(b, mode="r", dtype="uint8").reshape(-1, 4)
    rows.append(dict(comparison=label, bytes=int(x.size),
                     channel_mismatches=dict(zip("BGRA", np.count_nonzero(x != y, axis=0).tolist()))))
print(json.dumps(dict(scope="observed HP call, frame zero, diagnostic only", comparisons=rows), indent=2))
