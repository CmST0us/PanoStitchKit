#!/usr/bin/env python3
"""Compare full-host frame-zero captures to composed native-stage references.

This is a diagnostic, not a claim of full-host parity or SDK independence.
The capture prefix is the PSK_NATIVE_RENDER_FRAME0 destination.
"""
import json
import pathlib
import sys

import numpy as np

prefix = pathlib.Path(sys.argv[1])
build = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("build")
pairs = [
    ("upper_seam", str(prefix) + ".stage0", build / "real_projected_rolling_fixed_7680/0-eye0.bgra", "uint8"),
    ("lower_seam", str(prefix) + ".stage1", build / "real_projected_rolling_fixed_7680/0-eye1.bgra", "uint8"),
    ("cylinder", str(prefix) + ".stage2", build / "cylinder_rolling_fixed_8k_capture/0-cylinder.rgba16f", "uint16"),
    ("final", prefix, build / "rolling_fixed_8k_final_capture/0-final.rgba16f", "uint16"),
]
rows = []
for label, actual_path, reference_path, dtype in pairs:
    actual_path, reference_path = pathlib.Path(actual_path), pathlib.Path(reference_path)
    if not actual_path.is_file() or not reference_path.is_file():
        rows.append(dict(stage=label, error="missing capture or reference"))
        continue
    if actual_path.stat().st_size != reference_path.stat().st_size:
        rows.append(dict(stage=label, error="size mismatch", actual_bytes=actual_path.stat().st_size,
                         reference_bytes=reference_path.stat().st_size))
        continue
    actual = np.memmap(actual_path, dtype=dtype, mode="r")
    reference = np.memmap(reference_path, dtype=dtype, mode="r")
    different = (actual != reference).reshape(-1, 4)
    channel_names = "BGRA" if dtype == "uint8" else "RGBA"
    rows.append(dict(stage=label, words=int(actual.size),
                     mismatches=int(np.count_nonzero(different)),
                     channel_mismatches=dict(zip(channel_names,
                         np.count_nonzero(different, axis=0).tolist()))))
print(json.dumps(dict(scope="frame zero, composed reference", comparisons=rows), indent=2))
sys.exit(0 if all(row.get("mismatches") == 0 for row in rows) else 1)
