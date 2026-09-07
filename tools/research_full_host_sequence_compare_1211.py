#!/usr/bin/env python3
"""Compare a continuous native renderer capture with SDK sequence output."""
import json
import pathlib
import sys
import numpy as np
native, sdk = sys.argv[1], pathlib.Path(sys.argv[2])
rows = []
count = int(sys.argv[3]) if len(sys.argv) > 3 else 2
if not 1 <= count <= 512:
    raise SystemExit("Expected 1..512 frames")
for index in range(count):
    a = pathlib.Path(native + (f'.frame{index}' if index else ''))
    b = sdk / f'{index}-final.rgba16f'
    expected_bytes = 7680 * 3840 * 8
    if not a.is_file() or not b.is_file():
        rows.append(dict(frame=index, error='missing capture'))
        continue
    if a.stat().st_size != expected_bytes or b.stat().st_size != expected_bytes:
        rows.append(dict(frame=index, error='unexpected capture size'))
        continue
    x, y = [np.memmap(p, dtype='uint16', mode='r').reshape(-1, 4) for p in (a, b)]
    counts = np.count_nonzero(x != y, axis=0)
    rows.append(dict(frame=index, half_words=int(x.size), mismatches=int(counts.sum()),
                     channel_mismatches=dict(zip('RGBA', counts.tolist()))))
print(json.dumps(dict(scope='continuous full-renderer versus public SDK', frames=rows), indent=2))
sys.exit(0 if all(row.get('mismatches') == 0 for row in rows) else 1)
