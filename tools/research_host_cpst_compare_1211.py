#!/usr/bin/env python3
"""Compare captured complete-renderer CPST against source HP analysis."""
import json
import pathlib
import sys
import numpy as np
native, source = sys.argv[1:3]
rows = []
for name in ['extents.i32'] + [x + '.f32' for x in (
        'y00', 'cr00', 'cb00', 'y01', 'cr01', 'cb01',
        'alpha00', 'alpha01', 'mean_gray00', 'mean_gray01')]:
    a, b = pathlib.Path(native + '.cpst-' + name), pathlib.Path(source + '.source-cpst-' + name)
    if not a.is_file() or not b.is_file():
        rows.append(dict(name=name, error='missing capture'))
        continue
    if a.stat().st_size != b.stat().st_size:
        rows.append(dict(name=name, error='size mismatch', native_bytes=a.stat().st_size,
                         source_bytes=b.stat().st_size))
        continue
    x, y = np.fromfile(a, dtype='uint32'), np.fromfile(b, dtype='uint32')
    rows.append(dict(name=name, words=int(x.size), mismatches=int(np.count_nonzero(x != y))))
print(json.dumps(dict(scope='full renderer CPST, frame zero', comparisons=rows), indent=2))
sys.exit(0 if all(row.get('mismatches') == 0 for row in rows) else 1)
