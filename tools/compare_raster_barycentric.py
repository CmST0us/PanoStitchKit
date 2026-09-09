"""Compare directly interpolated UV with independently interpolated vertex bases.

Rejecting a reconstruction rules out that float32 post-combination; it does not
rule out higher-precision combinations within the hardware setup stage.
"""
import argparse
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('baseline', type=Path)
p.add_argument('basis', type=Path)
a = p.parse_args()
files = sorted(a.baseline.glob('*-0.f32le'))
if not files or {f.name for f in files} != {f.name for f in a.basis.glob('*-0.f32le')}:
    raise ValueError('Missing or different geometry sets')


def bits(v):
    return np.asarray(v, dtype='<f4').view('<u4')


def rtz(v):
    rounded = v.astype('<f4')
    away = np.abs(rounded.astype('f8')) > np.abs(v)
    return np.where(away, np.nextafter(rounded, np.float32(0)), rounded)


totals = {}
for path in files:
    w, h = map(int, path.name.split('-')[0].split('x'))
    uv = np.fromfile(path, '<f4').reshape(h, w, 4)
    basis = np.fromfile(a.basis / path.name, '<f4').reshape(h, w, 4)
    if not np.isfinite(basis).all():
        raise ValueError('Nonfinite basis')
    control = path.name.replace('-0.', '-1.')
    if (a.baseline / control).read_bytes() != (a.basis / control).read_bytes():
        raise ValueError('Position/unity control changed')
    triangle = basis[:, :, 3]
    if not np.isin(triangle, [0, 1]).all():
        raise ValueError('Invalid flat triangle identity')
    edge = ((2 * np.arange(w) + 1) * h)[None, :] - ((2 * np.arange(h) + 1) * w)[:, None]
    if np.any((edge < 0) & (triangle != 0)) or np.any((edge > 0) & (triangle != 1)):
        raise ValueError('Triangle identity differs from integer edge test')
    first = triangle == 0
    b0, b1, b2 = (basis[:, :, i].astype('f8') for i in range(3))
    # Original vertices: triangle 0 BR,BL,TL; triangle 1 BR,TL,TR.
    single = np.where(first, uv[:, :, 0], uv[:, :, 1])
    combined = np.where(first, uv[:, :, 1], uv[:, :, 0])
    sum_pair = np.where(first, b0 + b1, b0 + b2)
    complement = 1 - np.where(first, b2, b1)
    stats = {'pixels': w*h,
             'single_basis_diff': int(np.count_nonzero(bits(single) != bits(b0))),
             'sum_rne_diff': int(np.count_nonzero(bits(combined) != bits(sum_pair))),
             'sum_rtz_diff': int(np.count_nonzero(bits(combined) != bits(rtz(sum_pair)))),
             'complement_rne_diff': int(np.count_nonzero(bits(combined) != bits(complement))),
             'complement_rtz_diff': int(np.count_nonzero(bits(combined) != bits(rtz(complement)))),
             'partition_rne_not_one': int(np.count_nonzero(bits(b0+b1+b2) != bits(np.float32(1))))}
    print(path.stem, stats)
    for key, value in stats.items():
        totals[key] = totals.get(key, 0) + value
print('total', totals)
