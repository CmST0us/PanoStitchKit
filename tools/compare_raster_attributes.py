"""Test whether varying transforms commute with measured raster interpolation.

Only probes affine transforms of pure mathematical UVs. A rejected post-transform
is evidence about setup/interpolation, not a replacement interpolation algorithm.
"""
import argparse
from pathlib import Path
import numpy as np


def bits(values):
    return np.asarray(values, dtype='<f4').view('<u4')


def read(directory, name, width, height):
    result = np.fromfile(directory / name, '<f4').reshape(height, width, 4)
    if not np.isfinite(result).all():
        raise ValueError(f'Nonfinite trace: {directory / name}')
    return result


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('baseline', type=Path)
parser.add_argument('candidate', type=Path)
parser.add_argument('transform', choices=['flip-u', 'offset-u', 'half-u', 'double-u', 'negative-u', 'triple-u'])
args = parser.parse_args()
files = sorted(args.baseline.glob('*-0.f32le'))
if not files or {p.name for p in files} != {p.name for p in args.candidate.glob('*-0.f32le')}:
    raise ValueError('Missing or different geometry sets')
totals = np.zeros(5, dtype=np.int64)
for path in files:
    width, height = map(int, path.name.split('-')[0].split('x'))
    reference = read(args.baseline, path.name, width, height)
    candidate = read(args.candidate, path.name, width, height)
    name = path.name.replace('-0.', '-1.')
    if np.any(bits(read(args.baseline, name, width, height)) !=
              bits(read(args.candidate, name, width, height))):
        raise ValueError(f'Position/unity control changed: {name}')
    if np.any(bits(reference[:, :, 1]) != bits(candidate[:, :, 1])):
        raise ValueError(f'Unmodified vertical varying changed: {path.name}')
    if np.any(bits(candidate[:, :, :2]) != bits(candidate[:, :, 2:])):
        raise ValueError(f'Perspective/nonperspective mismatch: {path.name}')
    # These normal float32 UVs and small affine factors are exact in binary64.
    value = reference[:, :, 0].astype(np.float64)
    transforms = {
        'flip-u': lambda v: 1 - v, 'offset-u': lambda v: 1 + v,
        'half-u': lambda v: v * 0.5, 'double-u': lambda v: v * 2,
        'negative-u': lambda v: -v, 'triple-u': lambda v: v * 3,
    }
    exact = transforms[args.transform](value)
    nearest = exact.astype(np.float32)
    toward_zero = nearest.copy()
    rounded_up = np.abs(nearest.astype(np.float64)) > np.abs(exact)
    toward_zero[rounded_up] = np.nextafter(nearest[rounded_up], np.float32(0))
    expected = candidate[:, :, 0]
    counts = [expected.size,
              np.count_nonzero(bits(expected) != bits(nearest)),
              np.count_nonzero(bits(expected) != bits(toward_zero)),
              np.count_nonzero(bits(expected) != bits(expected[0:1, :])),
              0]
    # Reflection tests geometry symmetry independently of post-subtraction.
    if args.transform == 'flip-u':
        counts[4] = np.count_nonzero(bits(expected) != bits(reference[:, ::-1, 0]))
    totals += counts
    print(path.stem, dict(zip(['samples', 'rne_post_diff', 'rtz_post_diff',
                              'row_variation', 'reflected_baseline_diff'], counts)))
print('total', dict(zip(['samples', 'rne_post_diff', 'rtz_post_diff',
                         'row_variation', 'reflected_baseline_diff'], totals.tolist())))
