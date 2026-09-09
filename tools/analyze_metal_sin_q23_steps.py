"""Audit SFU2 step positions on the complete Q23 lattice in [0, 1/32].

This interval is a probe range, not an asserted hardware segment. The linear
staircase below is an exploratory candidate located from the event spectrum;
its necessary conditions do not prove an implementation or coefficient table.
"""

import argparse
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dense', help='Direct SFU2 six-float records at i*2^-23, i=0..262144')
    parser.add_argument('control', help='Earlier direct i*2^-20 grid over [0,1]')
    args = parser.parse_args()
    dense = np.fromfile(args.dense, '<f4').reshape(-1, 6)
    control = np.fromfile(args.control, '<f4').reshape(-1, 6)
    expected = np.arange(262145, dtype='<f4') * np.float32(2**-23)
    if dense.shape != (262145, 6) or control.shape != (1048577, 6):
        raise ValueError('Unexpected grid shape')
    if not np.array_equal(dense[:, 0].view('<u4'), expected.view('<u4')):
        raise ValueError('Dense input grid differs')
    if not np.isfinite(dense).all() or np.any((dense[:, 1] < 1) | (dense[:, 1] >= 2)):
        raise ValueError('Invalid direct outputs')
    if not np.array_equal(dense[::8].view('<u4'), control[:32769].view('<u4')):
        raise ValueError('Dense/control intersection differs')
    print(json.dumps({'control_records_bit_exact': 32769}))
    y = dense[:, 1].view('<u4').astype(np.int64)
    difference = np.diff(y)
    for sign in (1, -1):
        events = np.flatnonzero(difference * sign > 0) + 1
        print(json.dumps({'direction': 'rise' if sign > 0 else 'fall',
                          'count': len(events), 'first_index': int(events[0]),
                          'last_index': int(events[-1]),
                          'modulo_4_counts': np.bincount(events % 4, minlength=4).tolist()}))
    # Necessary condition for a candidate linear contribution plus a remainder
    # that is constant for each group of four Q23 inputs. Output ULP is 2^-23;
    # the candidate linear staircase operates in quarter-ULP integer units.
    n = np.arange(len(y), dtype=np.int64)
    linear = 10583 * n // 131072
    falls_inside_group = (difference < 0) & (n[1:] % 4 != 0)
    exceptions = n[1:][falls_inside_group & (np.diff(linear) != 1)]
    # If y=floor((R[group]-linear[n])/4), each observed y restricts R to an
    # integer interval. Intersect all four constraints without fitting R.
    lower = (4*y[:-1] + linear[:-1]).reshape(-1, 4).max(axis=1)
    upper = (4*y[:-1] + linear[:-1] + 3).reshape(-1, 4).min(axis=1)
    print(json.dumps({'candidate_linear_numerator': 10583, 'candidate_linear_denominator': 131072,
                      'nonboundary_falls': int(falls_inside_group.sum()),
                      'falls_outside_candidate_steps': exceptions.tolist(),
                      'empty_remainder_interval_groups': np.flatnonzero(lower > upper).tolist(),
                      'necessary_conditions_only': True}))


if __name__ == '__main__':
    main()
