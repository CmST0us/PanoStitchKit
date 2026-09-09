"""Check candidate integer SFU2 square terms with exact intercept bounds.

The linear and quadratic coefficients are research candidates, not recovered
SDK constants. For each candidate, allow an arbitrary real intercept A in
R=floor(A - 5291*q/2^30). Intersect all observed R intervals using integer
numerators. An empty intersection rejects this particular candidate for every
A. This does not exclude other coefficients or multiplication algorithms.
"""

import argparse
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dense')
    args = parser.parse_args()
    records = np.fromfile(args.dense, '<f4').reshape(-1, 6)
    expected = np.arange(262145, dtype='<f4') * np.float32(2**-23)
    if records.shape != (len(expected), 6) or not np.array_equal(
            records[:, 0].view('<u4'), expected.view('<u4')):
        raise ValueError('Expected complete Q23 grid over [0,1/32]')
    if not np.isfinite(records).all() or np.any((records[:, 1] < 1) | (records[:, 1] >= 2)):
        raise ValueError('Invalid SFU2 outputs')
    # Removing a fixed bit offset keeps all subsequent products within int64.
    y = records[:-1, 1].view('<u4').astype(np.int64) - 0x3fc90000
    n = np.arange(len(y), dtype=np.int64)
    centered_product = (131072 - n) * 10583
    trunc_product = np.sign(centered_product) * (np.abs(centered_product) // 131072)
    linear_modes = {
        'floor_index': 10583*n//131072,
        'truncate_centered': 10583-trunc_product,
    }
    d = np.arange(65536, dtype=np.int64) - 32768
    denominator = 1 << 30
    for linear_name, linear in linear_modes.items():
        lower = (4*y+linear).reshape(-1, 4).max(axis=1)
        upper = (4*y+linear+3).reshape(-1, 4).min(axis=1)
        print(json.dumps({'linear': linear_name,
                          'empty_group_intervals': np.flatnonzero(lower > upper).tolist()}))
        if linear_name == 'truncate_centered':
            # d<0 maps to -d-1, d>=0 maps to d. Thus mirror partners are
            # group 32767-z and group 32768+z. No square coefficient is used.
            mirror_lower = np.maximum(lower[:32768][::-1], lower[32768:])
            mirror_upper = np.minimum(upper[:32768][::-1], upper[32768:])
            print(json.dumps({'audit': 'ones_complement_mirror',
                              'empty_magnitude_indices': np.flatnonzero(
                                  mirror_lower > mirror_upper).tolist(),
                              'unique_remainders_excluding_known_exception': int(np.count_nonzero(
                                  mirror_lower[:-1] == mirror_upper[:-1])),
                              'compared_pairs_excluding_known_exception': 32767}))
            # This additional narrowing is conditional on a monotone remainder;
            # consistency does not establish that the hardware is monotone.
            conditional_lower = np.maximum.accumulate(mirror_lower[:-1][::-1])[::-1]
            conditional_upper = np.minimum.accumulate(mirror_upper[:-1])
            print(json.dumps({'audit': 'conditional_monotone_remainder',
                              'empty_magnitude_indices': np.flatnonzero(
                                  conditional_lower > conditional_upper).tolist(),
                              'unique_remainders': int(np.count_nonzero(
                                  conditional_lower == conditional_upper)),
                              'assumes_nondecreasing_square_contribution': True}))
        # Relax the model by omitting the already-known exceptional first group.
        # Every rejection below therefore has a witness away from that group.
        for transform, z in [('signed', d), ('magnitude', np.abs(d)),
                             ('ones_complement_magnitude', np.where(d < 0, -d-1, d))]:
            for omitted_bits in (0, 4, 5, 6, 7, 8, 9, 10):
                q = z*z - (z & ((1 << omitted_bits)-1))**2
                lows = lower[1:]*denominator + 5291*q[1:]
                highs = (upper[1:]+1)*denominator + 5291*q[1:]
                li = int(np.argmax(lows))
                ui = int(np.argmin(highs))
                low, high = int(lows[li]), int(highs[ui])
                print(json.dumps({'linear': linear_name, 'square_input': transform,
                                  'omitted_low_product_bits': omitted_bits,
                                  'quadratic_numerator': 5291, 'denominator': denominator,
                                  'intercept_lower_numerator': low,
                                  'intercept_upper_exclusive_numerator': high,
                                  'lower_witness_group': li+1, 'upper_witness_group': ui+1,
                                  'rejected_for_any_intercept': low >= high}))


if __name__ == '__main__':
    main()
