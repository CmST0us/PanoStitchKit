"""Test specified truncated partial-product models against SFU2 intervals.

Research only. Coefficients and the centered linear rule are hypotheses. Each
model permits any real additive constant; rejection uses exact integer bounds.
Passing these necessary conditions would still not prove a hardware algorithm.
"""

import argparse
import json

import numpy as np


def mirror_bounds(path):
    records = np.fromfile(path, '<f4').reshape(-1, 6)
    expected = np.arange(262145, dtype='<f4') * np.float32(2**-23)
    if records.shape != (len(expected), 6) or not np.array_equal(
            records[:, 0].view('<u4'), expected.view('<u4')):
        raise ValueError('Expected direct Q23 grid over [0,1/32]')
    if not np.isfinite(records).all() or np.any((records[:, 1] < 1) | (records[:, 1] >= 2)):
        raise ValueError('Invalid direct SFU2 output')
    y = records[:-1, 1].view('<u4').astype(np.int64) - 0x3fc90000
    n = np.arange(len(y), dtype=np.int64)
    product = (131072-n)*10583
    linear = 10583-np.sign(product)*(np.abs(product)//131072)
    low = (4*y+linear).reshape(-1, 4).max(axis=1)
    high = (4*y+linear+3).reshape(-1, 4).min(axis=1)
    # Omit z=32767: its mirror partner is the already exceptional group zero.
    return (np.maximum(low[:32768][::-1], low[32768:])[:-1],
            np.minimum(high[:32768][::-1], high[32768:])[:-1])


def candidates(z):
    for coefficient_columns in (False, True):
        for folded in (False, True):
            columns = np.zeros((44, len(z)), dtype=np.int64)
            for i in range(15):
                for j in range(i if folded else 0, 15):
                    coefficient_bits = [c for c in range(13) if (5291 >> c) & 1] if coefficient_columns else [0]
                    for c in coefficient_bits:
                        k = i+j+c+int(folded and i != j)
                        columns[k] += ((z >> i) & 1)*((z >> j) & 1)*(1 << k)
            exact = z*z*(5291 if coefficient_columns else 1)
            if not np.array_equal(columns.sum(axis=0), exact):
                raise AssertionError('Untruncated bit matrix does not reconstruct the exact product')
            retained = np.cumsum(columns[::-1], axis=0)[::-1]
            for cutoff in range(34 if coefficient_columns else 23):
                numerator = retained[cutoff] * (1 if coefficient_columns else 5291)
                yield {'model': 'bit_columns', 'coefficient_in_columns': coefficient_columns,
                       'folded_square': folded, 'cutoff': cutoff}, numerator
    terms = []
    for j in range(8):
        previous = ((z >> (2*j-1)) & 1) if j else 0
        digit = previous+((z >> (2*j)) & 1)-2*((z >> (2*j+1)) & 1)
        terms.append(digit*z*(1 << (2*j)))
    terms = np.array(terms)
    if not np.array_equal(terms.sum(axis=0), z*z):
        raise AssertionError('Untruncated radix-4 rows do not reconstruct the square')
    for cutoff in range(23):
        for mode in ('floor', 'toward_zero', 'nearest_ties_positive'):
            if mode == 'floor':
                rounded = (terms >> cutoff) << cutoff
            elif mode == 'toward_zero':
                rounded = np.sign(terms)*((np.abs(terms) >> cutoff) << cutoff)
            else:
                rounded = ((terms+(1 << cutoff)//2) >> cutoff) << cutoff
            yield {'model': 'radix4_rows', 'rounding': mode, 'cutoff': cutoff}, 5291*rounded.sum(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dense')
    args = parser.parse_args()
    low, high = mirror_bounds(args.dense)
    if np.any(low > high):
        raise ValueError('Mirror remainder assumptions have contradictory intervals')
    z = np.arange(len(low), dtype=np.int64)
    denominator = 1 << 30
    for description, numerator in candidates(z):
        lower = low*denominator+numerator
        upper = (high+1)*denominator+numerator
        li, ui = int(np.argmax(lower)), int(np.argmin(upper))
        l, u = int(lower[li]), int(upper[ui])
        print(json.dumps({**description, 'denominator': denominator,
                          'intercept_lower_numerator': l, 'intercept_upper_exclusive_numerator': u,
                          'lower_witness_magnitude': li, 'upper_witness_magnitude': ui,
                          'rejected_for_any_intercept': l >= u}))


if __name__ == '__main__':
    main()
