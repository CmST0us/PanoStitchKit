"""Diagnostic two-stage fixed-precision texture filtering hypotheses."""
import argparse
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('csv')
a = p.parse_args()
r = np.genfromtxt(a.csv, delimiter=',', names=True)
v = np.stack([r[k] for k in ['a', 'b', 'c', 'd']], axis=1)
expected = r['pixel'].astype('f4').view('u4')
if not len(r) or np.any(r['pixel'] != r['normalized']):
    raise ValueError('Missing samples or inconsistent coordinate controls')


def rounded(exact):
    f = exact.astype('f4')
    n = np.nextafter(f, np.where(f.astype('f8') < exact,
                                np.float32(np.inf), np.float32(-np.inf)).astype('f4'))
    tie = (f.astype('f8') + n.astype('f8')) * .5 == exact
    f = np.where(tie & (abs(n) > abs(f)), n, f).astype('f4')
    f[f == 0] = 0
    return f


results = []
for axis in ['horizontal', 'vertical']:
    inputs = v if axis == 'horizontal' else v[:, [0, 2, 1, 3]]
    fraction = r['fx'] if axis == 'horizontal' else r['fy']
    outer = r['fy'] if axis == 'horizontal' else r['fx']
    weights = np.stack([1-fraction, fraction, 1-fraction, fraction], axis=1)
    products = inputs * weights
    for exponent_source in ['input', 'product']:
        source = inputs if exponent_source == 'input' else products
        exponents = np.frexp(np.max(abs(source.reshape(-1, 2, 2)), axis=2))[1]
        for precision in range(24, 45):
            aligned = np.ldexp(products.reshape(-1, 2, 2),
                               (precision-exponents)[:, :, None])
            sums = np.ldexp(np.sum(np.trunc(aligned), axis=2), exponents-precision)
            final_products = sums * np.stack([1-outer, outer], axis=1)
            for final_source in ['input', 'product']:
                source2 = sums if final_source == 'input' else final_products
                exponent2 = np.frexp(np.max(abs(source2), axis=1))[1]
                for precision2 in range(24, 45):
                    aligned2 = np.ldexp(final_products, (precision2-exponent2)[:, None])
                    exact = np.ldexp(np.sum(np.trunc(aligned2), axis=1), exponent2-precision2)
                    bad = int(np.count_nonzero(rounded(exact).view('u4') != expected))
                    results.append((bad, axis, exponent_source, precision,
                                    final_source, precision2))
for result in sorted(results)[:20]:
    print(result)
print('samples=', len(r), 'candidates=', len(results))
