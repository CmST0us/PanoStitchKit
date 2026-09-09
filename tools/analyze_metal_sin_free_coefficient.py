"""Find exact feasibility certificates for R=floor(A-C*q) with free A and C.

The surrounding SFU2 linear/mirror assumptions remain conditional. Unlike the
fixed-coefficient audit, this permits every real C for the square-only models.
All separating constraints and feasibility checks use Python arbitrary-size
integers and rational numbers. An iteration limit reports unknown, not failure.
"""

import argparse
from fractions import Fraction
import json

import numpy as np

from analyze_metal_sin_partial_products import candidates, mirror_bounds


def rational(value):
    return {'numerator': value.numerator, 'denominator': value.denominator}


def solve(lower, upper, q, initial=Fraction(5291, 1 << 30), limit=128):
    lower, upper, q = list(map(int, lower)), list(map(int, upper)), list(map(int, q))
    if not lower or len(lower) != len(upper) or len(q) != len(lower):
        raise ValueError('Nonempty equal-length constraint arrays required')
    coefficient = initial
    lb = ub = None
    lb_witness = ub_witness = None
    for iteration in range(1, limit+1):
        p, d = coefficient.numerator, coefficient.denominator
        li = max(range(len(q)), key=lambda i: lower[i]*d+p*q[i])
        ui = min(range(len(q)), key=lambda i: (upper[i]+1)*d+p*q[i])
        low_a = lower[li]*d+p*q[li]
        high_a = (upper[ui]+1)*d+p*q[ui]
        if low_a < high_a:
            return {'status': 'feasible', 'iterations': iteration,
                    'coefficient': rational(coefficient),
                    'intercept': rational(Fraction(low_a+high_a, 2*d)),
                    'all_constraints_checked_exactly': True}
        # Necessarily C*(q[li]-q[ui]) < upper[ui]+1-lower[li].
        delta_q = q[li]-q[ui]
        delta_y = upper[ui]+1-lower[li]
        witness = {'lower_index': li, 'upper_index': ui,
                   'delta_q': delta_q, 'delta_y': delta_y}
        if delta_q == 0:
            if delta_y > 0:
                raise AssertionError('Chosen pair is not a separating constraint')
            return {'status': 'infeasible', 'iterations': iteration,
                    'constant_contradiction': witness}
        bound = Fraction(delta_y, delta_q)
        if delta_q > 0 and (ub is None or bound < ub):
            ub, ub_witness = bound, witness
        elif delta_q < 0 and (lb is None or bound > lb):
            lb, lb_witness = bound, witness
        if lb is not None and ub is not None:
            if lb >= ub:
                return {'status': 'infeasible', 'iterations': iteration,
                        'coefficient_lower_exclusive': rational(lb),
                        'coefficient_upper_exclusive': rational(ub),
                        'lower_witness': lb_witness, 'upper_witness': ub_witness}
            coefficient = (lb+ub)/2
        elif lb is not None:
            coefficient = lb+max(abs(lb), Fraction(1, 1 << 30))
        else:
            coefficient = ub-max(abs(ub), Fraction(1, 1 << 30))
    return {'status': 'unknown', 'iterations': limit, 'reason': 'iteration_limit'}


def verify_certificate(lower, upper, q, result):
    """Verify just the returned certificate; do not rerun the search."""
    def fraction(item):
        return Fraction(item['numerator'], item['denominator'])

    def difference(witness):
        i, j = witness['lower_index'], witness['upper_index']
        dq = int(q[i])-int(q[j])
        dy = int(upper[j])+1-int(lower[i])
        return dq, dy

    if result['status'] == 'feasible':
        c, a = fraction(result['coefficient']), fraction(result['intercept'])
        for lo, hi, value in zip(lower, upper, q):
            predicted = a-c*int(value)
            if not int(lo) <= predicted < int(hi)+1:
                raise AssertionError('Feasible witness violates an input interval')
    elif result['status'] == 'infeasible':
        if 'constant_contradiction' in result:
            dq, dy = difference(result['constant_contradiction'])
            if dq != 0 or dy > 0:
                raise AssertionError('Invalid constant contradiction')
        else:
            lq, ly = difference(result['lower_witness'])
            uq, uy = difference(result['upper_witness'])
            if not (lq < 0 < uq):
                raise AssertionError('Certificate inequalities have incorrect directions')
            lb, ub = Fraction(ly, lq), Fraction(uy, uq)
            if lb != fraction(result['coefficient_lower_exclusive']) or ub != fraction(result['coefficient_upper_exclusive']):
                raise AssertionError('Certificate bounds disagree with input constraints')
            if lb < ub:
                raise AssertionError('Certificate does not exclude all real coefficients')
    else:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dense')
    args = parser.parse_args()
    low, high = mirror_bounds(args.dense)
    z = np.arange(len(low), dtype=np.int64)
    for description, numerator in candidates(z):
        if description.get('coefficient_in_columns', False):
            # Changing C would change these bit matrices themselves; treating
            # their fixed 5291 pattern as free C would test a different model.
            continue
        if np.any(numerator % 5291):
            raise AssertionError('Square-only candidate contains a coefficient-dependent remainder')
        q = numerator//5291
        result = solve(low, high, q)
        verified = verify_certificate(low, high, q, result)
        print(json.dumps({**description, **result, 'certificate_verified': verified}), flush=True)


if __name__ == '__main__':
    main()
