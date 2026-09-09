"""Mathematical regression cases for exact interval certificates."""

from copy import deepcopy
from fractions import Fraction
import unittest

from analyze_metal_sin_free_coefficient import solve, verify_certificate


class CoefficientCertificateTests(unittest.TestCase):
    def check(self, lower, upper, q, status):
        result = solve(lower, upper, q)
        self.assertEqual(result['status'], status)
        self.assertTrue(verify_certificate(lower, upper, q, result))
        return result

    def test_negative_coefficient_is_allowed(self):
        result = self.check([0, 0, 1], [0, 0, 1], [0, 1, 2], 'feasible')
        self.assertLess(result['coefficient']['numerator'], 0)

    def test_upper_endpoint_is_excluded(self):
        self.check([0, 1], [0, 1], [5, 5], 'infeasible')

    def test_opposing_slope_constraints(self):
        self.check([0, 10, 0], [0, 10, 0], [0, 1, 2], 'infeasible')

    def test_arbitrary_size_integer_constraints(self):
        base = 1 << 80
        offset = 1 << 90
        self.check([base, base+10, base], [base, base+10, base],
                   [offset, offset+1, offset+2], 'infeasible')

    def test_nonzero_width_intervals(self):
        self.check([3, 3, 4], [5, 6, 7], [0, 1, 2], 'feasible')

    def test_iteration_limit_is_not_rejection(self):
        result = solve([0], [0], [0], limit=0)
        self.assertEqual(result['status'], 'unknown')
        self.assertFalse(verify_certificate([0], [0], [0], result))

    def test_tampered_bound_is_rejected(self):
        result = deepcopy(self.check([0, 10, 0], [0, 10, 0], [0, 1, 2], 'infeasible'))
        result['coefficient_lower_exclusive']['numerator'] += 1
        with self.assertRaises(AssertionError):
            verify_certificate([0, 10, 0], [0, 10, 0], [0, 1, 2], result)

    def test_arbitrary_initial_value(self):
        result = solve([0, 0, 1], [0, 0, 1], [0, 1, 2], initial=Fraction(10**40))
        self.assertEqual(result['status'], 'feasible')
        self.assertTrue(verify_certificate([0, 0, 1], [0, 0, 1], [0, 1, 2], result))


if __name__ == '__main__':
    unittest.main()
