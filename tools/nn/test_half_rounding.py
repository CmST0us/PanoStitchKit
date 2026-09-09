"""Exhaustive binary16 finite adjacent midpoints and signed subnormal boundaries."""
import unittest
import numpy as np
from ordinary_mil import round_half_away


class HalfRounding(unittest.TestCase):
    def test_every_finite_positive_midpoint_and_negative_mirror(self):
        bits = np.arange(0x7bff,dtype=np.uint16)
        lower = bits.view(np.float16).astype(np.float32)
        upper_half = (bits+1).view(np.float16)
        upper = upper_half.astype(np.float32)
        midpoint = (lower+upper)*np.float32(.5)
        np.testing.assert_array_equal(round_half_away(midpoint).view(np.uint16), (bits+1))
        np.testing.assert_array_equal(round_half_away(-midpoint).view(np.uint16), ((bits+1)|0x8000))
        below = np.nextafter(midpoint,np.float32(-np.inf))
        above = np.nextafter(midpoint,np.float32(np.inf))
        np.testing.assert_array_equal(round_half_away(below).view(np.uint16), bits)
        np.testing.assert_array_equal(round_half_away(above).view(np.uint16), bits+1)

    def test_exact_half_and_signed_zero(self):
        bits=np.concatenate([np.arange(0x7c00,dtype=np.uint16),np.arange(0x7c00,dtype=np.uint16)|0x8000])
        values=bits.view(np.float16).astype(np.float32)
        np.testing.assert_array_equal(round_half_away(values).view(np.uint16),bits)


if __name__=='__main__':
    unittest.main()
