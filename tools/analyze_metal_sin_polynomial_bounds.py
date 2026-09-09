"""Reject single-final-rounding polynomial hypotheses using integer witnesses.

Diagnostic only: no fitted coefficients or captured outputs enter the SDK.
For a degree-d polynomial, its (d+1)th equally spaced difference is zero.
Here every output lies in [1, 2), hence has the same float32 ULP. If each
output is the exact polynomial rounded once to nearest, the absolute
difference of the observed integer ULP values cannot exceed 2**d.
Exceeding that bound is a proof of rejection; passing is not proof of a fit.
This does not reject polynomials with intermediate rounding, different
segment boundaries, or a transformed input variable.
"""

import argparse
import json
import math

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", help="Six-float records from the direct SFU2 probe")
    args = parser.parse_args()
    raw = np.fromfile(args.grid, dtype="<f4")
    count = (1 << 20) + 1
    if raw.size != count * 6:
        raise ValueError("Unexpected direct grid record count")
    grid = raw.reshape(count, 6)
    expected = np.arange(count, dtype=np.float32) * np.float32(2**-20)
    if not np.array_equal(grid[:, 0].view("<u4"), expected.view("<u4")):
        raise ValueError("Input is not the exact i * 2^-20 grid")
    if not np.isfinite(grid).all() or np.any((grid[:, 1] < 1) | (grid[:, 1] >= 2)):
        raise ValueError("Outputs must be finite and have a common float32 ULP")
    # Exclude x=1: segments are half-open, so no witness straddles a boundary.
    units = grid[:-1, 1].view("<u4").astype(np.int64)
    for segments in (8, 16, 32, 64, 128, 256):
        values = units.reshape(segments, -1)
        width = values.shape[1]
        for degree in (1, 2, 3, 4):
            order = degree + 1
            max_stride = (width - 1) // order
            strides = sorted({max_stride, *(1 << k for k in range(max_stride.bit_length()))})
            coefficients = [(-1)**(order-j) * math.comb(order, j) for j in range(order+1)]
            largest = -1
            witness = None
            for stride in strides:
                length = width - order * stride
                difference = np.zeros((segments, length), dtype=np.int64)
                for j, coefficient in enumerate(coefficients):
                    difference += coefficient * values[:, j*stride:j*stride+length]
                flat = int(np.argmax(np.abs(difference)))
                segment, offset = np.unravel_index(flat, difference.shape)
                magnitude = abs(int(difference[segment, offset]))
                if magnitude > largest:
                    largest = magnitude
                    start = int(segment * width + offset)
                    indices = [start + j*stride for j in range(order+1)]
                    witness = {"indices": indices, "output_bits": [hex(int(units[i])) for i in indices],
                               "signed_difference_ulp": int(difference[segment, offset])}
            bound = 1 << degree
            print(json.dumps({"segments": segments, "degree": degree,
                              "round_to_nearest_bound_ulp": bound,
                              "max_observed_difference_ulp": largest,
                              "rejected": largest > bound, "witness": witness}))


if __name__ == "__main__":
    main()
