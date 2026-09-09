"""Generate adjacent-float SFU2 inputs or reject input-precision hypotheses.

Use generate INPUT, run the direct SFU2 Metal archive with that input, then
analyze INPUT OUTPUT. A conflict proves that quantizing the input alone by
the named rule cannot explain the observed function. No coefficients are
inferred and no captured data is used by the SDK.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def inputs():
    centers = np.array([float.fromhex('0x1.5ep-13'), 2**-8, 2**-6,
                        0.25, 0.5, 0.75, 888000 * 2**-20, 0.99], dtype='<f4')
    offsets = np.arange(-32768, 32769, dtype=np.int64)
    return np.unique((centers.view('<u4')[:, None].astype(np.int64) + offsets)
                     .astype('<u4').ravel()).view('<f4')


def paired_inputs():
    # Mix uniform numerical inputs with all positive float exponent ranges.
    state = 0x41875329
    bits = np.empty(524288, dtype='<u4')
    for i in range(len(bits)):
        state = (state * 1664525 + 1013904223) & 0xffffffff
        if i & 1:
            bits[i] = state % 0x3f800001
        else:
            bits[i] = np.float32((state >> 8) * 2**-24).view('u4')
    source = bits.view('<f4')
    paired = np.empty(len(source)*2, dtype='<f4')
    paired[::2] = source
    paired[1::2] = (np.floor(source.astype(np.float64)*2**23)*2**-23).astype('<f4')
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    generate = sub.add_parser('generate')
    generate.add_argument('input')
    analyze = sub.add_parser('analyze')
    analyze.add_argument('input')
    analyze.add_argument('output')
    generate_pairs = sub.add_parser('generate-pairs')
    generate_pairs.add_argument('input')
    generate_pairs.add_argument('--signed', action='store_true', help='Also measure negated pairs')
    analyze_pairs = sub.add_parser('analyze-pairs')
    analyze_pairs.add_argument('input')
    analyze_pairs.add_argument('output')
    analyze_pairs.add_argument('--signed', action='store_true')
    args = parser.parse_args()
    expected = paired_inputs() if args.command.endswith('-pairs') else inputs()
    if getattr(args, 'signed', False):
        expected = np.concatenate((expected, -expected))
    if args.command.startswith('generate'):
        with Path(args.input).open('xb') as file:
            file.write(expected.tobytes())
        print('samples=', len(expected))
        return
    source = np.fromfile(args.input, '<f4')
    raw = np.fromfile(args.output, '<f4')
    if not np.array_equal(source.view('<u4'), expected.view('<u4')):
        raise ValueError('Input differs from deterministic adjacent-float fixture')
    if raw.size != source.size * 6:
        raise ValueError('Unexpected output record count')
    records = raw.reshape(-1, 6)
    if not np.array_equal(records[:, 0].view('<u4'), source.view('<u4')):
        raise ValueError('Output input column differs')
    if not np.isfinite(records).all() or np.any((records[:, 1] < 1) | (records[:, 1] >= 2)):
        raise ValueError('Unexpected SFU2 output')
    bits = source.view('<u4').astype(np.uint64)
    output = records[:, 1].view('<u4')
    if args.command == 'analyze-pairs':
        conflicts = np.flatnonzero(output[::2] != output[1::2])
        changed = source[::2].view('<u4') != source[1::2].view('<u4')
        sign_conflicts = 0
        if args.signed:
            half = len(output) // 2
            sign_conflicts = int(np.count_nonzero(output[:half] != output[half:]))
        print(json.dumps({'pairs': len(changed), 'changed_input_pairs': int(changed.sum()),
                          'q23_magnitude_floor_output_conflicts': len(conflicts),
                          'sign_tested': args.signed, 'sign_output_conflicts': sign_conflicts}))
        if len(conflicts) or sign_conflicts:
            raise ValueError('Q23 magnitude floor / sign equivalence rejected')
        return
    for drop in range(1, 14):
        truncated = bits >> drop
        remainder = bits & ((1 << drop) - 1)
        half = 1 << (drop - 1)
        nearest = truncated + ((remainder > half) | ((remainder == half) & ((truncated & 1) != 0)))
        for mode, key in [('truncate', truncated), ('nearest_even', nearest)]:
            same = key[1:] == key[:-1]
            conflicts = np.flatnonzero(same & (output[1:] != output[:-1]))
            witness = None
            if len(conflicts):
                index = int(conflicts[0])
                witness = {'input_bits': [hex(int(v)) for v in bits[index:index+2]],
                           'output_bits': [hex(int(v)) for v in output[index:index+2]]}
            print(json.dumps({'dropped_mantissa_bits': drop, 'mode': mode,
                              'same_quantized_input_pairs': int(same.sum()),
                              'different_output_pairs': len(conflicts),
                              'rejected': bool(len(conflicts)), 'witness': witness}))
    for fraction_bits in range(16, 29):
        scaled = source.astype(np.float64) * 2**fraction_bits
        for mode, key in [('floor', np.floor(scaled)), ('nearest_even', np.rint(scaled))]:
            same = key[1:] == key[:-1]
            conflicts = np.flatnonzero(same & (output[1:] != output[:-1]))
            print(json.dumps({'fixed_fraction_bits': fraction_bits, 'mode': mode,
                              'same_quantized_input_pairs': int(same.sum()),
                              'different_output_pairs': len(conflicts),
                              'rejected': bool(len(conflicts))}))


if __name__ == '__main__':
    main()
