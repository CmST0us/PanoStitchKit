"""Run the first three existing native fixtures; fail unless every half hash matches."""
import argparse
import json
from pathlib import Path
import re
import time
import numpy as np
from ordinary_mil import load, execute


def half_hash(raw):
    h = 14695981039346656037
    for byte in raw:
        h = ((h ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resources', type=Path)
    parser.add_argument('--reference', type=Path, help='Raw Core ML fixture directory; hashes must match native goldens')
    parser.add_argument('--convolution', choices=['numpy','mnn-high','mnn-low','cpp-fixed16'], default='numpy')
    parser.add_argument('--half-rounding', choices=['even','away','normalization-away'], default='even')
    parser.add_argument('--cpp-library',type=Path,help='Path to research fixed16 shared library')
    parser.add_argument('--upsampling',choices=['numpy','fixed16','cpp-fixed16'],default='numpy')
    parser.add_argument('--elementwise',choices=['numpy','cpp'],default='numpy')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    golden = re.findall(r'UINT64_C\(0x([0-9a-f]+)\)', (repo / 'tests/pis_flow_ai_coreml_golden.hpp').read_text())
    if len(golden) != 10:
        raise ValueError('Unexpected golden fixture')
    references = {}
    if args.reference:
        for trial in range(3):
            for eye in range(2):
                raw = (args.reference / f'{trial}-{eye}.f16le').read_bytes()
                if len(raw) != 46080*2 or half_hash(raw) != int(golden[trial*2+eye], 16):
                    raise ValueError(f'Reference is not native golden: {trial}/{eye}')
                references[trial, eye] = np.frombuffer(raw, dtype='<f2').reshape(1,2,48,480)
    constants, nodes = load(args.resources)
    convolution = None
    if args.convolution == 'cpp-fixed16':
        if args.cpp_library is None: raise ValueError('Missing --cpp-library')
        from cpp_convolution import CppConvolution
        convolution = CppConvolution(args.cpp_library)
    elif args.convolution != 'numpy':
        from mnn_convolution import MnnConvolution
        convolution = MnnConvolution(precision=args.convolution.split('-')[1])
    upsampling=None
    if args.upsampling=='fixed16':
        from probe_upsample_arithmetic import fixed16_candidate
        upsampling=fixed16_candidate
    elif args.upsampling=='cpp-fixed16':
        if args.cpp_library is None:raise ValueError('Missing --cpp-library')
        from cpp_convolution import CppUpsampling
        upsampling=CppUpsampling(args.cpp_library)
    elementwise=None
    if args.elementwise=='cpp':
        if args.cpp_library is None:raise ValueError('Missing --cpp-library')
        from cpp_convolution import CppElementwise
        elementwise=CppElementwise(args.cpp_library)
    results = []
    for trial in range(3):
        inputs = [((np.arange(3*96*960)*(17+eye*6)+eye*29+trial*71)%256).astype(np.float32).reshape(1,3,96,960) for eye in range(2)]
        start = time.monotonic()
        outputs = execute(constants, nodes, *inputs, convolution=convolution, half_rounding=args.half_rounding,upsampling=upsampling,elementwise=elementwise)
        elapsed = time.monotonic() - start
        for eye, output in enumerate(outputs):
            h = half_hash(output.astype('<f2').tobytes())
            expected = int(golden[trial*2+eye], 16)
            results.append(dict(half_rounding=args.half_rounding, convolution=args.convolution, upsampling=args.upsampling, elementwise=args.elementwise, trial=trial, eye=eye, actual=f'{h:016x}', expected=f'{expected:016x}',
                                match=h == expected, inference_seconds=elapsed))
            if references:
                reference = references[trial, eye]
                delta = output.astype(np.float32)-reference.astype(np.float32)
                results[-1].update(mismatched_half_values=int(np.count_nonzero(output.view(np.uint16) != reference.view(np.uint16))),
                                   max_absolute_error=float(np.max(np.abs(delta))),
                                   mean_absolute_error=float(np.mean(np.abs(delta))),
                                   rmse=float(np.sqrt(np.mean(delta*delta))))
    print(json.dumps(results, indent=2))
    return 0 if all(row['match'] for row in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
