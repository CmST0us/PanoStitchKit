"""Compare research executor intermediates from a final-output-validated rebuilt graph."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from ordinary_mil import load, execute
from compare_ordinary import half_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resources',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('--convolution',choices=['numpy','mnn-high','mnn-low','cpp-fixed16'],default='numpy')
    parser.add_argument('--half-rounding',choices=['even','away','normalization-away'],default='even')
    parser.add_argument('--cpp-library',type=Path,help='Path to research fixed16 shared library')
    parser.add_argument('--upsampling',choices=['numpy','fixed16','cpp-fixed16'],default='numpy')
    args=parser.parse_args()
    validation=json.loads((args.reference/'validation.json').read_text())
    if not validation['taps']: raise ValueError('No intermediate outputs to compare')
    if not validation['native_match']: raise ValueError('Rebuilt graph did not match native final outputs')
    golden=re.findall(r'UINT64_C\(0x([0-9a-f]+)\)',(Path(__file__).resolve().parents[2]/'tests/pis_flow_ai_coreml_golden.hpp').read_text())
    constants,nodes=load(args.resources)
    convolution=None
    if args.convolution=='cpp-fixed16':
        if args.cpp_library is None:raise ValueError('Missing --cpp-library')
        from cpp_convolution import CppConvolution
        convolution=CppConvolution(args.cpp_library)
    elif args.convolution!='numpy':
        from mnn_convolution import MnnConvolution
        convolution=MnnConvolution(args.convolution.split('-')[1])
    upsampling=None
    if args.upsampling=='fixed16':
        from probe_upsample_arithmetic import fixed16_candidate
        upsampling=fixed16_candidate
    elif args.upsampling=='cpp-fixed16':
        if args.cpp_library is None:raise ValueError('Missing --cpp-library')
        from cpp_convolution import CppUpsampling
        upsampling=CppUpsampling(args.cpp_library)
    report=[]
    for trial in range(3):
        with np.load(args.reference/f'{trial}.npz',allow_pickle=False) as archive:
            references={name:archive[name].copy() for name in archive.files}
        for eye in range(2):
            output=references[f'out{eye}']
            if output.dtype!=np.float16 or output.shape!=(1,2,48,480) or half_hash(output.astype('<f2').tobytes())!=int(golden[trial*2+eye],16):
                raise ValueError('Stored final output is not native golden')
        def observe(name,actual):
            if name not in validation['taps']: return
            reference=references[name]
            if actual.shape!=reference.shape or not np.array_equal(reference.astype(np.float16).astype(reference.dtype),reference):
                raise ValueError('Intermediate reference contract differs')
            delta=actual.astype(np.float32)-reference.astype(np.float32)
            report.append(dict(trial=trial,name=name,count=actual.size,mismatches=int(np.count_nonzero(actual.view(np.uint16)!=reference.astype(np.float16).view(np.uint16))),
                               max_absolute_error=float(np.max(np.abs(delta))),mean_absolute_error=float(np.mean(np.abs(delta)))))
        inputs=[((np.arange(3*96*960)*(17+eye*6)+eye*29+trial*71)%256).astype(np.float32).reshape(1,3,96,960) for eye in range(2)]
        execute(constants,nodes,*inputs,convolution=convolution,observe=observe,half_rounding=args.half_rounding,upsampling=upsampling)
    print(json.dumps(report,indent=2))
    return 0 if all(r['mismatches']==0 for r in report) else 1


if __name__=='__main__':
    raise SystemExit(main())
