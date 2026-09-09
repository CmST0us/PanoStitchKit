"""Rebuild the locked MIL graph with public coremltools; verify final native hashes.

Research only. Intermediate outputs are not a valid oracle until the final
outputs in that same rebuilt graph pass the unchanged native golden gate.
"""
import argparse
from pathlib import Path
import json
import re
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from ordinary_mil import load
from compare_ordinary import half_hash


def rebuild(root, taps):
    constants, nodes = load(root)
    if any(t not in {n['name'] for n in nodes} for t in taps):
        raise ValueError('Unknown intermediate output')
    @mb.program(input_specs=[mb.TensorSpec(shape=(1,3,96,960), dtype=types.fp32) for _ in range(2)], opset_version=ct.target.iOS16)
    def program(in0, in1):
        env = dict(in0=in0, in1=in1)
        for name, value in constants.items():
            val = value[()] if value.ndim == 0 else value
            if value.dtype.kind in ('U','S'): val = str(val)
            env[name] = mb.const(val=val, name=name)
        for node in nodes:
            args = {key: tuple(env[v] for v in ref) if isinstance(ref,tuple) else env[ref] for key,ref in node['args'].items()}
            out = getattr(mb,node['op'])(name=node['name'], **args)
            if tuple(out.shape) != node['shape'] or types.builtin_to_string(out.dtype) != node['dtype']:
                raise ValueError('Rebuilt tensor contract differs: '+node['name'])
            env[node['name']] = out
        return tuple(env[name] for name in ['out0','out1'] + taps)
    return ct.convert(program, convert_to='mlprogram', minimum_deployment_target=ct.target.iOS16,
                      pass_pipeline=ct.PassPipeline.EMPTY, compute_units=ct.ComputeUnit.ALL,
                      outputs=[ct.TensorType(name=name,dtype=np.float16) for name in ['out0','out1']+taps],
                      compute_precision=ct.precision.FLOAT16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resources',type=Path)
    parser.add_argument('output',type=Path,help='New research output directory')
    parser.add_argument('--tap',action='append',default=[])
    args = parser.parse_args()
    if args.output.exists(): raise ValueError('Output directory exists')
    model = rebuild(args.resources,args.tap)
    golden = re.findall(r'UINT64_C\(0x([0-9a-f]+)\)', (Path(__file__).resolve().parents[2]/'tests/pis_flow_ai_coreml_golden.hpp').read_text())
    reports, results = [], []
    for trial in range(3):
        inputs = {'in'+str(eye): ((np.arange(3*96*960)*(17+eye*6)+eye*29+trial*71)%256).astype(np.float32).reshape(1,3,96,960) for eye in range(2)}
        result = model.predict(inputs)
        for eye in range(2):
            out = result['out'+str(eye)]
            feature = next(f for f in model.get_spec().description.output if f.name == 'out'+str(eye))
            if feature.type.multiArrayType.dataType != ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT16 or out.shape != (1,2,48,480):
                raise ValueError('Output contract changed')
            # Coremltools' Python proxy expands FLOAT16 MLMultiArray to float32.
            # Accept only an exact half -> float32 expansion, not a rounded result.
            half = out.astype(np.float16)
            if not np.isfinite(out).all() or not np.array_equal(half.astype(out.dtype), out):
                raise ValueError('Python output is not exactly representable in half')
            result['out'+str(eye)] = half
            out = half
            actual = half_hash(out.astype('<f2').tobytes())
            reports.append(dict(trial=trial,eye=eye,actual=f'{actual:016x}',expected=golden[trial*2+eye],match=actual==int(golden[trial*2+eye],16)))
        results.append(result)
    matched = all(row['match'] for row in reports)
    args.output.mkdir()
    (args.output/'validation.json').write_text(json.dumps(dict(native_match=matched,outputs=reports,taps=args.tap),indent=2)+'\n')
    # Save even mismatched experiments, but mark them as unvalidated references.
    for trial,result in enumerate(results): np.savez(args.output/f'{trial}.npz',**result)
    print(json.dumps(dict(native_match=matched,outputs=reports)))
    return 0 if matched else 1


if __name__ == '__main__':
    raise SystemExit(main())
