"""Check whether a standalone first Core ML convolution preserves full-graph taps."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from ordinary_mil import load
from compare_ordinary import half_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resources',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('--preserve-normalization',action='store_true')
    parser.add_argument('--impulses',action='store_true',help='Only after prefix baseline matches; compare isolated weight contributions')
    args=parser.parse_args()
    if args.impulses and not args.preserve_normalization: raise ValueError('Impulses require the original normalization prefix')
    validation=json.loads((args.reference/'validation.json').read_text())
    if not validation['native_match']: raise ValueError('Reference graph is not validated')
    constants,nodes=load(args.resources)
    node=next(n for n in nodes if n['op']=='conv')
    if node['name'] not in validation['taps'] or node['args']['x'] not in validation['taps']:
        raise ValueError('Missing first-convolution preactivation or input tap')
    @mb.program(input_specs=[mb.TensorSpec(shape=(1,6,96,960),dtype=types.fp16)],opset_version=ct.target.iOS16)
    def program(features):
        params={k:constants[v] for k,v in node['args'].items() if k!='x'}
        params['pad_type']=str(params['pad_type'])
        return mb.conv(x=features, name='result',**params)
    if args.preserve_normalization:
        @mb.program(input_specs=[mb.TensorSpec(shape=(1,3,96,960),dtype=types.fp32) for _ in range(2)],opset_version=ct.target.iOS16)
        def prefix(in0,in1):
            env=dict(in0=in0,in1=in1)
            for name,value in constants.items():
                val=value[()] if value.ndim==0 else value
                if value.dtype.kind in ('U','S'):val=str(val)
                env[name]=mb.const(val=val,name=name)
            for step in nodes:
                params={k:tuple(env[v] for v in ref) if isinstance(ref,tuple) else env[ref] for k,ref in step['args'].items()}
                out=getattr(mb,step['op'])(name='result' if step is node else step['name'],**params)
                env[step['name']]=out
                if step is node:return out
        program=prefix
    model=ct.convert(program,convert_to='mlprogram',minimum_deployment_target=ct.target.iOS16,
                     outputs=[ct.TensorType(name='result',dtype=np.float16)],pass_pipeline=ct.PassPipeline.EMPTY,
                     compute_units=ct.ComputeUnit.ALL,compute_precision=ct.precision.FLOAT16)
    golden=re.findall(r'UINT64_C\(0x([0-9a-f]+)\)',(Path(__file__).resolve().parents[2]/'tests/pis_flow_ai_coreml_golden.hpp').read_text())
    report=[]
    for trial in range(3):
        with np.load(args.reference/f'{trial}.npz',allow_pickle=False) as data:
            for eye in range(2):
                final=data[f'out{eye}']
                if final.dtype!=np.float16 or final.shape!=(1,2,48,480) or half_hash(final.astype('<f2').tobytes())!=int(golden[trial*2+eye],16):
                    raise ValueError('Saved final output differs from native golden')
            features=data[node['args']['x']];expected=data[node['name']]
        if not np.array_equal(features.astype(np.float16).astype(features.dtype),features): raise ValueError('Input is not half-exact')
        inputs={'features':features.astype(np.float16)}
        if args.preserve_normalization:
            inputs={'in'+str(eye):((np.arange(3*96*960)*(17+eye*6)+eye*29+trial*71)%256).astype(np.float32).reshape(1,3,96,960) for eye in range(2)}
        actual=model.predict(inputs)['result']
        if actual.shape!=expected.shape or not np.array_equal(actual.astype(np.float16).astype(actual.dtype),actual):
            raise ValueError('Output contract changed')
        report.append(dict(trial=trial,count=actual.size,mismatches=int(np.count_nonzero(actual.astype(np.float16).view(np.uint16)!=expected.astype(np.float16).view(np.uint16))),
                           max_absolute_error=float(np.max(np.abs(actual-expected)))))
    if args.impulses:
        if any(r['mismatches'] for r in report):raise ValueError('Prefix baseline failed; impulses cannot be an oracle')
        from first_conv_impulses import probe
        impulses=probe(model,constants,node)
        print(json.dumps(dict(baseline=report,impulses=impulses),indent=2))
        return 0 if all(r['mismatches']==0 for r in impulses) else 1
    print(json.dumps(report,indent=2))
    return 0 if all(r['mismatches']==0 for r in report) else 1


if __name__=='__main__':
    raise SystemExit(main())
