"""Isolate interpolation arithmetic using native-final-validated input/output taps.

Candidates are diagnostic only; none is selected as the SDK implementation.
All reference tensors stay local. Exit 1 means no single candidate matched all taps.
"""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from ordinary_mil import load, round_half_away
from compare_ordinary import half_hash


def interpolate(x, shape, coordinate, fraction, arithmetic, rounding):
    ih, iw = x.shape[-2:]
    oh, ow = shape[-2:]
    policies=rounding.split(':')
    if len(policies)==1: policies*=3
    if len(policies)!=3 or any(p not in ('even','away') for p in policies): raise ValueError('Invalid rounding policy')
    def rounder(policy):
        return (lambda v: np.asarray(v).astype(np.float16).astype(np.float32)) if policy=='even' else (lambda v: round_half_away(v).astype(np.float32))
    cast,stage,final=map(rounder,policies)

    def axis(size, target):
        if coordinate == 'double':
            v = np.arange(target, dtype=np.float64) * ((size-1)/(target-1))
        else:
            ratio = np.float32((size-1)/(target-1))
            if coordinate == 'half-scale': ratio = cast(np.asarray(ratio))
            v = np.arange(target, dtype=np.float32) * ratio
            if coordinate == 'half': v = cast(v)
        v = np.clip(v, 0, size-1)
        lo = v.astype(np.int64)
        f = (v-lo).astype(np.float64 if coordinate=='double' else np.float32)
        if fraction == 'half': f = cast(f)
        elif fraction.startswith('q'):
            scale = 2**int(fraction[1:])
            f = np.floor(f*scale+.5)/scale
        return lo, np.minimum(lo+1, size-1), f

    y0,y1,fy = axis(ih,oh)
    x0,x1,fx = axis(iw,ow)
    fx=fx[None,None,None,:]; fy=fy[None,None,:,None]
    x=x.astype(np.float64 if coordinate=='double' else np.float32)
    tl=x[:,:,y0[:,None],x0]; tr=x[:,:,y0[:,None],x1]
    bl=x[:,:,y1[:,None],x0]; br=x[:,:,y1[:,None],x1]
    if arithmetic.startswith('fixed16'):
        def product(a,b):
            a=cast(a); b=cast(b)
            ea=np.maximum((a.astype(np.float16).view(np.uint16)>>10)&31,1).astype(np.int32)-15
            eb=np.maximum((b.astype(np.float16).view(np.uint16)>>10)&31,1).astype(np.int32)-15
            p=a.astype(np.float64)*b.astype(np.float64)
            if 'gate' in arithmetic: p=np.where(ea+eb < -16,0,p)
            return np.copysign(np.floor(np.abs(p)*65536+.5),p)/65536
        if arithmetic.endswith('-four'):
            out=product(tl,cast((1-fx)*(1-fy)))+product(tr,cast(fx*(1-fy)))+product(bl,cast((1-fx)*fy))+product(br,cast(fx*fy))
        elif arithmetic.endswith('-y'):
            left=stage(product(tl,1-fy)+product(bl,fy))
            right=stage(product(tr,1-fy)+product(br,fy))
            out=product(left,1-fx)+product(right,fx)
        else:
            upper=stage(product(tl,1-fx)+product(tr,fx))
            lower=stage(product(bl,1-fx)+product(br,fx))
            out=product(upper,1-fy)+product(lower,fy)
    elif arithmetic == 'half-stages':
        upper=cast(tl*(1-fx)+tr*fx); lower=cast(bl*(1-fx)+br*fx)
        out=upper*(1-fy)+lower*fy
    elif arithmetic == 'half-ops':
        upper=cast(cast(tl*cast(1-fx))+cast(tr*fx))
        lower=cast(cast(bl*cast(1-fx))+cast(br*fx))
        out=cast(upper*cast(1-fy))+cast(lower*fy)
    elif arithmetic == 'half-stages-y':
        left=cast(tl*(1-fy)+bl*fy); right=cast(tr*(1-fy)+br*fy)
        out=left*(1-fx)+right*fx
    elif arithmetic == 'half-weights':
        upper=cast(tl*cast(1-fx)+tr*cast(fx))
        lower=cast(bl*cast(1-fx)+br*cast(fx))
        out=upper*cast(1-fy)+lower*cast(fy)
    elif arithmetic == 'lerp':
        upper=tl+(tr-tl)*fx; lower=bl+(br-bl)*fx
        out=upper+(lower-upper)*fy
    elif arithmetic == 'four-weights':
        out=tl*((1-fx)*(1-fy))+tr*(fx*(1-fy))+bl*((1-fx)*fy)+br*(fx*fy)
    else:
        upper=tl*(1-fx)+tr*fx; lower=bl*(1-fx)+br*fx
        out=upper*(1-fy)+lower*fy
    return final(out).astype(np.float16)


def fixed16_candidate(args,node):
    """Research candidate validated on four upsample taps, not arbitrary models."""
    if not bool(args['align_corners']) or tuple(node['shape'][:2])!=tuple(args['x'].shape[:2]):
        raise ValueError('Unsupported upsample contract')
    if tuple(node['shape'][-2:])!=tuple(2*v for v in args['x'].shape[-2:]):
        raise ValueError('Only the locked 2x upsample geometry is supported')
    return interpolate(args['x'],node['shape'],'float','half','fixed16-gate','even:away:away')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resources',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('--split-fixed-rounding',action='store_true',help='Isolate coefficient, intermediate and output rounding for fixed16 candidates')
    args=parser.parse_args()
    validation=json.loads((args.reference/'validation.json').read_text())
    if not validation['native_match']: raise ValueError('Unvalidated reference')
    constants,nodes=load(args.resources)
    nodes=[n for n in nodes if n['op']=='upsample_bilinear']
    required={v for n in nodes for v in (n['name'],n['args']['x'])}
    if not required <= set(validation['taps']): raise ValueError('Missing upsample taps')
    for n in nodes:
        if not bool(constants[n['args']['align_corners']]): raise ValueError('Only align-corners supported')
    golden=re.findall(r'UINT64_C\(0x([0-9a-f]+)\)',(Path(__file__).resolve().parents[2]/'tests/pis_flow_ai_coreml_golden.hpp').read_text())
    scores={}
    for trial in range(3):
        with np.load(args.reference/f'{trial}.npz',allow_pickle=False) as archive:
            for eye in range(2):
                value=archive[f'out{eye}']
                if value.dtype!=np.float16 or value.shape!=(1,2,48,480) or half_hash(value.astype('<f2').tobytes())!=int(golden[trial*2+eye],16):
                    raise ValueError('Final output is not native golden')
            for n in nodes:
                x=archive[n['args']['x']]; expected=archive[n['name']]
                if expected.shape!=n['shape'] or any(not np.array_equal(v,v.astype(np.float16).astype(v.dtype)) for v in (x,expected)):
                    raise ValueError('Tap is not half-exact')
                coordinates=('float','double') if args.split_fixed_rounding else ('float','double','half','half-scale')
                fractions=('half',) if args.split_fixed_rounding else ('float','half','q8','q10','q12','q16')
                arithmetics=('fixed16','fixed16-gate') if args.split_fixed_rounding else ('weighted','lerp','four-weights','half-stages','half-stages-y','half-weights','half-ops',
                                           'fixed16','fixed16-y','fixed16-four','fixed16-gate','fixed16-gate-y','fixed16-gate-four')
                roundings=tuple(':'.join((a,b,c)) for a in ('even','away') for b in ('even','away') for c in ('even','away')) if args.split_fixed_rounding else ('even','away')
                for coordinate in coordinates:
                    for fraction in fractions:
                        for arithmetic in arithmetics:
                            for rounding in roundings:
                                key='/'.join((coordinate,fraction,arithmetic,rounding))
                                actual=interpolate(x,n['shape'],coordinate,fraction,arithmetic,rounding)
                                mismatch=int(np.count_nonzero(actual.view(np.uint16)!=expected.astype(np.float16).view(np.uint16)))
                                delta=float(np.max(np.abs(actual.astype(np.float32)-expected.astype(np.float32))))
                                row=scores.setdefault(key,dict(candidate=key,count=0,mismatches=0,max_absolute_error=0,checks=[]))
                                row['count']+=actual.size; row['mismatches']+=mismatch
                                row['max_absolute_error']=max(row['max_absolute_error'],delta)
                                row['checks'].append(dict(trial=trial,name=n['name'],mismatches=mismatch))
    rows=sorted(scores.values(),key=lambda r:(r['mismatches'],r['max_absolute_error'],r['candidate']))
    print(json.dumps(rows,indent=2))
    return 0 if rows and rows[0]['mismatches']==0 else 1


if __name__=='__main__':
    raise SystemExit(main())
