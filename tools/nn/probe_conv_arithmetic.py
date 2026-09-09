"""Compare selected dense convolution arithmetic against validated native-preserving taps.

Diagnostic hypotheses only. No policy is selected automatically or installed as
an SDK implementation. A matching first layer would still not prove other layers.
"""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from ordinary_mil import load, round_half_away
from compare_ordinary import half_hash


def fixed_product_sum(windows, weights, bias, fractional_bits, flush_exponent_below=None):
    """Round each product and bias to signed Q-fractional_bits, ties away; sum exactly."""
    scale = 1 << fractional_bits
    def exponent_field(values):
        return np.maximum(((values.astype(np.float16).view(np.uint16) >> 10) & 31).astype(np.int32), 1) - 15
    input_exponents = exponent_field(windows) if flush_exponent_below is not None else None
    weight_exponents = exponent_field(weights) if flush_exponent_below is not None else None
    shape = (windows.shape[0], weights.shape[0], windows.shape[2], windows.shape[3])
    acc = np.zeros(shape, dtype=np.int64)
    def quantize(value):
        scaled = value * scale
        if not np.isfinite(scaled).all() or np.max(np.abs(scaled)) >= 2**52:
            raise ValueError('Fixed-point research range exceeded')
        return np.copysign(np.floor(np.abs(scaled)+.5),scaled).astype(np.int64)
    for channel in range(weights.shape[1]):
        for ky in range(weights.shape[2]):
            for kx in range(weights.shape[3]):
                product = windows[:,channel,:,:,ky,kx][:,None] * weights[None,:,channel,ky,kx,None,None]
                if flush_exponent_below is not None:
                    # Hypothesis derived from single-contribution probes. Use the
                    # effective half exponent (-14 for subnormals), without normalizing their mantissas.
                    exponent = input_exponents[:,channel,:,:,ky,kx][:,None] + weight_exponents[None,:,channel,ky,kx,None,None]
                    product = np.where(exponent < flush_exponent_below, 0, product)
                acc += quantize(product)
    acc += quantize(bias)[None,:,None,None]
    return acc.astype(np.float64) / scale


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resources',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('--preactivation',action='store_true',help='Compare signed convolution output before ReLU')
    parser.add_argument('--conv-index',type=int,default=0,help='Zero-based dense convolution index')
    parser.add_argument('--fractional-bits',type=int,action='append',help='Candidate fractional bits (default 15,16,17)')
    args=parser.parse_args()
    bits_to_test=args.fractional_bits or [15,16,17]
    if any(b<1 or b>24 for b in bits_to_test):raise ValueError('Invalid fractional bits')
    validation=json.loads((args.reference/'validation.json').read_text())
    if not validation['native_match']: raise ValueError('Unvalidated rebuilt graph')
    constants,nodes=load(args.resources)
    indices=[i for i,n in enumerate(nodes) if n['op']=='conv']
    if not 0<=args.conv_index<len(indices):raise ValueError('Invalid convolution index')
    index=indices[args.conv_index]
    node,activation=nodes[index:index+2]
    if not args.preactivation and (activation['op']!='relu' or activation['args']['x']!=node['name']):
        raise ValueError('Unexpected first activation contract')
    input_name=node['args']['x']
    output_name=node['name'] if args.preactivation else activation['name']
    if not {input_name,output_name} <= set(validation['taps']): raise ValueError('Required taps are absent')
    weight=constants[node['args']['weight']].astype(np.float64)
    bias=constants[node['args']['bias']].astype(np.float64)
    if int(constants[node['args']['groups']])!=1 or tuple(constants[node['args']['dilations']])!=(1,1):
        raise ValueError('Probe supports dense, unit-dilation convolutions only')
    pad=list(map(int,constants[node['args']['pad']]));sy,sx=map(int,constants[node['args']['strides']])
    kh,kw=weight.shape[-2:]
    golden=re.findall(r'UINT64_C\(0x([0-9a-f]+)\)',(Path(__file__).resolve().parents[2]/'tests/pis_flow_ai_coreml_golden.hpp').read_text())
    report=[]
    for trial in range(3):
        with np.load(args.reference/f'{trial}.npz',allow_pickle=False) as archive:
            for eye in range(2):
                final=archive[f'out{eye}']
                if final.dtype!=np.float16 or final.shape!=(1,2,48,480) or half_hash(final.astype('<f2').tobytes())!=int(golden[trial*2+eye],16):
                    raise ValueError('Final tensor is not native golden')
            x=archive[input_name].astype(np.float64);reference=archive[output_name]
            if not np.array_equal(x.astype(np.float16).astype(np.float64),x): raise ValueError('Input tap is not half-exact')
            if reference.shape!=node['shape'] or not np.array_equal(reference.astype(np.float16).astype(reference.dtype),reference):
                raise ValueError('Output tap contract differs')
            reference=reference.astype(np.float16)
        x=np.pad(x,((0,0),(0,0),(pad[0],pad[1]),(pad[2],pad[3])))
        windows=np.lib.stride_tricks.sliding_window_view(x,(kh,kw),axis=(2,3))[:,:,::sy,::sx]
        candidates={'fp64':np.einsum('ncyxij,ocij->noyx',windows,weight,optimize=True)+bias[None,:,None,None]}
        for bits in bits_to_test:
            candidates[f'fixed_product_{bits}']=fixed_product_sum(windows,weight,bias,bits)
            candidates[f'fixed_product_{bits}_exponent_gate']=fixed_product_sum(windows,weight,bias,bits,flush_exponent_below=-bits)
        for policy,values in candidates.items():
            for rounding,fn in [('even',lambda v:v.astype(np.float16)),('away',round_half_away)]:
                actual=fn(values)
                if not args.preactivation: actual=np.maximum(actual,np.float16(0))
                delta=actual.astype(np.float32)-reference.astype(np.float32)
                report.append(dict(conv_index=args.conv_index,node=node['name'],trial=trial,arithmetic=policy,output_rounding=rounding,count=actual.size,
                                   mismatches=int(np.count_nonzero(actual.view(np.uint16)!=reference.view(np.uint16))),
                                   max_absolute_error=float(np.max(np.abs(delta))),mean_absolute_error=float(np.mean(np.abs(delta)))))
    print(json.dumps(report,indent=2))
    return 0 if all(row['mismatches']==0 for row in report) else 1


if __name__=='__main__':
    raise SystemExit(main())
