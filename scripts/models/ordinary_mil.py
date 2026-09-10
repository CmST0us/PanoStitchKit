"""Locked 1.2.11 ordinary MIL graph reader and NumPy research executor.

No Core ML or DJI runtime. FP32 convolution accumulation is a candidate numerical
policy, NOT a claim of bit-exact Core ML execution. Every MIL output is cast to
its declared dtype; later backend ports can consume the same parsed graph.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import struct
import numpy as np

KEY = bytes.fromhex('632432422136443f564a703648616375')
HASHES = {'model.mil': 'c24bf9ad2aa05690017d85b2dd432a1338d08b848f65d3602c1a94fc3154765c',
          'weights/weight.bin': 'd991b650f7f718aaae4f3c86429951adcb2cd5806328c4363aeb3cf2ea8fe652'}
DTYPES = {'fp16': np.float16, 'fp32': np.float32, 'int32': np.int32, 'bool': np.bool_, 'string': np.str_}


def resource(root, name):
    encoded = (root / (name + '.eng.enc')).read_bytes()
    if hashlib.sha256(encoded).hexdigest() != HASHES[name]:
        raise ValueError('Unknown model fingerprint: ' + name)
    return bytes((v - KEY[i % 16]) % 256 for i, v in enumerate(encoded))


def literal(text):
    text = text.strip()
    if text.startswith('['):
        return [literal(v) for v in text[1:-1].split(',')] if text != '[]' else []
    if text.startswith('"'):
        return json.loads(text)
    if text in ('true', 'false'):
        return text == 'true'
    return float.fromhex(text) if '0x' in text else int(text)


def load(root):
    mil = resource(root, 'model.mil').decode()
    weights = resource(root, 'weights/weight.bin')
    constants, nodes = {}, []
    known = {'in0', 'in1'}
    pattern = re.compile(r'\s*tensor<(\w+), \[([^]]*)\]> (\w+) = (\w+)\((.*?)\)\[name = tensor<string, \[\]>\("[^"]+"\)(.*?)\];')
    for line in mil.splitlines():
        if not line.lstrip().startswith('tensor<'):
            continue
        match = pattern.fullmatch(line)
        if not match:
            raise ValueError('Unparsed MIL: ' + line)
        dtype, dims, name, op, arguments, attrs = match.groups()
        shape = tuple(int(x) for x in dims.split(',') if x.strip())
        if op == 'const':
            value = re.fullmatch(r', val = tensor<\w+, \[[^]]*\]>\((.*)\)', attrs).group(1)
            if value.startswith('BLOBFILE'):
                offset = int(re.search(r'offset = tensor<uint64, \[\]>\((\d+)\)', value).group(1))
                magic, kind, size, start = struct.unpack_from('<IIQQ', weights, offset)
                if magic != 0xdeadbeef or kind != 1 or dtype != 'fp16' or size != int(np.prod(shape))*2 or start+size > len(weights):
                    raise ValueError('Invalid weight record: ' + name)
                data = np.frombuffer(weights, dtype='<f2', count=size//2, offset=start).copy().reshape(shape)
            else:
                data = np.asarray(literal(value), dtype=DTYPES[dtype]).reshape(shape)
            constants[name] = data
        else:
            args = dict(re.findall(r'(\w+) = (\([^)]*\)|\w+)', arguments))
            refs = {key: tuple(v.strip() for v in value[1:-1].split(',')) if value.startswith('(') else value for key, value in args.items()}
            for value in refs.values():
                if any(v not in known for v in (value if isinstance(value, tuple) else (value,))):
                    raise ValueError('Unknown dependency: ' + name)
            if op not in {'cast', 'mul', 'sub', 'add', 'concat', 'conv', 'relu', 'upsample_bilinear'}:
                raise ValueError('Unsupported operation: ' + op)
            nodes.append(dict(name=name, op=op, dtype=dtype, shape=shape, args=refs))
        known.add(name)
    if len([n for n in nodes if n['op']=='conv']) != 77 or not {'out0','out1'} <= known:
        raise ValueError('Unexpected graph contract')
    return constants, nodes


def round_half_away(value):
    """IEEE binary16 nearest rounding, with exact ties away from zero."""
    value = np.asarray(value, dtype=np.float32)
    nearest = value.astype(np.float16)
    direction = np.where(value < 0, np.float16(-np.inf), np.float16(np.inf))
    with np.errstate(over="ignore", invalid="ignore"):
        farther = np.nextafter(nearest, direction, dtype=np.float16)
    tie = np.abs(value-nearest.astype(np.float32)) == np.abs(value-farther.astype(np.float32))
    return np.where(tie, farther, nearest)


def execute(constants, nodes, in0, in1, convolution=None, observe=None, half_rounding='even', upsampling=None,elementwise=None):
    if half_rounding not in ('even','away','normalization-away'): raise ValueError('Unknown half rounding policy')
    env = dict(constants, in0=np.asarray(in0, dtype=np.float32), in1=np.asarray(in1, dtype=np.float32))
    for x in (env['in0'], env['in1']):
        if x.shape != (1,3,96,960) or not np.isfinite(x).all() or x.min()<0 or x.max()>255:
            raise ValueError('Invalid input pixels')
    uses = collections.Counter(v for n in nodes for a in n['args'].values() for v in (a if isinstance(a,tuple) else (a,)))
    before_first_conv = True
    for n in nodes:
        a = {k: tuple(env[v] for v in ref) if isinstance(ref,tuple) else env[ref] for k,ref in n['args'].items()}
        op = n['op']
        if op == 'conv': before_first_conv = False
        if elementwise is not None and op in ('cast','add','sub','mul','relu','concat'):out=elementwise(a,n)
        elif op == 'cast': out = a['x'] if str(a['dtype'])=='fp16' else a['x'].astype(DTYPES[str(a['dtype'])])
        elif op in ('add','sub','mul'):
            out = {'add': np.add, 'sub': np.subtract, 'mul': np.multiply}[op](a['x'].astype(np.float32), a['y'].astype(np.float32))
        elif op == 'relu': out = np.maximum(a['x'],0)
        elif op == 'concat':
            if a['interleave']: raise ValueError('Interleave unsupported')
            out = np.concatenate(a['values'], axis=int(a['axis']))
        elif op == 'conv' and convolution is not None:
            out = convolution(a, n)
        elif op == 'conv':
            x, w = a['x'].astype(np.float32), a['weight'].astype(np.float32)
            top,bottom,left,right = map(int,a['pad']); sy,sx=map(int,a['strides'])
            if str(a['pad_type']) not in ('custom','valid') or tuple(a['dilations']) != (1,1): raise ValueError('Unsupported convolution')
            x = np.pad(x,((0,0),(0,0),(top,bottom),(left,right)))
            kh,kw=w.shape[-2:]; windows=np.lib.stride_tricks.sliding_window_view(x,(kh,kw),axis=(2,3))[:,:,::sy,::sx]
            groups=int(a['groups']); out=np.empty(n['shape'],np.float32); ci=x.shape[1]//groups; co=w.shape[0]//groups
            for g in range(groups):
                out[:,g*co:(g+1)*co]=np.einsum('ncyxij,ocij->noyx',windows[:,g*ci:(g+1)*ci],w[g*co:(g+1)*co],optimize=True)
            out += a['bias'].astype(np.float32)[None,:,None,None]
        elif op == 'upsample_bilinear' and upsampling is not None:
            out=upsampling(a,n)
        elif op == 'upsample_bilinear':
            x=a['x'].astype(np.float32); oh,ow=n['shape'][-2:]; ih,iw=x.shape[-2:]
            def coords(size,target,scale):
                v=np.arange(target,dtype=np.float32)
                return v*np.float32((size-1)/(target-1)) if a['align_corners'] and target>1 else np.maximum((v+.5)/np.float32(scale)-.5,0)
            y=coords(ih,oh,a['scale_factor_height']); xcoord=coords(iw,ow,a['scale_factor_width'])
            y0=y.astype(int); x0=xcoord.astype(int); fy=(y-y0).astype(np.float32)[None,None,:,None]; fx=(xcoord-x0).astype(np.float32)[None,None,None,:]
            y1=np.minimum(y0+1,ih-1); x1=np.minimum(x0+1,iw-1)
            upper=x[:,:,y0[:,None],x0]*(1-fx)+x[:,:,y0[:,None],x1]*fx
            lower=x[:,:,y1[:,None],x0]*(1-fx)+x[:,:,y1[:,None],x1]*fx
            out=upper*(1-fy)+lower*fy
        out=round_half_away(out) if n['dtype']=='fp16' and (half_rounding=='away' or (half_rounding=='normalization-away' and before_first_conv)) else np.asarray(out,dtype=DTYPES[n['dtype']])
        if out.shape != n['shape'] or not np.isfinite(out).all(): raise ValueError('Invalid output: '+n['name'])
        env[n['name']]=out
        if observe is not None: observe(n['name'],out)
        for ref in n['args'].values():
            for v in (ref if isinstance(ref,tuple) else (ref,)):
                uses[v]-=1
                if uses[v]==0 and v not in constants and v not in ('out0','out1'): env.pop(v,None)
    return env['out0'],env['out1']


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resources',type=Path)
    parser.add_argument('--zero-output',type=Path,help='Run zero input and write research half tensors to NPZ (no overwrite)')
    args=parser.parse_args(); constants,nodes=load(args.resources)
    print(json.dumps({'operations':dict(collections.Counter(n['op'] for n in nodes)), 'constants':len(constants)}))
    if args.zero_output:
        if args.zero_output.exists(): raise ValueError('Output exists')
        out=execute(constants,nodes,np.zeros((1,3,96,960)),np.zeros((1,3,96,960)))
        with args.zero_output.open('xb') as f: np.savez(f,out0=out[0],out1=out[1])
        print('research output written; numerical parity unproven')
