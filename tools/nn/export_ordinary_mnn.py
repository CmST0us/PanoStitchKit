"""Build a complete MNN performance graph from the resident 1.2.11 model.

Uses native MNN arithmetic; no per-node CPU readback and no parity gate.
Model assets stay on the machine performing conversion. Output is opt-in.
"""
import argparse
from pathlib import Path
import time
import subprocess
import tempfile
import numpy as np
import MNN
import MNN.expr as F
from ordinary_mil import load


def build(root, output, native_interp_helper=None, packed_convolutions=False, fusion_helper=None):
    constants, nodes = load(root)
    F.lazy_eval(True)
    arrays = []
    env = dict(constants)
    for name in ('in0', 'in1'):
        env[name] = F.placeholder([1, 3, 96, 960], F.NCHW, F.float)
        env[name].name = name

    def tensor(value):
        if isinstance(value, F.Var):
            return value
        a = np.ascontiguousarray(value, dtype=np.float32)
        arrays.append(a)
        return F.const(a, list(a.shape), F.NCHW, F.float)

    def upsample(x, shape, align):
        # Explicit half-pixel bilinear coordinates, independently on each axis.
        x = F.convert(x, F.NCHW)
        for axis in (3, 2):
            old, new = shape[axis] // 2, shape[axis]
            pos = np.arange(new, dtype=np.float32)
            pos = pos*(old-1)/(new-1) if align else (pos+.5)*.5-.5
            pos = np.clip(pos, 0, old-1)
            lo = np.floor(pos).astype(np.int32)
            hi = np.minimum(lo+1, old-1).astype(np.int32)
            low = F.const(lo, [new], F.NCHW, F.int)
            high = F.const(hi, [new], F.NCHW, F.int)
            weight_shape = [1]*4
            weight_shape[axis] = new
            weight = tensor((pos-lo).reshape(weight_shape))
            order = list(range(4))
            order[0], order[axis] = order[axis], order[0]
            swapped = F.transpose(x, order)
            a = F.transpose(F.gather(swapped, low), order)
            b = F.transpose(F.gather(swapped, high), order)
            x = a*(1.-weight) + b*weight
        return x

    for n in nodes:
        a = {k: tuple(env[v] for v in ref) if isinstance(ref, tuple) else env[ref]
             for k, ref in n['args'].items()}
        op = n['op']
        if op == 'cast':
            value = tensor(a['x'])
        elif op in ('add', 'sub', 'mul'):
            x, y = tensor(a['x']), tensor(a['y'])
            value = {'add': F.add, 'sub': F.subtract, 'mul': F.multiply}[op](x, y)
        elif op == 'relu':
            value = F.relu(a['x'])
        elif op == 'concat':
            if a['interleave']:
                raise ValueError('Unsupported interleaved concat')
            value = F.concat(a['values'], int(a['axis']))
        elif op == 'conv':
            top, bottom, left, right = map(int, a['pad'])
            if top != bottom or left != right:
                raise ValueError('Unsupported asymmetric padding')
            value = F.conv2d(F.convert(a['x'], F.NC4HW4), tensor(a['weight']), tensor(a['bias']),
                             stride=tuple(map(int, a['strides'])), padding=(top, left),
                             dilate=tuple(map(int, a['dilations'])), group=int(a['groups']), padding_mode=F.CAFFE)
            if not packed_convolutions:
                value = F.convert(value, F.NCHW)
        elif op == 'upsample_bilinear':
            value = upsample(a['x'], n['shape'], bool(a['align_corners']))
        else:
            raise ValueError(op)
        value.name = n['name']
        env[n['name']] = value
    if native_interp_helper or fusion_helper:
        with tempfile.TemporaryDirectory(prefix='.mnn-build-', dir=output.parent) as work:
            work = Path(work)
            raw, manifest = work/'expanded.mnn', work/'interpolation.tsv'
            F.save([env['out0'], env['out1']], str(raw))
            if native_interp_helper:
                manifest.write_text(''.join(
                    f"{n['name']}\t{n['args']['x']}\t{n['shape'][3]}\t{n['shape'][2]}\t"
                    f"{int(bool(constants[n['args']['align_corners']]))}\n"
                    for n in nodes if n['op'] == 'upsample_bilinear'))
                interpolated = work/'interpolated.mnn' if fusion_helper else output
                subprocess.run([str(native_interp_helper), str(raw), str(manifest), str(interpolated)], check=True)
                raw = interpolated
            if fusion_helper:
                subprocess.run([str(fusion_helper), str(raw), str(output)], check=True)
    else:
        F.save([env['out0'], env['out1']], str(output))


def benchmark(path, backend, count):
    model = MNN.Interpreter(str(path))
    session = model.createSession({'backend': backend, 'precision': 'low', 'numThread': 4})
    inputs = model.getSessionInputAll(session)
    outputs = model.getSessionOutputAll(session)
    values = np.arange(3*96*960, dtype=np.float32).reshape(1, 3, 96, 960) % 256
    times = []
    for i in range(count+1):
        tick = time.monotonic()
        for name, t in inputs.items():
            t.copyFrom(MNN.Tensor(values.shape, MNN.Halide_Type_Float, values, MNN.Tensor_DimensionType_Caffe))
        model.runSession(session)
        for name, t in outputs.items():
            host = MNN.Tensor(t.getShape(), MNN.Halide_Type_Float, MNN.Tensor_DimensionType_Caffe)
            t.copyToHostTensor(host)
            data = np.array(host.getData())
            if len(data) != 2*48*480 or not np.isfinite(data).all():
                raise ValueError('Invalid output '+name)
        elapsed = time.monotonic()-tick
        if i:
            times.append(elapsed)
        print(f'iteration={i} seconds={elapsed:.6f}', flush=True)
    print(f'backend_requested={backend} mean_seconds={np.mean(times):.6f} inputs={list(inputs)} outputs={list(outputs)}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('resources', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--backend', default='CPU')
    p.add_argument('--iterations', type=int, default=3)
    p.add_argument('--native-interp-helper', type=Path,
                   help='Compiled optimize_mnn_interpolation helper; reduces runtime layout conversions')
    p.add_argument('--packed-convolutions', action='store_true',
                   help='Keep convolution activations in MNN NC4HW4 layout')
    p.add_argument('--fusion-helper', type=Path,
                   help='Compiled optimize_mnn_fusions helper; embeds constant weights and fuses ordinary ReLU')
    args = p.parse_args()
    if args.output.exists():
        p.error('Output already exists')
    if args.iterations < 0:
        p.error('iterations must be nonnegative; use 0 to convert without benchmarking')
    for name in ('native_interp_helper', 'fusion_helper'):
        path = getattr(args, name)
        if path:
            path = path.expanduser().resolve()
            if not path.is_file():
                p.error(f'{name.replace("_", "-")} does not exist: {path}')
            setattr(args, name, path)
    build(args.resources, args.output, args.native_interp_helper, args.packed_convolutions, args.fusion_helper)
    if args.iterations:
        benchmark(args.output, args.backend, args.iterations)
