"""Research MNN convolution backend; other MIL operations and half boundaries stay explicit.

Each convolution transfers CPU arrays and reads its output back. This isolates
MNN arithmetic; it is not a serialized full graph or a production fast path.
"""
import numpy as np
import MNN.expr as F


class MnnConvolution:
    def __init__(self, precision='high', threads=4):
        if precision not in ('high', 'low'):
            raise ValueError('Unknown precision')
        F.set_global_executor_config(0, 1 if precision == 'high' else 2, threads)

    def __call__(self, args, node):
        groups = int(args['groups'])
        if groups != 1 and not (groups == args['x'].shape[1] == args['weight'].shape[0] and args['weight'].shape[1] == 1):
            raise ValueError('Only dense and depthwise MNN convolution are validated')
        top, bottom, left, right = map(int, args['pad'])
        if top != bottom or left != right or str(args['pad_type']) not in ('custom','valid'):
            raise ValueError('Unsupported MNN padding')
        storage = []  # MNN may defer reading the NumPy buffer until evaluation.
        def tensor(array):
            array = np.ascontiguousarray(array, dtype=np.float32)
            storage.append(array)
            return F.const(array, list(array.shape), F.NCHW, F.float)
        x, weight, bias = tensor(args['x']), tensor(args['weight']), tensor(args['bias'])
        packed = F.convert(x, F.NC4HW4)
        output = F.conv2d(packed, weight, bias,
                          stride=tuple(map(int,args['strides'])), padding=(top,left),
                          dilate=tuple(map(int,args['dilations'])), group=int(args['groups']), padding_mode=F.CAFFE)
        planar = F.convert(output, F.NCHW)
        data = np.array(planar.read(), dtype=np.float32, copy=True)
        if data.shape != node['shape']:
            raise ValueError('MNN convolution shape differs: ' + node['name'])
        return data
