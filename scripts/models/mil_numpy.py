"""用 NumPy 求值一张 MIL 图。**研究用的参照实现，不是产品路径。**

## 它为什么存在

HighPrecision 的 PostProcesser（warp 与 blend）编不上 NPU，所以那半边要由本项目自己
实现。直接写 C++ 意味着"读 MIL"与"写 kernel"两件事混在一次提交里，而读错了只会表现为
成片上某处不对。这个求值器把两件事分开：**先得到一份可执行的参照**，对着系统的 Core ML
验过，再照它移植——移植的每一步都有逐值可比的东西。

`ordinary_mil.py` 里有同一形状的东西（那张图的 NumPy 执行器），这份是通用的：它吃
`mil_graph.load()` 的产物。

**对拍是可复现的**：`verify_post_processing.py` 一条命令走完（解密模型包 → 造确定性
输入 → 这份求值 → 系统 Core ML → 逐输出比）。只在某一次会话里跑过的对拍等于没有。

## 数值政策

**float64 累加**，与 Core ML 的 fp16/fp32 不同。这是一份**语义**参照，不是逐位参照；
形状、采样位置、边界规则、算子顺序要对，最后一位不要求。对比时按相对误差看。

No model data is sent over the network.
"""
import numpy as np

from mil_graph import Literal


def _value(program, reference):
    """参数的**值**（常量或行内字面量）。"""
    if isinstance(reference, Literal):
        return reference.value
    if reference in program.constants:
        return program.constants[reference]
    raise ValueError("不是常量：" + str(reference))


def _text(program, reference):
    value = _value(program, reference)
    return value if isinstance(value, str) else str(value)


def _ints(program, reference):
    return [int(v) for v in np.asarray(_value(program, reference)).ravel()]


def _flag(program, reference):
    return bool(np.asarray(_value(program, reference)).ravel()[0])


def _number(program, reference):
    return float(np.asarray(_value(program, reference)).ravel()[0])


def _tensor(program, values, reference):
    """算子的张量输入：算出来的，或者一个常量。"""
    if reference in values:
        return values[reference]
    if reference in program.constants:
        resolved = program.constants[reference]
        if isinstance(resolved, str):
            raise ValueError("字符串常量不能当张量：" + reference)
        return np.asarray(resolved, dtype=np.float64)
    raise ValueError("既不是已算出的值也不是常量：" + reference)


def _pad_pairs(pairs):
    """MIL 的 pad 是每轴 (before, after) 交替；NumPy 要的是同样的成对形式。"""
    return [(pairs[i], pairs[i + 1]) for i in range(0, len(pairs), 2)]


def _pool(x, kernel, strides, pad, reduce_max):
    """valid/custom 填充的 2D 池化。**先按 pad 补，再按 kernel 滑。**"""
    top, bottom, left, right = pad
    if any(pad):
        x = np.pad(x, ((0, 0), (0, 0), (top, bottom), (left, right)),
                   mode="constant",
                   constant_values=(-np.inf if reduce_max else 0.0))
    kh, kw = kernel
    sh, sw = strides
    n, c, h, w = x.shape
    out_h = (h - kh) // sh + 1
    out_w = (w - kw) // sw + 1
    windows = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(2, 3))
    windows = windows[:, :, ::sh, ::sw]
    return (windows.max(axis=(-2, -1)) if reduce_max
            else windows.mean(axis=(-2, -1)))[:, :, :out_h, :out_w]


def _conv(x, weight, bias, pad, strides, dilations, groups):
    """显式卷积。**groups 要按 MIL 的语义分组**，depthwise 是 groups == C 的特例。"""
    top, bottom, left, right = pad
    if any(pad):
        x = np.pad(x, ((0, 0), (0, 0), (top, bottom), (left, right)),
                   mode="constant")
    n, cin, h, w = x.shape
    cout, cin_group, kh, kw = weight.shape
    dh, dw = dilations
    sh, sw = strides
    out_h = (h - (kh - 1) * dh - 1) // sh + 1
    out_w = (w - (kw - 1) * dw - 1) // sw + 1
    out = np.zeros((n, cout, out_h, out_w), dtype=np.float64)
    per_group_out = cout // groups
    for group in range(groups):
        channels = slice(group * cin_group, (group + 1) * cin_group)
        outputs = slice(group * per_group_out, (group + 1) * per_group_out)
        patch = x[:, channels]
        for ky in range(kh):
            for kx in range(kw):
                sliced = patch[:, :, ky * dh:ky * dh + out_h * sh:sh,
                               kx * dw:kx * dw + out_w * sw:sw]
                out[:, outputs] += np.tensordot(
                    sliced, weight[outputs, :, ky, kx],
                    axes=([1], [1])).transpose(0, 3, 1, 2)
    if bias is not None:
        out += np.asarray(bias, dtype=np.float64).reshape(1, -1, 1, 1)
    return out


def _resample_matrix(in_size, out_size, scale, align_corners, nearest):
    """一个轴上的重采样权重。与 `export_highprecision_onnx.py` 里那一份同一条公式。"""
    matrix = np.zeros((out_size, in_size), dtype=np.float64)
    for j in range(out_size):
        if nearest:
            # **按声明的尺寸算，不按给的 scale。** MIL 给的 scale 与 out/in 不完全
            # 相等（实测 1.0666677951812744 对 96/90 = 1.0666666…），而 `floor` 在
            # 整数点上对这点差异敏感：按 scale 算会在 j = 16/32/48/64/80 上各掉一格。
            # 对着 Core ML 量过——按形状算之后 blend 的最大差从 2.9e-3 掉到 float 的
            # 分辨率，所以这一条是产品的语义。
            source = np.floor(j * in_size / out_size)
        elif align_corners:
            source = j * (in_size - 1) / (out_size - 1) if out_size > 1 else 0.0
        else:
            source = (j + 0.5) / scale - 0.5
        source = min(max(source, 0.0), float(in_size - 1))
        low = int(np.floor(source))
        high = min(low + 1, in_size - 1)
        fraction = source - low
        if nearest:
            matrix[j, low] = 1.0
        else:
            matrix[j, low] += 1.0 - fraction
            matrix[j, high] += fraction
    return matrix


def _upsample(x, out_shape, height_scale, width_scale, align_corners, nearest):
    rows = _resample_matrix(x.shape[-2], out_shape[-2], height_scale,
                           align_corners, nearest)
    columns = _resample_matrix(x.shape[-1], out_shape[-1], width_scale,
                              align_corners, nearest)
    return np.einsum("ij,...jk,lk->...il", rows, x, columns, optimize=True)


def _reflect(value, low, high):
    """把坐标镜像折回 [low, high]。周期 2*(high-low)，折点在两端。"""
    if high <= low:
        return np.full_like(value, low)
    span = (high - low) * 2.0
    shifted = np.mod(value - low, span)
    return np.where(shifted <= (high - low), low + shifted, low + span - shifted)


def _grid_sample(x, coordinates, align_corners, padding):
    """归一化坐标的双线性重采样。

    `padding` 是 `"constant"`（零填充）、`"border"`（夹取）或 `"reflection"`（镜像）
    ——**三种的结果都不同**，而 warp 那一步用的是后两种（四个低分辨率 border、两个
    全尺寸 reflection）。与 `platforms/host/grid_sample.cpp` 是同一条规则的两份实现：
    那一份是产品路径，这一份是参照，两份都对着 ONNX 的 GridSample 验过。
    """
    n, c, h, w = x.shape
    _, out_h, out_w, _ = coordinates.shape
    xs = coordinates[..., 0]
    ys = coordinates[..., 1]
    if align_corners:
        sx = (xs + 1.0) / 2.0 * (w - 1)
        sy = (ys + 1.0) / 2.0 * (h - 1)
    else:
        sx = ((xs + 1.0) * w - 1.0) / 2.0
        sy = ((ys + 1.0) * h - 1.0) / 2.0
    if padding == "reflection":
        sx = _reflect(sx, 0.0 if align_corners else -0.5,
                      (w - 1.0) if align_corners else (w - 0.5))
        sy = _reflect(sy, 0.0 if align_corners else -0.5,
                      (h - 1.0) if align_corners else (h - 0.5))
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    dx = sx - x0
    dy = sy - y0
    out = np.zeros((n, c, out_h, out_w), dtype=np.float64)
    for vertical in (0, 1):
        for horizontal in (0, 1):
            xi = x0 + horizontal
            yi = y0 + vertical
            weight = ((dy if vertical else 1.0 - dy) *
                      (dx if horizontal else 1.0 - dx))
            if padding == "constant":
                weight = weight * ((xi >= 0) & (xi < w) & (yi >= 0) & (yi < h))
            gathered = x[:, :, np.clip(yi, 0, h - 1)[0], np.clip(xi, 0, w - 1)[0]]
            out += gathered * weight[:, np.newaxis]
    return out


def evaluate(program, inputs):
    """求值一张图。`inputs` 是 {名字: ndarray}，返回 {名字: ndarray}。

    没实现的算子**当场失败**。一个"顺手支持"了没验过的算子的求值器，比一个拒绝它的
    危险得多——它会给出一个看起来合理的错参照。
    """
    values = {}
    for name, _, shape in program.inputs:
        if name not in inputs:
            raise ValueError("缺输入：" + name)
        values[name] = np.asarray(inputs[name], dtype=np.float64).reshape(shape)

    for node in program.nodes:
        op, args = node.op, node.args
        if op == "cast":
            # dtype 只改精度，这份参照全程 float64；形状与值不变。
            out = _tensor(program, values, args["x"])
        elif op in ("add", "sub", "mul", "real_div"):
            left = _tensor(program, values, args["x"])
            right = _tensor(program, values, args["y"])
            out = {"add": np.add, "sub": np.subtract, "mul": np.multiply,
                   "real_div": np.divide}[op](left, right)
        elif op == "relu":
            out = np.maximum(_tensor(program, values, args["x"]), 0.0)
        elif op == "leaky_relu":
            x = _tensor(program, values, args["x"])
            out = np.where(x >= 0.0, x, x * _number(program, args["alpha"]))
        elif op == "clip":
            out = np.clip(_tensor(program, values, args["x"]),
                          _number(program, args["alpha"]),
                          _number(program, args["beta"]))
        elif op == "ceil":
            out = np.ceil(_tensor(program, values, args["x"]))
        elif op == "logical_not":
            out = np.logical_not(_tensor(program, values, args["x"]) != 0.0).astype(
                np.float64)
        elif op == "fill_like":
            reference = _tensor(program, values, args["ref_tensor"])
            out = np.full(reference.shape, _number(program, args["value"]),
                          dtype=np.float64)
        elif op == "reduce_sum":
            axes = tuple(_ints(program, args["axes"]))
            out = np.sum(_tensor(program, values, args["x"]), axis=axes,
                         keepdims=_flag(program, args["keep_dims"]))
        elif op == "reshape":
            out = _tensor(program, values, args["x"]).reshape(node.shape)
        elif op == "expand_dims":
            out = _tensor(program, values, args["x"]).reshape(node.shape)
        elif op == "transpose":
            out = np.transpose(_tensor(program, values, args["x"]),
                               _ints(program, args["perm"]))
        elif op == "tile":
            out = np.tile(_tensor(program, values, args["x"]),
                          _ints(program, args["reps"]))
        elif op == "concat":
            if _flag(program, args["interleave"]):
                raise ValueError("交错 concat 没实现")
            values_list = args["values"]
            if not isinstance(values_list, tuple):
                out = _tensor(program, values, values_list)
            else:
                out = np.concatenate(
                    [_tensor(program, values, v) for v in values_list],
                    axis=int(_number(program, args["axis"])))
        elif op == "stack":
            values_list = args["values"]
            out = np.stack([_tensor(program, values, v) for v in values_list],
                           axis=int(_number(program, args["axis"])))
        elif op == "split":
            sizes = _ints(program, args["split_sizes"])
            axis = int(_number(program, args["axis"]))
            pieces = np.split(_tensor(program, values, args["x"]),
                              np.cumsum(sizes)[:-1], axis=axis)
            for (name, shape), piece in zip(node.outputs, pieces):
                values[name] = piece.reshape(shape)
            continue
        elif op == "slice_by_index":
            x = _tensor(program, values, args["x"])
            begin = _ints(program, args["begin"])
            end = _ints(program, args["end"])
            begin_mask = ([bool(v) for v in np.asarray(
                _value(program, args["begin_mask"])).ravel()]
                if "begin_mask" in args else [False] * x.ndim)
            end_mask = ([bool(v) for v in np.asarray(
                _value(program, args["end_mask"])).ravel()]
                if "end_mask" in args else [False] * x.ndim)
            selector = []
            for axis in range(x.ndim):
                start = None if begin_mask[axis] else begin[axis]
                stop = None if end_mask[axis] else end[axis]
                selector.append(slice(start, stop))
            out = x[tuple(selector)].reshape(node.shape)
        elif op == "scatter":
            # MIL 的 `scatter(data, indices, updates, axis, mode="update")`：
            # 沿 axis 把 updates 写到 indices 指的位置。**下标可以重复**，而
            # "update" 模式下后写的赢——NumPy 的花式赋值正是这个语义。
            if _text(program, args["mode"]) != "update":
                raise ValueError("只实现了 update 模式的 scatter")
            if int(_number(program, args["axis"])) != 0:
                raise ValueError("只实现了 axis=0 的 scatter")
            data = np.array(_tensor(program, values, args["data"]), copy=True)
            indices = np.asarray(_value(program, args["indices"])
                                 if args["indices"] in program.constants
                                 else values[args["indices"]]).astype(np.int64).ravel()
            updates = _tensor(program, values, args["updates"]).ravel()
            data[indices] = updates
            out = data
        elif op == "max_pool":
            out = _pool(_tensor(program, values, args["x"]),
                        _ints(program, args["kernel_sizes"]),
                        _ints(program, args["strides"]),
                        _ints(program, args["pad"]), reduce_max=True)
        elif op == "avg_pool":
            out = _pool(_tensor(program, values, args["x"]),
                        _ints(program, args["kernel_sizes"]),
                        _ints(program, args["strides"]),
                        _ints(program, args["pad"]), reduce_max=False)
        elif op == "pad":
            mode = _text(program, args["mode"])
            if mode not in ("reflect", "constant"):
                raise ValueError("不支持的 pad 模式：" + mode)
            x = _tensor(program, values, args["x"])
            pairs = _pad_pairs(_ints(program, args["pad"]))
            out = (np.pad(x, pairs, mode="reflect") if mode == "reflect"
                   else np.pad(x, pairs, mode="constant",
                               constant_values=_number(program, args["constant_val"])))
        elif op == "conv":
            pad_type = _text(program, args["pad_type"])
            if pad_type not in ("custom", "valid"):
                raise ValueError("不支持的卷积填充：" + pad_type)
            bias = (np.asarray(_value(program, args["bias"]), dtype=np.float64)
                    if "bias" in args else None)
            out = _conv(_tensor(program, values, args["x"]),
                        np.asarray(_value(program, args["weight"]), dtype=np.float64),
                        bias, _ints(program, args["pad"]),
                        _ints(program, args["strides"]),
                        _ints(program, args["dilations"]),
                        int(_number(program, args["groups"])))
        elif op == "upsample_bilinear":
            out = _upsample(_tensor(program, values, args["x"]), node.shape,
                            _number(program, args["scale_factor_height"]),
                            _number(program, args["scale_factor_width"]),
                            _flag(program, args["align_corners"]), nearest=False)
        elif op == "upsample_nearest_neighbor":
            out = _upsample(_tensor(program, values, args["x"]), node.shape,
                            _number(program, args["scale_factor_height"]),
                            _number(program, args["scale_factor_width"]),
                            align_corners=False, nearest=True)
        elif op == "resample":
            if _text(program, args["coordinates_mode"]) != "normalized_minus_one_to_one":
                raise ValueError("只实现了归一化坐标的 resample")
            if _text(program, args["sampling_mode"]) != "bilinear":
                raise ValueError("只实现了双线性的 resample")
            padding = _text(program, args["padding_mode"])
            if padding not in ("constant", "border", "reflection"):
                raise ValueError("不支持的 resample 填充：" + padding)
            if padding == "constant" and _number(program, args["padding_value"]) != 0.0:
                raise ValueError("只实现了零值的 constant 填充")
            out = _grid_sample(_tensor(program, values, args["x"]),
                               _tensor(program, values, args["coordinates"]),
                               _flag(program, args["align_corners"]), padding)
        elif op == "matmul":
            left = _tensor(program, values, args["x"])
            right = _tensor(program, values, args["y"])
            if "transpose_x" in args and _flag(program, args["transpose_x"]):
                left = np.swapaxes(left, -1, -2)
            if "transpose_y" in args and _flag(program, args["transpose_y"]):
                right = np.swapaxes(right, -1, -2)
            out = left @ right
        elif op == "linear":
            weight = np.asarray(_value(program, args["weight"]), dtype=np.float64)
            out = _tensor(program, values, args["x"]) @ weight.T
            if "bias" in args:
                out = out + np.asarray(_value(program, args["bias"]), dtype=np.float64)
        elif op == "softmax":
            x = _tensor(program, values, args["x"])
            axis = int(_number(program, args["axis"]))
            shifted = x - np.max(x, axis=axis, keepdims=True)
            exponent = np.exp(shifted)
            out = exponent / np.sum(exponent, axis=axis, keepdims=True)
        elif op == "layer_norm":
            axes = tuple(_ints(program, args["axes"]))
            x = _tensor(program, values, args["x"])
            mean = np.mean(x, axis=axes, keepdims=True)
            variance = np.mean((x - mean) ** 2, axis=axes, keepdims=True)
            normalized = (x - mean) / np.sqrt(variance +
                                              _number(program, args["epsilon"]))
            out = (normalized *
                   np.asarray(_value(program, args["gamma"]), dtype=np.float64) +
                   np.asarray(_value(program, args["beta"]), dtype=np.float64))
        elif op == "gelu":
            if _text(program, args["mode"]) != "EXACT":
                raise ValueError("只实现了 EXACT 的 gelu")
            from math import sqrt
            x = _tensor(program, values, args["x"])
            from scipy.special import erf  # noqa: F401  (只在有它时用)
            out = 0.5 * x * (1.0 + erf(x / sqrt(2.0)))
        elif op == "batch_norm":
            x = _tensor(program, values, args["x"])
            shape = (1, -1) + (1,) * (x.ndim - 2)
            mean = np.asarray(_value(program, args["mean"]), np.float64).reshape(shape)
            variance = np.asarray(_value(program, args["variance"]),
                                  np.float64).reshape(shape)
            gamma = np.asarray(_value(program, args["gamma"]), np.float64).reshape(shape)
            beta = np.asarray(_value(program, args["beta"]), np.float64).reshape(shape)
            out = (x - mean) / np.sqrt(variance +
                                       _number(program, args["epsilon"])) * gamma + beta
        elif op == "gather":
            if int(_number(program, args["batch_dims"])) != 0:
                raise ValueError("batch_dims 非零的 gather 没实现")
            indices = np.asarray(_value(program, args["indices"])).astype(np.int64)
            out = np.take(_tensor(program, values, args["x"]), indices,
                          axis=int(_number(program, args["axis"])))
        else:
            raise ValueError("没实现的算子：" + op)
        values[node.name] = np.asarray(out, dtype=np.float64).reshape(node.shape)
    return {name: values[name] for name in program.outputs}
