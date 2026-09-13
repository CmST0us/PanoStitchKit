"""把 HighPrecision 的 NNBackbone 与 NNFlow 导成 ONNX，供 RK3588 的 FP16 编译。

图与权重在同一台机器上读取与转换。**No model data is sent over the network.**

## 为什么只有这两个，没有 PostProcesser

三套 PostProcesser 包里有四个 `scatter`（ScatterElements，扁平下标、mode=update）。
在 RKNN 2.3.2 上量过：`ScatterElements` 单独成图与夹在两个卷积之间都**没有 NPU
目标**，`ScatterND` 连工具自己的常量折叠都过不去。而 D-7 证明了没有 NPU 目标的
后果**可能**不是慢一点：D-7 那次，一个夹在两个 NPU 算子之间的 CPU `Resize` 在板子上
交给下一个算子的是**零**。但那不是「CPU 算子都会归零」——同样落在 CPU 上的 `Reshape`
（改批量维那种）在同一个位置算得对（相关 1.000000，板子实测）。所以落到 CPU 上是
**风险信号，不是结论**，每一处都要在板子上量。`scatter` 这一处还多一层：那四个的下标
是**数据相关**的（由 `ceil` / `logical_not` / `reduce_sum` 从 warp 网格算出来），
所以连换成常量掩码融合那条静态写法也没有。

于是分工是：两个 CNN 交给 NPU，warp 与 blend 由本项目自己实现（那本来也不是神经
网络，是重采样加多带融合）。详见
[behavior-baseline §4.4](../../docs/validation/behavior-baseline.md)。

## 三条与 ordinary 那份导出器一致的政策

1. **ONNX 里一律 float32**，`cast` 到 fp16/fp32 都写成 `Identity`：由 RKNN 决定
   内部的 fp16 打包。逐个节点显式半精度舍入不在这里做——这是性能后端，不是"与
   Core ML 逐位相同"的声明。
2. **所有上采样写成两次常量矩阵乘**，不用 `Resize`。这是 D-7 的修法：
   `align_corners` 的双线性与非整数比例的最近邻在 RKNN 2.3.2 上都没有 NPU 目标。
   可分离重采样就是两个矩阵，采样位置与权重由下面 `resample_matrix()` 按 MIL 给的
   `scale_factor` 算出来，与 Core ML 的取样位置逐个相同。一条路而不是两条，也省掉
   "这一个比例落在哪一边"这个每次都要重新问的问题。
3. **没实现的算子当场失败**，不猜。这两个模型用到的每一种算子都在下面有一个方法，
   而 `_OPS` 之外的任何算子都会抛错——一个"顺手支持"了没验过的算子的导出器，比一个
   拒绝它的导出器危险得多。
"""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from mil_graph import Literal, load

# LayerNormalization 要 17。实测 RKNN 2.3.2 接受它并把它编上 NPU。
OPSET = 17

# `GridSample` 换成自定义算子时用的类型名与域。
#
# **为什么要换名字**：librknnrt 2.3.2 里没有 `GridSample` 的 CPU 实现，板子上
# `rknn_init` 直接失败（只含一个 GridSample 的最小图同样失败）。厂商给的路是自定义
# 算子：编译期 `RKNN.reg_custom_op()` 声明，运行期 `rknn_register_custom_ops()` 把
# 实现注册上去。而声明按**类型名**匹配，所以图里那一步得叫一个标准算子集里没有的名字。
#
# 域也要换：标准域里的未知算子过不了 `onnx.checker` 的形状推断。放进自定义域之后检查器
# 不再类型检查它，代价是 **onnxruntime 也跑不了这张图**——所以它是一个开关，默认关：
# 关着导出的那一份是对拍用的预言器（`GridSample` 是标准算子，onnxruntime 跑得动）。
CUSTOM_GRID_SAMPLE_TYPE = 'cstGridSample'
CUSTOM_DOMAIN = 'rknn.custom'
# 填充模式的整数编码。**与 `platforms/host/grid_sample.hpp` 的 `GridSamplePadding`
# 同序**：0 零填充、1 夹取、2 镜像。两边的顺序错开时结果不同而都不报错，所以
# C 那一侧对这三个值做了穷举检查，收到别的值就拒绝注册。
CUSTOM_PADDING_ZEROS = 0
CUSTOM_PADDING_BORDER = 1
CUSTOM_PADDING_REFLECTION = 2

# 两个包的指纹。**拿错包必须是一次失败**，不是一次悄悄读成别的图。
FINGERPRINTS = {
    "NNBackbone.mlmodelc": {
        "model.mil": "33692b60c9c4e3d14d28ac0b4939dc2774f8f4fd1cf7d08e1b785c61460b6f2a",
        "weights/weight.bin": "f6909f645fe9516cdc4d6af7bb62535d0680efa86284ab84daf2b35263e896b3",
    },
    "NNFlow.mlmodelc": {
        "model.mil": "9b0a3f05a28198502c042f615a0160455e2bb5271cbc2025affe51a5f4bac909",
        "weights/weight.bin": "2e56f00ea1d3ccdf6266552941f2961e7e1d002fd5f964e8ff5fa39e415fbbd6",
    },
}


def resample_matrix(in_size, out_size, scale, align_corners, nearest):
    """一个轴上的重采样写成 `(out_size, in_size)` 的权重矩阵。

    `align_corners` 为真：`src = j·(in−1)/(out−1)`，两端精确落在源的两端。
    为假：`src = (j + 0.5)/scale − 0.5`，夹到 `[0, in−1]`——这是 Core ML 的
    `upsample_bilinear(align_corners=False)`，也就是 torch 的 half_pixel。**用 MIL
    给的 `scale`，不用 `out/in`**：那两个数不总是相等（实测 0.16666771471500397 对
    1/6），而采样位置由前者决定。
    最近邻：`src = floor(j/scale)`，同样夹取；每行只有一个 1。
    """
    matrix = np.zeros((out_size, in_size), dtype=np.float32)
    for j in range(out_size):
        if nearest:
            # **按声明的尺寸算，不按给的 scale。** MIL 给的 scale 与 out/in 不完全相等
            # （PostProcesser 里是 1.0666677951812744 对 96/90 = 1.0666666…），而
            # `floor` 在整数点上对这点差异敏感：按 scale 算会在 j = 16/32/48/64/80
            # 上各掉一格。对着 Core ML 量过（`scripts/models/mil_numpy.py` 那条对拍）：
            # 按形状算之后 blend 的最大差从 2.9e-3 掉到 1e-7。
            #
            # 双线性那两支仍然用 scale：那里的差是连续的、1e-5 像素量级，而实测按
            # scale 算已经与 Core ML 对到 1e-7，所以那不是同一个问题。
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


class Converter:
    """一次 MIL → ONNX 的转换。每种算子一个方法，`_OPS` 是唯一的分派表。"""

    def __init__(self, program, custom_grid_sample=False):
        # 见 `CUSTOM_GRID_SAMPLE_TYPE` 的抬头：板子那一份要换名字与域。
        self.custom_grid_sample = custom_grid_sample
        self.program = program
        self.nodes = []
        self.initializers = {}
        self.values = []
        self.counter = 0
        # MIL 名字 -> ONNX 张量名。恒等算子（fp16/fp32 的 cast、单输入的 concat、
        # 没有 bias 的 linear）在这里**记成别名**而不是发一个 `Identity`：RKNN 2.3.2
        # 的常量折叠在这张图上会被 Identity 链绕死（`check_inputs` 拿到 None 抛
        # TypeError，编译当场失败）。别名同时让图小 59 个节点。
        # 图的输出不能是别名——ONNX 的输出必须由某个节点产出。
        self.aliases = {}
        self.declared = set()

    # ---- 常量与辅助 ----

    def temporary(self, base):
        self.counter += 1
        return f"{base}_psk{self.counter}"

    def literal(self, array, base):
        """把一个数组登记成 initializer，返回它的名字。"""
        name = self.temporary(base)
        self.initializers[name] = numpy_helper.from_array(
            np.ascontiguousarray(array), name)
        return name

    def value(self, reference):
        """解出一个参数的**值**（常量或行内字面量）。引用张量时抛错。"""
        if isinstance(reference, Literal):
            return reference.value
        if isinstance(reference, tuple):
            raise ValueError("这个参数是张量列表，不是值")
        if reference in self.program.constants:
            return self.program.constants[reference]
        raise ValueError("不是常量：" + reference)

    def integers(self, reference):
        return [int(v) for v in np.asarray(self.value(reference)).ravel()]

    def flag(self, reference):
        return bool(np.asarray(self.value(reference)).ravel()[0])

    def number(self, reference):
        return float(np.asarray(self.value(reference)).ravel()[0])

    def text(self, reference):
        value = self.value(reference)
        return value if isinstance(value, str) else str(value)

    def identity(self, node, source):
        """恒等：能记别名就记别名，是图输出时才发一个真的 `Identity`。"""
        if node.name in self.program.outputs:
            self.add("Identity", [source], [node.name])
        else:
            self.aliases[node.name] = source

    def tensor(self, reference):
        """一个算子的张量输入：可能是别的算子的输出，也可能是一个常量。

        常量在这里登记成 initializer——MIL 里"常量张量"与"算子输出"在同一个命名
        空间里，而 ONNX 要求前者是 initializer。
        """
        while reference in self.aliases:
            reference = self.aliases[reference]
        if reference in self.program.constants:
            if reference not in self.initializers:
                array = np.asarray(self.program.constants[reference])
                if array.dtype == np.bool_:
                    raise ValueError("常量是 bool，这两个模型里不该出现")
                self.initializers[reference] = numpy_helper.from_array(
                    np.ascontiguousarray(array, dtype=np.float32), reference)
            return reference
        return reference

    def add(self, op_type, inputs, outputs, **attrs):
        self.nodes.append(helper.make_node(op_type, inputs, outputs,
                                           name=outputs[0], **attrs))

    def shape_of(self, reference):
        return self.program.shapes[reference]

    def declare(self, name, shape):
        """给一个中间张量登记形状。

        **这不是可选的。** MIL 节点的输出在 `convert()` 里统一登记了，但这里造出来的
        临时张量没有，而整图能编是因为工具链自己把它们推了出来。一旦图被切开
        （`scripts/models/split_nnflow.py`），那些临时张量会成为某一段的**输入**，
        而没有声明形状的输入让工具链崩在
        `graph_optimizer.fold_constant.check_inputs`（`TypeError: argument of type
        'NoneType' is not iterable`）——切分于是把一张能编的图切成了编不过的。
        """
        if (name in self.declared or name in self.program.shapes or
                name in self.program.outputs):
            return
        self.declared.add(name)
        self.values.append(helper.make_tensor_value_info(
            name, TensorProto.FLOAT, [int(v) for v in shape]))

    def reshape(self, source, shape, sink):
        self.add("Reshape", [source, self.literal(
            np.asarray(shape, dtype=np.int64), sink + "_shape")], [sink])
        self.declare(sink, shape)

    # ---- 逐算子 ----

    def op_cast(self, node):
        target = self.text(node.args["dtype"])
        if target not in ("fp16", "fp32"):
            raise ValueError("只处理到 fp16/fp32 的 cast，遇到：" + target)
        # 见抬头第 1 条：整张图是 float32，半精度由 RKNN 决定。
        self.identity(node, self.tensor(node.args["x"]))

    def op_elementwise(self, node):
        """逐元素运算。**秩 ≥ 5 时降到秩 4 再算。**

        NNFlow 里有两个 `[2,3,192,6,48]` 的 `add`（特征历史那一段）。RKNN 2.3.2 把
        它们放到 CPU 上，而它们交给下一个算子的是**垃圾**：板子上量到相关 0.0038、
        `|和|` 从 121288 变成 568263；同一条链上 s8 那一半（没有秩 5 的 add）则是
        精确的 1.000000。这与 D-7 是同一类缺陷——"编译器把算子标成 CPU 并返回成功"
        不等于"那个 CPU kernel 是对的"。

        逐元素且两侧同形时，**在哪个形状上算都一样**，所以这里把前几维并掉、在秩 4
        上算、再 reshape 回声明的形状。广播的情形不动：并维会改变广播的语义，而那
        比现在的问题更糟。
        """
        mapping = {"add": "Add", "sub": "Sub", "mul": "Mul", "real_div": "Div"}
        left = self.tensor(node.args["x"])
        right = self.tensor(node.args["y"])
        shape = list(node.shape)
        operands = [list(self.shape_of(node.args["x"])),
                    list(self.shape_of(node.args["y"]))]
        if len(shape) < 5:
            self.add(mapping[node.op], [left, right], [node.name])
            return
        if all(operand == shape for operand in operands):
            merged = [int(np.prod(shape[:-3]))] + [int(v) for v in shape[-3:]]
            plans = [merged, merged]
        else:
            # 广播的情形：**并末尾的轴**，条件是每个操作数在那两轴上要么都是 1、
            # 要么都与输出相同。图里那两个 `mul` 正是这样：
            # `[1152,1,9,8,8] × [1152,2,9,1,1]`，末两轴一边全满、一边全 1，
            # 并掉之后是 `[1152,1,9,64] × [1152,2,9,1]` —— 秩 4 的广播。
            #
            # 前面的轴**不并**：`[1152,1,...]` 与 `[1152,2,...]` 并掉第 1、2 轴会
            # 把广播的语义改掉，而那比现在的问题更糟。
            padded = [[1] * (len(shape) - len(operand)) + operand
                      for operand in operands]
            merged = list(shape)
            while len(merged) > 4:
                ok = True
                for operand in padded:
                    tail = (operand[-1], operand[-2])
                    if tail != (1, 1) and tail != (merged[-1], merged[-2]):
                        ok = False
                if not ok:
                    break
                for operand in padded:
                    operand[-2:] = [operand[-2] * operand[-1]]
                merged[-2:] = [merged[-2] * merged[-1]]
            if len(merged) > 4:
                # 并不下来就原样发出。**不猜**：并错一轴的后果是广播的语义变了。
                self.add(mapping[node.op], [left, right], [node.name])
                return
            plans = padded
        folded = []
        for source, plan in zip((left, right), plans):
            sink = self.temporary(node.name + "_r4in")
            self.reshape(source, plan, sink)
            # 临时张量也要登记 value_info：缺了它工具链的形状推断会在这里断掉
            # （切片那一处也是这么做的）。
            self.values.append(helper.make_tensor_value_info(
                sink, TensorProto.FLOAT, plan))
            folded.append(sink)
        computed = self.temporary(node.name + "_r4")
        self.add(mapping[node.op], folded, [computed])
        self.values.append(helper.make_tensor_value_info(
            computed, TensorProto.FLOAT, merged))
        self.reshape(computed, shape, node.name)

    def op_relu(self, node):
        self.add("Relu", [self.tensor(node.args["x"])], [node.name])

    def op_leaky_relu(self, node):
        self.add("LeakyRelu", [self.tensor(node.args["x"])], [node.name],
                 alpha=self.number(node.args["alpha"]))

    def op_clip(self, node):
        low = self.literal(np.float32(self.number(node.args["alpha"])), node.name + "_lo")
        high = self.literal(np.float32(self.number(node.args["beta"])), node.name + "_hi")
        self.add("Clip", [self.tensor(node.args["x"]), low, high], [node.name])

    def op_gelu(self, node):
        mode = self.text(node.args["mode"])
        if mode != "EXACT":
            raise ValueError("只实现了 EXACT 的 gelu，遇到：" + mode)
        # 0.5·x·(1 + erf(x/√2))。RKNN 把 Erf 编上了 NPU（量过）。
        source = self.tensor(node.args["x"])
        scaled, error, shifted, product = (self.temporary(node.name + "_gelu")
                                           for _ in range(4))
        self.add("Div", [source, self.literal(np.float32(np.sqrt(2.0)),
                                              node.name + "_sqrt2")], [scaled])
        self.add("Erf", [scaled], [error])
        self.add("Add", [error, self.literal(np.float32(1.0), node.name + "_one")],
                 [shifted])
        self.add("Mul", [source, shifted], [product])
        self.add("Mul", [product, self.literal(np.float32(0.5), node.name + "_half")],
                 [node.name])
        for temporary in (scaled, error, shifted, product):
            self.declare(temporary, node.shape)

    def op_softmax(self, node):
        self.add("Softmax", [self.tensor(node.args["x"])], [node.name],
                 axis=int(self.number(node.args["axis"])))

    def op_layer_norm(self, node):
        axes = self.integers(node.args["axes"])
        if axes != [-1]:
            raise ValueError(f"只实现了最后一轴的 layer_norm，遇到 {axes}")
        self.add("LayerNormalization",
                 [self.tensor(node.args["x"]), self.tensor(node.args["gamma"]),
                  self.tensor(node.args["beta"])], [node.name],
                 axis=-1, epsilon=self.number(node.args["epsilon"]))

    def op_linear(self, node):
        # MIL 的 weight 是 [out, in]：y = x·Wᵀ + b。
        weight = np.asarray(self.value(node.args["weight"]), dtype=np.float32)
        transposed = self.literal(np.ascontiguousarray(weight.T), node.name + "_wT")
        product = self.temporary(node.name + "_linear")
        self.add("MatMul", [self.tensor(node.args["x"]), transposed], [product])
        self.declare(product, node.shape)
        if "bias" in node.args:
            self.add("Add", [product, self.tensor(node.args["bias"])], [node.name])
        else:
            self.aliases[node.name] = product
            if node.name in self.program.outputs:
                raise ValueError("没有 bias 的 linear 直接当图输出，没处理")

    def op_matmul(self, node):
        left, right = self.tensor(node.args["x"]), self.tensor(node.args["y"])
        for key, reference in (("transpose_x", "x"), ("transpose_y", "y")):
            if key in node.args and self.flag(node.args[key]):
                source = left if reference == "x" else right
                rank = len(self.shape_of(node.args[reference])) if (
                    node.args[reference] in self.program.shapes) else 3
                perm = list(range(rank))
                perm[-2], perm[-1] = perm[-1], perm[-2]
                swapped = self.temporary(node.name + "_" + key)
                self.add("Transpose", [source], [swapped], perm=perm)
                if node.args[reference] in self.program.shapes:
                    original = list(self.shape_of(node.args[reference]))
                    self.declare(swapped, [original[axis] for axis in perm])
                if reference == "x":
                    left = swapped
                else:
                    right = swapped
        self.add("MatMul", [left, right], [node.name])

    def op_conv(self, node):
        pad_type = self.text(node.args["pad_type"])
        if pad_type not in ("custom", "valid"):
            raise ValueError("不支持的卷积填充：" + pad_type)
        top, bottom, left, right = self.integers(node.args["pad"])
        inputs = [self.tensor(node.args["x"]),
                  self.tensor(node.args["weight"])]
        if "bias" in node.args:
            inputs.append(self.tensor(node.args["bias"]))
        self.add("Conv", inputs, [node.name],
                 pads=[top, left, bottom, right],
                 strides=self.integers(node.args["strides"]),
                 dilations=self.integers(node.args["dilations"]),
                 group=int(self.number(node.args["groups"])))

    def op_avg_pool(self, node):
        top, bottom, left, right = self.integers(node.args["pad"])
        self.add("AveragePool", [self.tensor(node.args["x"])], [node.name],
                 kernel_shape=self.integers(node.args["kernel_sizes"]),
                 strides=self.integers(node.args["strides"]),
                 pads=[top, left, bottom, right],
                 ceil_mode=int(self.flag(node.args["ceil_mode"])),
                 count_include_pad=int(
                     not self.flag(node.args["exclude_padding_from_average"])))

    def op_max_pool(self, node):
        top, bottom, left, right = self.integers(node.args["pad"])
        self.add("MaxPool", [self.tensor(node.args["x"])], [node.name],
                 kernel_shape=self.integers(node.args["kernel_sizes"]),
                 strides=self.integers(node.args["strides"]),
                 pads=[top, left, bottom, right],
                 ceil_mode=int(self.flag(node.args["ceil_mode"])))

    def op_pad(self, node):
        mode = self.text(node.args["mode"])
        if mode not in ("reflect", "constant"):
            raise ValueError("不支持的 pad 模式：" + mode)
        # MIL 是每轴 (before, after) 交替；ONNX 是先所有 before、再所有 after。
        pairs = self.integers(node.args["pad"])
        before = pairs[0::2]
        after = pairs[1::2]
        inputs = [self.tensor(node.args["x"]),
                  self.literal(np.asarray(before + after, dtype=np.int64),
                               node.name + "_pads")]
        if mode == "constant":
            inputs.append(self.literal(
                np.float32(self.number(node.args["constant_val"])), node.name + "_fill"))
        self.add("Pad", inputs, [node.name], mode=mode)

    # ## 批量轴上的 split / concat 原样发出，**不要试图改写它**
    #
    # NNFlow 的时序注意力里有三对 `[576,3,192]` 上沿轴 0 的 split + concat（两条带
    # 对调）。RKNN 2.3.2 在这里算错（见 behavior-baseline §4.6：由 NPU 算子产出的
    # `[N,3,192]` 沿轴 0 排列，N ≥ 144 就错，N ≤ 72 精确），而**包在 reshape 里的改写
    # 一律被编译器折回去**——`[1,576,576]` 的 rank-3 视图与 `[2,288,3,192]` 的 N=2 视图
    # 都试过，板子上的结果与不改写**逐位相同**，算子表里仍然是
    # `Gather (576,192,1,3),(576)`。用 reshape 包起来不算改写。
    #
    # 所以这里不改写。解决那件事的地方是 `split_nnflow.py`：把图切开，那三次排列
    # 交给主机做。

    def op_concat(self, node):
        if self.flag(node.args["interleave"]):
            raise ValueError("交错 concat 没实现")
        values = node.args["values"]
        if not isinstance(values, tuple):
            # 单输入的 concat 就是恒等（图里真的有，见 out_3_cast_fp16）。
            self.identity(node, self.tensor(values))
            return
        self.add("Concat", [self.tensor(v) for v in values], [node.name],
                 axis=int(self.number(node.args["axis"])))

    def op_split(self, node):
        sizes = self.integers(node.args["split_sizes"])
        outputs = [name for name, _ in node.outputs]
        self.add("Split", [self.tensor(node.args["x"]),
                           self.literal(np.asarray(sizes, dtype=np.int64),
                                        node.name + "_sizes")],
                 outputs, axis=int(self.number(node.args["axis"])))

    def op_stack(self, node):
        values = node.args["values"]
        if not isinstance(values, tuple):
            raise ValueError("stack 只有一个输入？")
        axis = int(self.number(node.args["axis"]))
        if axis < 0:
            axis += len(node.shape)
        expanded = []
        for index, reference in enumerate(values):
            shape = list(self.shape_of(reference))
            shape.insert(axis, 1)
            sink = self.temporary(node.name + f"_stack{index}")
            self.reshape(self.tensor(reference), shape, sink)
            expanded.append(sink)
        self.add("Concat", expanded, [node.name], axis=axis)

    def op_expand_dims(self, node):
        self.reshape(self.tensor(node.args["x"]), list(node.shape), node.name)

    def op_reshape(self, node):
        self.reshape(self.tensor(node.args["x"]), list(node.shape), node.name)

    def op_transpose(self, node):
        self.add("Transpose", [self.tensor(node.args["x"])], [node.name],
                 perm=self.integers(node.args["perm"]))

    def op_gather(self, node):
        if int(self.number(node.args["batch_dims"])) != 0:
            raise ValueError("batch_dims 非零的 gather 没实现")
        indices = np.asarray(self.value(node.args["indices"])).astype(np.int64)
        self.add("Gather", [self.tensor(node.args["x"]),
                            self.literal(indices, node.name + "_indices")],
                 [node.name], axis=int(self.number(node.args["axis"])))

    def op_reduce_sum(self, node):
        self.add("ReduceSum", [self.tensor(node.args["x"]),
                               self.literal(np.asarray(self.integers(node.args["axes"]),
                                                       dtype=np.int64),
                                            node.name + "_axes")],
                 [node.name], keepdims=int(self.flag(node.args["keep_dims"])))

    def op_batch_norm(self, node):
        self.add("BatchNormalization",
                 [self.tensor(node.args["x"]), self.tensor(node.args["gamma"]),
                  self.tensor(node.args["beta"]), self.tensor(node.args["mean"]),
                  self.tensor(node.args["variance"])], [node.name],
                 epsilon=self.number(node.args["epsilon"]))

    def op_slice_by_index(self, node):
        """MIL 的三个 mask：begin_mask / end_mask 说"这一轴忽略给的值"，
        squeeze_mask 说"这一轴取一个下标并去掉"。形状全是静态的，所以这里把它们全部
        算成具体的 starts/ends，最后按声明的输出形状 reshape。"""
        shape = list(self.shape_of(node.args["x"]))
        begin = self.integers(node.args["begin"])
        end = self.integers(node.args["end"])
        begin_mask = ([self.flag(node.args["begin_mask"])] if False else
                      [bool(v) for v in np.asarray(
                          self.value(node.args["begin_mask"])).ravel()]
                      ) if "begin_mask" in node.args else [False] * len(shape)
        end_mask = ([bool(v) for v in np.asarray(
            self.value(node.args["end_mask"])).ravel()]
            if "end_mask" in node.args else [False] * len(shape))
        squeeze = ([bool(v) for v in np.asarray(
            self.value(node.args["squeeze_mask"])).ravel()]
            if "squeeze_mask" in node.args else [False] * len(shape))
        if "stride" in node.args and any(
                v != 1 for v in self.integers(node.args["stride"])):
            raise ValueError("非单位步长的 slice_by_index 没实现")
        starts, ends = [], []
        for axis, extent in enumerate(shape):
            if squeeze[axis]:
                index = begin[axis] + extent if begin[axis] < 0 else begin[axis]
                starts.append(index)
                ends.append(index + 1)
                continue
            starts.append(0 if begin_mask[axis] else
                          (begin[axis] + extent if begin[axis] < 0 else begin[axis]))
            ends.append(extent if end_mask[axis] else
                        (end[axis] + extent if end[axis] < 0 else end[axis]))

        source = self.tensor(node.args["x"])
        cut = self.temporary(node.name + "_slice")
        # 只有一个轴真的在切时，**在 rank-3 的视图上切**：
        # `[前面所有轴的积, 这一轴, 后面所有轴的积]`，切中间那一轴。元素顺序逐个不变
        # （前后两块都是整块搬运），而 rank-5 的切片会变成 rank-3 的——那是任何工具链
        # 都走得惯的形状。图里真的有 rank-5 的单轴切片（历史三帧那一维）。
        moving = [axis for axis, extent in enumerate(shape)
                  if not (starts[axis] == 0 and ends[axis] == extent)]
        if len(moving) == 1 and len(shape) > 4:
            axis = moving[0]
            before = int(np.prod(shape[:axis])) if axis > 0 else 1
            after = int(np.prod(shape[axis + 1:])) if axis + 1 < len(shape) else 1
            folded = self.temporary(node.name + "_folded")
            self.reshape(source, [before, shape[axis], after], folded)
            self.values.append(helper.make_tensor_value_info(
                folded, TensorProto.FLOAT, [before, shape[axis], after]))
            self.add("Slice", [folded,
                               self.literal(np.asarray([starts[axis]], dtype=np.int64),
                                            node.name + "_starts"),
                               self.literal(np.asarray([ends[axis]], dtype=np.int64),
                                            node.name + "_ends"),
                               self.literal(np.asarray([1], dtype=np.int64),
                                            node.name + "_axes")], [cut])
            self.values.append(helper.make_tensor_value_info(
                cut, TensorProto.FLOAT,
                [before, ends[axis] - starts[axis], after]))
            self.reshape(cut, list(node.shape), node.name)
            return

        axes = list(range(len(shape)))
        self.add("Slice", [source,
                           self.literal(np.asarray(starts, dtype=np.int64),
                                        node.name + "_starts"),
                           self.literal(np.asarray(ends, dtype=np.int64),
                                        node.name + "_ends"),
                           self.literal(np.asarray(axes, dtype=np.int64),
                                        node.name + "_axes")], [cut])
        self.values.append(helper.make_tensor_value_info(
            cut, TensorProto.FLOAT, [e - s for s, e in zip(starts, ends)]))
        if list(node.shape) == [e - s for s, e in zip(starts, ends)]:
            self.identity(node, cut)
        else:
            self.reshape(cut, list(node.shape), node.name)

    def op_resample(self, node):
        """MIL 的 `resample` 就是 GridSample：归一化到 [−1,1] 的 xy 坐标。"""
        mode = self.text(node.args["coordinates_mode"])
        if mode != "normalized_minus_one_to_one":
            raise ValueError("只实现了归一化坐标的 resample，遇到：" + mode)
        sampling = self.text(node.args["sampling_mode"])
        if sampling != "bilinear":
            raise ValueError("只实现了双线性的 resample，遇到：" + sampling)
        padding = self.text(node.args["padding_mode"])
        if padding != "constant" or self.number(node.args["padding_value"]) != 0.0:
            raise ValueError("只实现了零填充的 resample")
        align = int(self.flag(node.args["align_corners"]))
        inputs = [self.tensor(node.args["x"]),
                  self.tensor(node.args["coordinates"])]
        if self.custom_grid_sample:
            # **两个属性都是整数，不是 ONNX 的 `padding_mode` 字符串。**
            # 运行期取属性的唯一途径是 `rknn_custom_op_get_op_attr`，而它给出的是
            # `rknn_tensor_type` + 定长数组——那里没有字符串这一种。照抄 ONNX 的
            # `padding_mode="zeros"` 的话，板子上取不到它，就只能把填充模式写死在
            # C 里，而写死的那一份在换成 border 的 PostProcesser 上是错的，且不报错。
            # `cstGridSample` 本来就是我们自己域里的算子，属性怎么编码由我们定。
            self.nodes.append(helper.make_node(
                CUSTOM_GRID_SAMPLE_TYPE, inputs, [node.name], name=node.name,
                domain=CUSTOM_DOMAIN, align_corners=align,
                padding=CUSTOM_PADDING_ZEROS))
            return
        self.add("GridSample", inputs, [node.name], mode="bilinear",
                 padding_mode="zeros", align_corners=align)

    def _upsample(self, node, nearest):
        """见抬头第 2 条：写成两次常量矩阵乘，而不是 `Resize`。"""
        source_shape = list(self.shape_of(node.args["x"]))
        if len(source_shape) != 4:
            raise ValueError(f"只实现了四维的上采样，遇到 {source_shape}")
        height_scale = self.number(node.args["scale_factor_height"])
        width_scale = self.number(node.args["scale_factor_width"])
        align = (False if nearest else self.flag(node.args["align_corners"]))
        rows = resample_matrix(source_shape[2], node.shape[2], height_scale,
                               align, nearest)
        columns = resample_matrix(source_shape[3], node.shape[3], width_scale,
                                  align, nearest)
        # (out_h, in_h) × (N,C,in_h,in_w) 先换行，再 (N,C,out_h,in_w) × (in_w, out_w)。
        # MatMul 会把二维操作数在 N/C 上广播，所以这边不用写转置。
        partial = self.temporary(node.name + "_rows")
        self.add("MatMul", [self.literal(rows, node.name + "_rowmat"),
                            self.tensor(node.args["x"])], [partial])
        self.declare(partial, [source_shape[0], source_shape[1], node.shape[2],
                               source_shape[3]])
        self.add("MatMul", [partial,
                            self.literal(np.ascontiguousarray(columns.T),
                                         node.name + "_colmat")], [node.name])

    def op_upsample_bilinear(self, node):
        self._upsample(node, nearest=False)

    def op_upsample_nearest_neighbor(self, node):
        self._upsample(node, nearest=True)

    _OPS = {
        "cast": op_cast, "add": op_elementwise, "sub": op_elementwise,
        "mul": op_elementwise, "real_div": op_elementwise, "relu": op_relu,
        "leaky_relu": op_leaky_relu, "clip": op_clip, "gelu": op_gelu,
        "softmax": op_softmax, "layer_norm": op_layer_norm, "linear": op_linear,
        "matmul": op_matmul, "conv": op_conv, "avg_pool": op_avg_pool,
        "max_pool": op_max_pool, "pad": op_pad, "concat": op_concat,
        "split": op_split, "stack": op_stack, "expand_dims": op_expand_dims,
        "reshape": op_reshape, "transpose": op_transpose, "gather": op_gather,
        "reduce_sum": op_reduce_sum, "batch_norm": op_batch_norm,
        "slice_by_index": op_slice_by_index, "resample": op_resample,
        "upsample_bilinear": op_upsample_bilinear,
        "upsample_nearest_neighbor": op_upsample_nearest_neighbor,
    }

    def convert(self, name):
        for node in self.program.nodes:
            handler = self._OPS.get(node.op)
            if handler is None:
                raise ValueError(f"没实现的算子：{node.op}（{node.name}）")
            handler(self, node)
            for produced, shape in node.outputs:
                # 记成别名的名字在图里不存在，登记 value_info 会让检查器失败。
                if produced not in self.program.outputs and produced not in self.aliases:
                    self.values.append(helper.make_tensor_value_info(
                        produced, TensorProto.FLOAT, list(shape)))
        graph = helper.make_graph(
            self.nodes, name,
            [helper.make_tensor_value_info(entry[0], TensorProto.FLOAT, list(entry[2]))
             for entry in self.program.inputs],
            [helper.make_tensor_value_info(out, TensorProto.FLOAT,
                                           list(self.program.shapes[out]))
             for out in self.program.outputs],
            list(self.initializers.values()), value_info=self.values)
        opsets = [helper.make_opsetid("", OPSET)]
        if self.custom_grid_sample:
            opsets.append(helper.make_opsetid(CUSTOM_DOMAIN, 1))
        model = helper.make_model(graph, producer_name="PanoStitchKit",
                                  opset_imports=opsets)
        model.ir_version = 8
        # 自定义域里的算子检查器不做形状推断，所以 `full_check` 只对标准那一份有意义。
        onnx.checker.check_model(model, full_check=not self.custom_grid_sample)
        return model


def build(package, output, custom_grid_sample=False):
    package = Path(package)
    fingerprints = FINGERPRINTS.get(package.name)
    if fingerprints is None:
        raise ValueError(f"只导出 {' / '.join(FINGERPRINTS)}，不是 {package.name}")
    program = load(package, fingerprints)
    model = Converter(program, custom_grid_sample).convert(
        package.name.replace(".mlmodelc", ""))
    with tempfile.NamedTemporaryFile(prefix=".hp-", suffix=".onnx",
                                    dir=output.parent) as scratch:
        onnx.save(model, scratch.name)
        # 独占创建：不覆盖已经部署的模型。
        with output.open("xb") as destination:
            destination.write(Path(scratch.name).read_bytes())
    counts = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    print(f"exported={output} mil_nodes={len(program.nodes)} "
          f"onnx_nodes={len(model.graph.node)} inputs={len(program.inputs)} "
          f"outputs={len(program.outputs)} resizes={counts.get('Resize', 0)} "
          f"grid_samples={counts.get('GridSample', 0)} "
          f"custom_grid_samples={counts.get(CUSTOM_GRID_SAMPLE_TYPE, 0)} "
          f"native_float=1", flush=True)
    print("  " + " ".join(f"{op}={count}" for op, count in sorted(counts.items())),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="NNBackbone.mlmodelc 或 NNFlow.mlmodelc")
    parser.add_argument("output", type=Path)
    parser.add_argument("--custom-grid-sample", action="store_true",
                        help="把 GridSample 发成自定义算子（板子那一份需要；发了之后 "
                             "onnxruntime 跑不了这张图）")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    build(args.package, args.output, args.custom_grid_sample)
