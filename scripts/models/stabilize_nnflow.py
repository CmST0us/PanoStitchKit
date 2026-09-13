#!/usr/bin/env python3
"""K 维切开 + 树形求和，压那个注意力点积的 fp16 累加误差。

## 先说结论：**它在板子上没有效果，不要指望它**

这个脚本是可选的，**不在推荐流水线里**。留着它是为了别再试一遍：改写本身是精确的
（float32 上只差 8.5e-5），编译器也没有把它融回去（`exMatMul:var_728_cast_fp16#1` 从算子
表里消失了），但整条链的相关从 0.985984 / 0.972530 只动到 0.986637 / 0.973455 ——
第四位小数。

原因在下面第二节：那个点积的误差**不是累加主导的，是输入主导的**。

## 为什么是这一处

NNFlow 求初始光流的那一步是

    flow[i] = Σ_j softmax(<a_i, b_j>/√K)[j] · coord[j] − coord[i]

板子上量到的残差，逐张量追下来就落在这里：那个 `[288,128]×[128,288]` 的点积在 fp16 上
**顺序累加**，128 项累下来的误差是 √128·ulp（实测 logits 最大差 0.63，与模拟的 0.848
同量级），softmax 把它变成权重上 0.0165 的误差，再乘坐标的臂长（±47）就是 **0.4 px 的
光流误差**——而这个光流是用来采样相关体的，相关体沿采样方向变化很快，于是值上的差被放大
成几倍均值，再经六次递归精化累积。链末端因此只有 0.986 / 0.973，而 Core ML 自己的 fp16
路是 0.9990 / 0.9987。

用 numpy 逐条模拟过（`|a·b|` 取真实特征）：

| 累加方式 | logits 最大差 | 光流代理最大差 |
| --- | --- | --- |
| fp16 顺序（现状） | 0.8484 | 0.3869 px |
| fp32 累加 | 0.0001 | 0.0001 px |
| K 切 4 组 + 树形 fp16 求和 | 0.3397 | **0.1484 px** |
| K 切 16 组 | 0.1890 | 0.1432 px |

fp32 累加拿不到：`float_dtype` 只有 float16 / bfloat16 / tfloat32（后者让工具链直接崩），
而 `op_target` 只接受 Softmax 这类算子，MatMul 被融成 `exMatMul` 之后不在它的键空间里。
所以走切分：**同样的乘加次数**，只是把一条 128 项的链换成四条 32 项的链再树形相加。

## 为什么没用：误差是输入带进来的，不是累加出来的

后来用 numpy 判定了一次：**输入只舍到 fp16、注意力全用 float64 算，光流代理的最大差只有
0.026 px**；而板子上是 0.4 px，对应输入约 0.2% 的相对噪声——比 fp16 的表示误差大 5–10 倍。
往上追，segment-0 的输出 `x_9_cast_fp16` 在个别元素上已经差 4.5%（相关仍是 0.999990）。

也就是说误差**分布在整张图上**，从最前面的注意力块就开始了，没有单个算子可以修。压累加
自然压不动它。

## 只改这一处，而前提是被检查的

**不动那几个已经精确的注意力**（时序/交叉注意力被 RKNN 融成 `exSDPAttention`，板子上量到
0.99999——切开它既没必要又会破掉那个融合）。判据是"这个 softmax 的输出乘的是一个最后一维
很小的常量"，也就是上面那个坐标臂长：只有它会把权重误差放大成几十倍。

任何一条前提不满足就不动那一处：认错了的后果是一张算别的东西的图，而它不会报错。

## 用法

    python3 scripts/models/stabilize_nnflow.py nnflow.onnx nnflow-stable.onnx [--groups 4]
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# 4 组是模拟里性价比的拐点（0.1484 px，切到 16 组只到 0.1432）。
DEFAULT_GROUPS = 4
# 臂长常量的最后一维上限：坐标是 2 维的。再大就不是这个模式。
LEVER_LIMIT = 4


def shapes_of(graph):
    found = {}
    for collection in (graph.value_info, graph.input, graph.output):
        for entry in collection:
            found[entry.name] = [d.dim_value for d in entry.type.tensor_type.shape.dim]
    # **initializer 也要进来**：臂长常量的形状就在这里，只查 value_info 的话
    # 那条前提永远判成假，而"没找到"看起来像"图里没有这个模式"。
    for entry in graph.initializer:
        found[entry.name] = list(entry.dims)
    return found


def rewrite(source, target, groups=DEFAULT_GROUPS):
    model = onnx.load(str(source))
    graph = model.graph
    shapes = shapes_of(graph)
    initializers = {entry.name for entry in graph.initializer}
    producer = {name: node for node in graph.node for name in node.output}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            if name:
                consumers.setdefault(name, []).append(node)

    def amplified(logits):
        """这个 logits 的 softmax 是不是乘在一个"臂长"常量上。

        从 logits 往下走：可以经过若干个逐元素的缩放（图里有一次 `Mul` 乘 1/√K），
        然后必须是 `Softmax`，它的输出必须被一个 `MatMul` 消费，而那个 MatMul 的
        第二个操作数是**常量**且最后一维 ≤ 4。
        """
        name = logits
        for _ in range(4):
            following = consumers.get(name, [])
            if len(following) != 1:
                return False
            node = following[0]
            if node.op_type in ("Mul", "Div", "Add", "Sub"):
                name = node.output[0]
                continue
            if node.op_type != "Softmax":
                return False
            after = consumers.get(node.output[0], [])
            if len(after) != 1 or after[0].op_type != "MatMul":
                return False
            weight = after[0].input[1]
            shape = shapes.get(weight)
            return (weight in initializers and shape is not None and
                    1 <= shape[-1] <= LEVER_LIMIT)
        return False

    counter = [0]
    rewritten = []
    added = []

    def constant(array, base):
        counter[0] += 1
        name = f"{base}_stab{counter[0]}"
        graph.initializer.append(numpy_helper.from_array(
            np.ascontiguousarray(array), name))
        return name

    def declare(name, shape):
        graph.value_info.append(helper.make_tensor_value_info(
            name, TensorProto.FLOAT, [int(v) for v in shape]))

    for node in list(graph.node):
        if node.op_type != "MatMul":
            continue
        left, right = node.input[0], node.input[1]
        if left in initializers or right in initializers:
            continue
        left_shape, right_shape = shapes.get(left), shapes.get(right)
        out_shape = shapes.get(node.output[0])
        if not left_shape or not right_shape or not out_shape:
            continue
        if len(left_shape) != 3 or len(right_shape) != 3:
            continue
        contraction = left_shape[2]
        if contraction != right_shape[1] or contraction % groups != 0:
            continue
        if not amplified(node.output[0]):
            continue
        size = contraction // groups
        partials = []
        for index in range(groups):
            begin = constant(np.asarray([index * size], np.int64),
                             node.name + f"_lo{index}")
            end = constant(np.asarray([(index + 1) * size], np.int64),
                           node.name + f"_hi{index}")
            left_axis = constant(np.asarray([2], np.int64), node.name + f"_la{index}")
            right_axis = constant(np.asarray([1], np.int64), node.name + f"_ra{index}")
            left_slice = f"{node.name}_l{index}_stab"
            right_slice = f"{node.name}_r{index}_stab"
            added.append(helper.make_node("Slice", [left, begin, end, left_axis],
                                          [left_slice], name=left_slice))
            declare(left_slice, [left_shape[0], left_shape[1], size])
            added.append(helper.make_node("Slice", [right, begin, end, right_axis],
                                          [right_slice], name=right_slice))
            declare(right_slice, [right_shape[0], size, right_shape[2]])
            partial = f"{node.name}_p{index}_stab"
            added.append(helper.make_node("MatMul", [left_slice, right_slice],
                                          [partial], name=partial))
            declare(partial, out_shape)
            partials.append(partial)
        level = 0
        while len(partials) > 1:
            merged = []
            for index in range(0, len(partials), 2):
                if index + 1 == len(partials):
                    merged.append(partials[index])
                    continue
                total = f"{node.name}_s{level}_{index}_stab"
                added.append(helper.make_node(
                    "Add", [partials[index], partials[index + 1]], [total],
                    name=total))
                declare(total, out_shape)
                merged.append(total)
            partials = merged
            level += 1
        # 最后一步直接产出原来那个名字，下游不用改。
        final = partials[0]
        for entry in added:
            if entry.output[0] == final:
                entry.output[0] = node.output[0]
                entry.name = node.output[0] + "_stab"
                break
        graph.value_info.extend(
            [helper.make_tensor_value_info(node.output[0], TensorProto.FLOAT,
                                           [int(v) for v in out_shape])]
            if node.output[0] not in shapes else [])
        graph.node.remove(node)
        rewritten.append(node.name)

    if not rewritten:
        raise SystemExit("没有找到需要压累加误差的注意力点积，图没有动")
    graph.node.extend(added)
    available = {entry.name for entry in graph.initializer}
    available |= {entry.name for entry in graph.input}
    ordered, placed, pending = [], set(), list(graph.node)
    while pending:
        progressed, remaining = False, []
        for node in pending:
            if all(not name or name in placed or name in available
                   for name in node.input):
                ordered.append(node)
                placed.update(node.output)
                progressed = True
            else:
                remaining.append(node)
        if not progressed:
            raise SystemExit("重排不动了——改写引入了环")
        pending = remaining
    del graph.node[:]
    graph.node.extend(ordered)
    onnx.save(model, str(target))
    print(f"切开了 {len(rewritten)} 个注意力点积（每个 {groups} 组）："
          f"{', '.join(rewritten)}")
    print(f"写出 {target}（节点 {len(graph.node)}）")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--groups", type=int, default=DEFAULT_GROUPS,
                        help="K 维切几组（模拟里 4 是拐点）")
    arguments = parser.parse_args()
    if arguments.target.exists():
        raise SystemExit("Output already exists")
    rewrite(arguments.source, arguments.target, arguments.groups)


if __name__ == "__main__":
    main()
