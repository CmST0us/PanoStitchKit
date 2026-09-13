#!/usr/bin/env python3
"""把 NNFlow 里那次灾难性相消改写掉：`Σ w·v − g` → `Σ w·(v − g)`。

## 为什么需要它

NNFlow 求初始光流的那一步是

    flow[i] = Σ_j softmax(attn)[i,j] · value[j] − grid[i]

其中 `value` 与 `grid` 都是坐标（0..47 那个量级），而 flow 是它们的差（0.2 那个量级）。
**在 fp16 里这是灾难性相消**：两个 ~13 的数相减得到 ~0.19，有效位掉了六七位。板子上量
到的就是这个——相消之前每一个张量都与 float32 参照相关 ≥ 0.99998，相消之后
`flow_1` 掉到 0.95，再经过六次递归精化，最终光流变成 0.987 / 0.973。而 Core ML 自己的
fp16 路（`computeUnits = .all`）对它的 fp32 路是 0.9990 / 0.9987——**所以 0.987 不是这
个模型 fp16 的底线，是可以改的**。

## 改写是精确的

softmax 的每一行和为 1，所以

    Σ_j w[i,j]·v[j] − g[i] = Σ_j w[i,j]·(v[j] − g[i])

右边每一项都是**位移**（小量），没有相消。代价是常量从 `[288,2]` 变成 `[288,288,2]`
（每个出现处 332 KB 的 fp16），以及一个 matmul 变成两次 Mul + 两次 ReduceSum + 一次
Concat。

## 前提是被检查的，不是假设的

只改写**同时**满足这些的地方：`Sub(Reshape(MatMul(Softmax(x, 最后一轴), 常量 v)), 常量 g)`，
且 `v` 与 `g` 的最后一维相同、`g` 的元素数 = 行数 × 最后一维。任何一条不满足就不动那一处
——认错了的后果是一张算别的东西的图，而它不会报错。

## 用法

    python3 scripts/models/stabilize_nnflow.py nnflow.onnx nnflow-stable.onnx
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def shapes_of(graph):
    found = {}
    for collection in (graph.value_info, graph.input, graph.output):
        for entry in collection:
            found[entry.name] = [d.dim_value for d in entry.type.tensor_type.shape.dim]
    return found


def rewrite(source, target):
    model = onnx.load(str(source))
    graph = model.graph
    shapes = shapes_of(graph)
    initializers = {entry.name: entry for entry in graph.initializer}
    producer = {name: node for node in graph.node for name in node.output}
    counter = [0]
    rewritten = []

    def literal(array, base):
        counter[0] += 1
        name = f"{base}_stab{counter[0]}"
        graph.initializer.append(numpy_helper.from_array(
            np.ascontiguousarray(array, np.float32), name))
        return name

    def declare(name, shape):
        graph.value_info.append(helper.make_tensor_value_info(
            name, TensorProto.FLOAT, [int(v) for v in shape]))

    added = []
    for node in list(graph.node):
        if node.op_type != "Sub" or len(node.input) != 2:
            continue
        grid_name = node.input[1]
        if grid_name not in initializers:
            continue
        reshape = producer.get(node.input[0])
        if reshape is None or reshape.op_type != "Reshape":
            continue
        matmul = producer.get(reshape.input[0])
        if matmul is None or matmul.op_type != "MatMul":
            continue
        value_name = matmul.input[1]
        if value_name not in initializers:
            continue
        softmax = producer.get(matmul.input[0])
        if softmax is None or softmax.op_type != "Softmax":
            continue
        axis = next((a.i for a in softmax.attribute if a.name == "axis"), -1)
        weights_shape = shapes.get(softmax.output[0])
        if not weights_shape or len(weights_shape) != 3:
            continue
        if axis not in (-1, len(weights_shape) - 1):
            continue
        value = numpy_helper.to_array(initializers[value_name])
        grid = numpy_helper.to_array(initializers[grid_name])
        rows, columns = weights_shape[1], weights_shape[2]
        components = value.shape[-1]
        if value.size != columns * components:
            continue
        if grid.size != rows * components:
            continue
        value = value.reshape(columns, components).astype(np.float64)
        grid = grid.reshape(rows, components).astype(np.float64)

        # `D[c][i, j] = v[j, c] − g[i, c]`：每一项都是位移，没有相消。
        pieces = []
        for component in range(components):
            difference = (value[None, :, component] -
                          grid[:, component, None]).astype(np.float32)
            constant = literal(difference.reshape(1, rows, columns),
                               node.name + f"_delta{component}")
            product = f"{node.name}_scaled{component}_stab"
            added.append(helper.make_node("Mul", [softmax.output[0], constant],
                                          [product], name=product))
            declare(product, [1, rows, columns])
            reduced = f"{node.name}_sum{component}_stab"
            # ReduceSum 的 axes 是 int64 的输入，所以不走上面那个 float32 的 literal。
            axes_name = f"{node.name}_axes{component}_stab"
            graph.initializer.append(numpy_helper.from_array(
                np.asarray([2], np.int64), axes_name))
            added.append(helper.make_node("ReduceSum", [product, axes_name],
                                          [reduced], name=reduced, keepdims=1))
            declare(reduced, [1, rows, 1])
            pieces.append(reduced)
        joined = f"{node.name}_joined_stab"
        added.append(helper.make_node("Concat", pieces, [joined], name=joined, axis=2))
        declare(joined, [1, rows, components])
        # 原来的 Sub 产出什么形状，就 reshape 成什么形状。
        final_shape = shapes.get(node.output[0])
        if not final_shape:
            continue
        shape_name = f"{node.output[0]}_shape_stab"
        graph.initializer.append(numpy_helper.from_array(
            np.asarray(final_shape, np.int64), shape_name))
        added.append(helper.make_node("Reshape", [joined, shape_name],
                                      [node.output[0]], name=node.output[0] + "_stab"))
        graph.node.remove(node)
        rewritten.append(node.name)

    if not rewritten:
        raise SystemExit("没有找到可以改写的相消，图没有动")
    # 新节点按拓扑序插到 softmax 之后即可——这里统一追加再重排。
    graph.node.extend(added)
    order = {}
    for index, node in enumerate(graph.node):
        for name in node.output:
            order[name] = index
    # **重新收集 initializer 与图输入**：上面新加的常量不在最初那份字典里，漏了它们
    # 就会判成"这个节点的输入还没就绪"，重排于是停住。
    available = {entry.name for entry in graph.initializer}
    available |= {entry.name for entry in graph.input}
    ordered, placed, pending = [], set(), list(graph.node)
    while pending:
        progressed = False
        remaining = []
        for node in pending:
            ready = all(not name or name in placed or name in available
                        for name in node.input)
            if ready:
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
    print(f"改写了 {len(rewritten)} 处相消：{', '.join(rewritten)}")
    print(f"写出 {target}（节点 {len(graph.node)}）")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    arguments = parser.parse_args()
    if arguments.target.exists():
        raise SystemExit("Output already exists")
    rewrite(arguments.source, arguments.target)


if __name__ == "__main__":
    main()
