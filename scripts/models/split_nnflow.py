#!/usr/bin/env python3
"""把 NNFlow 切成若干子模型，批量轴上的排列交给主机做。

## 为什么必须切

RKNN 2.3.2 在 RK3588 上算错一件事：对**由 NPU 算子产出**的 `[N, 3, 192]` fp16 张量
沿轴 0 做排列（`Gather`，或等价的 `Split`+`Concat`——编译器自己会把后者折成前者），
`N ≥ 144` 时结果是错的，`N ≤ 72` 精确，而把同一次排列挪到**图的输入**上则任意 N 都
精确。`build()` 与 `rknn_run()` 都返回 0，没有任何诊断。完整的定位与那张五节点的最小
复现见 [behavior-baseline §4.6](../../docs/validation/behavior-baseline.md)。

NNFlow 的时序注意力里有**四处**这样的排列（`[576,3,192]`，把前后两半对调，两条带
互换），所以整张图编成一个 .rknn 必然算错。包在 reshape 里的改写一律被编译器折回去
（`[1,576,576]` 的 rank-3 视图与 `[2,288,3,192]` 的 N=2 视图都试过，板子上与不改写
**逐位相同**）——**用 reshape 包起来不算改写**。

于是把图在那四处切开：排列的源成为上一段的输出，排列的结果成为下一段的输入，中间那一次
排列在主机上做（一次 memcpy）。每个切口过一个 `[576,3,192]` 的 fp16 张量 = 648 KB。

## 判据

切出来的段**逐段都要验**，而不是只验最后的 flow：`verify_split.py`（同目录）把各段
在 onnxruntime 上串起来跑，与整图的输出比；板子上的判据是
`provider.rockchip.rknn_tensor_session` 与 `sdk.nnflow_split_parity`。

## 用法

    python3 scripts/models/split_nnflow.py nnflow.onnx 输出目录/

产出 `segment-0.onnx` … `segment-N.onnx` 与 `manifest.json`。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx.utils import extract_model

# 实测的判据：≤72 精确，≥144 开始错。默认按 144 切，低于它的排列不动
# （整图里批量 6 的那四处实测正确）。
DEFAULT_BATCH_LIMIT = 144


def tensor_shapes(graph):
    shapes = {}
    for collection in (graph.value_info, graph.input, graph.output):
        for entry in collection:
            shapes[entry.name] = [d.dim_value
                                  for d in entry.type.tensor_type.shape.dim]
    return shapes


def find_permutations(graph, shapes, limit):
    """找出"沿轴 0 的 Split 之后接一个换了顺序的 Concat"这种排列。

    只认这一种形式：一个 `Split(axis=0)` 的**全部**输出被同一个 `Concat(axis=0)`
    重新拼起来。别的形式（部分拼、跨源拼）这里如实不认，而不是猜——认错了会把一段
    正确的图切坏。
    """
    producer = {name: (index, node)
                for index, node in enumerate(graph.node) for name in node.output}
    found = []
    for index, node in enumerate(graph.node):
        if node.op_type != "Concat":
            continue
        axis = next((a.i for a in node.attribute if a.name == "axis"), None)
        if axis != 0:
            continue
        sources = [producer.get(name) for name in node.input]
        if any(entry is None or entry[1].op_type != "Split" for entry in sources):
            continue
        if len({entry[0] for entry in sources}) != 1:
            continue
        split_index, split = sources[0]
        if next((a.i for a in split.attribute if a.name == "axis"), None) != 0:
            continue
        if set(node.input) != set(split.output):
            continue
        source = split.input[0]
        shape = shapes.get(source)
        if not shape or shape[0] < limit:
            continue
        offsets, at = {}, 0
        for name in split.output:
            size = shapes[name][0]
            offsets[name] = (at, size)
            at += size
        if at != shape[0]:
            continue
        order = []
        for name in node.input:
            start, size = offsets[name]
            order += list(range(start, start + size))
        found.append({
            "source": source,
            "result": node.output[0],
            "order": order,
            "shape": shape,
            "produced_at": producer[source][0],
            "nodes": [split_index, index],
        })
    found.sort(key=lambda entry: entry["produced_at"])
    return found


def segment_nodes(graph, permutations):
    """按拓扑序把节点分段。排列本身不属于任何一段——它在主机上做。"""
    removed = {index for entry in permutations for index in entry["nodes"]}
    cuts = [entry["produced_at"] for entry in permutations]
    segments, start = [], 0
    for cut in cuts:
        segments.append({index for index in range(start, cut + 1)
                         if index not in removed})
        start = cut + 1
    segments.append({index for index in range(start, len(graph.node))
                     if index not in removed})
    return segments


def keep_high_rank_inside(graph, segments, shapes, initializers, graph_inputs,
                          produced_by_host):
    """**不让秩 ≥ 5 的张量跨段。**

    这是量出来的：切在 `x_31_cast_fp16`（`[2,1,192,6,48]`）上之后，消费它的那一段把它
    reshape 成 `[2,192,6,48]`，结果**前 64 个通道对、后面全错**；同一位置 rank-4 的那条
    （`x_35` → `var_696`）精确 1.000000。运行时对秩 5 的图输入报的 dims 与 size 与我们
    喂进去的排布不是一回事，而 `rknn_inputs_set` 与 `rknn_run` 都返回 0。

    这些秩 5 的张量在图里本来就是两个 rank-4 张量之间的一次 reshape 绕行，所以**把产出
    它的节点复制进消费它的那一段**就行——代价是几个 reshape 算两遍。复制而不是搬走：
    同一个张量可能被多段消费。
    """
    def rank(name):
        return len(shapes.get(name, []))

    producer = {name: index
                for index, node in enumerate(graph.node) for name in node.output}
    changed = True
    rounds = 0
    while changed:
        changed = False
        rounds += 1
        if rounds > 64:
            raise SystemExit("秩 5 的张量绕不出来了——这张图不是 reshape 绕行那种情形")
        for members in segments:
            inside = {name for index in members
                      for name in graph.node[index].output}
            for index in sorted(members):
                for name in graph.node[index].input:
                    if (not name or name in initializers or name in graph_inputs
                            or name in produced_by_host or name in inside):
                        continue
                    # **秩未知的也不许跨段**：没有声明形状的输入同样让工具链崩在
                    # fold_constant 上。导出器那一侧已经补了 `declare`，这里是兜底。
                    if 1 <= rank(name) <= 4:
                        continue
                    source = producer.get(name)
                    if source is None:
                        raise SystemExit(f"秩 5 的 {name} 没有产出者")
                    if source not in members:
                        members.add(source)
                        changed = True
        # 复制进来的节点可能又引入新的秩 5 跨段，所以循环到稳定。
    return segments


def boundary(graph, indices, initializers, graph_inputs, graph_outputs,
             needed_outside):
    """一段的输入与输出：跨进来的张量与跨出去的张量。"""
    inside = {name for index in sorted(indices)
              for name in graph.node[index].output}
    consumed = [name for index in sorted(indices)
                for name in graph.node[index].input if name]
    inputs, seen = [], set()
    for name in consumed:
        if name in inside or name in initializers or name in seen:
            continue
        seen.add(name)
        inputs.append(name)
    outputs = [name for name in sorted(inside)
               if name in graph_outputs or name in needed_outside]
    return inputs, outputs


def split(source, target, limit=DEFAULT_BATCH_LIMIT):
    model = onnx.load(str(source))
    graph = model.graph
    shapes = tensor_shapes(graph)
    permutations = find_permutations(graph, shapes, limit)
    if not permutations:
        raise SystemExit("这张图里没有需要交给主机的批量轴排列，不用切")
    segments = segment_nodes(graph, permutations)
    initializers = {entry.name for entry in graph.initializer}
    graph_inputs = {entry.name for entry in graph.input}
    graph_outputs = {entry.name for entry in graph.output}
    # 排列的结果由主机产生，记成"外部提供"。
    produced_by_host = {entry["result"] for entry in permutations}
    segments = keep_high_rank_inside(graph, segments, shapes, initializers,
                                     graph_inputs, produced_by_host)

    # 每段产出的张量集合。复制过之后同一个张量可能在多段里产出，所以按段算。
    produced = [{name for index in members for name in graph.node[index].output}
                for members in segments]
    needed = {number: set() for number in range(len(segments))}
    for number, members in enumerate(segments):
        for index in sorted(members):
            for name in graph.node[index].input:
                if (not name or name in initializers or name in graph_inputs
                        or name in produced_by_host or name in produced[number]):
                    continue
                # 谁最早产出它，就由那一段输出。
                for home in range(number):
                    if name in produced[home]:
                        needed[home].add(name)
                        break
    for entry in permutations:
        for home, names in enumerate(produced):
            if entry["source"] in names:
                needed[home].add(entry["source"])
                break

    # 整图里每个张量的 value_info，给下面补回各段用。
    known = {}
    for collection in (graph.value_info, graph.input, graph.output):
        for entry in collection:
            known[entry.name] = entry

    target.mkdir(parents=True, exist_ok=True)
    manifest = {"segments": [], "permutations": []}
    for number, members in enumerate(segments):
        inputs, outputs = boundary(graph, members, initializers, graph_inputs,
                                   graph_outputs, needed[number])
        path = target / f"segment-{number}.onnx"
        extract_model(str(source), str(path), inputs, outputs)
        piece = onnx.load(str(path))
        # **把自定义域的 opset import 补回去。** `extract_model` 只带标准域，于是含
        # `cstGridSample` 的那几段会在 load_onnx 时报
        # `No opset import for domain 'rknn.custom'`——切分把一张能编的图切成了不能编的。
        present = {entry.domain for entry in piece.opset_import}
        used = {node.domain for node in piece.graph.node if node.domain}
        for entry in model.opset_import:
            if entry.domain in used and entry.domain not in present:
                piece.opset_import.append(entry)
        # **把 value_info 补回来。** `extract_model` 只保留它自己算得出来的那些，而
        # 少了形状的中间张量会让工具链崩在 `graph_optimizer.fold_constant.check_inputs`
        # （`TypeError: argument of type 'NoneType' is not iterable`）——切分于是把一张
        # 能编的图切成了编不过的。
        declared = {entry.name for entry in piece.graph.value_info}
        declared |= {entry.name for entry in piece.graph.input}
        declared |= {entry.name for entry in piece.graph.output}
        mentioned = {name for node in piece.graph.node
                     for name in list(node.input) + list(node.output) if name}
        for name in sorted(mentioned - declared):
            entry = known.get(name)
            if entry is not None:
                piece.graph.value_info.append(entry)
        onnx.save(piece, str(path))
        manifest["segments"].append({
            "file": path.name,
            "nodes": len(piece.graph.node),
            "inputs": [{"name": name, "shape": shapes.get(name)} for name in inputs],
            "outputs": [{"name": name, "shape": shapes.get(name)} for name in outputs],
        })
        print(f"segment-{number}: 节点 {len(piece.graph.node):4d} "
              f"入 {len(inputs):2d} 出 {len(outputs):2d}", flush=True)
    for entry in permutations:
        manifest["permutations"].append({
            "source": entry["source"], "result": entry["result"],
            "shape": entry["shape"], "order": entry["order"]})
        print(f"主机排列：{entry['source']} -> {entry['result']} {entry['shape']}",
              flush=True)
    # 面向行的清单，给 C++ 那一侧（`RknnTensorChain`）。排列写成"块"：
    # split+concat 产生的排列一定是若干整块的重排，写成块之后清单是可读的，
    # 而一个 576 项的下标数组不是。
    lines = ["# NNFlow 切开之后的链。由 scripts/models/split_nnflow.py 生成。",
             "# 批量轴上的排列交给主机做，理由见 docs/validation/behavior-baseline.md §4.6。"]
    for number in range(len(segments)):
        lines.append(f"segment segment-{number}.rknn")
    for entry in permutations:
        order = entry["order"]
        stride = int(np.prod(entry["shape"][1:])) if len(entry["shape"]) > 1 else 1
        blocks, start, count = [], order[0], 1
        for previous, current in zip(order, order[1:]):
            if current == previous + 1:
                count += 1
            else:
                blocks.append((start, count))
                start, count = current, 1
        blocks.append((start, count))
        parts = " ".join(f"{s} {c}" for s, c in blocks)
        lines.append(f"permute {entry['source']} {entry['result']} "
                     f"{entry['shape'][0]} {stride} {parts}")
    (target / "chain.txt").write_text("\n".join(lines) + "\n")

    total = sum(len(members) for members in segments)
    manifest["node_count"] = {"original": len(graph.node), "kept": total,
                              "moved_to_host": len(graph.node) - total}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"原图 {len(graph.node)} 个节点，各段加起来 {total} 个"
          f"（秩 5 的绕行被复制进消费段，所以可能多于原图），"
          f"{len(permutations)} 次排列交给主机", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--batch-limit", type=int, default=DEFAULT_BATCH_LIMIT,
                        help="批量达到这个数的轴 0 排列才交给主机（实测 ≤72 精确）")
    arguments = parser.parse_args()
    split(arguments.source, arguments.target, arguments.batch_limit)


if __name__ == "__main__":
    main()
