#!/usr/bin/env python3
"""把切开的 NNFlow 串起来跑一遍，与整图比。

先在 onnxruntime 上验：**切分逻辑对不对**与**RKNN 算得对不对**是两件事，混在一起查
会分不清。这一步只回答前者——各段加主机排列串起来，是否与整图逐位相同。

    python3 scripts/models/verify_split.py nnflow.onnx 切分目录/ 夹具目录/

夹具目录里每个图输入一个 `<名字>.f32`（float32，按 ONNX 声明的形状）。

## 门槛为什么不是"逐位"

两个来源，都不是切分的错：

* 切开之后 onnxruntime 对各段的融合与整图不同，归约的求和顺序会变，float32 上留 ~1e-6。
* **主机那一段是 float64 算的**（注意力），而参照整图是 float32 —— 差出来的 ~2e-4 里有一部分
  是**参照自己的**舍入，方向上主机那份更准。

所以门槛是 1e-3。切分真出错的方式（少一段、排列的块错位、注意力接错输入）会把结果动到
0.1 以上。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime

TOLERANCE = 1e-3


def session(path):
    return onnxruntime.InferenceSession(str(path),
                                        providers=["CPUExecutionProvider"])


def declared(model):
    return {entry.name: [d.dim_value for d in entry.type.tensor_type.shape.dim]
            for entry in model.graph.input}


def host_attention(rule, directory, left, right):
    """主机上按 float64 算那个对应场注意力。

    与 `RknnTensorChain` 那一份是同一条规则：`z[i,j] = Σ_c X[c,i]·Y[c,j] · scale`，
    对 j 做 softmax，`out[i] = Σ_j w[i,j]·value[j] − grid[i]`。留在 NPU 上时 fp16 给出
    0.4046 px 的误差，这里是 0.0144 px。
    """
    rows, channels = rule["rows"], rule["channels"]
    components = rule["components"]
    X = np.asarray(left, np.float64).reshape(channels, rows)
    Y = np.asarray(right, np.float64).reshape(channels, rows)
    value = np.fromfile(directory / rule["value"], np.float32).reshape(rows, components)
    grid = np.fromfile(directory / rule["grid"], np.float32).reshape(rows, components)
    z = (X.T @ Y) * rule["scale"]
    z -= z.max(1, keepdims=True)
    w = np.exp(z)
    w /= w.sum(1, keepdims=True)
    out = w @ value.astype(np.float64) - grid.astype(np.float64)
    return np.ascontiguousarray(out, np.float32).ravel()


def run_chain(directory, manifest, feeds):
    """按顺序跑各段，段间按 manifest 做主机排列与主机注意力。返回所有产出的张量。"""
    available = dict(feeds)
    permutations = {entry["source"]: entry for entry in manifest["permutations"]}
    attentions = manifest.get("attentions", [])
    for segment in manifest["segments"]:
        runner = session(directory / segment["file"])
        inputs = {}
        for entry in segment["inputs"]:
            name = entry["name"]
            if name not in available:
                raise SystemExit(f"{segment['file']} 少一个输入：{name}")
            # 按这一段声明的形状喂。主机算出来的张量是扁的（C++ 那一侧只按元素数
            # 核对），而 onnxruntime 要求秩相符。
            inputs[name] = np.ascontiguousarray(
                available[name], np.float32).reshape(entry["shape"])
        produced = runner.run(None, inputs)
        for meta, value in zip(runner.get_outputs(), produced):
            available[meta.name] = np.asarray(value, np.float32)
            rule = permutations.get(meta.name)
            if rule is not None:
                order = np.asarray(rule["order"], np.int64)
                available[rule["result"]] = np.ascontiguousarray(
                    available[meta.name][order], np.float32)
        # 两路输入都到齐的注意力就地算掉。
        for rule in attentions:
            if rule["result"] in available:
                continue
            if rule["left"] in available and rule["right"] in available:
                available[rule["result"]] = host_attention(
                    rule, directory, available[rule["left"]],
                    available[rule["right"]])
    return available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="没切的整图")
    parser.add_argument("directory", type=Path, help="split_nnflow.py 的产出目录")
    parser.add_argument("fixture", type=Path)
    arguments = parser.parse_args()

    whole = onnx.load(str(arguments.source))
    feeds = {name: np.fromfile(arguments.fixture / f"{name}.f32",
                               np.float32).reshape(shape)
             for name, shape in declared(whole).items()}
    manifest = json.loads((arguments.directory / "manifest.json").read_text())

    reference = session(arguments.source)
    expected = dict(zip([m.name for m in reference.get_outputs()],
                        reference.run(None, feeds)))
    available = run_chain(arguments.directory, manifest, feeds)

    ok = True
    for name, want in expected.items():
        if name not in available:
            print(f"{name}: 串起来之后没有产出")
            ok = False
            continue
        got = available[name]
        difference = float(np.abs(np.asarray(want, np.float64) -
                                  got.astype(np.float64)).max())
        print(f"{name}: 最大差 {difference:.3e} 峰值 {np.abs(got).max():.6f}")
        ok &= difference <= TOLERANCE
    print(f"\n切分等价（{TOLERANCE:g} 内）" if ok else "\n切分改变了结果")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
