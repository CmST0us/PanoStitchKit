#!/usr/bin/env python3
"""把切开的 NNFlow 串起来跑一遍，与整图比。

先在 onnxruntime 上验：**切分逻辑对不对**与**RKNN 算得对不对**是两件事，混在一起查
会分不清。这一步只回答前者——各段加主机排列串起来，是否与整图逐位相同。

    python3 scripts/models/verify_split.py nnflow.onnx 切分目录/ 夹具目录/

夹具目录里每个图输入一个 `<名字>.f32`（float32，按 ONNX 声明的形状）。

## 门槛为什么不是"逐位"

切开之后 onnxruntime 对各段的融合与整图不同，归约的求和顺序会变，于是 float32 上留一个
~1e-6 的差。要求恰好 0 会把一个正确的切分判成错的。1e-5 是 float32 在这些量级上的噪声
量级，而切分真出错的方式（少一段、排列的块错位）会把结果动到 0.1 以上。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime

TOLERANCE = 1e-5


def session(path):
    return onnxruntime.InferenceSession(str(path),
                                        providers=["CPUExecutionProvider"])


def declared(model):
    return {entry.name: [d.dim_value for d in entry.type.tensor_type.shape.dim]
            for entry in model.graph.input}


def run_chain(directory, manifest, feeds):
    """按顺序跑各段，段间按 manifest 做主机排列。返回所有产出的张量。"""
    available = dict(feeds)
    permutations = {entry["source"]: entry for entry in manifest["permutations"]}
    for segment in manifest["segments"]:
        runner = session(directory / segment["file"])
        inputs = {}
        for entry in segment["inputs"]:
            name = entry["name"]
            if name not in available:
                raise SystemExit(f"{segment['file']} 少一个输入：{name}")
            inputs[name] = available[name]
        produced = runner.run(None, inputs)
        for meta, value in zip(runner.get_outputs(), produced):
            available[meta.name] = np.asarray(value, np.float32)
            rule = permutations.get(meta.name)
            if rule is not None:
                order = np.asarray(rule["order"], np.int64)
                available[rule["result"]] = np.ascontiguousarray(
                    available[meta.name][order], np.float32)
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
