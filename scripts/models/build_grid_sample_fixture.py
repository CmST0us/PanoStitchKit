#!/usr/bin/env python3
"""`cstGridSample` 的板上夹具：六个最小 .rknn 加各自的 onnxruntime 参照。

## 为什么需要它

`registerGridSampleCustomOp` 那一侧只有插上板子才能验：主机上没有 librknnrt，
而**编译期的工具链对"CPU 上有没有这个 kernel"是沉默的**（D-7 就是这么漏掉的）。
NNFlow 整张图 412 MB、十九个输入，拿它当回归用例太重也测不准——它跑通只说明
"没崩"，说不出坐标序、填充模式、alignCorners 是不是都对。

所以夹具是**只含一个 `cstGridSample` 的图**：六个变体覆盖三种填充 × 两种
alignCorners，每一个都有 onnxruntime 用标准 `GridSample` 算出的参照。属性取错、
xy 接反、fp16 解错，六个里至少有一个会不一样。

## 输入为什么是 1/64 的倍数

产物是 fp16 的（`float_dtype='float16'`），所以输入在进模型时会被舍。夹具里
每一个数都是 1/64 的倍数，在 fp16 里**精确**——这样参照与实测之间唯一的误差源
是输出那一次舍入（~1e-3 相对），而不是"输入本来就不是同一个数"。

坐标里**故意有界外点**：三种填充模式的区别只在那里看得见。

## 用法

    python3 scripts/models/build_grid_sample_fixture.py <输出目录>

需要 x86 的 RKNN-Toolkit2 2.3.2、`onnx<1.16` 与 onnxruntime，与其余模型工具
同一个容器。产物提交进仓库：板子上没有这套工具链。
"""
import argparse
import hashlib
import pathlib
import sys

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from export_highprecision_onnx import (  # noqa: E402
    CUSTOM_DOMAIN, CUSTOM_GRID_SAMPLE_TYPE, CUSTOM_PADDING_BORDER,
    CUSTOM_PADDING_REFLECTION, CUSTOM_PADDING_ZEROS)

BATCH, CHANNELS, HEIGHT, WIDTH = 2, 2, 4, 5
OUT_HEIGHT, OUT_WIDTH = 3, 3

# 0=zeros / 1=border / 2=reflection，与 `GridSamplePadding` 同序。
PADDINGS = (("zeros", "zeros", CUSTOM_PADDING_ZEROS),
            ("border", "border", CUSTOM_PADDING_BORDER),
            ("reflection", "reflection", CUSTOM_PADDING_REFLECTION))


def quantize(values):
    """舍到 1/64 的倍数——见抬头。"""
    return (np.round(np.asarray(values, np.float64) * 64.0) / 64.0).astype(np.float32)


def fixtures():
    rng = np.random.default_rng(11)
    source = quantize(rng.uniform(-1.0, 1.0, (BATCH, CHANNELS, HEIGHT, WIDTH)))
    grid = quantize(rng.uniform(-1.6, 1.6, (BATCH, OUT_HEIGHT, OUT_WIDTH, 2)))
    # 保证每一批都有界外点，且不是只差一点点：随机取样不一定给得到。
    grid[0, 0, 0] = (-1.5, -1.25)
    grid[0, 2, 2] = (1.5, 1.25)
    grid[1, 1, 1] = (1.375, -1.375)
    return source, grid


def value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def graph_nodes(custom, padding_name, padding_code, align):
    if custom:
        return [helper.make_node(
            CUSTOM_GRID_SAMPLE_TYPE, ["source", "grid"], ["sampled"],
            name="sampled", domain=CUSTOM_DOMAIN, align_corners=align,
            padding=padding_code)]
    return [helper.make_node(
        "GridSample", ["source", "grid"], ["sampled"], name="sampled",
        mode="bilinear", padding_mode=padding_name, align_corners=align)]


def build_model(custom, padding_name, padding_code, align):
    graph = helper.make_graph(
        graph_nodes(custom, padding_name, padding_code, align), "grid_sample",
        [value("source", [BATCH, CHANNELS, HEIGHT, WIDTH]),
         value("grid", [BATCH, OUT_HEIGHT, OUT_WIDTH, 2])],
        [value("sampled", [BATCH, CHANNELS, OUT_HEIGHT, OUT_WIDTH])])
    opsets = [helper.make_opsetid("", 17)]
    if custom:
        opsets.append(helper.make_opsetid(CUSTOM_DOMAIN, 1))
    model = helper.make_model(graph, producer_name="PanoStitchKit",
                              opset_imports=opsets)
    model.ir_version = 8
    if not custom:
        onnx.checker.check_model(model, full_check=True)
    return model


class CustomGridSample:
    """编译期声明。**只有形状推断是必须正确的**——`compute` 在这里只被模拟器用到，
    板子上跑的是 `grid_sample_custom_op.cpp` 那一份。返回值必须是**列表**：
    厂商的例子是 `return [tmp_1, tmp_2]`，返回裸数组时工具链会去取它的第一片。"""

    op_type = CUSTOM_GRID_SAMPLE_TYPE

    def shape_infer(self, node, in_shapes, in_dtypes):
        source, grid = in_shapes[0], in_shapes[1]
        return [[source[0], source[1], grid[1], grid[2]]], [in_dtypes[0]]

    def compute(self, node, inputs):
        return [np.zeros((inputs[0].shape[0], inputs[0].shape[1],
                          inputs[1].shape[1], inputs[1].shape[2]),
                         dtype=inputs[0].dtype)]


def reference(model, source, grid):
    session = onnxruntime.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, {"source": source, "grid": grid})[0]


def convert(path, output):
    from rknn.api import RKNN
    rknn = RKNN(verbose=False)
    try:
        for step, call in (("config", lambda: rknn.config(
                target_platform="rk3588", float_dtype="float16")),
                          ("reg_custom_op",
                           lambda: rknn.reg_custom_op(CustomGridSample())),
                          ("load_onnx", lambda: rknn.load_onnx(model=str(path))),
                          ("build", lambda: rknn.build(do_quantization=False)),
                          ("export", lambda: rknn.export_rknn(str(output)))):
            if (code := call()) != 0:
                raise SystemExit(f"{step} 失败：{code}")
    finally:
        rknn.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=pathlib.Path)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    source, grid = fixtures()
    (arguments.output / "source.f32").write_bytes(source.tobytes())
    (arguments.output / "grid.f32").write_bytes(grid.tobytes())

    names = []
    for padding_name, onnx_padding, padding_code in PADDINGS:
        for align in (0, 1):
            name = f"{padding_name}-{'align' if align else 'half'}"
            oracle = build_model(False, onnx_padding, padding_code, align)
            expected = reference(oracle, source, grid)
            (arguments.output / f"{name}.reference.f32").write_bytes(
                expected.astype(np.float32).tobytes())
            custom = build_model(True, onnx_padding, padding_code, align)
            onnx_path = arguments.output / f"{name}.onnx"
            onnx.save(custom, onnx_path)
            convert(onnx_path, arguments.output / f"{name}.rknn")
            onnx_path.unlink()
            names.append(name)
            print(f"{name}: 参照范围 [{expected.min():.6f}, {expected.max():.6f}]")

    digests = []
    for path in sorted(arguments.output.iterdir()):
        if path.suffix in (".rknn", ".f32"):
            digests.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  "
                           f"{path.name}")
    (arguments.output / "SHA256SUMS").write_text("\n".join(digests) + "\n")
    print(f"变体={len(names)} 形状={BATCH}x{CHANNELS}x{HEIGHT}x{WIDTH} "
          f"→ {BATCH}x{CHANNELS}x{OUT_HEIGHT}x{OUT_WIDTH}")


if __name__ == "__main__":
    main()
