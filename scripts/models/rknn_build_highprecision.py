"""把 HighPrecision 的 ONNX 编成 RK3588 的 .rknn（NNBackbone / NNFlow）。

## 它为什么与 `rknn_build_ordinary.py` 分开

两件事只有这条链需要：

1. **注册自定义算子。** NNFlow 里十个 `resample` 被导出成 `rknn.custom` 域里的
   `cstGridSample`（librknnrt 2.3.2 没有 `GridSample` 的 CPU kernel，见
   behavior-baseline §4.6）。编译期必须 `reg_custom_op` 声明它，否则形状推断没有
   依据；运行期由 `platforms/providers/rockchip-rknn` 挂上真实现。
2. **`compute` 必须返回列表。** 厂商的例子是 `return [tmp_1, tmp_2]`。返回裸 ndarray
   时工具链去取它的第一片，症状是一个形状上报 `Invalid rank for input: sampled
   Got: 3 Expected: 4`、另一个形状上是 graph_optimizer 里的 `IndexError`——两条都
   指不到真正的原因。**这一条花了很久，所以写在这里。**

## 两道守卫，都是"编译器说了然后返回成功"

`unplaced_ops`（D-7）与 `register_task_overflow`（NNFlow）都从
`rknn_build_ordinary` 里复用——同一个缺陷形状不该有两份判据。

## 用法

    python3 scripts/models/export_highprecision_onnx.py <NNFlow.mlmodelc> \
        nnflow.onnx --custom-grid-sample
    python3 scripts/models/rknn_build_highprecision.py nnflow.onnx nnflow.rknn \
        --expect-cpu-ops 5

需要 x86 的 RKNN-Toolkit2 2.3.2 与 `onnx<1.16`，与其余模型工具同一个容器。
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from rknn.api import RKNN
from rknn.api.custom_op import get_node_attr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rknn_build_ordinary import (  # noqa: E402
    captured_log, register_task_overflow, unplaced_ops)
from export_highprecision_onnx import (  # noqa: E402
    CUSTOM_GRID_SAMPLE_TYPE, CUSTOM_PADDING_BORDER, CUSTOM_PADDING_REFLECTION,
    CUSTOM_PADDING_ZEROS)


def _reflect(value, low, high):
    if high <= low:
        return np.full_like(value, low)
    span = (high - low) * 2.0
    shifted = np.mod(value - low, span)
    return np.where(shifted <= (high - low), low + shifted, low + span - shifted)


class CustomGridSample:
    """编译期的声明。与 `platforms/host/grid_sample.cpp` 同一条规则。

    这一份 `compute` 只给模拟器与量化用；板子上跑的是 C 那一份。两份都对着 ONNX 的
    `GridSample` 验过（`provider.rockchip.grid_sample_custom_op` 六个变体）。
    """

    op_type = CUSTOM_GRID_SAMPLE_TYPE

    def shape_infer(self, node, in_shapes, in_dtypes):
        source, grid = in_shapes[0], in_shapes[1]
        return [[source[0], source[1], grid[1], grid[2]]], [in_dtypes[0]]

    def compute(self, node, inputs):
        x = np.asarray(inputs[0], dtype=np.float64)
        coordinates = np.asarray(inputs[1], dtype=np.float64)
        align = bool(get_node_attr(node, "align_corners"))
        padding = int(get_node_attr(node, "padding"))
        batch, channels, height, width = x.shape
        _, out_height, out_width, _ = coordinates.shape
        xs, ys = coordinates[..., 0], coordinates[..., 1]
        if align:
            sx, sy = (xs + 1.0) / 2.0 * (width - 1), (ys + 1.0) / 2.0 * (height - 1)
        else:
            sx = ((xs + 1.0) * width - 1.0) / 2.0
            sy = ((ys + 1.0) * height - 1.0) / 2.0
        if padding == CUSTOM_PADDING_REFLECTION:
            low_x, high_x = (0.0, width - 1.0) if align else (-0.5, width - 0.5)
            low_y, high_y = (0.0, height - 1.0) if align else (-0.5, height - 0.5)
            sx, sy = _reflect(sx, low_x, high_x), _reflect(sy, low_y, high_y)
        elif padding not in (CUSTOM_PADDING_ZEROS, CUSTOM_PADDING_BORDER):
            raise ValueError(f"padding 只认 0/1/2，收到 {padding}")
        x0, y0 = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
        dx, dy = sx - x0, sy - y0
        out = np.zeros((batch, channels, out_height, out_width), dtype=np.float64)
        zeros = padding == CUSTOM_PADDING_ZEROS
        for vertical in (0, 1):
            for horizontal in (0, 1):
                xi, yi = x0 + horizontal, y0 + vertical
                weight = (dy if vertical else 1.0 - dy) * (dx if horizontal else 1.0 - dx)
                if zeros:
                    weight = weight * ((xi >= 0) & (xi < width) &
                                       (yi >= 0) & (yi < height))
                rows = np.clip(yi, 0, height - 1)
                columns = np.clip(xi, 0, width - 1)
                for index in range(batch):
                    out[index] += (x[index][:, rows[index], columns[index]] *
                                   weight[index])
        # **返回列表**：见抬头第 2 条。
        return [out.astype(np.asarray(inputs[0]).dtype)]


def build(source, output, expect_cpu_ops=0):
    source, output = source.resolve(), output.resolve()
    previous = Path.cwd()
    with tempfile.TemporaryDirectory(prefix=".rknn-", dir=output.parent) as work:
        model = None
        try:
            os.chdir(work)
            model = RKNN(verbose=True)
            result = model.config(target_platform="rk3588",
                                  float_dtype="float16", optimization_level=3)
            if result != 0:
                raise RuntimeError(f"RKNN config failed: {result}")
            log = []
            with captured_log(log):
                # 一个进程里只有第一次生效；后续会打印
                # "The op_type ... is invalid, Ignore this call!"，那是"已经注册过"。
                result = model.reg_custom_op(CustomGridSample())
            if result != 0:
                raise RuntimeError(f"RKNN custom op registration failed: {result}")
            with captured_log(log):
                result = model.load_onnx(model=str(source))
            if result != 0:
                raise RuntimeError(f"RKNN ONNX import failed: {result}")
            with captured_log(log):
                result = model.build(do_quantization=False)
            if result != 0:
                raise RuntimeError(f"RKNN compilation failed: {result}")
            # 两道守卫都在发布之前：返回 0 不是证据。
            text = "".join(log)
            unplaced_ops(text, expected=expect_cpu_ops)
            register_task_overflow(text)
            generated = Path(work) / "highprecision.rknn"
            result = model.export_rknn(str(generated))
            if result != 0:
                raise RuntimeError(f"RKNN export failed: {result}")
            os.link(generated, output)
        finally:
            try:
                if model is not None:
                    model.release()
            finally:
                os.chdir(previous)
    print(f"exported={output} target=rk3588 precision=float16 "
          f"bytes={output.stat().st_size}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="导出器产出的 .onnx")
    parser.add_argument("output", type=Path)
    parser.add_argument("--expect-cpu-ops", type=int, default=0,
                        help="这个模型已知会留在 CPU 上的算子数（在板子上量过的那个数）")
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise SystemExit("Output already exists")
    build(arguments.source, arguments.output,
          expect_cpu_ops=arguments.expect_cpu_ops)


if __name__ == "__main__":
    main()
