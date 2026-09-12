"""Export the resident ordinary 1.2.11 graph for native FP16 NPU compilation.

The graph and weights are read and converted on the same machine. Explicit
per-node half rounding is omitted; this is a performance backend, not a claim
of bit-exact Core ML arithmetic. No model data is sent over the network.
"""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from ordinary_mil import load


def build(resources, output, stop_at=None):
    """Export the graph, optionally truncated at ``stop_at``.

    ``stop_at`` exists for the D-7 investigation. The four ``Resize`` ops that
    RKNN silently places on CPU are **not** trailing operations: each of their
    outputs feeds both a convolution and a residual ``add`` (verified on the MIL
    graph). So "cut the four Resizes out of the model" means splitting it into
    five sub-models with four NPU round trips, not amputating a tail. Truncating
    before the first Resize lets us ask the prior question instead: does the
    Resize-free prefix convert faithfully at all?
    """
    constants, source = load(resources)
    if stop_at is not None:
        names = [node["name"] for node in source]
        if stop_at not in names:
            raise ValueError("No such node: " + stop_at)
        source = source[:names.index(stop_at) + 1]
    nodes, initializers, values = [], {}, []

    def tensor(name):
        if name in constants and name not in initializers:
            data = np.asarray(constants[name])
            if data.dtype.kind not in "fiu":
                raise ValueError("Not a numeric tensor: " + name)
            # RKNN decides internal FP16 packing; use ONNX FLOAT consistently.
            initializers[name] = numpy_helper.from_array(
                np.ascontiguousarray(data, dtype=np.float32), name)
        return name

    for node in source:
        name, op, args = node["name"], node["op"], node["args"]
        attrs = {}
        if op == "cast":
            target, inputs = "Identity", [tensor(args["x"])]
        elif op in ("add", "sub", "mul"):
            target = {"add": "Add", "sub": "Sub", "mul": "Mul"}[op]
            inputs = [tensor(args["x"]), tensor(args["y"])]
        elif op == "relu":
            target, inputs = "Relu", [tensor(args["x"])]
        elif op == "concat":
            if bool(constants[args["interleave"]]):
                raise ValueError("Interleaved concat is unsupported")
            target, inputs = "Concat", [tensor(x) for x in args["values"]]
            attrs["axis"] = int(constants[args["axis"]])
        elif op == "conv":
            pad_type = str(constants[args["pad_type"]])
            if pad_type not in ("custom", "valid"):
                raise ValueError("Unsupported convolution padding: " + pad_type)
            top, bottom, left, right = map(int, constants[args["pad"]])
            target = "Conv"
            inputs = [tensor(args[k]) for k in ("x", "weight", "bias")]
            attrs.update(pads=[top, left, bottom, right],
                         strides=list(map(int, constants[args["strides"]])),
                         dilations=list(map(int, constants[args["dilations"]])),
                         group=int(constants[args["groups"]]))
        elif op == "upsample_bilinear":
            height = float(constants[args["scale_factor_height"]])
            width = float(constants[args["scale_factor_width"]])
            if height != 2.0 or width != 2.0:
                raise ValueError("Expected ordinary model 2x interpolation")
            scales = name + "_onnx_scales"
            initializers[scales] = numpy_helper.from_array(
                np.array([1, 1, height, width], dtype=np.float32), scales)
            target, inputs = "Resize", [tensor(args["x"]), "", scales]
            attrs.update(mode="linear", coordinate_transformation_mode=(
                "align_corners" if bool(constants[args["align_corners"]]) else "half_pixel"))
        else:
            raise ValueError("Unsupported ordinary graph operation: " + op)
        nodes.append(helper.make_node(target, inputs, [name], name=name, **attrs))
        if name not in ("out0", "out1"):
            values.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, node["shape"]))

    if stop_at is None:
        outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT,
                                                 [1, 2, 48, 480])
                   for name in ("out0", "out1")]
    else:
        # The truncated graph has exactly one output: the node we stopped at.
        # Its value_info was already emitted above, so drop it from there —
        # a name may not be both an output and a value_info entry.
        shape = source[-1]["shape"]
        values = [v for v in values if v.name != stop_at]
        outputs = [helper.make_tensor_value_info(stop_at, TensorProto.FLOAT,
                                                 list(shape))]
    graph = helper.make_graph(nodes, "ordinary_1_2_11_native_float",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3, 96, 960])
         for name in ("in0", "in1")],
        outputs,
        list(initializers.values()), value_info=values)
    model = helper.make_model(graph, producer_name="PanoStitchKit",
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    with tempfile.NamedTemporaryFile(prefix=".ordinary-", suffix=".onnx", dir=output.parent) as f:
        onnx.save(model, f.name)
        # Exclusive creation prevents overwriting an existing deployed model.
        with output.open("xb") as dst:
            dst.write(Path(f.name).read_bytes())
    print(f"exported={output} nodes={len(nodes)} convolutions="
          f"{sum(n.op_type == 'Conv' for n in nodes)} resizes="
          f"{sum(n.op_type == 'Resize' for n in nodes)} native_float=1", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stop-at", default=None,
                        help="Truncate the graph after this node; the node "
                             "becomes the single output. For the D-7 "
                             "investigation only — never for a shipped model.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    build(args.resources, args.output, args.stop_at)
