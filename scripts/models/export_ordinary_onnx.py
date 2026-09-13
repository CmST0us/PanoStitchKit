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


def align_corners_matrix(n_in, n_out):
    """The ``(n_out, n_in)`` weights of one align_corners bilinear axis.

    Row ``j`` holds the same two taps ``Resize`` would read at
    ``j * (n_in - 1) / (n_out - 1)``, so the matrix form is that arithmetic
    rewritten, not an approximation of it.
    """
    matrix = np.zeros((n_out, n_in), dtype=np.float32)
    for j in range(n_out):
        source = j * (n_in - 1) / (n_out - 1)
        low = int(np.floor(source))
        high = min(low + 1, n_in - 1)
        fraction = source - low
        matrix[j, low] += 1.0 - fraction
        matrix[j, high] += fraction
    return matrix


def build(resources, output, stop_at=None):
    """Export the graph, optionally truncated at ``stop_at``.

    ``stop_at`` is how D-7 was localized, and it is kept for the next question
    of that shape. Truncation turns "the model computes something else" into a
    bisection: the prefix that stops before the first upsample matched its ONNX
    reference on the board at 0.999997, stopping *at* that upsample still
    matched at 0.999998 — and stopping one node later, at the first NPU op that
    consumes it, collapsed to 0.29. One op boundary, found by five compiles
    instead of by reading the compiler's mind.
    """
    constants, source = load(resources)
    if stop_at is not None:
        names = [node["name"] for node in source]
        if stop_at not in names:
            raise ValueError("No such node: " + stop_at)
        source = source[:names.index(stop_at) + 1]
    nodes, initializers, values = [], {}, []
    # Every tensor's shape, because the upsample below sizes its matrices from
    # its *input*. The two model inputs are the only shapes no node declares.
    shapes = {"in0": (1, 3, 96, 960), "in1": (1, 3, 96, 960)}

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
        shapes[name] = tuple(node["shape"])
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
            # The ordinary graph's four upsamples are all align_corners. A
            # half_pixel one would be a different filter, so it is refused here
            # rather than silently resampled by the matrices below.
            if not bool(constants[args["align_corners"]]):
                raise ValueError("Expected align_corners interpolation")
            # **Not** ``Resize`` — this is the fix for D-7, and the reason it
            # took months to find. RKNN 2.3.2 has no NPU target for ``Resize``
            # with ``align_corners`` (it does compile the other two coordinate
            # modes onto the NPU): it places the op on the CPU, prints
            # ``E RKNN: Unkown op target: 0``, and **returns success**. A CPU op
            # between two NPU ops then hands the next one **zeros** — measured on
            # a three-op graph, NPU conv -> CPU Resize -> NPU conv gives an
            # all-zero output, while the very same Resize as the model's last op
            # is exact to 5e-4. So all four upsamples returned zero, every
            # refinement of the coarse-to-fine pyramid saw no flow at all, and
            # the compiled model's answer barely moved with its input.
            #
            # A separable resample is two constant matrices, and those compile
            # into transposes and 1x1 convolutions that stay on the NPU. Same
            # taps, same weights: the two forms agree to 2.4e-6 in ONNX, and the
            # matrix form matches its ONNX reference on the board.
            _, channels, in_height, in_width = shapes[args["x"]]
            rows, columns = name + "_up_rows", name + "_up_columns"
            initializers[rows] = numpy_helper.from_array(
                align_corners_matrix(in_height, 2 * in_height), rows)
            initializers[columns] = numpy_helper.from_array(
                np.ascontiguousarray(
                    align_corners_matrix(in_width, 2 * in_width).T), columns)
            # MatMul broadcasts a 2-D operand over N and C, so no transpose is
            # needed on our side: (2H,H) x (1,C,H,W) resamples the rows, then
            # (1,C,2H,W) x (W,2W) the columns.
            partial = name + "_up_rows_applied"
            nodes.append(helper.make_node("MatMul", [rows, tensor(args["x"])],
                                          [partial], name=partial))
            values.append(helper.make_tensor_value_info(
                partial, TensorProto.FLOAT,
                [1, channels, 2 * in_height, in_width]))
            target, inputs = "MatMul", [partial, columns]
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
    # ``resizes`` stays in the report on purpose: D-7 is the defect that a
    # single ``Resize`` reintroduces, so the count belongs where it is read.
    print(f"exported={output} nodes={len(nodes)} convolutions="
          f"{sum(n.op_type == 'Conv' for n in nodes)} upsamples="
          f"{sum(n.op_type == 'MatMul' for n in nodes) // 2} resizes="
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
