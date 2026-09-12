"""Compile an ordinary ONNX graph to RK3588 FP16 or explicit calibrated INT8."""
import argparse
import os
import signal
from pathlib import Path
import tempfile

from rknn.api import RKNN


def build(source, output, dataset=None):
    source, output = source.resolve(), output.resolve()
    rows = []
    if dataset is not None:
        dataset = dataset.resolve()
        for line in dataset.read_text().splitlines():
            if not line.strip():
                continue
            names = line.split()
            if len(names) != 2:
                raise ValueError("Each dataset row must name two .npy files; whitespace in paths is unsupported")
            pair = [(dataset.parent / name).resolve() for name in names]
            if any(any(c.isspace() for c in str(p)) for p in pair):
                raise ValueError("Whitespace in calibration paths is unsupported by the dataset format")
            if any(not p.is_file() or p.suffix != ".npy" for p in pair):
                raise ValueError("Calibration requires existing pairs of prepared NCHW .npy inputs")
            rows.append(" ".join(str(p) for p in pair))
        if not rows:
            raise ValueError("Calibration dataset is empty")
    previous = Path.cwd()
    # Isolate compiler scratch files as well as the exported model. The final
    # model is published atomically, without overwriting a deployed file.
    with tempfile.TemporaryDirectory(prefix=".rknn-", dir=output.parent) as work:
        model = None
        try:
            os.chdir(work)
            model = RKNN(verbose=True)
            # Normalization is already represented in the imported graph.
            result = model.config(target_platform="rk3588", float_dtype="float16",
                                  optimization_level=3, quantized_dtype="w8a8", quantized_method="channel")
            if result != 0:
                raise RuntimeError(f"RKNN config failed: {result}")
            result = model.load_onnx(model=str(source))
            if result != 0:
                raise RuntimeError(f"RKNN ONNX import failed: {result}")
            quantization = {}
            if dataset is not None:
                normalized = Path(work) / "dataset.txt"
                normalized.write_text("\n".join(rows) + "\n")
                quantization["dataset"] = str(normalized)
            result = model.build(do_quantization=dataset is not None, **quantization)
            if result != 0:
                raise RuntimeError(f"RKNN compilation failed: {result}")
            generated = Path(work) / "ordinary.rknn"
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
    print(f"exported={output} target=rk3588 quantized={int(dataset is not None)} "
          f"precision={'int8_experimental' if dataset is not None else 'float16'}", flush=True)


def verify(source, output, minimum_correlation=0.99):
    """Run the ONNX graph and the compiled model on one input and compare.

    This exists because of D-7. The compiler accepted this very graph, printed
    four ``E RKNN: Unkown op target: 0`` lines (one per ``Resize``), placed those
    four ops on the CPU, and **returned success**. The resulting model's output is
    uncorrelated with the ONNX reference (measured: 0.15 / -0.21 / 0.24 / -0.19)
    with peaks 3-6x too small. Nothing failed; the defect surfaced months later
    as "the NPU flow field does not match the reference".

    So the conversion tool checks its own product. A compile that succeeds but
    computes something else is the failure mode worth spending a minute on.
    """
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - environment dependent
        print(f"verify=skipped reason={type(exc).__name__}:{exc}", flush=True)
        return None

    session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    specs = session.get_inputs()
    shapes = [[d if isinstance(d, int) else 1 for d in s.shape] for s in specs]
    # Deterministic, non-degenerate input. A constant input cannot distinguish a
    # broken graph from a working one: both give a constant answer.
    feed = {}
    tensors = []
    for index, (spec, shape) in enumerate(zip(specs, shapes)):
        n, c, h, w = shape
        y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        # The normalization lives inside the graph and expects 0-255 code values;
        # feeding 0-1 makes every input look the same to the network.
        base = (0.5 + 0.3 * np.sin((x + index * 11) * 0.13)
                + 0.15 * np.sin(y * 0.09 + index)) * 255.0
        tensor = np.broadcast_to(base, (n, c, h, w)).astype(np.float32).copy()
        feed[spec.name] = tensor
        tensors.append(tensor)
    reference = [np.asarray(o, dtype=np.float64).ravel() for o in session.run(None, feed)]

    model = RKNN(verbose=False)
    try:
        if model.load_rknn(str(output)) != 0:
            raise RuntimeError("verify: load_rknn failed")
        if model.init_runtime(target="rk3588") != 0:
            # No device (or librknnrt is not where the toolkit looks for it).
            print("verify=skipped reason=no_rk3588_runtime", flush=True)
            return None
        produced = model.inference(inputs=tensors,
                                   data_format=["nchw"] * len(tensors))
    finally:
        model.release()
    produced = [np.asarray(o, dtype=np.float64).ravel() for o in produced]

    worst = 1.0
    for index, (want, have) in enumerate(zip(reference, produced)):
        if want.std() == 0.0 or have.std() == 0.0:
            raise RuntimeError(f"verify: output[{index}] is constant")
        correlation = float(np.corrcoef(want, have)[0, 1])
        worst = min(worst, correlation)
        print(f"verify output[{index}]: correlation={correlation:.6f} "
              f"onnx_peak={np.abs(want).max():.4f} rknn_peak={np.abs(have).max():.4f}",
              flush=True)
    if worst < minimum_correlation:
        raise RuntimeError(
            f"verify: compiled model does not match the ONNX graph "
            f"(worst correlation {worst:.6f} < {minimum_correlation}). "
            f"Check the build log for 'Unkown op target' and for ops placed on CPU.")
    return worst


if __name__ == "__main__":
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quantization-dataset", type=Path,
                        help="Opt into INT8; text file with one pair of prepared NCHW input .npy paths per line")
    parser.add_argument("--skip-verify", action="store_true",
                        help="Do not compare the compiled model against the ONNX graph. "
                             "Only for hosts without a device; see D-7 for why the check exists")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error("ONNX input does not exist")
    if args.output.exists():
        parser.error("Output already exists")
    if args.quantization_dataset is not None and not args.quantization_dataset.is_file():
        parser.error("Quantization dataset does not exist")
    build(args.source, args.output, args.quantization_dataset)
    if not args.skip_verify:
        verify(args.source, args.output)
