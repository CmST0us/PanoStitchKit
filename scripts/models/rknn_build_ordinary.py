"""Compile an ordinary ONNX graph to RK3588 FP16 or explicit calibrated INT8."""
import argparse
import contextlib
import os
import signal
import sys
from pathlib import Path
import tempfile

from rknn.api import RKNN

# The compiler's own spelling of "unknown". It prints this line once per op it
# cannot place on the NPU and then **returns success**; see `unplaced_ops`.
UNPLACED_MARKER = "Unkown op target"

# The second thing the compiler says and then ignores. A register field in the
# NPU command encoding is too narrow for the value the compiler computed; it
# prints one line per occurrence and `build()` still returns 0. Measured on
# NNFlow: a 13-bit field (limit 0x1fff) handed 0xb810, and the op downstream of
# it produced `inf` on the board while its predecessor of the same shape was
# correct to 0.999992. See behavior-baseline 4.6.
REGISTER_OVERFLOW_MARKER = "REGTASK: The bit width of field value exceeds the limit"


@contextlib.contextmanager
def captured_log(sink):
    """Capture the compiler's log, appending it to ``sink`` as one string.

    ``contextlib.redirect_stderr`` cannot see these lines: they are written to
    file descriptor 2 by the native library, not through ``sys.stderr``. The text
    is re-emitted on the way out, so capturing it costs the operator nothing.
    """
    with tempfile.TemporaryFile(mode="w+") as buffer:
        sys.stderr.flush()
        saved = os.dup(2)
        os.dup2(buffer.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            buffer.seek(0)
            text = buffer.read()
            sink.append(text)
            sys.stderr.write(text)
            sys.stderr.flush()


def unplaced_ops(log, expected=0):
    """Fail if the compiler left more ops on the CPU than the caller expects.

    This is the check that D-7 needed and nobody had. A ``Resize`` with
    ``align_corners`` has no NPU target in RKNN 2.3.2: the compiler prints
    ``E RKNN: Unkown op target: 0``, puts the op on the CPU, and reports success.
    That particular CPU op, **between** two NPU ops, then hands the next one zeros
    (measured on a three-op graph; the same op as the model's last one is exact),
    so the model computes something else while every return code says it is fine.

    **CPU placement is a risk signal, not a verdict.** A ``Reshape`` that changes
    the batch dimension also lands on the CPU and computes correctly in the same
    sandwich (correlation 1.000000, max diff 2.9e-4, measured on the board). So
    this takes a number instead of demanding zero: the operator states how many
    ops this model is known to leave on the CPU, and any change in that number is
    a change that needs a decision. Default 0.

    The check is on the log rather than on the outputs because **the simulator
    cannot see this defect**: running the broken model through
    ``init_runtime()`` on the host reproduces the ONNX reference at 0.99999,
    because nothing is on a real NPU there. Only a device shows it — which is
    what ``verify`` is for, and why this cheap check exists for hosts without
    one.
    """
    count = log.count(UNPLACED_MARKER)
    if count == expected:
        return
    raise RuntimeError(
        f"{count} operation(s) have no NPU target and were placed on the CPU; "
        f"this model expects {expected}. Some CPU ops compute correctly in the "
        f"middle of a graph and some return zeros (D-7: an align_corners Resize "
        f"did, a batch-changing Reshape did not), so the number has to be stated "
        f"and measured on a device, not assumed. Either express the op with "
        f"something the compiler can place — the align_corners upsample became "
        f"two constant matrices in export_ordinary_onnx.py — or pass "
        f"--expect-cpu-ops with the number measured on a board.")


def register_task_overflow(log):
    """Fail if the compiler could not encode a value into an NPU register field.

    Unlike CPU placement, this one has no benign form we have found: the field
    holds a shape or stride the hardware command needs, and when it overflows the
    op reads or writes the wrong place. On NNFlow it produced `inf` two ops later.

    The reason this needs a guard rather than a comment: **`build()` returns 0**.
    Exactly like `Unkown op target` (D-7), the compiler states the problem and
    then reports success, so an unguarded pipeline publishes a model that computes
    something else. There is no `--expect` escape hatch here on purpose — a number
    would invite treating it as normal, and we have no measurement showing any
    occurrence is harmless.
    """
    count = log.count(REGISTER_OVERFLOW_MARKER)
    if count == 0:
        return
    raise RuntimeError(
        f"The compiler reported {count} register-field overflow(s) "
        f"('{REGISTER_OVERFLOW_MARKER}') and then returned success. The model "
        f"would compute something else: on NNFlow the op downstream of the "
        f"overflow produced inf while its predecessor of the same shape was "
        f"correct to 0.999992. Make the graph smaller (split it) or use a "
        f"toolkit/runtime where the field fits; do not publish this artifact.")


def build(source, output, dataset=None, expect_cpu_ops=0):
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
            log = []
            with captured_log(log):
                result = model.load_onnx(model=str(source))
            if result != 0:
                raise RuntimeError(f"RKNN ONNX import failed: {result}")
            quantization = {}
            if dataset is not None:
                normalized = Path(work) / "dataset.txt"
                normalized.write_text("\n".join(rows) + "\n")
                quantization["dataset"] = str(normalized)
            with captured_log(log):
                result = model.build(do_quantization=dataset is not None, **quantization)
            if result != 0:
                raise RuntimeError(f"RKNN compilation failed: {result}")
            # Before publishing the file: a successful return is not evidence.
            unplaced_ops("".join(log), expected=expect_cpu_ops)
            register_task_overflow("".join(log))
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

    This exists because of D-7, and it needs a **device**: the compiler accepted
    the graph, printed four ``E RKNN: Unkown op target: 0`` lines (one per
    ``Resize``), placed those four ops on the CPU, and returned success, and the
    resulting model's output was uncorrelated with the ONNX reference on RK3588
    (measured: 0.15 / -0.21 / 0.24 / -0.19, peaks 3-6x too small). The same file
    on the host simulator reproduced the reference at 0.99999 — so a host check
    would have signed off on it. ``unplaced_ops`` is the part that runs anywhere;
    this is the part that answers the actual question.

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
    parser.add_argument("--expect-cpu-ops", type=int, default=0,
                        help="How many ops this model is known to leave on the CPU. "
                             "Measured on a device, never guessed; see unplaced_ops")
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
    build(args.source, args.output, args.quantization_dataset,
          expect_cpu_ops=args.expect_cpu_ops)
    if not args.skip_verify:
        verify(args.source, args.output)
