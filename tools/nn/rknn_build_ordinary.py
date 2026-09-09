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


if __name__ == "__main__":
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quantization-dataset", type=Path,
                        help="Opt into INT8; text file with one pair of prepared NCHW input .npy paths per line")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error("ONNX input does not exist")
    if args.output.exists():
        parser.error("Output already exists")
    if args.quantization_dataset is not None and not args.quantization_dataset.is_file():
        parser.error("Quantization dataset does not exist")
    build(args.source, args.output, args.quantization_dataset)
