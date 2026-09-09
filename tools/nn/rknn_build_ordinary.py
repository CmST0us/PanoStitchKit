"""Compile a locally generated ordinary ONNX graph to non-quantized RK3588 FP16."""
import argparse
from pathlib import Path
import tempfile

from rknn.api import RKNN


def build(source, output):
    model = RKNN(verbose=True)
    try:
        # Normalization is already represented in the imported graph.
        result = model.config(target_platform="rk3588", float_dtype="float16",
                              optimization_level=3)
        if result != 0:
            raise RuntimeError(f"RKNN config failed: {result}")
        result = model.load_onnx(model=str(source))
        if result != 0:
            raise RuntimeError(f"RKNN ONNX import failed: {result}")
        result = model.build(do_quantization=False)
        if result != 0:
            raise RuntimeError(f"RKNN FP16 compilation failed: {result}")
        with tempfile.TemporaryDirectory(prefix=".rknn-", dir=output.parent) as work:
            generated = Path(work) / "ordinary.rknn"
            result = model.export_rknn(str(generated))
            if result != 0:
                raise RuntimeError(f"RKNN export failed: {result}")
            with output.open("xb") as dst:
                dst.write(generated.read_bytes())
        print(f"exported={output} target=rk3588 quantized=0 float_dtype=float16", flush=True)
    finally:
        model.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error("ONNX input does not exist")
    if args.output.exists():
        parser.error("Output already exists")
    build(args.source, args.output)
