"""Calibrate experimental INT8 from this SDK's prepared inputs; remove intermediates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from benchmark_export import stop_process


def interrupt(signum, frame):
    raise KeyboardInterrupt


def run(command, log, *, env=None, timeout=600):
    with log.open("wb") as out:
        process = subprocess.Popen([str(arg) for arg in command], stdout=out,
                                   stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
            if code:
                raise RuntimeError(f"Command exited {code}; see {log}")
        finally:
            if process.poll() is None:
                stop_process(process)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(data)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--onnx", type=Path, default=ROOT / "build/ordinary-fp16.onnx")
    parser.add_argument("--fp16-model", type=Path, default=ROOT / "build/ordinary-fp16.rknn")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/linux/pano_stitch_linux")
    parser.add_argument("--resources", type=Path, default=ROOT / "resources/dji-studio/1.2.11-build28782")
    parser.add_argument("--rknn-include", type=Path, default=ROOT / "build/rknn-runtime")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "build/benchmarks")
    parser.add_argument("--frames", type=int, help="Optional prefix; default is all frames")
    parser.add_argument("--expected-fp16-sha256", help="Optional known baseline export digest")
    args = parser.parse_args()
    for name in ("input", "output", "onnx", "fp16_model", "binary", "resources", "rknn_include", "results_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Output must not exist and its parent must be a directory")
    for path in (args.input, args.onnx, args.fp16_model, args.binary, args.rknn_include / "rknn_api.h"):
        if not path.is_file():
            parser.error(f"Missing required file: {path}")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    records = Path(tempfile.mkdtemp(prefix="int8-calibration-", dir=args.results_dir))
    result = {"status": "failed", "purpose": "experimental full-graph INT8; not reference parity",
              "arguments": {k: str(v) for k, v in vars(args).items()},
              "sample_stride": 30, "maximum_pairs": 16}
    work = None
    previous_term = signal.signal(signal.SIGTERM, interrupt)
    try:
        result["input_sha256"] = digest(args.input)
        result["onnx_sha256"] = digest(args.onnx)
        result["fp16_model_sha256"] = digest(args.fp16_model)
        with tempfile.TemporaryDirectory(prefix=".work-", dir=records) as temporary:
            work = Path(temporary)
            capture = work / "inputs"
            capture.mkdir()
            hook = work / "capture.so"
            run(["c++", "-O2", "-std=c++17", "-shared", "-fPIC", f"-I{args.rknn_include}",
                 ROOT / "tools/nn/rknn_capture_inputs.cpp", "-ldl", "-o", hook], records / "hook-build.log")
            env = dict(os.environ, LD_PRELOAD=str(hook), PSK_RKNN_CAPTURE_DIR=str(capture),
                       PSK_DMA_DIRECT_MESH="1", PSK_RKNN_NATIVE_INPUT="0")
            command = [sys.executable, ROOT / "tools/benchmark_export.py", "--label", "int8-calibration-export",
                       "--results-dir", records, "--timeout", "600", "--expected-width", "3840", "--expected-height", "1920"]
            if args.expected_fp16_sha256:
                command += ["--expected-sha256", args.expected_fp16_sha256]
            if args.frames:
                command += ["--expected-frames", args.frames]
            command += ["--", args.binary, args.input, "{output}", "--resources", args.resources,
                        "--dma-buf", "--dma-input", "nv15", "--async-gpu", "--rknn-model", args.fp16_model,
                        "--seam-width", "960"]
            if args.frames:
                command += ["--frames", args.frames]
            run(command, records / "capture.log", env=env, timeout=660)
            rows, samples = [], []
            for first in sorted(capture.glob("*-in0.f32")):
                pair = []
                for eye in range(2):
                    raw = capture / (first.name[:6] + f"-in{eye}.f32")
                    pixels = np.fromfile(raw, dtype="<f4").reshape(1, 3, 96, 960)
                    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 255:
                        raise ValueError("Captured pixels are outside the model input contract")
                    data = raw.with_suffix(".npy")
                    np.save(data, pixels)
                    pair.append(str(data))
                    samples.append({"file": raw.name, "sha256": digest(raw)})
                rows.append(" ".join(pair))
            if not 1 <= len(rows) <= 16:
                raise RuntimeError("Expected 1–16 captured input pairs")
            dataset = work / "dataset.txt"
            dataset.write_text("\n".join(rows) + "\n")
            result["calibration_samples"] = samples
            candidate = work / "ordinary-int8.rknn"
            run([sys.executable, ROOT / "tools/nn/rknn_build_ordinary.py", args.onnx, candidate,
                 "--quantization-dataset", dataset], records / "model-build.log")
            result["model_sha256"] = digest(candidate)
            result["model_bytes"] = candidate.stat().st_size
            with tempfile.TemporaryDirectory(prefix=".rknn-publish-", dir=args.output.parent) as publishing:
                generated = Path(publishing) / "model.rknn"
                shutil.copyfile(candidate, generated)
                os.link(generated, args.output)
            result["status"] = "passed"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        result["error"] = str(error)
    except KeyboardInterrupt:
        result["error"] = "interrupted"
        result["status"] = "interrupted"
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        result["temporary_files_removed"] = work is None or not work.exists()
        report = records / "result.json"
        report.write_text(json.dumps(result, indent=2) + "\n")
        print(f"status={result['status']} report={report}", flush=True)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
