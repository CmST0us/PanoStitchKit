#!/usr/bin/env python3
"""Benchmark an exporter, retaining evidence while deleting its temporary video."""

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import tempfile
import time


RECORDED_ENV = (
    "PSK_DMA_FIXED_MASKS",
    "PSK_DMA_SPLIT_ESTIMATION",
    "PSK_DMA_ROTATION_GRID",
    "PSK_MPP_RGBA_INPUT",
    "PSK_DMA_DIRECT_MESH", "PSK_DMA_ALLOCATION_CACHE", "PSK_DMA_AI_LOOKAHEAD", "PSK_CPST_BIG_CPU", "PSK_COMPENSATION_LOOKAHEAD", "PSK_RKNN_NATIVE_INPUT",
    "PSK_RKNN_CORE_MASK", "PSK_RKNN_GPU_INPUT",
    "PSK_GLES_PARALLEL_ALPHA", "PSK_GLES_PACK_READBACK", "PSK_GLES_PACK_STATISTICS", "PSK_GLES_EDGE_STATISTICS", "PSK_GLES_ORDINARY_STATISTICS",
    "PSK_PROFILE", "PSK_PROFILE_THREAD", "PSK_GPU_PROFILE", "PSK_GPU_PROFILE_SYNC", "PAN_MESA_DEBUG", "LD_LIBRARY_PATH",
    "LIBGL_DRIVERS_PATH", "__EGL_VENDOR_LIBRARY_FILENAMES", "MESA_SHADER_CACHE_DIR",
    "MESA_SHADER_CACHE_MAX_SIZE", "MESA_SHADER_CACHE_DISABLE", "MESA_EXTENSION_OVERRIDE", "BIFROST_MESA_DEBUG",
)


def preserve_child_logs(work, records):
    """Keep bounded TUI diagnostics before deleting the owned scratch directory."""
    saved = []
    skipped = 0
    for path in sorted(work.glob("output.mp4.*.log")):
        if path.is_symlink() or not path.is_file():
            continue
        if len(saved) == 4:
            skipped += 1
            continue
        # Never follow a replaced symlink or block on a special file.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                continue
            source.seek(max(0, info.st_size - 256 * 1024))
            data = source.read(256 * 1024)
        destination = records / f"child-{len(saved) + 1:02d}.log"
        destination.write_bytes(data)
        saved.append({"source": path.name, "file": destination.name,
                      "original_bytes": info.st_size, "retained_bytes": len(data),
                      "truncated_to_tail": info.st_size > len(data)})
    return {"files": saved, "skipped_by_count_limit": skipped,
            "max_files": 4, "max_bytes_per_file": 256 * 1024}


def stop_process(process):
    # The export may have decoder/encoder children. Stop the group before cleanup.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    # A child can outlive the group leader after SIGTERM.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def interrupt(signum, frame):
    raise KeyboardInterrupt


def wait_export(process, timeout):
    # POSIX Popen.wait(timeout=...) polls with sleeps up to 50 ms. Wait for the
    # exit notification directly, using a signal only to enforce the deadline.
    # This CLI already owns the main-thread signal handling for cancellation.
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RuntimeError("benchmark cannot replace an existing alarm timer")

    def timed_out(signum, frame):
        raise subprocess.TimeoutExpired(process.args, timeout)

    previous = signal.signal(signal.SIGALRM, timed_out)
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout)
        return process.wait()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Short name for this measurement")
    parser.add_argument("--results-dir", type=Path, default=Path("build/benchmarks"))
    parser.add_argument("--timeout", type=float, default=120, help="Export timeout in seconds")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--expected-frames", type=int)
    parser.add_argument("--expected-width", type=int)
    parser.add_argument("--expected-height", type=int)
    parser.add_argument("--expected-fps", type=Fraction)
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="After --, exporter command with exactly one {output} argument")
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if not args.command or args.command.count("{output}") != 1:
        parser.error("the command must contain exactly one standalone {output} argument")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.label):
        parser.error("label must use 1–64 letters, digits, dots, underscores or hyphens")
    if not 0 < args.timeout < float("inf"):
        parser.error("timeout must be finite and positive")
    if args.expected_sha256 and not re.fullmatch(r"[a-fA-F0-9]{64}", args.expected_sha256):
        parser.error("expected-sha256 must contain 64 hexadecimal digits")
    return args


def benchmark(args):
    args.results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    records = Path(tempfile.mkdtemp(prefix=f"{timestamp}-{args.label}-",
                                    dir=args.results_dir)).resolve()
    result = {
        "label": args.label,
        "started_utc": timestamp,
        "cwd": str(Path.cwd()),
        "command_template": args.command,
        "environment": {key: os.environ[key] for key in RECORDED_ENV if key in os.environ},
        "timeout_seconds": args.timeout,
        "timing_method": "blocking waitpid with SIGALRM deadline; wall includes launch and process-group cleanup",
        "validation": "ffprobe stream metadata and file SHA-256; no full decode check",
        "expectations": {key: str(value) for key, value in vars(args).items()
                         if key.startswith("expected_") and value is not None},
        "status": "failed",
    }
    work = None
    exit_code = 1
    previous_term = signal.signal(signal.SIGTERM, interrupt)
    try:
        with tempfile.TemporaryDirectory(prefix=".work-", dir=records) as temporary:
            work = Path(temporary)
            output = work / "output.mp4"
            command = [str(output) if value == "{output}" else value for value in args.command]
            result["command"] = command
            with (records / "export.log").open("wb") as log:
                started = time.perf_counter()
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    result["returncode"] = wait_export(process, args.timeout)
                finally:
                    # Even a successfully exited leader can leave helpers writing
                    # into the scratch directory. Stop the group before hashing.
                    stop_process(process)
                    result["returncode"] = process.returncode
                    result["wall_seconds"] = round(time.perf_counter() - started, 6)
                    try:
                        result["child_logs"] = preserve_child_logs(work, records)
                    except OSError as error:
                        # Diagnostic retention must not prevent scratch cleanup or
                        # hide the original export failure/cancellation.
                        result["child_logs_error"] = str(error)
            if result["returncode"] != 0:
                raise RuntimeError(f"export exited with code {result['returncode']}")
            result["output_bytes"] = output.stat().st_size
            digest = hashlib.sha256()
            with output.open("rb") as video:
                for chunk in iter(lambda: video.read(1024 * 1024), b""):
                    digest.update(chunk)
            result["sha256"] = digest.hexdigest()
            with (records / "ffprobe.log").open("wb") as log:
                probe = subprocess.run(
                    [args.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "stream=codec_name,profile,width,height,r_frame_rate,nb_frames,duration",
                     "-of", "json", str(output)],
                    stdout=subprocess.PIPE, stderr=log, check=True, timeout=60)
            result["ffprobe"] = json.loads(probe.stdout)
            streams = result["ffprobe"].get("streams", [])
            if len(streams) != 1:
                raise RuntimeError("expected one selected video stream")
            stream = streams[0]
            for field, expected in (("nb_frames", args.expected_frames),
                                    ("width", args.expected_width), ("height", args.expected_height)):
                if expected is not None and str(stream.get(field)) != str(expected):
                    raise RuntimeError(f"{field}: expected {expected}, got {stream.get(field)}")
            if args.expected_fps is not None and Fraction(stream["r_frame_rate"]) != args.expected_fps:
                raise RuntimeError(f"frame rate: expected {args.expected_fps}, got {stream['r_frame_rate']}")
            if args.expected_sha256 and result["sha256"] != args.expected_sha256.lower():
                raise RuntimeError("output SHA-256 differs from the expected file")
            result["status"] = "passed"
            exit_code = 0
    except KeyboardInterrupt:
        result["status"] = "interrupted"
        result["error"] = "interrupted by signal or keyboard"
        exit_code = 130
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        result["status"] = "failed"
        result["error"] = str(error)
        exit_code = 1
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        result["temporary_files_removed"] = work is None or not work.exists()
        report = records / "result.json"
        report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(f"status={result['status']} report={report}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(benchmark(parse_args()))
