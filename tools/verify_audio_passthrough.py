#!/usr/bin/env python3
"""Verify AAC packet/timestamp and decoded PCM preservation without raw dumps."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def probe(path, selector):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", selector, "-show_streams",
        "-show_packets", "-show_data_hash", "sha256", "-show_entries",
        "stream=index,codec_name,sample_rate,channels,time_base,extradata_hash,"
        "width,height,r_frame_rate,nb_frames:packet=stream_index,pts,dts,duration,data_hash,flags,side_data_list",
        "-of", "json", str(path)], capture_output=True, check=True, timeout=60)
    return json.loads(result.stdout)


def video_evidence(path):
    data = probe(path, "v:0")
    if len(data["streams"]) != 1:
        raise ValueError("expected exactly one selected video stream")
    packets = [{key: p[key] for key in ("pts", "dts", "duration", "data_hash", "flags")}
               for p in data["packets"]]
    return {"stream": data["streams"][0], "packets": len(packets),
            "packet_sha256": hashlib.sha256(json.dumps(packets, sort_keys=True).encode()).hexdigest()}


def pcm_evidence(path, stream, end_sample=None):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
               "-map", f"0:{stream['index']}", "-c:a", "pcm_s32le"]
    if end_sample is not None:
        command += ["-af", f"atrim=end_sample={end_sample}"]
    command += ["-f", "s32le", "pipe:1"]
    # Stream into a digest; decoded audio is never retained on disk or in RAM.
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as process:
            digest = hashlib.sha256()
            size = 0
            for chunk in iter(lambda: process.stdout.read(65536), b""):
                digest.update(chunk)
                size += len(chunk)
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read(4096).decode(errors="replace"))
    frame_bytes = 4 * int(stream["channels"])
    if not size or size % frame_bytes:
        raise ValueError("invalid decoded PCM size")
    return {"samples_per_channel": size // frame_bytes, "bytes": size, "sha256": digest.hexdigest()}


def verify(source, output):
    video = video_evidence(output)
    end = Fraction(video["packets"], 1) / Fraction(video["stream"]["r_frame_rate"])
    original, exported = probe(source, "a"), probe(output, "a")
    if not original["streams"] or len(original["streams"]) != len(exported["streams"]):
        raise ValueError("source/export audio stream count mismatch or no audio")
    results = []
    for before, after in zip(original["streams"], exported["streams"]):
        for key in ("codec_name", "sample_rate", "channels", "extradata_hash"):
            if before[key] != after[key]:
                raise ValueError(f"audio metadata changed: {key}")
        def packets(data, stream, cutoff=None):
            time_base = Fraction(stream["time_base"])
            selected = []
            for packet in data["packets"]:
                if packet["stream_index"] != stream["index"]:
                    continue
                if cutoff is not None and packet["pts"] * time_base >= cutoff:
                    continue
                selected.append({key: str(packet[key] * time_base) for key in ("pts", "dts", "duration")})
                selected[-1].update(data_hash=packet["data_hash"], flags=packet["flags"],
                                    side_data=packet.get("side_data_list", []))
            return selected
        expected, actual = packets(original, before, end), packets(exported, after)
        if not expected or expected != actual:
            raise ValueError("AAC packet payload, timestamps, duration, flags or side data changed")
        pcm = pcm_evidence(output, after)
        reference_pcm = pcm_evidence(source, before, pcm["samples_per_channel"])
        if pcm != reference_pcm:
            raise ValueError("decoded PCM differs from the original audio prefix")
        results.append({"source_index": before["index"], "output_index": after["index"],
                        "packets": len(actual), "pcm": pcm,
                        "end_seconds": str(Fraction(actual[-1]["pts"]) + Fraction(actual[-1]["duration"]))})
    return {"status": "passed", "validation": "exact AAC packets/timestamps/side data and decoded signed 32-bit PCM",
            "video": video, "audio": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video-only", action="store_true", help="Record video evidence for a no-audio control")
    parser.add_argument("--result-json", type=Path)
    args = parser.parse_args()
    result = {"video": video_evidence(args.output)} if args.video_only else verify(args.source, args.output)
    report = json.dumps(result, indent=2) + "\n"
    if args.result_json:
        args.result_json.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
