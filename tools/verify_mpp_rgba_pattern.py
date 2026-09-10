#!/usr/bin/env python3
"""Decode pano_test_mpp_rgba's color bars; also works as benchmark --ffprobe."""

import json
import subprocess
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path):
    metadata = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,profile,pix_fmt,width,height,nb_frames,r_frame_rate,"
        "color_range,color_space,color_transfer,color_primaries", "-of", "json", path]))
    expected = dict(codec_name="hevc", profile="Main", pix_fmt="yuv420p",
                    width=258, height=130, nb_frames="12", r_frame_rate="30/1",
                    color_range="tv", color_space="bt709", color_transfer="bt709",
                    color_primaries="bt709")
    require(metadata.get("streams") == [expected], f"Unexpected stream: {metadata}")
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-i", path,
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
    width, height = 258, 130
    frame_bytes = width * height * 3 // 2
    require(len(raw) == 12 * frame_bytes, "Decoded frame count/size mismatch")
    require(all(raw[i * frame_bytes:(i + 1) * frame_bytes] == raw[:frame_bytes]
                for i in range(1, 12)), "Alpha changed visible pixels")
    colors = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0),
              (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255)]
    means = []
    for bar, (red, green, blue) in enumerate(colors):
        # Independent BT.709 limited-range equations. The 3-code tolerance
        # includes fixed-point CSC rounding and fixed-QP codec reconstruction;
        # this is a channel/range check, not lossless or DJI parity acceptance.
        expected = [16 + (0.2126 * red + 0.7152 * green + 0.0722 * blue) * 219 / 255,
                    128 + (-0.114572 * red - 0.385428 * green + 0.5 * blue) * 224 / 255,
                    128 + (0.5 * red - 0.454153 * green - 0.045847 * blue) * 224 / 255]
        actual = []
        for plane in range(3):
            scale = 1 if plane == 0 else 2
            stride = width // scale
            offset = 0 if plane == 0 else width * height + (plane - 1) * width * height // 4
            values = [raw[offset + y * stride + x]
                      for y in range(8 // scale, 120 // scale)
                      for x in range((32 * bar + 8) // scale, (32 * bar + 24) // scale)]
            mean = sum(values) / len(values)
            require(abs(mean - expected[plane]) <= 3,
                    f"Bar {bar} plane {plane}: {mean}, expected {expected[plane]}")
            actual.append(mean)
        means.append(actual)
    return dict(color_pattern="passed", metadata=metadata["streams"][0],
                alpha_invariant_frames=12, yuv_means=means)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Pass a probe MP4, or use as benchmark_export.py --ffprobe")
    result = verify(sys.argv[-1])
    if len(sys.argv) == 2:
        print(json.dumps(result))
    else:
        print(json.dumps(result), file=sys.stderr)
        subprocess.run(["ffprobe", *sys.argv[1:]], check=True)
