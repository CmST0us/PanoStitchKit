#!/usr/bin/env python3
"""Audit pinned native data-stream selection and temperature camera routing.

An optional OSV argument reports the corresponding system-FFmpeg streams;
this does not claim to execute the native demuxer or verify frame timing.
"""
import hashlib
import json
import pathlib
import subprocess
import sys

bundle = pathlib.Path(sys.argv[1])
expected = "c3a24aa35487aba875e55a1d6a2dece27ee5b537d64f709c0e38ec6880f4708f"
actual = hashlib.sha256(bundle.read_bytes()).hexdigest()
if actual != expected:
    raise SystemExit("Refusing unrecognized research bundle: " + actual)

def disassemble(begin, end):
    return subprocess.check_output([
        "xcrun", "llvm-objdump", "-d", "--start-address=" + hex(begin),
        "--stop-address=" + hex(end), str(bundle)], text=True)

setter = disassemble(0x100212934, 0x10021294c)
master = disassemble(0x1002114ec, 0x100211558)
slave = disassemble(0x100211558, 0x1002115c4)
scan = disassemble(0x100221c18, 0x100221cf4)
primary = disassemble(0x100222100, 0x100222114)
secondary = disassemble(0x1002267c4, 0x1002267d8)
lookup = disassemble(0x100223d30, 0x100223d68)
for text, checks in [
    (setter, ["#0x464", "[x2]", "[x3]", "[x8, #0x8]"]),
    (master, ["#0x46c", "EisGetCpuMeshForPanoAndRollingShutterCalibrationCameraMaster"]),
    (slave, ["#0x464", "EisGetCpuMeshForPanoAndRollingShutterCalibrationCameraSlave"]),
    (scan, ["ldr\tx10, [x10, #0x10]", "ldr\tw10, [x10]",
            "cmp\tw10, #0x2", "ccmp\tw22, #0x1, #0x0, eq",
            "b.gt\t0x100221ce0", "add\tx0, x19, #0x220",
            "push_back", "add\tw22, w22, #0x1",
            "add\tx20, x20, #0x8", "b.lo\t0x100221c58"]),
    (primary, ["mov\tw2, #0x0", "getProductMetaByFrame"]),
    (secondary, ["mov\tw2, #0x1", "getProductMetaByFrame"]),
    (lookup, ["mov\tx21, x2", "sxtw\tx24, w21",
              "ldr\tx8, [x0, #0x220]", "ldr\tx8, [x8, x24, lsl #3]"]),
]:
    for check in checks:
        if check not in text:
            raise SystemExit("Native routing audit failed: " + check)
report = {
    "version": "1.2.11-build28782", "bundle_sha256": actual,
    "track0": {"wrapper_offset": "0x464", "camera": "slave", "camera_number": "01"},
    "track1": {"wrapper_offset": "0x46c", "camera": "master", "camera_number": "00"},
    "native_stream_selection": {
        "rule": "first two codec_type=2 (DATA) streams in demuxer order",
        "track0_selected_ordinal": 0, "track1_selected_ordinal": 1,
        "scan_address": "0x100221c18",
        "primary_lookup_address": "0x100222110",
        "secondary_lookup_address": "0x1002267d4",
    },
    "scope": "pinned native static routing audit; dynamic frame timing and temperature state not verified",
}
if len(sys.argv) > 2:
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=index,codec_type,codec_tag_string", "-of", "json", sys.argv[2]
    ], text=True))["streams"]
    selected = [s for s in streams if s.get("codec_type") == "data"][:2]
    if len(selected) != 2:
        raise SystemExit("OSV does not contain two data streams")
    report["system_ffmpeg_osv_selection"] = selected
    report["osv"] = str(pathlib.Path(sys.argv[2]).resolve())
    report["native_demuxer_executed"] = False
print(json.dumps(report, indent=2))
