#!/usr/bin/env python3
"""Derive a research-only 1.2.11 arm64 EIS bundle; never used by the SDK."""
import argparse
import hashlib
from pathlib import Path
import struct
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('pano_preview_executable', type=Path)
parser.add_argument('output_bundle', type=Path)
args = parser.parse_args()
if args.output_bundle.exists():
    raise SystemExit('Output already exists')
source_hash = hashlib.sha256(args.pano_preview_executable.read_bytes()).hexdigest()
if source_hash != 'b652c6d991e9f3416deea1a34822e80c61ddc8b72496ed6b8da01b49557599b3':
    raise SystemExit('Expected DJI Studio 1.2.11 build 28782 PanoPreview fingerprint')
args.output_bundle.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(['xcrun', 'lipo', str(args.pano_preview_executable), '-thin', 'arm64', '-output', str(args.output_bundle)], check=True)
data = bytearray(args.output_bundle.read_bytes())
assert struct.unpack_from('<I', data, 0)[0] == 0xfeedfacf
assert struct.unpack_from('<I', data, 12)[0] == 2
struct.pack_into('<I', data, 12, 8)  # MH_EXECUTE -> MH_BUNDLE; text/data unchanged.
args.output_bundle.write_bytes(data)
subprocess.run(['codesign', '--force', '--sign', '-', str(args.output_bundle)], check=True)
print(hashlib.sha256(args.output_bundle.read_bytes()).hexdigest(), args.output_bundle)
