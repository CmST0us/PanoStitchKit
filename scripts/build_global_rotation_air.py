#!/usr/bin/env python3
"""Build the source-owned global rotation shaders using Apple's Metal tools."""
import argparse
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--header', type=Path)
    args = parser.parse_args()
    sources = Path(__file__).resolve().parent.parent / 'src' / 'metal'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='psk-global-air-') as temp:
        objects = []
        for stage in ('vertex', 'fragment'):
            obj = Path(temp) / (stage + '.air')
            subprocess.run(['xcrun', 'air-as', str(sources / ('global_rotation_' + stage + '.air.ll')), '-o', str(obj)], check=True)
            objects.append(str(obj))
        subprocess.run(['xcrun', 'metallib', *objects, '-o', str(args.output.resolve())], check=True)

    if args.header:
        data = args.output.read_bytes()
        args.header.parent.mkdir(parents=True, exist_ok=True)
        rows = [','.join(str(x) for x in data[i:i+32]) for i in range(0, len(data), 32)]
        args.header.write_text('#pragma once\n// Generated from project AIR sources.\nstatic const unsigned char psk_global_rotation_metallib[] = {\n' + ',\n'.join(rows) + '\n};\n')


if __name__ == '__main__':
    main()
