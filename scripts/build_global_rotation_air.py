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
    parser.add_argument('--air-as', type=Path, help='Assembler selected by the macOS CMake toolchain')
    parser.add_argument('--metallib', type=Path, help='Linker selected by the macOS CMake toolchain')
    # 着色器源码的目录。默认是 Metal provider 自己的 shaders/——它是唯一的消费者。
    # 旧实现退场之前这两个 .air.ll 住在 src/metal/ 并由两处引用（旧库与 provider）。
    parser.add_argument('--sources', type=Path,
                        help='Directory holding global_rotation_{vertex,fragment}.air.ll')
    args = parser.parse_args()
    assembler = [str(args.air_as)] if args.air_as else ['xcrun', '--sdk', 'macosx', 'air-as']
    linker = [str(args.metallib)] if args.metallib else ['xcrun', '--sdk', 'macosx', 'metallib']
    sources = args.sources.resolve() if args.sources else (
        Path(__file__).resolve().parent.parent / 'platforms' / 'providers' / 'metal'
        / 'shaders')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='psk-global-air-') as temp:
        objects = []
        for stage in ('vertex', 'fragment'):
            obj = Path(temp) / (stage + '.air')
            subprocess.run([*assembler, str(sources / ('global_rotation_' + stage + '.air.ll')), '-o', str(obj)], check=True)
            objects.append(str(obj))
        subprocess.run([*linker, *objects, '-o', str(args.output.resolve())], check=True)

    if args.header:
        data = args.output.read_bytes()
        args.header.parent.mkdir(parents=True, exist_ok=True)
        rows = [','.join(str(x) for x in data[i:i+32]) for i in range(0, len(data), 32)]
        args.header.write_text('#pragma once\n// Generated from project AIR sources.\nstatic const unsigned char psk_global_rotation_metallib[] = {\n' + ',\n'.join(rows) + '\n};\n')


if __name__ == '__main__':
    main()
