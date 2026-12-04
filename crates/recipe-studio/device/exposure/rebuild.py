#!/usr/bin/env python3
"""Rebuild the embedded T4 cubin and forward-compatible PTX.

The release uses rustc 1.99.1, llvm-tools, the nvptx64-nvidia-cuda Rust target
and NVIDIA ptxas/fatbinary. Only kernel regeneration needs these tools.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
TARGET = 'nvptx64-nvidia-cuda'


def build_ptx(scratch, output):
    version = subprocess.check_output(['rustc', '-vV'], text=True)
    host = next(line.split(': ', 1)[1] for line in version.splitlines() if line.startswith('host:'))
    sysroot = subprocess.check_output(['rustc', '--print', 'sysroot'], text=True).strip()
    llvm = Path(sysroot) / 'lib' / 'rustlib' / host / 'bin'
    build = scratch / 'target'
    subprocess.run(['cargo', 'build', '--locked', '--release', '--target', TARGET], cwd=ROOT,
                   env={**os.environ, 'CARGO_TARGET_DIR': str(build),
                        'RUSTC_BOOTSTRAP': 'studio_exposure_device'}, check=True)
    module = build / TARGET / 'release' / 'deps' / 'studio_exposure_device.optimized.o'
    ir = subprocess.check_output([llvm / 'llvm-dis', module, '-o', '-'], text=True)
    # LLVM's NVPTX backend expands dynamic memcpy and memset into byte loops.
    # Only rewrite non-volatile calls of dynamic size. Fixed sizes retain LLVM's
    # inline lowering. The replacements support unaligned pointers and odd sizes.
    for intrinsic, replacement in [('memcpy.p0.p0.i64', 'exposure_word_copy'),
                                   ('memset.p0.i64', 'exposure_word_set')]:
        pattern = r'(?<=call void )@llvm\.' + re.escape(intrinsic) + r'(?=\([^\n]*, i64 %[^,]+, i1 false\))'
        ir = re.sub(pattern, '@' + replacement, ir)
    index = ir.index('attributes #0')
    expanded = scratch / 'solver.ll'
    expanded.write_text(ir[:index] + (ROOT / 'word_memory.ll').read_text() + '\n' + ir[index:])
    subprocess.run([llvm / 'llc', '-O3', '-march=nvptx64', '-mcpu=sm_70', '-mattr=+ptx70',
                    expanded, '-o', output], check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--ptx-output', type=Path, help='emit the portable PTX for inspection')
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        ptx = args.ptx_output.resolve() if args.ptx_output else scratch / 'exposure.ptx'
        build_ptx(scratch, ptx)
        if args.ptx_output:
            return
        cubin = scratch / 'exposure.cubin'
        result = scratch / 'exposure.fatbin'
        subprocess.run(['ptxas', '-arch=sm_75', '--fmad=false', '-O2', ptx, '-o', cubin], check=True)
        subprocess.run(['fatbinary', '--64', '--create=' + str(result),
                        '--image3=kind=elf,sm=75,file=' + str(cubin),
                        '--image3=kind=ptx,sm=70,file=' + str(ptx)], check=True)
        (ROOT / 'solver.fatbin').write_bytes(result.read_bytes())


if __name__ == '__main__':
    main()
