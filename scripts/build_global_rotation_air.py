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
        for stage in ('vertex', 'fragment', 'coordinates'):
            obj = Path(temp) / (stage + '.air')
            subprocess.run([*assembler, str(sources / ('global_rotation_' + stage + '.air.ll')), '-o', str(obj)], check=True)
            objects.append(str(obj))
        # Preserve the existing AIR sampling math in a callable helper.
        helper = (sources / 'global_rotation_fragment.air.ll').read_text().replace(
            '@psk_global_rotation_fragment', '@pano_sample_rotated')
        helper = '\n'.join(line for line in helper.splitlines()
                           if not line.startswith('!air.fragment ='))
        helper_path = Path(temp) / 'sample.ll'
        helper_path.write_text(helper)
        helper_obj = Path(temp) / 'sample.air'
        subprocess.run([*assembler, str(helper_path), '-o', str(helper_obj)], check=True)
        original = (sources.parent / 'src/kernels/p010_convert.cpp').read_text().split('R"METAL(', 1)[1].split(')METAL"', 1)[0]
        prefix = original[:original.index('kernel void psk_p010_decode')]
        ycbcr = original[original.index('inline float3 psk_y_cb_cr'):original.index('kernel void psk_p010_encode')]
        kernel = original[original.index('kernel void psk_p010_encode'):]
        kernel = kernel.replace('psk_p010_encode', 'psk_rotation_p010').replace('texture2d<half, access::read> rgba', 'texture2d<half> rgba')
        kernel = kernel.replace('constant P010Parameters& parameters [[buffer(0)]],', 'constant FusedParameters& fused [[buffer(0)]], texture2d<float, access::read> uv [[texture(3)]],')
        kernel = kernel.replace('    if (gid.x', '    constant P010Parameters& parameters = fused.color;\n    if (gid.x', 1)
        kernel = kernel.replace('psk_read_rgb(rgba, ', 'psk_rotated_rgb(rgba, uv, fused, ')
        extra = """
struct FusedParameters { P010Parameters color; float3x3 rotation; float2 destination; float2 source; };
extern "C" float4 pano_sample_rotated(float4, float3, float2, float2, float2,
    texture2d<half>, constant float3x3&, constant float2&, constant float2&);
inline float3 psk_rotated_rgb(texture2d<half> rgba, texture2d<float, access::read> uv,
    constant FusedParameters& p, uint2 coordinate) {
    float4 v = pano_sample_rotated(float4(0), float3(0), uv.read(coordinate).xy,
        float2(0), float2(0), rgba, p.rotation, p.destination, p.source);
    return float3(psk_clip_unit(v.r), psk_clip_unit(v.g), psk_clip_unit(v.b));
}
"""
        msl = Path(temp) / 'fused.metal'
        msl.write_text(prefix + extra + ycbcr + kernel)
        compiler = args.air_as.with_name('metal') if args.air_as else Path(subprocess.check_output(['xcrun', '--sdk', 'macosx', '--find', 'air-as'], text=True).strip()).with_name('metal')
        fused_obj = Path(temp) / 'fused.air'
        subprocess.run([str(compiler), '-c', '-std=macos-metal2.1', '-fno-fast-math', str(msl), '-o', str(fused_obj)], check=True)
        objects.extend([str(helper_obj), str(fused_obj)])
        subprocess.run([*linker, *objects, '-o', str(args.output.resolve())], check=True)

    if args.header:
        data = args.output.read_bytes()
        args.header.parent.mkdir(parents=True, exist_ok=True)
        rows = [','.join(str(x) for x in data[i:i+32]) for i in range(0, len(data), 32)]
        args.header.write_text('#pragma once\n// Generated from project AIR sources.\nstatic const unsigned char psk_global_rotation_metallib[] = {\n' + ',\n'.join(rows) + '\n};\n')


if __name__ == '__main__':
    main()
