#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Proprietary
"""Measure Studio project looks with 10-bit HEVC patches.

Generate the three clips, add them consecutively to an empty 16:9 project and export
the entire timeline at 30 fps, 3840x2160, 10-bit HEVC, high bitrate, with no edits.
Bake each HDR space/style separately. A black/white header identifies every page
and input even if Studio changes the order during import.

For the 1.2.41 package, use generate to create the hvc1 charts. Export one SDR
project and four HDR targets (HLG, PQ1000, PQ2000, PQ4000) in each of the three
styles (accurate, bright, professional). Bake each export to g<T>-<S>.bin,
where T is 0..4 in the above order, S is 0/1/2 respectively (use g0-0 for SDR).
Repeat SDR once with charts from generate --sample-entry hev1, baking sw-sdr.bin.
Use --skip-frames N if the timeline starts with independent validation patches.
Run pack DIRECTORY OUTPUT to assemble the twenty runtime tables. Bright SDR
uses the neural model; its chart response depends on surrounding content.
"""
import argparse
from array import array
from pathlib import Path
import json
import struct
import subprocess
import sys

SIZE = 33
COUNT = SIZE ** 3
WIDTH, HEIGHT = 1920, 1080
COLS, ROWS = 120, 67
HEADER = 8
CAPACITY = COLS * ROWS - HEADER
PAGES = (COUNT + CAPACITY - 1) // CAPACITY
HOLD = 6
SIGNALS = [('sdr', 'bt709', 'bt709', 'bt709'),
           ('hlg', 'arib-std-b67', 'bt2020', 'bt2020nc'),
           ('pq', 'smpte2084', 'bt2020', 'bt2020nc')]


def coefficients(sdr):
    return (0.2126, 0.0722) if sdr else (0.2627, 0.0593)


def generate(directory, full, sample_entry):
    directory.mkdir(parents=True, exist_ok=True)
    for signal, (name, trc, primaries, matrix) in enumerate(SIGNALS):
        kr, kb = coefficients(signal == 0)
        quant = 'full' if full else 'limited'
        path = directory / f'{signal + 1}-{name}.mp4'
        args = ['ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo', '-s', '1920x1080',
                '-r', '30', '-pix_fmt', 'yuv420p10le', '-color_range', 'pc' if full else 'tv',
                '-color_trc', trc, '-color_primaries', primaries, '-colorspace', matrix,
                '-i', '-', '-c:v', 'libx265',
                '-preset', 'ultrafast', '-x265-params', f'lossless=1:log-level=error:pools=2:colorprim={primaries}:transfer={trc}:colormatrix={matrix}:range={quant}',
                '-tag:v', sample_entry, '-color_range', 'pc' if full else 'tv', '-color_trc', trc, '-colorspace', matrix,
                '-color_primaries', primaries, str(path)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            for page in range(PAGES):
                ident = signal * PAGES + page
                header = [0, 1] + [(ident >> bit) & 1 for bit in range(HEADER - 2)]
                patches = [(x, x, x) for x in header]
                for i in range(page * CAPACITY, (page + 1) * CAPACITY):
                    patches.append(tuple(((i // step) % SIZE) / (SIZE - 1)
                                         for step in (1, SIZE, SIZE * SIZE)))
                rows = [bytearray() for _ in range(3)]
                for row in range(ROWS):
                    lines = [bytearray() for _ in range(3)]
                    for r, g, b in patches[row * COLS:(row + 1) * COLS]:
                        y = kr * r + (1 - kr - kb) * g + kb * b
                        codes = [64 + 876 * y, 512 + 448 * (b - y) / (1 - kb),
                                 512 + 448 * (r - y) / (1 - kr)]
                        if full:
                            codes = [1023 * y, 512 + 511.5 * (b - y) / (1 - kb),
                                     512 + 511.5 * (r - y) / (1 - kr)]
                        for channel, code in enumerate(codes):
                            lines[channel] += struct.pack('<H', round(code)) * (16 if channel == 0 else 8)
                    for channel, line in enumerate(lines):
                        rows[channel] += line * (16 if channel == 0 else 8)
                        if row == ROWS - 1:
                            rows[channel] += line * (8 if channel == 0 else 4)
                frame = b''.join(rows)
                for _ in range(HOLD):
                    encoder.stdin.write(frame)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f'Could not create {path}')


def bake(video, target, output, skip_frames):
    probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                     '-show_streams', '-of', 'json', str(video)])
    info = json.loads(probe)['streams'][0]
    w, h = info['width'], info['height']
    signal = next(s for s in SIGNALS if s[0] == target)
    if ((w, h) != (3840, 2160) or info['pix_fmt'] != 'yuv420p10le'
            or info['color_range'] != 'tv' or info['color_transfer'] != signal[1]
            or info['color_primaries'] != signal[2] or info['color_space'] != signal[3]
            or int(info['nb_frames']) != skip_frames + 3 * HOLD * PAGES or info['r_frame_rate'] != '30/1'):
        raise ValueError('Reference must have the expected dimensions, color tags, duration and frame rate')
    kr, kb = coefficients(target == 'sdr')
    tables = [bytearray(COUNT * 6) for _ in SIGNALS]
    seen = set()
    pixel_count = w * h
    args = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(video), '-an', '-vf',
            f'select=gte(n\\,{skip_frames})*eq(mod(n-{skip_frames}\\,{HOLD})\\,{HOLD // 2})', '-fps_mode', 'passthrough', '-f', 'rawvideo',
            '-pix_fmt', 'yuv420p10le', '-']
    with subprocess.Popen(args, stdout=subprocess.PIPE) as decoder:
        while data := decoder.stdout.read(pixel_count * 3):
            samples = array('H')
            samples.frombytes(data)
            if sys.byteorder != 'little':
                samples.byteswap()
            def patch(cell):
                x, y = (cell % COLS) * 32 + 16, (cell // COLS) * 32 + 16
                uv = (y // 2) * (w // 2) + x // 2
                return (samples[y * w + x], samples[pixel_count + uv], samples[pixel_count * 5 // 4 + uv])
            low, high = patch(0)[0], patch(1)[0]
            if high - low < 200:
                raise ValueError('No calibration header')
            ident = sum((patch(2 + bit)[0] > (low + high) / 2) << bit for bit in range(HEADER - 2))
            if ident >= 3 * PAGES or ident in seen:
                raise ValueError(f'Invalid or duplicate calibration page {ident}')
            seen.add(ident)
            source, page = divmod(ident, PAGES)
            for i in range(page * CAPACITY, min(COUNT, (page + 1) * CAPACITY)):
                yi, cb, cr = patch(HEADER + i % CAPACITY)
                y = (yi - 64) / 876
                r, b = y + (1 - kr) * (cr - 512) / 448, y + (1 - kb) * (cb - 512) / 448
                g = (y - kr * r - kb * b) / (1 - kr - kb)
                struct.pack_into('<3H', tables[source], i * 6,
                                 *(round(min(1, max(0, c)) * 65535) for c in (r, g, b)))
        if decoder.wait() or len(seen) != 3 * PAGES:
            raise ValueError('Missing calibration pages')
    output.write_bytes(b''.join(tables))


def pack(directory, output):
    """Pack only the transforms used at runtime. Bright SDR uses neural inference."""
    stride = COUNT * 6
    def source(name, index):
        data = (directory / (name + '.bin')).read_bytes()
        if len(data) != 3 * stride:
            raise ValueError(f'Invalid reference length: {name}')
        return data[index * stride:(index + 1) * stride]
    tables = [source(name, index) for name in ('g0-0', 'sw-sdr') for index in (1, 2)]
    for target in range(1, 5):
        for style, index in ((0, 0), (2, 0), (1, 1), (1, 2)):
            tables.append(source(f'g{target}-{style}', index))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b''.join(tables))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    gen = commands.add_parser('generate')
    gen.add_argument('directory', type=Path)
    gen.add_argument('--full', action='store_true')
    measure = commands.add_parser('bake')
    measure.add_argument('video', type=Path)
    measure.add_argument('target', choices=['sdr', 'hlg', 'pq'])
    measure.add_argument('output', type=Path)
    measure.add_argument('--skip-frames', type=int, default=0)
    gen.add_argument('--sample-entry', choices=['hvc1', 'hev1'], default='hvc1')
    bundle = commands.add_parser('pack')
    bundle.add_argument('directory', type=Path)
    bundle.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.action == 'generate':
        generate(args.directory, args.full, args.sample_entry)
    elif args.action == 'pack':
        pack(args.directory, args.output)
    else:
        bake(args.video, args.target, args.output, args.skip_frames)
