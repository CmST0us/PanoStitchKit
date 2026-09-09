#!/usr/bin/env python3
"""Portable calibration-only preview export. Not the 1:1 ordinary AI pipeline."""
import argparse
import curses
from fractions import Fraction
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
FRAME = re.compile(r'^frame=(\d+)/(\d+)$')


def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return result


def probe(path):
    data = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'V', '-show_streams',
        '-of', 'json', str(path)], text=True))['streams']
    if len(data) != 2 or any((s['width'], s['height']) != (3840, 3840) for s in data):
        raise ValueError('Expected two 3840x3840 video streams')
    rates = [Fraction(s['avg_frame_rate']) for s in data]
    if rates[0] != rates[1] or not 0 < rates[0] <= 120:
        raise ValueError('Unsupported or mismatched video frame rates')
    counts = [s.get('nb_frames') for s in data]
    if any(not c or not c.isdigit() for c in counts):
        counted = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'V', '-count_frames',
            '-show_entries', 'stream=nb_read_frames', '-of', 'json', str(path)], text=True))
        counts = [s['nb_read_frames'] for s in counted['streams']]
    if len(set(counts)) != 1 or int(counts[0]) <= 0:
        raise ValueError('Mismatched or empty eye streams')
    return str(rates[0]), int(counts[0])


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def draw(screen, text, done, total):
    screen.erase()
    h, w = screen.getmaxyx()
    lines = ['PanoStitchKit — BASIC CALIBRATION', 'AI: OFF | Stabilization: OFF | 8-bit preview',
             '', text, f'{done}/{total} frames ({100 * done / total:.1f}%)',
             '', 'q / Esc / Ctrl-C: cancel']
    for y, line in enumerate(lines[:max(0, h-1)]):
        try:
            screen.addnstr(y, 0, line, max(0, w-1))
        except curses.error:
            pass
    screen.refresh()


def run(args, screen=None):
    fps, available = probe(args.input)
    total = args.frames or available
    if total > available:
        raise ValueError('Requested frame count exceeds the input')
    if screen:
        screen.nodelay(True)
    eye = args.width // 2
    processes = []
    reader = None
    with tempfile.TemporaryDirectory(prefix='.panostitch-basic-', dir=args.output.parent) as directory, \
            tempfile.NamedTemporaryFile(mode='w', prefix=args.output.name+'.', suffix='.log',
                                        dir=args.output.parent, delete=False) as log:
        args.log = Path(log.name)
        partial = Path(directory) / 'panorama.mp4'
        log.write(f'mode=basic-calibration ai=off stabilization=off output_depth=8 encoder={args.encoder} decoder={args.decoder}\n')
        log.flush()
        try:
            if args.decoder == 'mpp-gles':
                decoder = subprocess.Popen([
                    str(args.decoder_binary), str(args.input), str(eye), str(total)],
                    stdout=subprocess.PIPE, stderr=log)
            else:
                decoder = subprocess.Popen([
                    'ffmpeg', '-nostdin', '-v', 'error', '-threads', '4', '-i', str(args.input),
                    '-filter_complex_threads', '2', '-filter_complex',
                    f'[0:V:0]scale={eye}:{eye},format=bgra[a];[0:V:1]scale={eye}:{eye},format=bgra[b];[a][b]hstack=shortest=1[v]',
                    '-map', '[v]', '-frames:v', str(total), '-fps_mode', 'passthrough',
                    '-pix_fmt', 'bgra', '-threads', '2', '-f', 'rawvideo', 'pipe:1'],
                    stdout=subprocess.PIPE, stderr=log)
            processes.append(decoder)
            native = subprocess.Popen([str(args.binary), str(args.input), str(eye), str(args.width), str(total)],
                                      stdin=decoder.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      bufsize=0)
            processes.append(native)
            decoder.stdout.close()
            if args.encoder == 'mpp':
                rate = Fraction(fps)
                video_only = Path(directory) / 'mpp-video.mp4'
                converter = subprocess.Popen([
                    'ffmpeg', '-nostdin', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgra',
                    '-s', f'{args.width}x{args.width//2}', '-r', fps, '-i', 'pipe:0',
                    '-frames:v', str(total), '-vf',
                    'v360=input=equirect:output=equirect:pitch=-90,scale=out_color_matrix=bt709:out_range=tv,format=nv12',
                    '-threads', '4', '-f', 'rawvideo', '-pix_fmt', 'nv12', 'pipe:1'],
                    stdin=native.stdout, stdout=subprocess.PIPE, stderr=log)
                processes.append(converter)
                native.stdout.close()
                encoder = subprocess.Popen([
                    str(args.mpp_binary), str(args.width), str(args.width//2),
                    str(rate.numerator), str(rate.denominator), str(total), str(video_only)],
                    stdin=converter.stdout, stdout=subprocess.DEVNULL, stderr=log)
                processes.append(encoder)
                converter.stdout.close()
            else:
                encoder = subprocess.Popen([
                    'ffmpeg', '-nostdin', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgra',
                    '-s', f'{args.width}x{args.width//2}', '-r', fps, '-i', 'pipe:0',
                    '-i', str(args.input), '-map', '0:v:0', '-map', '1:a?', '-frames:v', str(total),
                    '-vf', 'v360=input=equirect:output=equirect:pitch=-90,format=yuv420p',
                    '-threads', '4', '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '20',
                    '-c:a', 'copy', '-shortest', '-movflags', '+faststart',
                    '-metadata', 'comment=PanoStitchKit basic calibration; AI off; stabilization off', str(partial)],
                    stdin=native.stdout, stdout=subprocess.DEVNULL, stderr=log)
                processes.append(encoder)
                native.stdout.close()
            messages = queue.Queue()
            def consume():
                for raw in native.stderr:
                    line = raw.decode('utf-8', errors='replace').strip()
                    log.write(line+'\n')
                    log.flush()
                    messages.put(line)
            reader = threading.Thread(target=consume, daemon=True)
            reader.start()
            done, started = 0, time.monotonic()
            while any(p.poll() is None for p in processes) or not messages.empty():
                for p in processes:
                    if p.poll() not in (None, 0):
                        raise RuntimeError(f'Export process failed ({p.returncode}); log: {args.log}')
                try:
                    line = messages.get(timeout=.1)
                    match = FRAME.fullmatch(line)
                    if match:
                        done = int(match[1])
                        if screen is None:
                            print(f'BASIC — {done}/{total} frames, {time.monotonic()-started:.1f}s', flush=True)
                except queue.Empty:
                    pass
                if screen:
                    draw(screen, f'Elapsed: {time.monotonic()-started:.1f}s', done, total)
                    if screen.getch() in (ord('q'), ord('Q'), 27, 3):
                        raise KeyboardInterrupt()
            reader.join(timeout=5)
            if any(p.wait() for p in processes):
                raise RuntimeError(f'Export failed; log: {args.log}')
            if args.encoder == 'mpp':
                remux = subprocess.Popen([
                    'ffmpeg', '-nostdin', '-v', 'error', '-i', str(video_only), '-i', str(args.input),
                    '-map', '0:v:0', '-map', '1:a?', '-c', 'copy', '-shortest', '-movflags', '+faststart',
                    '-metadata', 'comment=PanoStitchKit basic calibration; AI off; stabilization off; MPP HEVC 8-bit',
                    str(partial)], stdout=subprocess.DEVNULL, stderr=log)
                processes.append(remux)
                while remux.poll() is None:
                    if screen:
                        draw(screen, 'Finalizing audio and MP4', done, total)
                        if screen.getch() in (ord('q'), ord('Q'), 27, 3):
                            raise KeyboardInterrupt()
                    time.sleep(.1)
                if remux.returncode:
                    raise RuntimeError(f'MP4 audio remux failed; log: {args.log}')
            if not partial.is_file() or partial.stat().st_size == 0:
                raise RuntimeError(f'Export failed; log: {args.log}')
            info = json.loads(subprocess.check_output([
                'ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0',
                '-show_entries', 'stream=nb_read_packets', '-of', 'json', str(partial)], text=True))
            if int(info['streams'][0]['nb_read_packets']) != total:
                raise RuntimeError('Output frame count does not match the requested range')
            if args.overwrite:
                os.replace(partial, args.output)
            else:
                os.link(partial, args.output)
        finally:
            for p in reversed(processes):
                stop(p)
            if reader is not None:
                reader.join(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--binary', type=Path, default=ROOT/'build/linux/pano_stitch_basic_stream')
    parser.add_argument('--decoder', choices=('software', 'mpp-gles'), default='software',
                        help='software decode/scale or MPP decode with GLES linear resize; no fallback')
    parser.add_argument('--decoder-binary', type=Path, default=ROOT/'build/linux/pano_osv_mpp_bgra_stream')
    parser.add_argument('--encoder', choices=('software', 'mpp'), default='software',
                        help='software H.264 or explicit MPP HEVC Main/8-bit; no fallback')
    parser.add_argument('--mpp-binary', type=Path, default=ROOT/'build/linux/pano_mpp_encode_nv12')
    parser.add_argument('--width', type=positive, default=3840, help='panorama width; height is half')
    parser.add_argument('--frames', type=positive)
    parser.add_argument('--no-tui', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    args.input, args.output, args.binary = (p.expanduser().resolve() for p in (args.input, args.output, args.binary))
    args.decoder_binary = args.decoder_binary.expanduser().resolve()
    if args.decoder == 'mpp-gles' and not args.decoder_binary.is_file():
        parser.error('MPP/GLES decoder binary is missing; build pano_osv_mpp_bgra_stream')
    args.mpp_binary = args.mpp_binary.expanduser().resolve()
    if args.encoder == 'mpp' and not args.mpp_binary.is_file():
        parser.error('MPP encoder binary is missing; build pano_mpp_encode_nv12')
    if not args.input.is_file() or not args.binary.is_file():
        parser.error('Input or native binary is missing')
    if not 256 <= args.width <= 7680 or args.width % 4:
        parser.error('--width must be divisible by four and between 256 and 7680')
    if args.output == args.input or (args.output.exists() and not args.overwrite):
        parser.error('Output exists or equals input; use a new path or --overwrite')
    if not args.output.parent.is_dir() or any(shutil.which(t) is None for t in ('ffmpeg', 'ffprobe')):
        parser.error('Output directory, ffmpeg or ffprobe is missing')
    print(f'BASIC CALIBRATION: AI OFF, STABILIZATION OFF, 8-BIT OUTPUT, ENCODER={args.encoder}, DECODER={args.decoder}', flush=True)
    try:
        if not args.no_tui and sys.stdin.isatty() and sys.stdout.isatty():
            curses.wrapper(lambda screen: run(args, screen))
        else:
            run(args)
    except (Exception, KeyboardInterrupt) as error:
        print(f'Export failed/cancelled: {error}; log: {getattr(args, "log", "not created")}', file=sys.stderr)
        return 1
    print(f'Basic panorama: {args.output}\nLog: {args.log}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
