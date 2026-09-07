#!/usr/bin/env python3
"""Verify a source NN or HighPrecision+EIS OSV run with Studio filesystem access denied."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('input', type=Path)
    parser.add_argument('resources', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frames', type=int, default=6)
    parser.add_argument('--mode', choices=['hp', 'nn'], default='hp')
    args = parser.parse_args()
    if args.frames < 2:
        parser.error('At least two frames are needed to exercise temporal state')
    if args.output.exists():
        parser.error('Output already exists; choose a new path')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    profile = '(version 1)(allow default)(deny file-read* (subpath "/Applications/DJI Studio.app"))'
    sandbox = ['/usr/bin/sandbox-exec', '-p', profile]
    studio = Path('/Applications/DJI Studio.app/Contents/Info.plist')
    if studio.exists():
        probe = subprocess.run(sandbox + ['/bin/cat', str(studio)], capture_output=True)
        if probe.returncode == 0 or b'Operation not permitted' not in probe.stderr:
            raise RuntimeError('Studio access-denial negative control failed')
    command = sandbox + [str(args.executable.resolve()), str(args.input.resolve()),
        str(args.output.resolve()), '--frames', str(args.frames),
        '--backend', 'source', '--resources', str(args.resources.resolve())]
    if args.mode == 'hp':
        command.append('--high-precision')
    log_path = args.output.with_suffix('.log')
    with log_path.open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    output = log_path.read_text()
    for expected in ['dji_osv_main10_ok=1', f'high_precision={int(args.mode == "hp")}', 'ai_backend=source',
                     'original_rgba16f_uploads=0', 'final_rgba16f_readbacks=0',
                     'p010_cpu_readbacks=0', 'p010_cpu_uploads=0']:
        if expected not in output:
            raise RuntimeError('Missing run invariant: ' + expected)
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,nb_frames',
        '-of', 'json', str(args.output)], capture_output=True, text=True, check=True)
    stream = json.loads(probe.stdout)['streams'][0]
    if (stream['codec_name'] != 'hevc' or stream['profile'] != 'Main 10'
            or stream['pix_fmt'] != 'yuv420p10le' or stream['width'] != 7680
            or stream['height'] != 3840 or int(stream['nb_frames']) != args.frames):
        raise RuntimeError('Unexpected encoded stream: ' + repr(stream))
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(args.output), '-f', 'null', '-'], check=True)
    print(json.dumps({'studio_access': 'denied', 'mode': args.mode,
                      'scope': 'source NN+EIS runtime and decode, not native pixel parity',
                      'stream': stream, 'log': str(log_path)}, indent=2))


if __name__ == '__main__':
    main()
