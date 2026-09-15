#!/usr/bin/env python3
"""Measure macOS pano-export launch with the same clock as its C++ timeline.

Example: python3 tools/dev/measure_export_launch.py --log /tmp/run.log
  --output /tmp/run.json -- build/macos-dev/bin/pano-export ...
This enables PANO_TIMELINE unless --no-timeline is set for production timing.
It does not validate or delete the exported video.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--no-timeline', action='store_true',
                        help='Measure production timing without C++ timeline events')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('An export command is required after --')
    if sys.platform != 'darwin':
        parser.error('Cross-process clock matching is verified only on macOS')
    if args.log.resolve() == args.output.resolve():
        parser.error('Log and summary paths must differ')
    processes = subprocess.check_output(['ps', '-axo', 'pid=,comm='], text=True)
    active_tests = []
    for line in processes.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) == 2 and Path(fields[1]).name.startswith('pano_test_'):
            active_tests.append(f'{fields[0]} ({Path(fields[1]).name})')
    if active_tests:
        parser.error('Pano test processes are still running; resolve them before timing: ' +
                     ', '.join(active_tests))
    env = os.environ.copy()
    if args.no_timeline:
        env.pop('PANO_TIMELINE', None)
    else:
        env['PANO_TIMELINE'] = '1'
    env.pop('PANO_PROFILE', None)
    # macOS libc++ steady_clock uses CLOCK_MONOTONIC_RAW. Python monotonic()
    # uses a different clock here; mixing them can produce false launch delays.
    clock = lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) / 1e9
    markers = {}
    progress = {}
    with args.log.open('w') as log:
        start = clock()
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            arrived = clock()
            log.write(line)
            fields = line.rstrip('\n').split('\t')
            if len(fields) == 10 and fields[0] == 'PANO_TRACE':
                _, wall, _, phase, name, *_ = fields
                if name in ('export.lifecycle', 'export.startup', 'frame.execute'):
                    key = name + '.' + phase
                    # The first frame is useful; retain the lifecycle end too.
                    markers.setdefault(key, {'elapsed_seconds': int(wall) / 1e6 - start,
                                             'arrival_seconds': arrived - start})
            match = re.search(r'frame=(\d+)/', line)
            if match:
                progress[match[1]] = arrived - start
        returncode = process.wait()
        total = clock() - start
    result = {'command': command, 'timeline_enabled': not args.no_timeline,
              'returncode': returncode, 'total_seconds': total,
              'markers': markers, 'progress_arrival_seconds': progress}
    entry = markers.get('export.lifecycle.B')
    end = markers.get('export.lifecycle.E')
    startup_begin = markers.get('export.startup.B')
    startup_end = markers.get('export.startup.E')
    if entry:
        result['before_main_marker_seconds'] = entry['elapsed_seconds']
    if end:
        result['after_main_marker_seconds'] = total - end['elapsed_seconds']
    if startup_begin and startup_end:
        result['startup_scope_seconds'] = (startup_end['elapsed_seconds'] -
                                           startup_begin['elapsed_seconds'])
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ('command', 'markers', 'progress_arrival_seconds')}, indent=2))
    return returncode


if __name__ == '__main__':
    sys.exit(main())
