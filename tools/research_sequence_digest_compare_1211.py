#!/usr/bin/env python3
"""Compare completed full-renderer/source sequence manifests, including inputs."""
import argparse
import json
from pathlib import Path
import re
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('native', type=Path)
p.add_argument('sdk', type=Path)
a = p.parse_args()
reports = [json.loads((root / 'completion.json').read_text()) for root in (a.native, a.sdk)]
if not (reports[0]['route'] == 'native' and reports[1]['route'] == 'sdk'):
    raise RuntimeError('Incorrect producer routes')
for key in ('mode', 'frames', 'input'):
    if not reports[0][key] == reports[1][key]:
        raise RuntimeError(f'Different {key}')
for report in reports:
    if not report['exit_codes'] == [0, 0, 0]:
        raise RuntimeError('Unsuccessful producer')
frames = reports[0]['frames']
rows = []
for root in (a.native, a.sdk):
    data = [json.loads(line) for line in (root / 'frames.jsonl').read_text().splitlines()]
    expected = [(f, k, e) for f in range(frames) for k, e in [('input', 0), ('input', 1), ('output', -1)]]
    if not [(r['frame'], r['kind'], r['eye']) for r in data] == expected:
        raise RuntimeError('Incomplete or reordered sequence')
    for r in data:
        if not re.fullmatch('[0-9a-f]{64}', r['sha256']):
            raise RuntimeError('Invalid digest')
        if not r['bytes'] == (3840 * 3840 * 3 if r['kind'] == 'input' else 7680 * 3840 * 8):
            raise RuntimeError('Unexpected frame size')
    rows.append(data)
mismatches = [{'frame': x['frame'], 'kind': x['kind'], 'eye': x['eye']} for x, y in zip(*rows) if x != y]
print(json.dumps({'scope': 'complete native video renderer versus public source SDK', 'comparison': 'SHA-256 of every complete input and output frame', 'mode': reports[0]['mode'], 'frames': frames, 'output_half_words': frames * 7680 * 3840 * 4, 'mismatches': mismatches}, indent=2))
raise SystemExit(bool(mismatches))
