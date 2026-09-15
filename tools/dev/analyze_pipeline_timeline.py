#!/usr/bin/env python3
"""Summarize PANO_TIMELINE TSV; optionally export a Chrome/Perfetto trace.

PTS is joined using exact rational values and clock IDs. CPU scopes are inclusive;
GPU duration records are measurements, not a fabricated GPU scheduling timeline.
"""
import argparse
import collections
from fractions import Fraction
import gzip
import json
from pathlib import Path
import statistics


def summary(values):
    if not values:
        return {'count': 0}
    v = sorted(values)
    return {'count': len(v), 'mean_ms': statistics.mean(v),
            'median_ms': statistics.median(v), 'p95_ms': v[int((len(v)-1)*.95)],
            'total_ms': sum(v)}


def analyze(path, skip, end, trace_path):
    if skip < 0 or end <= skip:
        raise ValueError("Require 0 <= skip < end")
    records = []
    for line in path.read_text().splitlines():
        if not line.startswith('PANO_TRACE\t'):
            continue
        fields = line.split('\t')
        if len(fields) != 10:
            raise ValueError('Malformed timeline record')
        _, wall, thread, phase, name, value, scale, clock, source, detail = fields
        pts = (int(clock), Fraction(int(value), int(scale))) if int(scale)>0 else None
        records.append(dict(wall=int(wall), thread=thread, phase=phase, name=name,
                            pts=pts, source=source, detail=int(detail), value=value, scale=scale))
    if not records:
        raise ValueError('No timeline records')
    frames = sorted({r['pts'] for r in records if r['name']=='frame.execute' and r['phase']=='B'})
    selected = set(frames[skip:end])
    if not selected:
        raise ValueError("No frame.execute events in requested frame range")
    starts = collections.defaultdict(list)
    spans = []
    instants = collections.defaultdict(list)
    for r in records:
        key = (r['thread'], r['name'], r['source'])
        if r['phase']=='B':
            starts[key].append(r)
        elif r['phase']=='E':
            if not starts[key]:
                raise ValueError('Unmatched timeline end')
            began = starts[key].pop()
            if began['pts'] != r['pts']:
                raise ValueError('Scope PTS changed')
            spans.append((began, r['wall'], (r['wall']-began['wall'])/1000))
        else:
            instants[r['name']].append(r)
    if any(starts.values()):
        raise ValueError('Incomplete timeline scopes')
    unframed = collections.defaultdict(list)
    for r, _, ms in spans:
        if r['pts'] is None:
            unframed[r['name']].append(ms)
    grouped = collections.defaultdict(list)
    by_thread = collections.defaultdict(lambda: collections.defaultdict(list))
    gpu_scopes = collections.defaultdict(list)
    for r, _, ms in spans:
        if r['pts'] in selected:
            grouped[r['name']].append(ms)
            by_thread[r['thread']][r['name']].append(ms)
    # Command-buffer addresses can be reused. Match both frame identity and
    # enclosing scope, never just the pointer or the nearest event in the log.
    command_spans = collections.defaultdict(list)
    for r, stop, _ in spans:
        if r['pts'] in selected:
            command_spans[(r['thread'], r['pts'], r['source'])].append((r, stop))
    for r in instants['gpu.duration_us']:
        if r['pts'] not in selected:
            continue
        candidates = [(began, stop) for began, stop in
                      command_spans[(r['thread'], r['pts'], r['source'])]
                      if began['wall'] <= r['wall'] <= stop]
        name = min(candidates, key=lambda s: s[1]-s[0]['wall'])[0]['name'] if candidates else 'unmatched'
        gpu_scopes[name].append(r['detail']/1000)
    points = collections.defaultdict(dict)
    for name in ['queue.push','queue.take','frame.ready','encoder.received','vt.encode.callback']:
        for r in instants[name]:
            points[name][r['pts']] = r['wall']
    def deltas(a, b):
        return summary([(points[b][p]-points[a][p])/1000 for p in selected
                        if p in points[a] and p in points[b]])
    # Waits with no known PTS are selected by the steady-state wall interval.
    begin_by_pts = {r['pts']:r['wall'] for r,_,_ in spans if r['name']=='frame.execute'}
    walls = [begin_by_pts[p] for p in selected]
    lo, hi = min(walls), max(walls)
    for r, stop, ms in spans:
        if r['name']=='queue.wait_frame' and lo <= r['wall'] <= hi:
            grouped[r['name']].append(ms)
    callbacks = collections.defaultdict(list)
    for r in instants['vt.decode.callback']:
        if r['pts'] in selected:
            callbacks[r['pts']].append(r['wall'])
    pair_to_take = summary([(points['queue.take'][p]-max(callbacks[p]))/1000
                           for p in selected if len(callbacks[p])==2 and p in points['queue.take']])
    frame_end = {r['pts']:stop for r,stop,_ in spans if r['name']=='frame.execute'}
    execute_to_callback = summary([(points['vt.encode.callback'][p]-frame_end[p])/1000
                                  for p in selected if p in points['vt.encode.callback']])
    encode_begin = {r['pts']:r['wall'] for r,_,_ in spans if r['name']=='vt.encode.call'}
    submit_to_callback = summary([(points['vt.encode.callback'][p]-encode_begin[p])/1000
                                 for p in selected if p in points['vt.encode.callback'] and p in encode_begin])
    in_flight = 0
    depth = []
    for r in sorted(records, key=lambda r:r['wall']):
        if r['name']=='vt.encode.call' and r['phase']=='B':
            in_flight += 1
            if r['pts'] in selected:
                depth.append(in_flight)
        elif r['name']=='vt.encode.callback':
            in_flight -= 1
    if in_flight != 0:
        raise ValueError('Encode submit/callback count mismatch')
    result = {'record_count':len(records), 'frame_count':len(frames),
              'selected_frames':len(selected), 'selection':[skip,end],
              'cpu_scopes':{k:summary(v) for k,v in grouped.items()},
              # Startup has no PTS; these scopes cover the entire recording.
              'unframed_cpu_scopes':{k:summary(v) for k,v in unframed.items()},
              'cpu_scopes_by_thread':{t:{k:summary(v) for k,v in scopes.items()}
                                      for t,scopes in by_thread.items()},
              'frame_execute_threads':sorted({r['thread'] for r,_,_ in spans
                                              if r['name']=='frame.execute' and r['pts'] in selected}),
              'gpu_duration_by_scope':{k:summary(v) for k,v in gpu_scopes.items()},
              'queue_residency':deltas('queue.push','queue.take'),
              'pair_callback_to_take':pair_to_take,
              'execute_end_to_encode_callback':execute_to_callback,
              'encode_submit_to_callback':submit_to_callback,
              'encode_outstanding_at_submit':dict(collections.Counter(depth)),
              'ready_to_received':deltas('frame.ready','encoder.received'),
              'callback_errors':sum(r['detail'] != 0 for name in ('vt.decode.callback','vt.encode.callback') for r in instants[name]),
              'encoder_backpressure_events':sum(r['pts'] in selected for r in instants['encoder.backpressure']),
              'queue_depth_on_take':dict(collections.Counter(r['detail'] for r in instants['queue.take'] if r['pts'] in selected)),
              'gpu_duration':summary([r['detail']/1000 for r in instants['gpu.duration_us'] if r['pts'] in selected]),
              'note':'Inclusive CPU scopes must not be summed with nested children; callback latency includes queueing.'}
    if trace_path:
        zero = min(r['wall'] for r in records)
        threads = {thread:i+1 for i,thread in enumerate(sorted({r['thread'] for r in records}))}
        trace=[]
        for r in records:
            event={'name':r['name'],'ph':r['phase'],'pid':1,'tid':threads[r['thread']],
                   'ts':r['wall']-zero,'args':{'pts':r['value']+'/'+r['scale'],
                   'source':r['source'],'detail':r['detail'],'clock':r['pts'][0] if r['pts'] else 0}}
            if r['phase']=='I':
                event['ph']='i';event['s']='t'
            trace.append(event)
        payload=json.dumps({'traceEvents':trace,'displayTimeUnit':'ms'},separators=(',',':')).encode()
        trace_path.write_bytes(gzip.compress(payload,mtime=0) if trace_path.suffix=='.gz' else payload)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log',type=Path)
    parser.add_argument('--skip',type=int,default=50)
    parser.add_argument('--end',type=int,default=550)
    parser.add_argument('--trace',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.log,args.skip,args.end,args.trace),indent=2)+'\n')


if __name__=='__main__':
    main()
