#!/usr/bin/env python3
"""Stream decoded eyes into a native/source sequence probe with bounded disk use."""
import argparse
import json
import os
from pathlib import Path
import subprocess

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('route',choices=['native','sdk'])
p.add_argument('mode',choices=['nn','hp'])
p.add_argument('input',type=Path)
p.add_argument('directory',type=Path)
p.add_argument('--frames',type=int,required=True)
p.add_argument('--executable',type=Path,help='Explicit current native or SDK probe binary')
p.add_argument('--capture-range',type=int,nargs=2,metavar=('FIRST','LAST'),help='Save selected absolute frames while processing the entire prefix')
a=p.parse_args()
if not 1<=a.frames<=100000:p.error('Expected 1..100000 frames')
if a.capture_range and not 0<=a.capture_range[0]<=a.capture_range[1]<a.frames:p.error('Capture range must be within processed frames')
a.directory.mkdir(parents=True,exist_ok=False)
root=a.directory.resolve()
for eye in range(2):os.mkfifo(root/f'eye{eye}.p010')
# A run must not inherit diagnostic overrides (temperature, lens, DNG, etc.).
env={key:value for key,value in os.environ.items() if not key.startswith('PSK_')}
env.update(PSK_STREAM_INPUT='1',PSK_SEQUENCE_DIGEST=str(root/'frames.jsonl'))
if a.capture_range:env.update(PSK_CAPTURE_FROM=str(a.capture_range[0]),PSK_CAPTURE_THROUGH=str(a.capture_range[1]))
if a.mode=='nn':env['PSK_ORDINARY_AI']='1'
resources=str(Path('resources/dji-studio/1.2.11-build28782').resolve())
if a.route=='native':
    env.update(PSK_NATIVE_RENDER_FRAME_COUNT=str(a.frames),PSK_NATIVE_FINAL_ONLY='1',
               PSK_NATIVE_DIGEST_ONLY='1',PSK_NATIVE_P010_ROOT=str(root),
               PSK_NATIVE_RENDERER_SETUP=resources,
               PSK_NATIVE_RENDERER_SHADER='/Applications/DJI Studio.app/Contents/Resources/Media/pano.metallib',
               PSK_NATIVE_RENDER_FRAME0=str(root/'unused-capture'))
    command=[str(a.executable.resolve()) if a.executable else 'build/pano_host_1211_metadata','build/research-reference-1.2.11/PanoPreview.full.bundle',str(a.input.resolve()),'0','21','-1']
else:
    env.update(PSK_REFERENCE_FRAME_COUNT=str(a.frames),PSK_SDK_CAPTURE_ONLY='1')
    command=['sandbox-exec','-p','(version 1)(allow default)(deny file-read* (subpath "/Applications/DJI Studio.app"))',
             str(a.executable.resolve()) if a.executable else 'build/main10_real_reference_replay',str(a.input.resolve()),resources,str(root),'-','7680']
if a.capture_range:
    if a.route=='native':
        env.pop('PSK_NATIVE_DIGEST_ONLY')
        env.pop('PSK_NATIVE_FINAL_ONLY')
        env['PSK_NATIVE_CAPTURE_CPST']='1'
        env['PSK_NATIVE_RENDER_FRAME0']=str(root/'capture.rgba16f')
    else:env['PSK_SDK_CAPTURE']=str(root/'captures')
processes=[]
logs=[]
try:
    log=(root/'consumer.log').open('w');logs.append(log)
    consumer=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT);processes.append(consumer)
    for eye in range(2):
        log=(root/f'decoder{eye}.log').open('w');logs.append(log)
        decoder=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-threads','2','-i',str(a.input.resolve()),
                                  '-map',f'0:v:{eye}','-frames:v',str(a.frames),'-pix_fmt','p010le',
                                  '-threads','2','-f','rawvideo','-y',str(root/f'eye{eye}.p010')],
                                 stdout=log,stderr=subprocess.STDOUT)
        processes.append(decoder)
    result=consumer.wait()
    if result:raise RuntimeError(f'Consumer failed: {result}; see {root}/consumer.log')
    codes=[result]+[decoder.wait() for decoder in processes[1:]]
    if any(codes):raise RuntimeError(f'Decoder failed: {codes}')
    rows=[json.loads(line) for line in (root/'frames.jsonl').read_text().splitlines()]
    keys=[(r['frame'],r['kind'],r['eye']) for r in rows]
    expected=[(f,k,e) for f in range(a.frames) for k,e in [('input',0),('input',1),('output',-1)]]
    if keys!=expected:raise RuntimeError('Missing, duplicate, or reordered digest rows')
    report={'route':a.route,'mode':a.mode,'frames':a.frames,'exit_codes':codes,'parity':'not_checked',
            'digest_rows':len(rows),'input':str(a.input.resolve()),'capture_range':a.capture_range}
    (root/'completion.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
finally:
    for process in processes:
        if process.poll() is None:process.terminate()
    for process in processes:
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.wait()
    for log in logs:log.close()
    for eye in range(2):(root/f'eye{eye}.p010').unlink(missing_ok=True)
