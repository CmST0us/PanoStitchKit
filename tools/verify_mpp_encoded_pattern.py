"""Independently decode the 128x128, 30-frame NV12 MPP probe pattern."""
import argparse
import hashlib
import json
import subprocess
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('bitstream')
p.add_argument('--mp4',action='store_true',help='Also require exact SDK MP4 packet timing')
a=p.parse_args()
metadata=json.loads(subprocess.check_output([
    'ffprobe','-v','error','-count_frames','-select_streams','v:0',
    '-show_entries','stream=codec_name,profile,pix_fmt,width,height,nb_read_frames',
    '-of','json',a.bitstream]))
streams=metadata['streams']
if len(streams)!=1:raise ValueError('Expected one video stream')
s=streams[0]
if (s.get('codec_name'),s.get('profile'),s.get('pix_fmt'),s.get('width'),
    s.get('height'),s.get('nb_read_frames'))!=('hevc','Main','yuv420p',128,128,'30'):
    raise ValueError(f'Unexpected actual stream contract: {s}')
raw=subprocess.check_output(['ffmpeg','-v','error','-xerror','-i',a.bitstream,
                             '-f','rawvideo','-pix_fmt','yuv420p','-'])
if len(raw)!=30*128*128*3//2:raise ValueError('Decoded byte count mismatch')
frames=np.frombuffer(raw,'u1').reshape(30,128*128*3//2)
y=frames[:,:128*128].reshape(30,128,128).astype('i2')
expected=np.stack([np.broadcast_to(16+(np.arange(128)+i*7)%220,(128,128))
                   for i in range(30)])
error=abs(y-expected)
chroma=abs(frames[:,128*128:].astype('i2')-128)
unique=len({hashlib.sha256(frame).digest() for frame in frames})
print('frames=30 unique_frames=',unique,'luma_mean_abs=',float(error.mean()),
      'luma_max_abs=',int(error.max()),'chroma_max_abs=',int(chroma.max()))
# Content gates for this simple fixed-QP moving gradient, not a general codec
# quality metric and not an exact/lossless codec comparison.
if unique!=30 or error.mean()>2 or error.max()>16 or chroma.max()>2:
    raise ValueError('Decoded moving pattern failed content checks')
if a.mp4:
    timing=json.loads(subprocess.check_output([
        'ffprobe','-v','error','-select_streams','v:0','-show_packets',
        '-show_entries','stream=codec_tag_string,time_base,avg_frame_rate,duration_ts:packet=pts,dts,duration',
        '-of','json',a.bitstream]))
    stream=timing['streams'][0]
    if (stream.get('codec_tag_string'),stream.get('time_base'),
        stream.get('avg_frame_rate'),stream.get('duration_ts'))!=('hvc1','1/30000','30000/1001',30030):
        raise ValueError(f'MP4 stream timing/tag mismatch: {stream}')
    packets=timing['packets']
    if len(packets)!=30 or any((v.get('pts'),v.get('dts'),v.get('duration'))!=(i*1001,i*1001,1001)
                               for i,v in enumerate(packets)):
        raise ValueError('MP4 packet timestamps were changed')
    print('MP4 hvc1 time_base=1/30000 packet_pts_dts_duration=exact total_ticks=30030')
