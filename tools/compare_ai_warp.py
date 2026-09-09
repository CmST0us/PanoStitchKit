"""Compare board warp bytes only after validating every native golden hash."""
import argparse
from pathlib import Path
import re
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('native',type=Path)
p.add_argument('candidate',type=Path)
a=p.parse_args()
header=(Path(__file__).resolve().parent.parent/'tests/ai_warp_golden.hpp').read_text()
hashes=[int(v,16) for v in re.findall(r'UINT64_C\(0x([0-9a-f]+)\)',header.split('thresholdHashes')[0])]
assert len(hashes)==48
index=0;total=0;maximum=0;matches=0
for shape,(w,h) in enumerate(((37,49),(960,96),(113,15))):
 for fmt in range(2):
  for trial in range(4):
   for eye in range(2):
    name=f'{shape}-{fmt}-{trial}-{eye}.rgba'
    native=(a.native/name).read_bytes();candidate=(a.candidate/name).read_bytes()
    if len(native)!=w*h*4 or len(candidate)!=len(native):raise ValueError('Wrong size: '+name)
    digest=14695981039346656037
    for byte in native:digest=((digest^byte)*1099511628211)&((1<<64)-1)
    if digest!=hashes[index]:raise ValueError('Native hash changed: '+name)
    index+=1
    delta=abs(np.frombuffer(native,'u1').astype('i2')-np.frombuffer(candidate,'u1').astype('i2'))
    count=int(np.count_nonzero(delta));largest=int(delta.max());total+=count;maximum=max(maximum,largest);matches+=count==0
    print(name,'mismatched_bytes='+str(count),'max_abs='+str(largest))
print('matching_images=%d/48 mismatched_bytes=%d max_abs=%d'%(matches,total,maximum))
