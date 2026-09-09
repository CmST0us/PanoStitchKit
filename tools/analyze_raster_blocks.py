"""Infer diagnostic tile origins from UV intervals; never generate SDK tables."""
import argparse
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('directory',type=Path)
a=p.parse_args()
files=sorted(a.directory.glob('*-0.f32le'))
if not files:raise ValueError('No raster records')
total=0;different=0;invalid=0;ambiguous=0
for path in files:
 w,h=map(int,path.name.split('-')[0].split('x'))
 trace=np.fromfile(path,'<f4').reshape(h,w,4)
 for axis,n,values in [('x',w,trace[0,:,0]),('y',h,trace[:,0,1])]:
  plane=trace[:,:,0] if axis=='x' else trace[:,:,1].T
  if not np.all(plane==values):raise ValueError('UV depends on other axis')
  coefficient=float(values[0])*2
  reconstructed=np.empty(n,dtype='f4');bad_origins=0
  origins=[];ambiguous_blocks=[]
  for start in range(0,n,32):
   v=values[start:start+32]
   local=(np.arange(len(v),dtype='f8')+.5)*coefficient
   lower=np.max(v.astype('f8')-local)
   upper=np.min(np.nextafter(v,np.float32(np.inf)).astype('f8')-local)
   origin=np.float32(lower)
   if float(origin)<lower:origin=np.nextafter(origin,np.float32(np.inf))
   if not lower<=float(origin)<upper:bad_origins+=1
   if start and float(np.nextafter(origin,np.float32(np.inf)))<upper:
    ambiguous_blocks.append(start//32);ambiguous+=1
   exact=float(origin)+local;rounded=exact.astype('f4')
   reconstructed[start:start+len(v)]=np.where(rounded.astype('f8')>exact,
                                              np.nextafter(rounded,np.float32(-np.inf)),rounded)
   origins.append(float(origin))
  mismatch=int(np.count_nonzero(reconstructed.view('u4')!=values.view('u4')))
  total+=n;different+=mismatch;invalid+=bad_origins
  # Measured slope is used only to identify a residual in origin generation.
  exact=np.arange(len(origins),dtype='f8')*32*coefficient
  base=exact.astype('f4');base=np.where(base.astype('f8')>exact,np.nextafter(base,np.float32(-np.inf)),base)
  residual=np.asarray(origins,dtype='f4').view('u4').astype('i8')-base.view('u4').astype('i8')
  print(path.stem,axis,'samples=',n,'infeasible_origins=',bad_origins,
        'reconstruction_differences=',mismatch,
        'ambiguous_nonzero_blocks=',ambiguous_blocks,
        'origin_residual_blocks=',[(i,int(d)) for i,d in enumerate(residual) if d])
print('axis_samples=',total,'reconstruction_differences=',different,'infeasible_origins=',invalid,'ambiguous_nonzero_origins=',ambiguous)
