"""Compare independent raster varyings and reject invalid position controls."""
import argparse
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('directory',type=Path)
p.add_argument('--native-traces',type=Path)
a=p.parse_args()
files=sorted(a.directory.glob('*-0.f32le'))
if not files:raise ValueError('No raster files')
shapes={(37,49):0,(960,96):1,(113,15):2}
for path in files:
 w,h=map(int,path.name.split('-')[0].split('x'))
 trace=np.fromfile(path,'<f4').reshape(h,w,4)
 control=np.fromfile(path.with_name(path.name.replace('-0.','-1.')),'<f4').reshape(h,w,4)
 if not np.all(np.isfinite(trace)) or not np.all(np.isfinite(control)):raise ValueError('Nonfinite trace')
 if not np.all(control[:,:,1]==np.arange(w)+.5) or not np.all(control[:,:,2]==(np.arange(h)+.5)[:,None]) or np.any(control[:,:,3]!=0):raise ValueError('Position controls changed')
 print(path.stem,'unity_differences=',np.count_nonzero(control[:,:,0]!=1),
       'perspective_vs_linear=',np.count_nonzero(trace[:,:,:2].view('u4')!=trace[:,:,2:].view('u4')))
 if a.native_traces and (w,h) in shapes:
  native=np.fromfile(a.native_traces/f'{shapes[(w,h)]}-1.f32le','<f4').reshape(h,w,4)
  print(' native_uv_differences=',np.count_nonzero(native[:,:,:2].view('u4')!=trace[:,:,:2].view('u4')))
 for offset,name in [(0,'perspective'),(2,'linear')]:
  for axis,n,values in [('x',w,trace[0,:,offset]),('y',h,trace[:,0,offset+1])]:
   positions=np.arange(n,dtype='f8')+.5
   lower=np.max(values.astype('f8')/positions)
   upper=np.min(np.nextafter(values,np.float32(np.inf)).astype('f8')/positions)
   print(' ',name,axis,'constant_slope_RTZ_interval=',lower,upper,'feasible=',lower<upper)
   # Diagnostic only: coefficient is measured, not derived from dimensions.
   coefficient=float(values[0])*2
   def truncate_positive(exact):
    rounded=exact.astype('f4')
    return np.where(rounded.astype('f8')>exact,
                    np.nextafter(rounded,np.float32(-np.inf)),rounded).astype('f4')
   direct=truncate_positive(positions*coefficient)
   base=np.floor((positions-.5)/32)*32
   tiled=truncate_positive(truncate_positive(base*coefficient).astype('f8')+
                           (positions-base)*coefficient)
   print('  measured_slope_direct_differences=',np.count_nonzero(direct.view('u4')!=values.view('u4')),
         'measured_slope_tile32_differences=',np.count_nonzero(tiled.view('u4')!=values.view('u4')))
