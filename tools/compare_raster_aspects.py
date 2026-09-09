"""Compare fixed-width raster UVs while changing triangle height."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('directory',type=Path)
a=p.parse_args()
files=sorted(a.directory.glob('*-0.f32le'))
if not files:raise ValueError('No raster records')
for path in files:
 w,h=map(int,path.name.split('-')[0].split('x'))
 baseline=np.fromfile(a.directory/f'{w}x1-0.f32le','<f4').reshape(1,w,4)[0,:,0]
 trace=np.fromfile(path,'<f4').reshape(h,w,4)
 if not np.all(np.isfinite(trace)):raise ValueError('Nonfinite UV')
 values=trace[0,:,0]
 if not np.all(trace[:,:,0]==values):raise ValueError('Horizontal UV varies by row')
 print(f'{w}x{h}',
       'horizontal_differences_from_height1=',np.count_nonzero(values.view('u4')!=baseline.view('u4')),
       'measured_horizontal_coefficient=',float(values[0])*2)
