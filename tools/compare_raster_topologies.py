"""Compare equivalent full-screen raster topologies with position controls."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('baseline',type=Path)
p.add_argument('candidates',type=Path,nargs='+')
a=p.parse_args()
files=sorted(a.baseline.glob('*-0.f32le'))
if not files:raise ValueError('No baseline raster files')
for directory in a.candidates:
 if {p.name for p in directory.glob('*-0.f32le')}!={p.name for p in files}:raise ValueError('Different geometry sets')
 total=0;differences=0;control_differences=0;outside=0
 for path in files:
  w,h=map(int,path.name.split('-')[0].split('x'))
  reference=np.fromfile(path,'<f4').reshape(h,w,4)
  candidate=np.fromfile(directory/path.name,'<f4').reshape(h,w,4)
  control_name=path.name.replace('-0.','-1.')
  control=np.fromfile(a.baseline/control_name,'<f4').reshape(h,w,4)
  other_control=np.fromfile(directory/control_name,'<f4').reshape(h,w,4)
  if not all(np.all(np.isfinite(v)) for v in [reference,candidate,control,other_control]):raise ValueError('Nonfinite trace')
  mask=reference.view('u4')!=candidate.view('u4')
  n=int(np.count_nonzero(mask));controls=int(np.count_nonzero(control.view('u4')!=other_control.view('u4')))
  # Exact integer edge test for alternate-diagonal upper-right triangle at
  # pixel centers. Useful localization only; never a replacement render.
  triangle=((2*np.arange(w)+1)*h)[None,:]+((2*np.arange(h)+1)*w)[:,None]>=2*w*h
  outside_count=int(np.count_nonzero(mask&~triangle[:,:,None]))
  row_vary=int(np.count_nonzero(candidate[:,:,0]!=candidate[0,:,0]))
  total+=reference.size;differences+=n;control_differences+=controls;outside+=outside_count
  print(directory.name,path.stem,'varying_differences=',n,'controls=',controls,
        'horizontal_row_variation=',row_vary,'differences_outside_upper_right=',outside_count)
 print(directory.name,'float_components=',total,'varying_differences=',differences,
       'control_differences=',control_differences,'outside_upper_right=',outside)
 if control_differences:raise ValueError('Control outputs changed')
