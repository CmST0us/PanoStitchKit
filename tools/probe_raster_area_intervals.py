"""Test shared area-reciprocal hypotheses using measured slopes and origins.

Intervals are diagnostic existence checks, not a generated reciprocal table.
RNE midpoint endpoint inclusivity is deliberately not treated as proof.
"""
import argparse
from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('directories',type=Path,nargs='+')
p.add_argument('--intermediate',action='store_true',help='Sweep intermediate nearest rounding before float32 truncation')
p.add_argument('--scaled-u',type=Path,help='Jointly constrain one baseline directory with a scaled horizontal attribute trace')
p.add_argument('--u-scale',type=int,default=3)
p.add_argument('--coefficients-only',action='store_true')
a=p.parse_args()
if a.scaled_u and (len(a.directories)!=1 or a.u_scale<=0):
    p.error('--scaled-u requires one baseline directory and a positive --u-scale')

@lru_cache(maxsize=None)
def bounds(v,rule):
    v=np.float32(v)
    exact=Fraction(float(v))
    below=Fraction(float(np.nextafter(v,np.float32(-np.inf))))
    above=Fraction(float(np.nextafter(v,np.float32(np.inf))))
    if rule.startswith('RN') and rule.endswith('_RTZ'):
        precision=int(rule[2:-4])
        def lower_half_ulp(value):
            mantissa,exponent=math.frexp(float(value))
            if mantissa==.5:exponent-=1
            shift=exponent-precision-1
            return Fraction(2**shift) if shift>=0 else Fraction(1,2**(-shift))
        return exact-lower_half_ulp(exact),above-lower_half_ulp(above)
    return (exact,above) if rule=='RTZ' else ((below+exact)/2,(exact+above)/2)

records=[]
ambiguous_origins=[]
for directory in a.directories:
 for path in sorted(directory.glob('*-0.f32le')):
  w,h=map(int,path.name.split('-')[0].split('x'))
  t=np.fromfile(path,'<f4').reshape(h,w,4)
  coefficients=[];origins=[]
  for n,other,v in [(w,h,t[0,:,0]),(h,w,t[:,0,1])]:
   c=float(v[0])*2;coefficients.append((c,other))
   for start in range(32,n,32):
    vv=v[start:start+32];local=(np.arange(len(vv))+.5)*c
    lower=np.max(vv.astype('f8')-local)
    upper=np.min(np.nextafter(vv,np.float32(np.inf)).astype('f8')-local)
    origin=np.float32(lower)
    if float(origin)<lower:origin=np.nextafter(origin,np.float32(np.inf))
    if not lower<=float(origin)<upper:raise ValueError('No float32 tile origin')
    last=np.float32(upper)
    if float(last)>=upper:last=np.nextafter(last,np.float32(-np.inf))
    if last>origin:ambiguous_origins.append((str(path),start,float(origin),float(last)))
    origins.append((float(origin),start*other,float(last)))
  if a.scaled_u:
   scaled=np.fromfile(a.scaled_u/path.name,'<f4').reshape(h,w,4)
   if not np.isfinite(scaled).all():raise ValueError('Nonfinite scaled trace')
   if not np.array_equal(scaled[:,:,0],np.broadcast_to(scaled[0,:,0],(h,w))):
    raise ValueError('Scaled horizontal UV depends on row')
   c=float(scaled[0,0,0])*2
   coefficients.append((c,h*a.u_scale))
   for start in range(32,w,32):
    vv=scaled[0,start:start+32,0];local=(np.arange(len(vv))+.5)*c
    lower=np.max(vv.astype('f8')-local)
    upper=np.min(np.nextafter(vv,np.float32(np.inf)).astype('f8')-local)
    origin=np.float32(lower)
    if float(origin)<lower:origin=np.nextafter(origin,np.float32(np.inf))
    if not lower<=float(origin)<upper:raise ValueError('No scaled float32 tile origin')
    last=np.float32(upper)
    if float(last)>=upper:last=np.nextafter(last,np.float32(-np.inf))
    if last>origin:ambiguous_origins.append((str(a.scaled_u/path.name),start,float(origin),float(last)))
    origins.append((float(origin),start*h*a.u_scale,float(last)))
  if a.coefficients_only:origins=[]
  records.append((path,coefficients,origins))
if not records:raise ValueError('No records')
print('ambiguous_origin_intervals=',ambiguous_origins)
rules=['RTZ','RNE']
if a.intermediate:rules += [f'RN{precision}_RTZ' for precision in range(25,33)]
summaries=[]
for coefficient_rule in rules:
 for origin_rule in rules:
  feasible=0;float_feasible=0;failures=[];boundary=[]
  for path,coefficients,origins in records:
   lower=Fraction(0);upper=float('inf')
   for values,rule in [(coefficients,coefficient_rule),(origins,origin_rule)]:
    for value,factor,*last in values:
     # Keep every feasible float32 origin. Taking only the lowest origin can
     # falsely exclude a model when the measured block has multiple solutions.
     lo,_=bounds(value,rule);_,hi=bounds(last[0] if last else value,rule)
     lower=max(lower,lo/factor);upper=min(upper,hi/factor)
   if lower<upper:
    feasible+=1
    candidate=np.float32(float(lower))
    if float(candidate)<lower:candidate=np.nextafter(candidate,np.float32(np.inf))
    float_feasible+=float(candidate)<upper
   elif lower==upper:boundary.append(path.stem)
   else:failures.append(path.stem)
  summaries.append((feasible,float_feasible,coefficient_rule,origin_rule,len(failures),len(boundary)))
  if not a.intermediate:print('coefficient=',coefficient_rule,'origin=',origin_rule,
        'nonempty_intervals=',feasible,'float32_candidates=',float_feasible,
        'total=',len(records),'empty_intervals=',failures,
        'midpoint_boundary_requires_exact_check=',boundary)
if a.intermediate:
 for summary in sorted(summaries,reverse=True)[:20]:
  print('nonempty,float32,coefficient,origin,empty,boundary=',summary)
 print('records=',len(records),'models=',len(summaries))
