"""Report measured transition brackets without treating them as exact cutoffs."""
import argparse
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('csv')
a=p.parse_args()
r=np.genfromtxt(a.csv,delimiter=',',names=True)
if not len(r) or np.any(r['pixel']!=r['normalized']):raise ValueError('Sampler coordinate controls differ')
for key in np.unique(r['exponent'][r['pattern']==15]):
    rows=r[(r['exponent']==key)&(r['pattern']==15)]
    values=np.stack([rows[k] for k in ['a','b','c','d']],axis=1)
    small=np.min(abs(values),axis=1)
    changed=np.flatnonzero(rows['pixel']!=rows['pixel'][0])
    if not len(changed):print('case',int(key),'no transition within scan');continue
    at=changed[0]
    if at==0:raise ValueError('No lower transition bracket')
    print('case=%d last_unchanged=%.17g first_changed=%.17g step=%d'%(key,small[at-1],small[at],rows['gap'][at]))
