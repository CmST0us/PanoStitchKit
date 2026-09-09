"""Compare diagnostic alignment hypotheses with independent Metal probes."""
import argparse
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('csv')
a=p.parse_args()
r=np.genfromtxt(a.csv,delimiter=',',names=True)
if not len(r) or np.any(r['pixel']!=r['normalized']):raise ValueError('Sampler coordinate controls differ')
v=np.stack([r[k] for k in ['a','b','c','d']],axis=1)
w=np.stack([(1-r['fx'])*(1-r['fy']),r['fx']*(1-r['fy']),(1-r['fx'])*r['fy'],r['fx']*r['fy']],axis=1)
exponent=np.frexp(np.max(abs(v),axis=1))[1]
def round_away(exact):
    value=exact.astype('f4')
    other=np.nextafter(value,np.where(value.astype('f8')<exact,np.float32(np.inf),np.float32(-np.inf)).astype('f4'))
    take=((value.astype('f8')+other.astype('f8'))*.5==exact)&(abs(other)>abs(value))
    return np.where(take,other,value).astype('f4')
expected=r['pixel'].astype('f4')
for model in ['input_ceil_41','sum_ceil_42','products_truncate_42',
              'max_product_truncate_39','signed_product_truncate_39',
              'operand_exponents_truncate_39']:
    if model=='input_ceil_41':
        scaled=np.ldexp(v,(41-exponent)[:,None]);aligned=np.ldexp(np.copysign(np.ceil(abs(scaled)),scaled),(exponent-41)[:,None]);exact=np.sum(aligned*w,axis=1)
    elif model=='sum_ceil_42':
        total=np.sum(v*w,axis=1);scaled=np.ldexp(total,42-exponent);exact=np.ldexp(np.copysign(np.ceil(abs(scaled)),scaled),exponent-42)
    elif model=='products_truncate_42':
        scaled=np.ldexp(v*w,(42-exponent)[:,None]);exact=np.ldexp(np.sum(np.trunc(scaled),axis=1),exponent-42)
    else:
        terms=v*w
        magnitude=np.max(abs(terms),axis=1)
        if model=='signed_product_truncate_39':
            magnitude=np.maximum(np.sum(np.maximum(terms,0),axis=1),
                                 -np.sum(np.minimum(terms,0),axis=1))
        product_exponent=np.frexp(magnitude)[1]
        if model=='operand_exponents_truncate_39':
            # Align before normalizing the mantissa product: its carry does
            # not contribute to the shared exponent.
            operand_exponents=np.frexp(abs(v))[1]+np.frexp(w)[1]-1
            product_exponent=np.max(np.where(terms!=0,operand_exponents,-1022),axis=1)
            product_exponent=np.where(magnitude==0,0,product_exponent)
        scaled=np.ldexp(terms,(39-product_exponent)[:,None])
        exact=np.ldexp(np.sum(np.trunc(scaled),axis=1),product_exponent-39)
    value=round_away(exact);value[value==0]=0
    mismatch=value.view('u4')!=expected.view('u4')
    print(model,'matching=%d/%d'%(len(r)-np.count_nonzero(mismatch),len(r)),'max_abs=%.9g'%np.max(abs(value-expected)))
