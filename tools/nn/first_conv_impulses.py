"""Single-contribution arithmetic experiment for a validated normalization/conv prefix."""
import sys
import numpy as np
from ordinary_mil import round_half_away


def probe(model, constants, node):
    weights=constants[node['args']['weight']].astype(np.float64)
    bias=constants[node['args']['bias']].astype(np.float64)
    if weights.shape!=(32,6,3,3):raise ValueError('Unexpected first-convolution shape')
    raw=np.arange(256,dtype=np.float32)
    normalized=round_half_away(round_half_away(raw*np.float32(float.fromhex('0x1.01p-7'))).astype(np.float32)-1).astype(np.float64)
    ys=1+(np.arange(256)//100)*4;xs=1+(np.arange(256)%100)*4
    quant=lambda x:np.copysign(np.floor(np.abs(x*65536)+.5),x)/65536
    records=[]
    for channel in range(6):
        for ky in range(3):
            for kx in range(3):
                # 127.5 normalizes exactly to zero. Contributions are spatially
                # separated so each sampled output sees one nonzero input only.
                inputs={f'in{i}':np.full((1,3,96,960),127.5,np.float32) for i in range(2)}
                inputs[f'in{channel//3}'][0,channel%3,2*ys-1+ky,2*xs-1+kx]=raw
                actual=model.predict(inputs)['result'][0][:,ys,xs]
                weight=weights[:,channel,ky,kx,None]
                exponent=lambda x:np.maximum(((x.astype(np.float16).view(np.uint16)>>10)&31).astype(np.int32),1)-15
                product=weight*normalized[None]
                product=np.where(exponent(weight)+exponent(normalized[None]) < -16,0,product)
                candidate=round_half_away(quant(product)+quant(bias[:,None]))
                different=actual.astype(np.float16).view(np.uint16)!=candidate.view(np.uint16)
                locations=np.argwhere(different)
                records.append(dict(channel=channel,ky=ky,kx=kx,count=actual.size,mismatches=int(different.sum()),
                                    examples=[dict(out_channel=int(o),pixel_code=int(v),weight=float(weights[o,channel,ky,kx]),bias=float(bias[o]),
                                                   expected=float(actual[o,v]),candidate=float(candidate[o,v])) for o,v in locations[:8]]))
        print(f'impulse input channel {channel} complete',file=sys.stderr,flush=True)
    return records
