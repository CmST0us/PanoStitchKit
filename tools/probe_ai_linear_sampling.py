"""Local diagnostic hypotheses for native linear sampling; no SDK policy selection."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from compare_ai_resample import fnv


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path)
    p.add_argument('--quantization',action='store_true',help='Probe fixed-point interpolation stages with 8-bit weights')
    p.add_argument('--fixed-sample4',action='store_true',help='Isolate the best fixed4 byte-domain sample hypothesis')
    p.add_argument('--byte-interpolation',action='store_true',help='Interpolate exact source byte values before UNORM conversion')
    p.add_argument('--coordinates',choices=['double','float-div','float-mul','float-fma','float-raster'],default='double')
    args=p.parse_args()
    golden=(Path(__file__).resolve().parents[1]/'tests/ai_resample_golden.hpp').read_text()
    hashes=[int(v,16) for v in re.findall(r'UINT64_C\(0x([0-9a-f]+)\)',golden)[:16]]
    rows=[]
    for shape,(w,h,ow,oh) in enumerate([(37,49,960,96),(960,96,480,48),(1920,384,960,96),(61,7,113,15)]):
        for eye in range(2):
            raw=(args.reference/f'0-0-{shape}-{eye}.raw').read_bytes()
            if len(raw)!=ow*oh*4 or fnv(raw)!=hashes[shape*2+eye]:raise ValueError('Reference hash differs')
            reference=np.frombuffer(raw,np.uint8).reshape(oh,ow,4)
            y,x,c=np.indices((h,w,4));pixels=(x*13+y*7+c*37+eye*53)%256
            frame=eye+1
            pixels=np.where(x%4==0,128,np.where(x%4==1,(pixels+frame)%256,np.where(x%4==2,(pixels+frame*71)%256,pixels)))
            image=pixels.astype(np.float64)/255
            if args.byte_interpolation:image=pixels.astype(np.float64)
            xs=np.maximum((np.arange(ow)+.5)*w/ow-.5,0);ys=np.maximum((np.arange(oh)+.5)*h/oh-.5,0)
            def coordinates(size,target):
                index=np.arange(target,dtype=np.float32)
                inv=np.float32(1/target)
                if args.coordinates=='float-div':uv=(index+np.float32(.5))/np.float32(target)
                elif args.coordinates=='float-raster':uv=(index.astype(np.float64)*float(inv)+float(np.float32(.5)*inv)).astype(np.float32)
                else:uv=(index+np.float32(.5))*inv
                if args.coordinates=='float-fma':return np.maximum((uv.astype(np.float64)*size-.5).astype(np.float32),0)
                return np.maximum(uv*np.float32(size)-np.float32(.5),0)
            if args.coordinates!='double':xs,ys=coordinates(w,ow),coordinates(h,oh)
            x0=xs.astype(int);y0=ys.astype(int);x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1)
            for bits in ((8,) if args.quantization or args.fixed_sample4 else (0,6,7,8,9,10,11,12,16)):
                fx=xs-x0;fy=ys-y0
                if bits:fx=np.floor(fx*2**bits+.5)/2**bits;fy=np.floor(fy*2**bits+.5)/2**bits
                fx=fx[None,:,None];fy=fy[:,None,None]
                upper=image[y0[:,None],x0]*(1-fx)+image[y0[:,None],x1]*fx
                lower=image[y1[:,None],x0]*(1-fx)+image[y1[:,None],x1]*fx
                policies=[('none',0,'even')]
                if args.fixed_sample4:policies=[('byte',4,'away')]
                if args.quantization:
                    policies += [(domain,precision,rounding) for domain in ('byte','unorm') for precision in range(4,17) for rounding in ('even','floor','away')]
                for domain,precision,rounding in policies:
                    scale=(255 if domain=='byte' else 1)*2**precision
                    if args.byte_interpolation:scale/=255
                    def quantize(value):
                        if domain=='none':return value
                        v=value*scale
                        return (np.floor(v) if rounding=='floor' else np.floor(v+.5) if rounding=='away' else np.rint(v))/scale
                    for stage in (('horizontal','final','both') if args.quantization else ('final',)):
                        u,l=(quantize(upper),quantize(lower)) if stage in ('horizontal','both') else (upper,lower)
                        value=u*(1-fy)+l*fy
                        if stage in ('final','both'):value=quantize(value)
                        if args.byte_interpolation:value=value/255
                        value=value.astype(np.float16).astype(np.float64)
                        actual=np.rint(value*255).astype(np.uint8)
                        delta=actual.astype(np.int16)-reference.astype(np.int16)
                        rows.append(dict(shape=shape,eye=eye,fraction_bits=bits,domain=domain,precision=precision,rounding=rounding,stage=stage,count=actual.size,mismatches=int(np.count_nonzero(delta)),max_absolute_error=int(np.abs(delta).max())))
    print(json.dumps(rows,indent=2))
    totals={}
    for row in rows:
        key=tuple(row[k] for k in ('fraction_bits','domain','precision','rounding','stage'))
        totals[key]=totals.get(key,0)+row['mismatches']
    return 0 if totals and min(totals.values())==0 else 1


if __name__=='__main__':raise SystemExit(main())
