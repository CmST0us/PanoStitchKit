"""Compare local resample outputs only after validating all 32 native hashes."""
import argparse
import json
from pathlib import Path
import re
import numpy as np


def fnv(raw):
    value=14695981039346656037
    for byte in raw:value=((value^byte)*1099511628211)&((1<<64)-1)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path);parser.add_argument('candidate',type=Path)
    args=parser.parse_args()
    golden=(Path(__file__).resolve().parents[1]/'tests/ai_resample_golden.hpp').read_text()
    hashes=[int(v,16) for v in re.findall(r'UINT64_C\(0x([0-9a-f]+)\)',golden)[:32]]
    references=[]
    for op in range(2):
        for fmt in range(2):
            for shape,(w,h) in enumerate([(960,96),(480,48),(960,96),(113,15)]):
                for eye in range(2):
                    name=f'{op}-{fmt}-{shape}-{eye}.raw';raw=(args.reference/name).read_bytes()
                    if len(raw)!=w*h*4 or fnv(raw)!=hashes[len(references)]:raise ValueError('Reference is not native golden: '+name)
                    references.append((name,w,h,raw))
    rows=[]
    for name,w,h,raw in references:
        actual=(args.candidate/name).read_bytes()
        if len(actual)!=len(raw):raise ValueError('Candidate shape differs: '+name)
        a=np.frombuffer(actual,np.uint8).reshape(h,w,4);b=np.frombuffer(raw,np.uint8).reshape(h,w,4)
        delta=a.astype(np.int16)-b.astype(np.int16)
        coords=np.argwhere(delta!=0)[:8]
        rows.append(dict(name=name,count=a.size,mismatches=int(np.count_nonzero(delta)),max_absolute_error=int(np.abs(delta).max()),
                         per_channel=np.count_nonzero(delta,axis=(0,1)).tolist(),
                         examples=[dict(y=int(y),x=int(x),channel=int(c),expected=int(b[y,x,c]),actual=int(a[y,x,c])) for y,x,c in coords]))
    print(json.dumps(rows,indent=2))
    return int(any(r['mismatches'] for r in rows))


if __name__=='__main__':raise SystemExit(main())
