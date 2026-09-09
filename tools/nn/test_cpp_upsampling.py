"""Cross-language geometry/boundary regression, separate from native parity gates."""
import argparse
from pathlib import Path
import numpy as np
from cpp_convolution import CppUpsampling
from probe_upsample_arithmetic import fixed16_candidate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library',type=Path)
    args=parser.parse_args()
    run=CppUpsampling(args.library)
    rng=np.random.default_rng(31791)
    count=0
    for c,h,w in [(2,12,120),(2,24,240),(3,1,1),(2,1,31),(2,19,1),(3,7,17),(1,3,8192)]:
        # Sample signed normal and subnormal bit patterns; remain below overflow.
        bits=rng.integers(0,0x4800,size=(1,c,h,w),dtype=np.uint16)
        bits |= rng.integers(0,2,size=bits.shape,dtype=np.uint16)<<15
        x=bits.view(np.float16);saved=x.copy()
        params={'x':x,'align_corners':True}
        node={'shape':(1,c,h*2,w*2),'name':'geometry_probe'}
        actual=run(params,node);expected=fixed16_candidate(params,node)
        if not np.array_equal(actual.view(np.uint16),expected.view(np.uint16)):
            raise AssertionError(f'Cross-language mismatch: {c}/{h}/{w}')
        if not np.array_equal(x.view(np.uint16),saved.view(np.uint16)):
            raise AssertionError('Input was modified')
        count+=actual.size
    print(f'{count} signed normal/subnormal half values match; input unchanged')


if __name__=='__main__':
    main()
