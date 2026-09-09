"""Check MNN layout/group/stride/padding wiring with exact small integer data."""
import unittest
import numpy as np
from mnn_convolution import MnnConvolution


class ConvolutionWiring(unittest.TestCase):
    def test_group_stride_padding(self):
        for groups, stride, pad in ((1,1,0),(1,2,1),(2,1,1),(4,2,0)):
            with self.subTest(groups=groups, stride=stride, pad=pad):
                x = (np.arange(4*7*9).reshape(1,4,7,9)%7-3).astype(np.float16)
                weight = (np.arange(4*(4//groups)*3*3).reshape(4,4//groups,3,3)%3-1).astype(np.float16)
                bias = np.arange(4,dtype=np.float16)-2
                shape = (1,4,(7+2*pad-3)//stride+1,(9+2*pad-3)//stride+1)
                expected = np.empty(shape,np.float32)
                for oc in range(4):
                    base = (oc//(4//groups))*(4//groups)
                    for y in range(shape[2]):
                        for col in range(shape[3]):
                            total = float(bias[oc])
                            for ci in range(4//groups):
                                for ky in range(3):
                                    for kx in range(3):
                                        iy,ix=y*stride-pad+ky,col*stride-pad+kx
                                        if 0<=iy<7 and 0<=ix<9:
                                            total += float(x[0,base+ci,iy,ix])*float(weight[oc,ci,ky,kx])
                            expected[0,oc,y,col] = total
                args=dict(x=x,weight=weight,bias=bias,pad=[pad]*4,pad_type='custom',strides=[stride]*2,dilations=[1,1],groups=groups)
                if groups == 2:
                    with self.assertRaises(ValueError):
                        MnnConvolution('high')(args,dict(name='wiring',shape=shape))
                    continue
                for precision in ('high','low'):
                    actual=MnnConvolution(precision)(args,dict(name='wiring',shape=shape))
                    np.testing.assert_array_equal(actual,expected)


if __name__ == '__main__':
    unittest.main()
