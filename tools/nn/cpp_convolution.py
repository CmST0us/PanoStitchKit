"""Research C++ fixed16 convolution adapter; keeps all other MIL steps explicit."""
import ctypes as C
from pathlib import Path
import numpy as np


class CppConvolution:
    def __init__(self, library):
        self.library=C.CDLL(str(Path(library).resolve()))
        self.run=self.library.pano_fixed16_conv
        pointer=C.POINTER(C.c_uint16)
        self.run.argtypes=[pointer,C.c_size_t,pointer,C.c_size_t,pointer,C.c_size_t,C.POINTER(C.c_size_t),pointer,C.c_size_t,C.POINTER(C.c_char),C.c_size_t]
        self.run.restype=C.c_int

    def __call__(self,args,node):
        top,bottom,left,right=map(int,args['pad']);sy,sx=map(int,args['strides'])
        if top!=bottom or top!=left or top!=right or sy!=sx or tuple(args['dilations'])!=(1,1) or str(args['pad_type']) not in ('valid','custom'):
            raise ValueError('Unsupported C++ convolution geometry')
        x,w,b=[np.ascontiguousarray(args[k],dtype=np.float16) for k in ('x','weight','bias')]
        if x.shape[0]!=1 or w.shape[2]!=w.shape[3]:raise ValueError('Unsupported C++ tensor shape')
        geometry=(C.c_size_t*8)(x.shape[3],x.shape[2],x.shape[1],w.shape[0],w.shape[2],sy,top,int(args['groups']))
        out=np.empty(node['shape'],dtype=np.float16);error=C.create_string_buffer(512)
        pointer=C.POINTER(C.c_uint16)
        status=self.run(x.ctypes.data_as(pointer),x.size,w.ctypes.data_as(pointer),w.size,b.ctypes.data_as(pointer),b.size,
                        geometry,out.ctypes.data_as(pointer),out.size,error,len(error))
        if status:raise RuntimeError(node['name']+': '+error.value.decode())
        return out


class CppUpsampling:
    def __init__(self,library):
        self.library=C.CDLL(str(Path(library).resolve()))
        self.run=self.library.pano_fixed16_upsample
        pointer=C.POINTER(C.c_uint16)
        self.run.argtypes=[pointer,C.c_size_t,C.c_size_t,C.c_size_t,C.c_size_t,pointer,C.c_size_t,C.POINTER(C.c_char),C.c_size_t]
        self.run.restype=C.c_int

    def __call__(self,args,node):
        x=np.ascontiguousarray(args['x'],dtype=np.float16)
        if x.ndim!=4 or x.shape[0]!=1 or not bool(args['align_corners']) or tuple(node['shape'])!=(1,x.shape[1],2*x.shape[2],2*x.shape[3]):
            raise ValueError('Unsupported C++ upsample geometry')
        out=np.empty(node['shape'],dtype=np.float16);error=C.create_string_buffer(512)
        pointer=C.POINTER(C.c_uint16)
        status=self.run(x.ctypes.data_as(pointer),x.size,x.shape[3],x.shape[2],x.shape[1],out.ctypes.data_as(pointer),out.size,error,len(error))
        if status:raise RuntimeError(node['name']+': '+error.value.decode())
        return out


class CppElementwise:
    def __init__(self,library):
        self.library=C.CDLL(str(Path(library).resolve()))
        self.run=self.library.pano_fixed16_elementwise
        fp=C.POINTER(C.c_float);hp=C.POINTER(C.c_uint16)
        self.run.argtypes=[fp,C.c_size_t,fp,C.c_size_t,C.c_int,hp,C.c_size_t,C.POINTER(C.c_char),C.c_size_t]
        self.run.restype=C.c_int

    def __call__(self,args,node):
        operations={'cast':0,'add':1,'sub':2,'mul':3,'relu':4,'concat':5}
        if node['dtype']!='fp16' or node['op'] not in operations:raise ValueError('Unsupported elementwise node')
        if node['op']=='concat':
            if int(args['axis'])!=1 or bool(args['interleave']) or len(args['values'])!=2:
                raise ValueError('Unsupported concatenation')
            x,b=args['values']
            if x.ndim!=4 or b.ndim!=4 or x.shape[0]!=1 or b.shape[0]!=1 or x.shape[2:]!=b.shape[2:]:
                raise ValueError('Unsupported concatenation shape')
        else:x,b=args['x'],args.get('y',np.empty(0,np.float32))
        x=np.ascontiguousarray(x,dtype=np.float32);b=np.ascontiguousarray(b,dtype=np.float32)
        out=np.empty(node['shape'],dtype=np.float16);error=C.create_string_buffer(512)
        fp=C.POINTER(C.c_float);hp=C.POINTER(C.c_uint16)
        status=self.run(x.ctypes.data_as(fp),x.size,b.ctypes.data_as(fp),b.size,operations[node['op']],out.ctypes.data_as(hp),out.size,error,len(error))
        if status:raise RuntimeError(node['name']+': '+error.value.decode())
        return out
