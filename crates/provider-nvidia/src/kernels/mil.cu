// SPDX-License-Identifier: LicenseRef-Proprietary
//
// CoreML MIL 图的 CUDA 算子库。每个 kernel 对应 MIL 的一个算子语义，
// 张量一律密集行主序 NCHW（任意维数按 flat + shape/stride 描述）。
// fp16 路径用 __half 存储、float 累加（ANe/GPU 的 fp16 存储语义），
// 由模板参数 H 选择；fp32 路径 H=0。
//
// 编译：nvrtc --gpu-architecture=compute_75 --std=c++14（PTX，驱动 JIT 到本机 SM）。
// 产物 mil.ptx 随 crate 嵌入（include_bytes!）。改了本文件后必须重编 PTX：
//   nvrtcCreateProgram/CompileProgram（头文件搜索路径加 CUDA runtime 的 include/，
//   cuda_fp16.h 在那里），nvrtcGetPTX 写出 mil.ptx。PTX 文本以 NUL 结尾交给
//   cuModuleLoadData，驱动内置 JIT（libnvidia-ptxjitcompiler）编到本机 SM。

#include <cuda_fp16.h>

#define PANO_INF __int_as_float(0x7f800000)

typedef unsigned long long u64;
typedef long long i64;

template<int H> struct Ty { typedef float T; };
template<> struct Ty<1> { typedef __half T; };

__device__ __forceinline__ float ld(const float* p, i64 i) { return p[i]; }
__device__ __forceinline__ float ld(const __half* p, i64 i) { return __half2float(p[i]); }
__device__ __forceinline__ void st(float* p, i64 i, float v) { p[i]=v; }
__device__ __forceinline__ void st(__half* p, i64 i, float v) { p[i]=__float2half(v); }

#define DEV __device__ __forceinline__

DEV i64 numel(const i64* shape, int n) {
    i64 r=1; for(int i=0;i<n;++i) r*=shape[i]; return r;
}

// flat 下标 → 各维坐标（最后一维最快）
DEV void unrank(i64 flat, const i64* shape, int n, i64* out) {
    for(int i=n-1;i>=0;--i){ out[i]=flat%shape[i]; flat/=shape[i]; }
}

// 广播：把输出坐标映射到输入 flat（输入维为 1 的取 0；输入维数少于输出时右对齐）
DEV i64 bcast_index(const i64* coord, const i64* oshape, const i64* ishape, int on, int in_) {
    i64 idx=0;
    int off=on-in_;
    for(int i=0;i<in_;++i){
        i64 c = ishape[i]==1 ? 0 : coord[off+i];
        idx = idx*ishape[i] + c;
    }
    return idx;
}

DEV int refl_idx(int i, int size) {
    if(size==1) return 0;
    int period=2*(size-1);
    i=abs(i)%period;
    return i>=size?period-i:i;
}

// ---------------------------------------------------------------------------
// C 入口（extern "C"，模板实例化 fp16 / fp32 两份）
// ---------------------------------------------------------------------------
#define INST_BINARY(H, name) \
extern "C" __global__ void name(const void* a, const void* b, void* out, \
    const i64* ashape, const i64* bshape, const i64* oshape, int an, int bn, int on, int op, i64 total) { \
    binary_kernel<H><<<1,1>>>(a,b,out,ashape,bshape,oshape,an,bn,on,op,total); }

// 上面这种嵌套 launch 不行——直接用宏定义显式实例化的 __global__ 包装。
#undef INST_BINARY

#define WRAP2(H, suffix) \
extern "C" __global__ void binary_##suffix(const void* a, const void* b, void* out, \
    const i64* ashape, const i64* bshape, const i64* oshape, int an, int bn, int on, int op, i64 total) { \
    typedef typename Ty<H>::T T; \
    const T* A=(const T*)a; const T* B=(const T*)b; T* O=(T*)out; \
    i64 i = (i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; \
    i64 coord[8]; unrank(i, oshape, on, coord); \
    i64 ia=bcast_index(coord, oshape, ashape, on, an); \
    i64 ib=bcast_index(coord, oshape, bshape, on, bn); \
    float x=ld(A,ia), y=ld(B,ib), r; \
    switch(op){ case 0: r=x*y; break; case 1: r=x+y; break; case 2: r=x-y; break; default: r=x/y; break; } \
    st(O,i,r); \
} \
extern "C" __global__ void unary_##suffix(const void* in, void* out, i64 total, int op, float alpha, float beta) { \
    typedef typename Ty<H>::T T; \
    const T* A=(const T*)in; T* O=(T*)out; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; \
    float x=ld(A,i), r; \
    switch(op){ \
        case 1: r=fmaxf(x,0.0f); break; \
        case 2: r=x>=0.0f?x:x*alpha; break; \
        case 3: r=fminf(fmaxf(x,alpha),beta); break; \
        case 4: r=ceilf(x); break; \
        case 5: r=0.5f*x*(1.0f+erff(x*0.70710678118654752440f)); break; \
        case 6: { float t=0.79788456080286535588f*(x+0.044715f*x*x*x); r=0.5f*x*(1.0f+tanhf(t)); break; } \
        case 8: r=-x; break; \
        default: r=x; break; \
    } \
    st(O,i,r); \
} \
extern "C" __global__ void fill_##suffix(void* out, float value, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; st((T*)out,i,value); \
} \
extern "C" __global__ void copy_##suffix(const void* in, void* out, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; st((T*)out,i,ld((const T*)in,i)); \
} \
extern "C" __global__ void cast_to_bool_##suffix(const void* in, unsigned char* out, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; out[i]= ld((const T*)in,i)!=0.0f ? 1:0; \
} \
extern "C" __global__ void cast_from_bool_##suffix(const unsigned char* in, void* out, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; st((T*)out, i, in[i]?1.0f:0.0f); \
} \
extern "C" __global__ void tile_##suffix(const void* in, void* out, const i64* ishape, const i64* reps, int n, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; \
    i64 coord[8]; i64 oshape[8]; \
    for(int d=0;d<n;++d) oshape[d]=ishape[d]*reps[d]; \
    unrank(i,oshape,n,coord); \
    i64 idx=0; \
    for(int d=0;d<n;++d) idx=idx*ishape[d]+coord[d]%ishape[d]; \
    st((T*)out,i,ld((const T*)in,idx)); \
} \
extern "C" __global__ void gather_##suffix(const void* in, const int* indices, void* out, \
    const i64* ishape, const i64* idxshape, int in_n, int idx_n, int axis, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; \
    i64 oshape[16]; int on=0; \
    for(int d=0;d<axis;++d) oshape[on++]=ishape[d]; \
    for(int d=0;d<idx_n;++d) oshape[on++]=idxshape[d]; \
    for(int d=axis+1;d<in_n;++d) oshape[on++]=ishape[d]; \
    i64 coord[16]; unrank(i,oshape,on,coord); \
    i64 ii=0; \
    for(int d=0;d<idx_n;++d) ii=ii*idxshape[d]+coord[axis+d]; \
    i64 sel=indices[ii]; \
    i64 idx=0; \
    for(int d=0;d<axis;++d) idx=idx*ishape[d]+coord[d]; \
    idx=idx*ishape[axis]+sel; \
    for(int d=axis+1;d<in_n;++d) idx=idx*ishape[d]+coord[axis+idx_n+(d-axis-1)]; \
    st((T*)out,i,ld((const T*)in,idx)); \
} \
extern "C" __global__ void scatter_update_##suffix(const int* indices, const void* updates, void* out, i64 total, i64 slice) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; \
    i64 row=i/slice, col=i%slice; \
    st((T*)out,(i64)indices[row]*slice+col,ld((const T*)updates,i)); \
} \
extern "C" __global__ void transpose_##suffix(const void* in, void* out, const i64* ishape, const int* perm, int n, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; \
    i64 oshape[8]; \
    for(int d=0;d<n;++d) oshape[d]=ishape[perm[d]]; \
    i64 coord[8]; unrank(i,oshape,n,coord); \
    i64 ic[8]; \
    for(int d=0;d<n;++d) ic[perm[d]]=coord[d]; \
    i64 idx=0; \
    for(int d=0;d<n;++d) idx=idx*ishape[d]+ic[d]; \
    st((T*)out,i,ld((const T*)in,idx)); \
} \
extern "C" __global__ void slice_##suffix(const void* in, void* out, const i64* ishape, \
    const i64* begin, const int* map, int in_n, int on, const i64* oshape, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; \
    i64 coord[8]; unrank(i,oshape,on,coord); \
    i64 ic[8]; int k=0; \
    for(int d=0;d<in_n;++d){ if(map[d]<0) ic[d]=begin[d]; else ic[d]=begin[d]+coord[k++]; } \
    i64 idx=0; \
    for(int d=0;d<in_n;++d) idx=idx*ishape[d]+ic[d]; \
    st((T*)out,i,ld((const T*)in,idx)); \
} \
extern "C" __global__ void concat_copy_##suffix(const void* in, void* out, const i64* ishape, \
    const i64* oshape, int n, int axis, i64 offset, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; \
    i64 coord[8]; unrank(i,ishape,n,coord); \
    coord[axis]+=offset; \
    i64 idx=0; \
    for(int d=0;d<n;++d) idx=idx*oshape[d]+coord[d]; \
    st((T*)out,idx,ld((const T*)in,i)); \
} \
extern "C" __global__ void stack_copy_##suffix(const void* in, void* out, i64 inner, \
    int nstack, i64 slot, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; \
    i64 o=i/inner, c=i%inner; \
    st((T*)out,(o*nstack+slot)*inner+c,ld((const T*)in,i)); \
} \
extern "C" __global__ void conv2d_##suffix(const void* x, const void* w, const void* bias, void* out, \
    int N, int C, int Hh, int W, int OC, int KH, int KW, int sy, int sx, int dy, int dx, \
    int pl, int pt, int groups, int OH, int OW) { \
    typedef typename Ty<H>::T T; \
    const T* X=(const T*)x; const T* Wt=(const T*)w; const T* B=(const T*)bias; T* O=(T*)out; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    i64 total=(i64)N*OC*OH*OW; \
    if(i>=total) return; \
    int ow=i%OW; i64 r=i/OW; \
    int oh=r%OH; r/=OH; \
    int oc=r%OC; int n=r/OC; \
    int g=oc/(OC/groups); \
    int icg=C/groups; \
    float acc = B ? ld(B,oc) : 0.0f; \
    int ih0=oh*sy-pt, iw0=ow*sx-pl; \
    for(int ic=0;ic<icg;++ic){ \
        const T* xp = X + (((i64)n*C + g*icg+ic)*Hh)*W; \
        const T* wp = Wt + ((i64)oc*icg+ic)*KH*KW; \
        for(int ky=0;ky<KH;++ky){ \
            int ih=ih0+ky*dy; \
            if(ih<0||ih>=Hh) continue; \
            for(int kx=0;kx<KW;++kx){ \
                int iw=iw0+kx*dx; \
                if(iw<0||iw>=W) continue; \
                acc += ld(xp,(i64)ih*W+iw)*ld(wp,ky*KW+kx); \
            } \
        } \
    } \
    st(O,i,acc); \
} \
extern "C" __global__ void pool2d_##suffix(const void* x, void* out, \
    int N, int C, int Hh, int W, int KH, int KW, int sy, int sx, int pl, int pt, int OH, int OW, int is_avg) { \
    typedef typename Ty<H>::T T; \
    const T* X=(const T*)x; T* O=(T*)out; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    i64 total=(i64)N*C*OH*OW; \
    if(i>=total) return; \
    int ow=i%OW; i64 r=i/OW; \
    int oh=r%OH; r/=OH; \
    int c=r%C; int n=r/C; \
    const T* xp = X + (((i64)n*C+c)*Hh)*W; \
    float acc = is_avg?0.0f:-PANO_INF; \
    int ih0=oh*sy-pt, iw0=ow*sx-pl; \
    for(int ky=0;ky<KH;++ky){ \
        int ih=ih0+ky; \
        for(int kx=0;kx<KW;++kx){ \
            int iw=iw0+kx; \
            float v; \
            if(ih<0||ih>=Hh||iw<0||iw>=W) v=is_avg?0.0f:-PANO_INF; \
            else v=ld(xp,(i64)ih*W+iw); \
            acc = is_avg ? acc+v : fmaxf(acc,v); \
        } \
    } \
    if(is_avg) acc/= (float)(KH*KW); \
    st(O,i,acc); \
} \
extern "C" __global__ void upsample_nearest_##suffix(const void* x, void* out, int NC, int Hh, int W, \
    int OH, int OW, float sh, float sw) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    i64 total=(i64)NC*OH*OW; \
    if(i>=total) return; \
    int ow=i%OW; i64 r=i/OW; \
    int oh=r%OH; int nc=r/OH; \
    int ih=min((int)floorf(oh/sh),Hh-1); \
    int iw=min((int)floorf(ow/sw),W-1); \
    st((T*)out,i,ld((const T*)x,((i64)nc*Hh+ih)*W+iw)); \
} \
extern "C" __global__ void upsample_bilinear_##suffix(const void* x, void* out, int NC, int Hh, int W, \
    int OH, int OW, int align_corners) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    i64 total=(i64)NC*OH*OW; \
    if(i>=total) return; \
    int ow=i%OW; i64 r=i/OW; \
    int oh=r%OH; int nc=r/OH; \
    float fy,fx; \
    if(align_corners){ \
        fy = OH>1 ? oh*(float)(Hh-1)/(OH-1) : 0.0f; \
        fx = OW>1 ? ow*(float)(W-1)/(OW-1) : 0.0f; \
    } else { \
        fy = (oh+0.5f)*Hh/OH-0.5f; \
        fx = (ow+0.5f)*W/OW-0.5f; \
    } \
    fy=fminf(fmaxf(fy,0.0f),(float)(Hh-1)); \
    fx=fminf(fmaxf(fx,0.0f),(float)(W-1)); \
    int y0=(int)floorf(fy), x0=(int)floorf(fx); \
    int y1=min(y0+1,Hh-1), x1=min(x0+1,W-1); \
    float ty=fy-y0, tx=fx-x0; \
    const T* xp=(const T*)x+(i64)nc*Hh*W; \
    float v00=ld(xp,(i64)y0*W+x0), v01=ld(xp,(i64)y0*W+x1); \
    float v10=ld(xp,(i64)y1*W+x0), v11=ld(xp,(i64)y1*W+x1); \
    float top=v00+(v01-v00)*tx, bot=v10+(v11-v10)*tx; \
    st((T*)out,i,top+(bot-top)*ty); \
} \
extern "C" __global__ void resample_##suffix(const void* x, const void* coords, void* out, \
    int N, int C, int Hh, int W, int OH, int OW, int mode, int padding, float pv, int coords_fp16) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    i64 total=(i64)N*C*OH*OW; \
    if(i>=total) return; \
    int ow=i%OW; i64 r=i/OW; \
    int oh=r%OH; r/=OH; \
    int c=r%C; int n=r/C; \
    i64 co=((i64)n*OH+oh)*OW*2+ow*2; \
    float gx,gy; \
    if(coords_fp16!=0){ gx=ld((const __half*)coords,co); gy=ld((const __half*)coords,co+1); } \
    else { gx=ld((const float*)coords,co); gy=ld((const float*)coords,co+1); } \
    if(mode==0){ gx=(gx+1.0f)*(W-1)*0.5f; gy=(gy+1.0f)*(Hh-1)*0.5f; } \
    else if(mode==1){ gx=((gx+1.0f)*W-1.0f)*0.5f; gy=((gy+1.0f)*Hh-1.0f)*0.5f; } \
    int x0=(int)floorf(gx), y0=(int)floorf(gy); \
    int x1=x0+1, y1=y0+1; \
    float tx=gx-x0, ty=gy-y0; \
    bool mx0=true,my0=true,mx1=true,my1=true; \
    if(padding==1){ \
        mx0=x0>=0&&x0<W; mx1=x1>=0&&x1<W; \
        my0=y0>=0&&y0<Hh; my1=y1>=0&&y1<Hh; \
        x0=max(0,min(x0,W-1)); x1=max(0,min(x1,W-1)); \
        y0=max(0,min(y0,Hh-1)); y1=max(0,min(y1,Hh-1)); \
    } else if(padding==2){ \
        x0=refl_idx(x0,W); x1=refl_idx(x1,W); \
        y0=refl_idx(y0,Hh); y1=refl_idx(y1,Hh); \
    } else { \
        x0=max(0,min(x0,W-1)); x1=max(0,min(x1,W-1)); \
        y0=max(0,min(y0,Hh-1)); y1=max(0,min(y1,Hh-1)); \
    } \
    const T* xp=(const T*)x+((i64)n*C+c)*Hh*W; \
    float v00=(mx0&&my0)?ld(xp,(i64)y0*W+x0):pv; \
    float v01=(mx1&&my0)?ld(xp,(i64)y0*W+x1):pv; \
    float v10=(mx0&&my1)?ld(xp,(i64)y1*W+x0):pv; \
    float v11=(mx1&&my1)?ld(xp,(i64)y1*W+x1):pv; \
    float top=v00+(v01-v00)*tx, bot=v10+(v11-v10)*tx; \
    st((T*)out,i,top+(bot-top)*ty); \
} \
extern "C" __global__ void pad2d_##suffix(const void* x, void* out, int NC, int Hh, int W, \
    int OH, int OW, int pl, int pt, int reflect, float cv) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    i64 total=(i64)NC*OH*OW; \
    if(i>=total) return; \
    int ow=i%OW; i64 r=i/OW; \
    int oh=r%OH; int nc=r/OH; \
    int ih=oh-pt, iw=ow-pl; \
    const T* xp=(const T*)x+(i64)nc*Hh*W; \
    float v; \
    if(reflect!=0){ ih=refl_idx(ih,Hh); iw=refl_idx(iw,W); v=ld(xp,(i64)ih*W+iw); } \
    else { if(ih<0||ih>=Hh||iw<0||iw>=W) v=cv; else v=ld(xp,(i64)ih*W+iw); } \
    st((T*)out,i,v); \
} \
extern "C" __global__ void linear_##suffix(const void* x, const void* w, const void* bias, void* out, \
    i64 rows, int K, int J) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    i64 total=rows*J; \
    if(i>=total) return; \
    int j=i%J; i64 row=i/J; \
    const T* xp=(const T*)x+row*K; \
    const T* wp=(const T*)w+(i64)j*K; \
    float acc = bias?ld((const T*)bias,j):0.0f; \
    for(int k=0;k<K;++k) acc+=ld(xp,k)*ld(wp,k); \
    st((T*)out,i,acc); \
} \
extern "C" __global__ void matmul_##suffix(const void* a, const void* b, void* out, \
    i64 B, int M, int K, int J, int tx, int ty) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    i64 total=B*M*J; \
    if(i>=total) return; \
    int j=i%J; i64 r=i/J; \
    int m=r%M; i64 batch=r/M; \
    const T* ap=(const T*)a+batch*M*K; \
    const T* bp=(const T*)b+batch*K*J; \
    float acc=0.0f; \
    for(int k=0;k<K;++k){ \
        float av = tx!=0 ? ld(ap,(i64)k*M+m) : ld(ap,(i64)m*K+k); \
        float bv = ty!=0 ? ld(bp,(i64)j*K+k) : ld(bp,(i64)k*J+j); \
        acc+=av*bv; \
    } \
    st((T*)out,i,acc); \
} \
extern "C" __global__ void softmax_##suffix(const void* x, void* out, i64 rows, int D, i64 inner) { \
    typedef typename Ty<H>::T T; \
    i64 row=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(row>=rows) return; \
    i64 o=row/inner, c=row%inner; \
    const T* xp=(const T*)x+(o*D)*inner+c; \
    T* op=(T*)out+(o*D)*inner+c; \
    float m=-PANO_INF; \
    for(int d=0;d<D;++d) m=fmaxf(m,ld(xp,(i64)d*inner)); \
    float sum=0.0f; \
    for(int d=0;d<D;++d) sum+=expf(ld(xp,(i64)d*inner)-m); \
    float inv=1.0f/sum; \
    for(int d=0;d<D;++d) st(op,(i64)d*inner,expf(ld(xp,(i64)d*inner)-m)*inv); \
} \
extern "C" __global__ void layer_norm_##suffix(const void* x, const void* gamma, const void* beta, \
    void* out, i64 rows, int D, float eps) { \
    typedef typename Ty<H>::T T; \
    i64 row=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(row>=rows) return; \
    const T* xp=(const T*)x+row*D; \
    T* op=(T*)out+row*D; \
    float mean=0.0f; \
    for(int d=0;d<D;++d) mean+=ld(xp,d); \
    mean/=D; \
    float var=0.0f; \
    for(int d=0;d<D;++d){ float t=ld(xp,d)-mean; var+=t*t; } \
    var/=D; \
    float inv=rsqrtf(var+eps); \
    for(int d=0;d<D;++d) \
        st(op,d,(ld(xp,d)-mean)*inv*ld((const T*)gamma,d)+ld((const T*)beta,d)); \
} \
extern "C" __global__ void batch_norm_##suffix(const void* x, const void* mean, const void* var, \
    const void* gamma, const void* beta, void* out, int N, int C, i64 HW, float eps) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    i64 total=(i64)N*C*HW; \
    if(i>=total) return; \
    int c=(i/HW)%C; \
    float inv=rsqrtf(ld((const T*)var,c)+eps); \
    float v=(ld((const T*)x,i)-ld((const T*)mean,c))*inv*ld((const T*)gamma,c)+ld((const T*)beta,c); \
    st((T*)out,i,v); \
} \
extern "C" __global__ void split_copy_##suffix(const void* in, void* out, i64 outer, \
    i64 size, i64 inner, i64 full, i64 offset, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; \
    i64 c=i%inner; i64 r=i/inner; \
    i64 s=r%size; i64 o=r/size; \
    st((T*)out,i,ld((const T*)in,(o*full+offset+s)*inner+c)); \
} \
extern "C" __global__ void reduce_sum_##suffix(const void* x, void* out, const i64* ishape, \
    int n, int axis, i64 total) { \
    typedef typename Ty<H>::T T; \
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x; \
    if(i>=total) return; \
    i64 oshape[8]; int on=0; \
    for(int d=0;d<n;++d) if(d!=axis) oshape[on++]=ishape[d]; \
    i64 coord[8]; unrank(i,oshape,on,coord); \
    i64 base=0; int k=0; \
    i64 stride_after=1; \
    for(int d=axis+1;d<n;++d) stride_after*=ishape[d]; \
    for(int d=0;d<axis;++d) base=base*ishape[d]+coord[k++]; \
    base=base*ishape[axis]*stride_after; \
    i64 tail=0; \
    for(int d=axis+1;d<n;++d) tail=tail*ishape[d]+coord[k++]; \
    float acc=0.0f; \
    for(int a=0;a<ishape[axis];++a) \
        acc+=ld((const T*)x, base+(i64)a*stride_after+tail); \
    st((T*)out,i,acc); \
}

WRAP2(1, h)
WRAP2(0, f)


extern "C" __global__ void cast_f_to_h(const float* in, __half* out, i64 total) {
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total) return;
    out[i]=__float2half(in[i]);
}
extern "C" __global__ void cast_h_to_f(const __half* in, float* out, i64 total) {
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total) return;
    out[i]=__half2float(in[i]);
}


extern "C" __global__ void copy_u8(const unsigned char* in, unsigned char* out, i64 total) {
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total) return;
    out[i]=in[i];
}
extern "C" __global__ void slice_u8(const unsigned char* in, unsigned char* out, const i64* ishape,
    const i64* begin, const int* map, int in_n, int on, const i64* oshape, i64 total) {
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total) return;
    i64 coord[8]; unrank(i,oshape,on,coord);
    i64 ic[8]; int k=0;
    for(int d=0;d<in_n;++d){ if(map[d]<0) ic[d]=begin[d]; else ic[d]=begin[d]+coord[k++]; }
    i64 idx=0;
    for(int d=0;d<in_n;++d) idx=idx*ishape[d]+ic[d];
    out[i]=in[idx];
}
extern "C" __global__ void concat_copy_u8(const unsigned char* in, unsigned char* out, const i64* ishape,
    const i64* oshape, int n, int axis, i64 offset, i64 total) {
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total) return;
    i64 coord[8]; unrank(i,ishape,n,coord);
    coord[axis]+=offset;
    i64 idx=0;
    for(int d=0;d<n;++d) idx=idx*oshape[d]+coord[d];
    out[idx]=in[i];
}
extern "C" __global__ void cast_from_bool_u8(const unsigned char* in, unsigned char* out, i64 total) {
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total) return;
    out[i]=in[i]?1:0;
}

extern "C" __global__ void logical_not_u8(const unsigned char* in, unsigned char* out, i64 total) {
    i64 i=(i64)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total) return;
    out[i]=in[i]?0:1;
}
