#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct P { uint w, h, red, sx, sy; float scale; };
struct Term { uint source; float weight; };
uint reflect(int x, uint n) {
    int period = 2 * (int(n) - 1);
    x = (x % period + period) % period;
    return uint(x < int(n) ? x : period - x);
}
kernel void pyramid(constant P& p [[buffer(0)]], device const uchar4* input [[buffer(1)]],
                    device uchar4* output [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.w / 2 || g.y >= p.h / 2) return;
    uint4 total(0); uint taps[5] = {1,4,6,4,1};
    for (int y=-2; y<=2; ++y) {
        uint4 row(0);
        for (int x=-2; x<=2; ++x)
            row += uint4(input[reflect(int(g.y)*2+y,p.h)*p.w + reflect(int(g.x)*2+x,p.w)]) * taps[x+2];
        total += row * taps[y+2];
    }
    output[g.y*(p.w/2)+g.x] = uchar4((total+128)>>8);
}
kernel void areaPack(constant P& p [[buffer(0)]], device const uchar4* input [[buffer(1)]],
                     device uchar4* output [[buffer(2)]], device float* color [[buffer(3)]],
                     device float* mask [[buffer(4)]], device const uint* xi [[buffer(5)]],
                     device const Term* xt [[buffer(6)]], device const uint* yi [[buffer(7)]],
                     device const Term* yt [[buffer(8)]], uint2 g [[thread_position_in_grid]]) {
    if(g.x>=768 || g.y>=96) return;
    uchar4 pixel;
    if (p.sx && p.sy) {
        uint4 sum(0);
        for(uint y=0;y<p.sy;++y) for(uint x=0;x<p.sx;++x)
            sum+=uint4(input[(g.y*p.sy+y)*(p.w/2)+g.x*p.sx+x]);
        pixel = p.sx==2 && p.sy==2 ? uchar4((sum+2)>>2) : uchar4(rint(float4(sum)*p.scale));
    } else {
        float4 sum(0);
        for(uint y=yi[g.y];y<yi[g.y+1];++y) {
            float4 row(0);
            for(uint x=xi[g.x];x<xi[g.x+1];++x) {
                float4 product=float4(input[yt[y].source*(p.w/2)+xt[x].source])*xt[x].weight;
                row=row+product;
            }
            float4 product=row*yt[y].weight;
            sum=sum+product;
        }
        pixel=uchar4(clamp(rint(sum),0.0f,255.0f));
    }
    uint at=g.y*768+g.x;
    output[at]=pixel;
    for(uint c=0;c<3;++c) {
        uint component=c==1 ? 1 : (c==0 ? p.red : 2-p.red);
        color[c*73728+at]=fma(float(pixel[component]),float(2.0f/255.0f),-1.0f);
        mask[c*73728+at]=float(pixel.w)*float(1.0f/255.0f);
    }
}

struct U { uint w,h,sc,sy,sx,halfType; };
kernel void unpack(constant U& p [[buffer(0)]], device const uchar* source [[buffer(1)]],
                   device uchar4* output [[buffer(2)]], device atomic_uint* bad [[buffer(3)]],
                   uint2 g [[thread_position_in_grid]]) {
    if(g.x>=p.w || g.y>=p.h)return;
    uchar4 pixel(0,0,0,255);
    for(uint c=0;c<3;++c) {
        uint at=c*p.sc+g.y*p.sy+g.x*p.sx;
        float v;
        if(p.halfType) {
            ushort bits=((device const ushort*)source)[at];
            if((bits&0x7c00)==0x7c00) atomic_store_explicit(bad,1,memory_order_relaxed);
            v=float(as_type<half>(bits));
        } else {
            uint bits=((device const uint*)source)[at];
            if((bits&0x7f800000)==0x7f800000) atomic_store_explicit(bad,1,memory_order_relaxed);
            v=as_type<float>(bits);
        }
        float product=v*127.5f;
        float value=product+127.5f;
        uint integer=!(value>0.0f) ? 0 : value>=4294967296.0f ? 0xffffffffu : uint(value);
        pixel[2-c]=uchar(integer&255);
    }
    output[g.y*p.w+g.x]=pixel;
}

kernel void packHigh(constant P& p [[buffer(0)]], device const uchar4* input [[buffer(1)]],
                     device float* output [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if(g.x>=p.w || g.y>=p.h)return;
    uint at=g.y*p.w+g.x;uchar4 pixel=input[at];
    for(uint c=0;c<3;++c) {
        uint component=c==1 ? 1 : c==0 ? p.red : 2-p.red;
        output[c*p.w*p.h+at]=fma(float(pixel[component]),float(2.0f/255.0f),-1.0f);
    }
}
