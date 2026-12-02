#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
constant uint W=768,H=96,N=73728;
struct P {uint w,h,slot,axis,taps,col_begin,col_count;};
uint reflectIndex(int x,uint n) {int period=2*(int(n)-1); x=(x%period+period)%period;return uint(x<int(n)?x:period-x);}
float samplePlane(device const float* a,float2 q,uint w,uint h) {
 q=clamp(q,float2(0),float2(w-1,h-1));uint2 lo=uint2(floor(q)),hi=min(lo+1,uint2(w-1,h-1));float2 d=q-float2(lo);
 float top=a[lo.y*w+lo.x]*(1-d.x)+a[lo.y*w+hi.x]*d.x;
 float bottom=a[hi.y*w+lo.x]*(1-d.x)+a[hi.y*w+hi.x]*d.x;
 return top*(1-d.y)+bottom*d.y;
}
float2 grid(float2 f,uint2 g) {float2 q=f*0.5f+float2(g);return (q*float2(1.0f/767,1.0f/95))*2-1;}
kernel void initialize(constant P& p [[buffer(0)]],device const float* flow [[buffer(1)]],device const float* mask [[buffer(2)]],device float* faded [[buffer(3)]],device float* cleared [[buffer(4)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y>=H)return;uint i=g.y*W+g.x;float weight=p.slot==0?min(float(g.y),47.0f)/47.0f:1.0f-float(max(int(g.y)-48,0))/47.0f;
 for(uint c=0;c<2;++c)faded[c*N+i]=flow[c*N+i]*weight;
 for(uint c=0;c<3;++c)cleared[c*N+i]=((p.slot==0&&g.y>=70)||(p.slot==1&&g.y<28))?0:mask[c*N+i];
}
kernel void sampleMask(constant P& p [[buffer(0)]],device const float* flow [[buffer(1)]],device const float* mask [[buffer(2)]],device float* out [[buffer(3)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y>=H)return;uint i=g.y*W+g.x;float2 q=grid(float2(flow[i],flow[N+i]),g);q=((q+1)*float2(W,H)-1)*0.5f;
 for(uint c=0;c<3;++c){float v=samplePlane(mask+c*N,q,W,H);out[c*N+i]=p.axis?clamp(ceil(v),0.0f,1.0f):v;}
}
kernel void erode(constant P& p [[buffer(0)]],device const float* a [[buffer(1)]],device float* out [[buffer(2)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y>=H)return;
 // Core ML selects the nearest pooled texel at the destination pixel center.
 uint x=(2*g.x+1)*(W-6)/(2*W), y=(2*g.y+1)*(H-6)/(2*H);
 for(uint c=0;c<3;++c){float v=INFINITY;for(uint dy=0;dy<7;++dy)for(uint dx=0;dx<7;++dx)v=min(v,a[c*N+(y+dy)*W+x+dx]);out[c*N+g.y*W+g.x]=v;}
}
kernel void repair(constant P& p [[buffer(0)]],device const float* a [[buffer(1)]],device const float* b [[buffer(2)]],device const float* m [[buffer(3)]],device float* out [[buffer(4)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y)return;float sa=0,sb=0,sm=0;for(uint y=0;y<H;++y){sa+=a[y*W+g.x];sb+=b[y*W+g.x];sm+=m[y*W+g.x];}
 float overflow=max((96-sb)-sa,0.0f);float num=((overflow*0.5f)*1.2f)*1.5f;float own=p.slot==0?sa:sb;
 float ratio=min(num/(clamp(sm-own,0.0f,100000.0f)+0.001f),1.0f);
 for(uint c=0;c<2;++c)for(uint y=0;y<H;++y)out[c*N+y*W+g.x]=1-ratio;
}
kernel void blur(constant P& p [[buffer(0)]],device const float* a [[buffer(1)]],device const float* taps [[buffer(2)]],device float* out [[buffer(3)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y>=H)return;for(uint c=0;c<p.slot;++c){float v=0;for(uint k=0;k<p.taps;++k){int delta=int(k)-int(p.taps/2);uint x=p.axis?g.x:reflectIndex(int(g.x)+delta,W);uint y=p.axis?reflectIndex(int(g.y)+delta,H):g.y;v+=taps[k]*a[c*N+y*W+x];}out[c*N+g.y*W+g.x]=v;}
}
kernel void repairedFlow(constant P& p [[buffer(0)]],device const float* a [[buffer(1)]],device const float* repair [[buffer(2)]],device float* out [[buffer(3)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=W||g.y>=H)return;uint i=g.y*W+g.x;for(uint c=0;c<2;++c){float v=a[c*N+i]*repair[c*N+i];if(g.x>=761){float t=float(g.x-761)/6;uint left=c*N+g.y*W;v=t*(a[left]*repair[left])+(1-t)*v;}out[c*N+i]=v;}
}
float normalizedGrid(device const float* flow,uint c,uint x,uint y) {float coord=c?float(y):float(x);float q=flow[c*N+y*W+x]*0.5f+coord;return ((q*(c?1.0f/95:1.0f/767))*2)-1;}
float upGrid(device const float* a,uint c,float2 q) {uint2 lo=uint2(q),hi=min(lo+1,uint2(W-1,H-1));float2 d=q-float2(lo);float u=normalizedGrid(a,c,lo.x,lo.y)*(1-d.x)+normalizedGrid(a,c,hi.x,lo.y)*d.x;float b=normalizedGrid(a,c,lo.x,hi.y)*(1-d.x)+normalizedGrid(a,c,hi.x,hi.y)*d.x;return u*(1-d.y)+b*d.y;}
float mirror(float x,uint n) {float hi=float(n-1);float t=fmod(abs(x),2*hi);return min(t,2*hi-t);}
uchar quantize(float v){float value=v*127.5f+127.5f;uint i=!(value>0)?0:value>=4294967296.0f?0xffffffffu:uint(value);return uchar(i&255);}
float3 color(uchar4 v){return fma(float3(v.xyz),float3(2.0f/255.0f),float3(-1));}
kernel void warpImage(constant P& p [[buffer(0)]],device const float* flow [[buffer(1)]],device const uchar4* in [[buffer(2)]],device uchar4* out [[buffer(3)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;float2 q=float2(g)*float2(767.0f/float(p.w-1),95.0f/float(p.h-1));float2 norm=float2(upGrid(flow,0,q),upGrid(flow,1,q));float2 pos=(norm+1)*0.5f*float2(p.w-1,p.h-1);pos=float2(mirror(pos.x,p.w),mirror(pos.y,p.h));uint2 lo=uint2(pos),hi=min(lo+1,uint2(p.w-1,p.h-1));float2 d=pos-float2(lo);
 float3 top=color(in[lo.y*p.w+lo.x])*(1-d.x)+color(in[lo.y*p.w+hi.x])*d.x;float3 bot=color(in[hi.y*p.w+lo.x])*(1-d.x)+color(in[hi.y*p.w+hi.x])*d.x;float3 v=top*(1-d.y)+bot*d.y;out[g.y*p.w+g.x]=uchar4(quantize(v.x),quantize(v.y),quantize(v.z),255);
}
kernel void weight(constant P& p [[buffer(0)]],device const float* a [[buffer(1)]],device const float* b [[buffer(2)]],device const float* ramp [[buffer(3)]],device float* out [[buffer(4)]],uint2 g [[thread_position_in_grid]]){
 if(g.x>=W||g.y>=H)return;for(uint c=0;c<3;++c){uint i=c*N+g.y*W+g.x;float v=clamp(ramp[g.y]+(1-b[i]),0.0f,1.0f);float removed=v*(1-a[i]);out[i]=clamp(v-removed,0.0f,1.0f);}
}

kernel void blurBlendWeight(constant P& p [[buffer(0)]], device const float* weight [[buffer(1)]],
                            constant float* taps [[buffer(2)]], device float* output [[buffer(3)]],
                            uint2 g [[thread_position_in_grid]]) {
    if (g.x >= W || g.y >= H) return;
    for (uint channel = 0; channel < 3; ++channel) {
        float total = 0;
        for (int dy = 0; dy < 3; ++dy) {
            uint row = channel * N + reflectIndex(int(g.y) + dy - 1, H) * W;
            float sum = 0;
            for (int dx = 0; dx < 3; ++dx) {
                uint x = reflectIndex(int(g.x) + dx - 1, W);
                sum = fma(taps[dy * 3 + dx], weight[row + x], sum);
            }
            total += sum;
        }
        output[channel * N + g.y * W + g.x] = total;
    }
}

kernel void blendImage(constant P& p [[buffer(0)]],device const float* weight [[buffer(1)]],device const uchar4* a [[buffer(2)]],device const uchar4* b [[buffer(3)]],device uchar4* out [[buffer(4)]],uint2 g [[thread_position_in_grid]]){
 uint cols=p.col_count?p.col_count:p.w;if(g.x>=cols||g.y>=p.h)return;uint x=(p.col_begin+g.x)%p.w;uint i=g.y*p.w+x;float2 q=float2(float(x),float(g.y))*float2(767.0f/float(p.w-1),95.0f/float(p.h-1));float3 va=color(a[i]),vb=color(b[i]);uchar4 pixel(0,0,0,255);for(uint c=0;c<3;++c){float w=samplePlane(weight+(2-c)*N,q,W,H);pixel[c]=quantize(va[c]*w+vb[c]*(1-w));}out[i]=pixel;
}
