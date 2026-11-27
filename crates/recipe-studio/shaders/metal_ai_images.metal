
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct P { uint w,h,sw,sh,red,eye,edges,fw,fh; float sx,sy; };
float4 pixel(device const uchar4* src, uint w, uint h, float x, float y) {
 float bx=floor(x), by=floor(y); int ix=int(bx), iy=int(by);
 uint x0=uint(clamp(ix,0,int(w)-1)), x1=uint(clamp(ix+1,0,int(w)-1));
 uint y0=uint(clamp(iy,0,int(h)-1)), y1=uint(clamp(iy+1,0,int(h)-1));
 float4 a=float4(src[y0*w+x0]), b=float4(src[y0*w+x1]);
 float4 c=float4(src[y1*w+x0]), d=float4(src[y1*w+x1]);
 float4 top=fma(b-a,x-bx,a), bottom=fma(d-c,x-bx,c);
 return fma(bottom-top,y-by,top);
}
uchar4 q(float4 x) { return uchar4(round(clamp(x,0.0f,255.0f))); }
kernel void convert(constant P& p [[buffer(0)]],device const uchar4* src [[buffer(1)]],
 device uchar4* dst [[buffer(2)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 uchar4 v=src[g.y*p.w+g.x]; if(p.red==2)v=v.bgra;
 if(p.edges && ((p.eye==0 && p.h>=20 && g.y>p.h-20)||(p.eye==1 && g.y<20)))v.a=0;
 dst[g.y*p.w+g.x]=v;
}
kernel void halfsize(constant P& p [[buffer(0)]],device const uchar4* src [[buffer(1)]],
 device uchar4* dst [[buffer(2)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 float x=fma(float(g.x)+0.5f,p.sx,-0.5f), y=fma(float(g.y)+0.5f,p.sy,-0.5f);
 dst[g.y*p.w+g.x]=q(float4(half4(pixel(src,p.sw,p.sh,x,y)*(1.0f/255.0f)))*255.0f);
}
constant float gaussian[25]={
 .0144195556640625f,.0280914306640625f,.035064697265625f,.0280914306640625f,.0144195556640625f,
 .0280914306640625f,.0546875f,.06829833984375f,.0546875f,.0280914306640625f,
 .035064697265625f,.06829833984375f,.0853271484375f,.06829833984375f,.035064697265625f,
 .0280914306640625f,.0546875f,.06829833984375f,.0546875f,.0280914306640625f,
 .0144195556640625f,.0280914306640625f,.035064697265625f,.0280914306640625f,.0144195556640625f};
kernel void gauss(constant P& p [[buffer(0)]],device const uchar4* src [[buffer(1)]],
 device uchar4* dst [[buffer(2)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 float x=fma(float(g.x)+0.5f,p.sx,-0.5f), y=fma(float(g.y)+0.5f,p.sy,-0.5f); float3 rgb=0;
 for(int ky=-2;ky<=2;ky++)for(int kx=-2;kx<=2;kx++)
  rgb=fma(pixel(src,p.sw,p.sh,x+float(kx),y+float(ky)).rgb*(1.0f/255.0f),gaussian[(ky+2)*5+kx+2],rgb);
 float a=pixel(src,p.sw,p.sh,x,y).a*(1.0f/255.0f);
 dst[g.y*p.w+g.x]=q(clamp(float4(rgb,a),0.0f,1.0f)*255.0f);
}
// The warp mapping is separable before flow interpolation. Compute the exact
// per-axis divisions and clamped grid indices once instead of per pixel.
kernel void warpAxes(constant P& p [[buffer(0)]], device float4* axes [[buffer(1)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y)return;
 if(g.x<p.sw) {
  float u=precise::divide(float(g.x)+0.5f,float(p.sw));
  float x=clamp(fma(u,float(p.fw),-0.5f),0.0f,float(p.fw-1));
  uint x0=uint(floor(x)),x1=min(x0+1,p.fw-1);
  axes[g.x]=float4(u,x,float(x0),float(x1));
 }
 if(g.x<p.sh) {
  float t=precise::divide(float(g.x)+0.5f,float(p.sh));
  float y=clamp(fma(t,float(p.fh),-0.5f),0.0f,float(p.fh-1));
  uint y0=uint(floor(y)),y1=min(y0+1,p.fh-1);
  axes[p.sw+g.x]=float4(t,y,float(y0),float(y1));
 }
}
kernel void warpPair(constant P& p [[buffer(0)]], device const uchar4* srcA [[buffer(1)]],
 device uchar4* dstA [[buffer(2)]], device const uchar4* srcB [[buffer(3)]],
 device uchar4* dstB [[buffer(4)]], device const float2* flow [[buffer(5)]],
 device const float* thresholds [[buffer(6)]], device const float4* axes [[buffer(7)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 float4 ax=axes[g.x],ay=axes[p.w+g.y];
 float u=ax.x,t=ay.x,x=ax.y,y=ay.y;
 uint x0=uint(ax.z),x1=uint(ax.w),y0=uint(ay.z),y1=uint(ay.w);
 float2 a=flow[y0*p.fw+x0],b=flow[y0*p.fw+x1],c=flow[y1*p.fw+x0],d=flow[y1*p.fw+x1];
 float2 top=fma(b-a,x-float(x0),a),bottom=fma(d-c,x-float(x0),c);
 float2 f=fma(bottom-top,y-float(y0),top)*float2(p.sx,p.sy);
 // Both eyes use exactly the same interpolated flow. Keep their sampling
 // expressions separate to preserve the original arithmetic and quantization.
 float cyA=(float(p.h)+min(-f.y,thresholds[g.x]))*t;
 float cyB=fma(float(p.h),t,max(f.y,-thresholds[g.x])*(1.0f-t));
 float cxA=fma(float(p.w),u,(-f.x)*t);
 float cxB=fma(float(p.w),u,f.x*(1.0f-t));
 if(cxA>float(p.w))cxA+=1.0f-float(p.w);
 if(cxB>float(p.w))cxB+=1.0f-float(p.w);
 dstA[g.y*p.w+g.x]=cyA>=0.0f&&cyA<=float(p.h)?q(pixel(srcA,p.w,p.h,cxA-0.5f,cyA-0.5f)):uchar4(0);
 dstB[g.y*p.w+g.x]=cyB>=0.0f&&cyB<=float(p.h)?q(pixel(srcB,p.w,p.h,cxB-0.5f,cyB-0.5f)):uchar4(0);
}

kernel void importTexture(constant P& p [[buffer(0)]], texture2d<float,access::read> tex [[texture(0)]],
 device uchar4* out [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
 if(g.x<p.w&&g.y<p.h)out[g.y*p.w+g.x]=q(tex.read(g)*255.0f);
}
kernel void exportTexture(constant P& p [[buffer(0)]], device const uchar4* in [[buffer(1)]],
 texture2d<float,access::write> tex [[texture(0)]], uint2 g [[thread_position_in_grid]]) {
 if(g.x<p.w&&g.y<p.h)tex.write(float4(in[g.y*p.w+g.x])*(1.0f/255.0f),g);
}
kernel void readFlowTexture(constant P& p [[buffer(0)]], texture2d<float,access::read> tex [[texture(0)]],
 device float2* out [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
 if(g.x<p.w&&g.y<p.h)out[g.y*p.w+g.x]=tex.read(g).rg;
}
kernel void columnBounds(constant P& p [[buffer(0)]],device const uchar4* a [[buffer(1)]],
 device const uchar4* b [[buffer(2)]],device int2* out [[buffer(3)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y)return;int top=0,bottom=int(p.sh)-1;
 for(int y=int(p.sh)-1;y>=0;--y)if(b[y*p.w+g.x].a<p.edges){top=y+1;break;}
 for(uint y=0;y<p.sh;++y)if(a[y*p.w+g.x].a<p.edges){bottom=y?int(y)-1:0;break;}
 out[g.x]=int2(bottom,top);
}
kernel void validityMask(constant P& p [[buffer(0)]],device const uchar4* a [[buffer(1)]],
 device uchar* out [[buffer(2)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w||g.y>=p.h)return;
 float py=fma(float(g.y)+0.5f,p.sy,-0.5f);int y0=int(floor(py)),wy=int((float(y0+1)-py)*128.0f);
 int top=clamp(y0,0,int(p.sh)-1),bottom=clamp(y0+1,0,int(p.sh)-1);
 float px=fma(float(g.x),p.sx,fma(p.sx,0.5f,-0.5f));int x1=int(ceil(px)),wx=int((float(x1)-px)*128.0f);
 int left=clamp(x1-1,0,int(p.sw)-1),right=clamp(x1,0,int(p.sw)-1);
 int l=(int(a[top*p.sw+left].a)*wy+int(a[bottom*p.sw+left].a)*(128-wy)+64)>>7;
 int r=(int(a[top*p.sw+right].a)*wy+int(a[bottom*p.sw+right].a)*(128-wy)+64)>>7;
 out[g.y*p.w+g.x]=uchar((l*wx+r*(128-wx)+64)>>7);
}
