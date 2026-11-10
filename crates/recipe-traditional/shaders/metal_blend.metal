#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct Params { uint w, h; int step; uint red, eye; int deviceType;
 float threshold, validDifference, maskedDifference;
 uint gridW,gridH;float scaleW,scaleH; };
uint4 pisLowSample(device const uchar4* image,uint w,uint h,float x,float y) {
 float2 pos=float2(x,y),base=floor(pos);
 int2 a=clamp(int2(base),int2(0),int2(w-1,h-1));
 int2 b=clamp(int2(base)+1,int2(0),int2(w-1,h-1));
 float2 f=floor((pos-base)*256.0f+0.5f)*(1.0f/256.0f);
 float4 tl=float4(image[a.y*w+a.x]),tr=float4(image[a.y*w+b.x]);
 float4 bl=float4(image[b.y*w+a.x]),br=float4(image[b.y*w+b.x]);
 float4 top=fma(tr-tl,f.x,tl),bottom=fma(br-bl,f.x,bl);
 return uint4(floor(fma(fma(bottom-top,f.y,top),16.0f,0.5f)));
}
float4 pisLowNormalized(uint4 i,constant float* table) {
 return float4(table[i.r],table[i.g],table[i.b],table[i.a]);
}
constant float lowWeights[25]={
 .0144195556640625f,.0280914306640625f,.035064697265625f,.0280914306640625f,.0144195556640625f,
 .0280914306640625f,.0546875f,.06829833984375f,.0546875f,.0280914306640625f,
 .035064697265625f,.06829833984375f,.0853271484375f,.06829833984375f,.035064697265625f,
 .0280914306640625f,.0546875f,.06829833984375f,.0546875f,.0280914306640625f,
 .0144195556640625f,.0280914306640625f,.035064697265625f,.0280914306640625f,.0144195556640625f};
kernel void pisLowResize(constant Params& p [[buffer(0)]],
 device const uchar4* input [[buffer(1)]],device uchar4* output [[buffer(2)]],
 device const float* axes [[buffer(3)]],constant float* table [[buffer(4)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y>=p.h)return;
 float4 value=pisLowNormalized(pisLowSample(input,p.gridW,p.gridH,axes[g.x],axes[p.w+g.y]),table);
 output[g.y*p.w+g.x]=uchar4(rint(clamp(float4(half4(value)),0.0f,1.0f)*255.0f));
}
kernel void pisLowGaussian(constant Params& p [[buffer(0)]],
 device const uchar4* input [[buffer(1)]],device uchar4* output [[buffer(2)]],
 device const float* axes [[buffer(3)]],constant float* table [[buffer(4)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y>=p.h)return;
 float3 sum=0;
 for(uint y=0;y<5;++y)for(uint x=0;x<5;++x){
  float4 value=pisLowNormalized(pisLowSample(input,p.gridW,p.gridH,
    axes[g.x*6+x],axes[p.w*6+g.y*6+y]),table);
  sum=fma(value.rgb,lowWeights[y*5+x],sum);
 }
 float4 center=pisLowNormalized(pisLowSample(input,p.gridW,p.gridH,
   axes[g.x*6+5],axes[p.w*6+g.y*6+5]),table);
 output[g.y*p.w+g.x]=uchar4(rint(clamp(float4(sum,center.a),0.0f,1.0f)*255.0f));
}
float4 pisWarpSample(device const uchar4* image, uint w,uint h,float x,float y) {
 float2 p=clamp(float2(x,y)-0.5f,float2(0),float2(w-1,h-1));
 uint2 a=uint2(floor(p)),b=min(a+1,uint2(w-1,h-1));float2 f=p-float2(a);
 float4 tl=float4(image[a.y*w+a.x]),tr=float4(image[a.y*w+b.x]);
 float4 bl=float4(image[b.y*w+a.x]),br=float4(image[b.y*w+b.x]);
 float4 top=fma(tr-tl,f.x,tl),bottom=fma(br-bl,f.x,bl);
 return fma(bottom-top,f.y,top);
}
kernel void pisWarp(constant Params& p [[buffer(0)]],
 device const uchar4* upper [[buffer(1)]],device const uchar4* lower [[buffer(2)]],
 device const float2* grid [[buffer(3)]],device const float* axes [[buffer(4)]],
 device uchar4* outUpper [[buffer(5)]],device uchar4* outLower [[buffer(6)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y>=p.h)return;
 float u=axes[g.x],t=axes[p.w+g.y],w=float(p.w),h=float(p.h);
 float2 pos=clamp(fma(float2(u,t),float2(p.gridW,p.gridH),-0.5f),
                   float2(0),float2(p.gridW-1,p.gridH-1));
 uint2 a=uint2(floor(pos)),b=min(a+1,uint2(p.gridW-1,p.gridH-1));
 float2 f=pos-float2(a);
 float2 tl=grid[a.y*p.gridW+a.x],tr=grid[a.y*p.gridW+b.x];
 float2 bl=grid[b.y*p.gridW+a.x],br=grid[b.y*p.gridW+b.x];
 float2 top=fma(tr-tl,f.x,tl),bottom=fma(br-bl,f.x,bl);
 float2 flow=fma(bottom-top,f.y,top);
 float uy=fma(-p.scaleH,flow.y,h)*t;
 // Match the host compiler's contraction: fuse w*u with the already-rounded
 // displacement, not displacement*t with an already-rounded w*u.
 float ux=fma(w,u,(p.scaleH*flow.x)*(-t));
 float ly=fma(h,t,(p.scaleW*flow.y)*(1.0f-t));
 float lx=fma(w,u,(p.scaleW*flow.x)*(1.0f-t));
 if(ux<0)ux+=w;if(ux>=w)ux-=w;
 if(lx<0)lx+=w;if(lx>=w)lx-=w;
 uint i=g.y*p.w+g.x;
 outUpper[i]=uy>=0 && uy<h?uchar4(round(clamp(pisWarpSample(upper,p.w,p.h,ux,uy),0.0f,255.0f))):uchar4(0);
 outLower[i]=ly>=0 && ly<h?uchar4(round(clamp(pisWarpSample(lower,p.w,p.h,lx,ly),0.0f,255.0f))):uchar4(0);
}
float4 pisNormalized(uchar4 value, constant float* table) {
 return float4(table[value.r],table[value.g],table[value.b],table[value.a]);
}
float4 pisHistogramPixel(uchar4 value, uint red, constant float* table) {
 if(red==2)value=value.bgra;
 return float4(half4(pisNormalized(value,table)));
}
float pisHistogramLuma(float3 value) {
 return fma(value.r,0.2125999927520752f,
            fma(value.g,0.7152000069618225f,value.b*0.0722000002861023f));
}
kernel void pisHistogram(constant Params& p [[buffer(0)]],
 device const uchar4* upper [[buffer(1)]],device const uchar4* lower [[buffer(2)]],
 device uchar* mask [[buffer(3)]],device uint* columns [[buffer(4)]],
 constant float* table [[buffer(5)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y)return;
 int uh=0,lh=0,count=0;
 for(uint y=0;y<p.h;++y) {
  uh+=as_type<ushort>(half(table[upper[y*p.w+g.x].a]))>0x3bec;
  lh+=as_type<ushort>(half(table[lower[y*p.w+g.x].a]))>0x3bec;
 }
 int height=int(p.h),overlapBegin=height-lh;
 bool strong=overlapBegin<uh+height/-10;
 int begin=clamp(strong?overlapBegin:0,0,height);
 int end=clamp(strong?uh:height,begin,height);
 float ratio=precise::divide(float(max(uh+lh-height,0)),float(height));
 float gap=float(half(clamp(1.0f-ratio,0.0f,0.2f)*5.0f));
 float masked=float(half(p.maskedDifference)),valid=float(half(p.validDifference));
 float delta=float(half(float(half(valid-masked))*gap));
 float threshold=float(half(delta+masked));
 float4 gray=0;
 uint upperBins[24]={0},lowerBins[24]={0};
 for(int row=0;row<height;++row) {
  uint i=uint(row)*p.w+g.x;
  mask[i]=0;
  if(row<begin || row>=end)continue;
  float4 a=pisHistogramPixel(upper[i],p.red,table);
  float4 b=pisHistogramPixel(lower[i],p.red,table);
  bool av=as_type<ushort>(half(a.a))>=0x3bec;
  bool bv=as_type<ushort>(half(b.a))>=0x3bec;
  float ay=av?pisHistogramLuma(a.rgb):0;
  float by=bv?pisHistogramLuma(b.rgb):0;
  if(av) {gray.x+=ay;gray.y+=1;upperBins[clamp(int(fma(ay,23.0f,0.5f)),0,23)]++;}
  if(bv) {gray.z+=by;gray.w+=1;lowerBins[clamp(int(fma(by,23.0f,0.5f)),0,23)]++;}
  if(!av || !bv)continue;
  float3 differences=abs(float3(half3(a.rgb-b.rgb)));
  float maximum=max(differences.r,max(differences.g,differences.b));
  bool rejected=maximum>threshold;
  if(!rejected) {
   float bright=float(half(max(ay,by)+0.0010004043579101562f));
   float dark=float(half(min(ay,by)+0.0010004043579101562f));
   float contrast=float(half(precise::divide(bright,dark)));
   float darkRelative=float(half(precise::divide(maximum,dark)));
   float brightRelative=float(half(precise::divide(maximum,bright)));
   rejected=contrast>2.2000000476837158f || darkRelative>1.2998046875f ||
            brightRelative>0.300048828125f;
  }
  if(!rejected){mask[i]=255;count++;}
 }
 // Packed scalar layout, deliberately not float4-aligned: three ints, four
 // floats and two 24-bin histograms match ExposureHistogramColumnStatistics.
 uint base=g.x*55;
 columns[base]=uint(uh);columns[base+1]=uint(lh);columns[base+2]=uint(count);
 for(uint c=0;c<4;++c)columns[base+3+c]=as_type<uint>(gray[c]);
 for(uint bin=0;bin<24;++bin) {
  columns[base+7+bin]=upperBins[bin];columns[base+31+bin]=lowerBins[bin];
 }
}
struct ColumnConfig { int upperHeight, lowerHeight; uint histogramOverride; };
struct ColorStatistics { int4 count; float4 y, cr, cb; };
float3 pisStatisticsColor(float3 rgb) {
 float y=fma(rgb.b,0.11400000005960464f,
             fma(rgb.r,0.29899999499320984f,rgb.g*0.5870000123977661f));
 return float3(y*100.0f,fma(rgb.r-y,71.30000305175781f,50.0f),
               fma(rgb.b-y,56.400001525878906f,50.0f))*0.01f;
}
kernel void pisColorStatistics(constant Params& p [[buffer(0)]],
 device const uchar4* upper [[buffer(1)]],device const uchar4* lower [[buffer(2)]],
 device const uchar* mask [[buffer(3)]],device const ColumnConfig* config [[buffer(4)]],
 device ColorStatistics* output [[buffer(5)]],constant float* table [[buffer(6)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y)return;
 ColumnConfig c=config[g.x];
 ColorStatistics out;out.count=0;out.y=0;out.cr=0;out.cb=0;
 int begin=int(p.h)-c.lowerHeight,end=c.upperHeight;
 for(int row=begin;row<end;++row) {
  uint i=uint(row)*p.w+g.x;
  if(mask[i]<=127 && !c.histogramOverride)continue;
  float4 a=pisHistogramPixel(upper[i],p.red,table);
  float4 b=pisHistogramPixel(lower[i],p.red,table);
  bool av=as_type<ushort>(half(a.a))>=0x3bec;
  bool bv=as_type<ushort>(half(b.a))>=0x3bec;
  float3 ac=pisStatisticsColor(av?a.rgb:float3(0));
  float3 bc=pisStatisticsColor(bv?b.rgb:float3(0));
  if(av) {
   out.count[0]++;
   out.y[0]=float(half(out.y[0]+ac.x));
   out.cr[0]=float(half(out.cr[0]+ac.y));
   out.cb[0]=float(half(out.cb[0]+ac.z));
  }
  if(bv) {
   out.count[3]++;
   out.y[3]=float(half(out.y[3]+bc.x));
   out.cr[3]=float(half(out.cr[3]+bc.y));
   out.cb[3]=float(half(out.cb[3]+bc.z));
  }
  if(av && bv && row>=begin+4 && row<end-4) {
   out.count[1]++;out.count[2]++;
   out.y[1]=float(half(out.y[1]+ac.x));out.y[2]=float(half(out.y[2]+bc.x));
   out.cr[1]=float(half(out.cr[1]+ac.y));out.cr[2]=float(half(out.cr[2]+bc.y));
   out.cb[1]=float(half(out.cb[1]+ac.z));out.cb[2]=float(half(out.cb[2]+bc.z));
  }
 }
 output[g.x]=out;
}
kernel void pisCompensate(constant Params& p [[buffer(0)]],
 device uchar4* image [[buffer(1)]],device const float4* gains [[buffer(2)]],
 device const float* alphas [[buffer(3)]],constant float* table [[buffer(4)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y>=p.h)return;
 uint i=g.y*p.w+g.x;
 uchar4 bytes=image[i]; if(p.red==2)bytes=bytes.bgra;
 float4 rgba=float4(half4(pisNormalized(bytes,table)));
 if(p.deviceType==1 && as_type<ushort>(half(rgba.a))<0x3b33) {image[i]=uchar4(0);return;}
 float3 gain=gains[p.eye*p.w+g.x].xyz;
 float alpha=alphas[p.eye*p.h+g.y]; if(p.eye==1)alpha=float(half(alpha));
 float y=fma(rgba.b,0.11400000005960464f,
             fma(rgba.r,0.29899999499320984f,rgba.g*0.5870000123977661f));
 float3 color=float3(y*100.0f,fma(rgba.r-y,71.30000305175781f,50.0f),
                    fma(rgba.b-y,56.400001525878906f,50.0f));
 color=min(color*gain,100.0f);
 float cy=color.x*0.009999999776482582f;
 float r=fma(color.y,0.014025245793163776f,cy-0.70126229524612427f);
 float b=fma(color.z,0.017730494961142540f,cy-0.88652479648590088f);
 float green=fma(-b,0.11400000005960464f,
                 fma(-r,0.29899999499320984f,cy))*1.7035775184631348f;
 float3 mixed=float3(half3(fma(float3(r,green,b)-rgba.rgb,alpha,rgba.rgb)));
 uchar4 out=uchar4(round(clamp(float4(mixed,rgba.a),0.0f,1.0f)*255.0f));
 image[i]=p.red==2?out.bgra:out;
}
kernel void pisBounds(constant Params& p [[buffer(0)]],
 device const uchar4* a [[buffer(1)]],device const uchar4* b [[buffer(2)]],
 device int* last [[buffer(3)]],device int* first [[buffer(4)]],
 constant float* table [[buffer(5)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y)return;
 int l=int(p.h)-1,r=0;
 for(int y=int(p.h)-1;y>=0;--y)
  if(table[b[uint(y)*p.w+g.x].a]<p.threshold){r=y+1;break;}
 for(uint y=0;y<p.h;++y)
  if(table[a[y*p.w+g.x].a]<p.threshold){l=y?int(y)-1:0;break;}
 last[g.x]=l;first[g.x]=r;
}
constant float weights[25] = {
 .002969f,.013306f,.021938f,.013306f,.002969f,
 .013306f,.059634f,.098320f,.059634f,.013306f,
 .021938f,.098320f,.162103f,.098320f,.021938f,
 .013306f,.059634f,.098320f,.059634f,.013306f,
 .002969f,.013306f,.021938f,.013306f,.002969f
};
float4 pisBlendLimits(float l,float r,constant Params& p) {
 float delta=l-r,halfFloor=floor(delta*0.5f);
 float loMargin=(delta-min(halfFloor,110.0f))*0.5f;
 float hiMargin=(delta-min(halfFloor,float(p.step)))*0.5f;
 float loBegin=clamp(r+loMargin,0.0f,float(p.h-1)),loEnd=clamp(l-loMargin,0.0f,float(p.h-1));
 float hiBegin=clamp(r+hiMargin,0.0f,float(p.h-1)),hiEnd=clamp(l-hiMargin,0.0f,float(p.h-1));
 if(!(loEnd>loBegin))loEnd=loBegin+1.0f;
 if(!(hiEnd>hiBegin))hiEnd=hiBegin+1.0f;
 return float4(loBegin,loEnd,hiBegin,hiEnd);
}
uchar4 pisGaussianAt(constant Params& p, device const uchar4* image,
 constant float* table, uint2 g) {
 float4 sum=0; uint k=0;
 for(int y=-2;y<=2;++y)for(int x=-2;x<=2;++x) {
  uint sx=uint(clamp(int(g.x)+x,0,int(p.w)-1));
  uint sy=uint(clamp(int(g.y)+y,0,int(p.h)-1));
  float4 value=pisNormalized(image[sy*p.w+sx],table);
  sum=fma(value,weights[k++],sum);
 }
 return uchar4(round(clamp(sum,0.0f,1.0f)*255.0f));
}
float rightWeight(float y,float begin,float end) {
 if(y<begin)return 0; if(y>end)return 1;
 return precise::divide(clamp(y,begin,end)-begin,end-begin);
}
kernel void pisBlend(constant Params& p [[buffer(0)]],
 device const uchar4* a [[buffer(1)]],device const uchar4* b [[buffer(2)]],
 device const int* last [[buffer(3)]],device const int* first [[buffer(4)]],
 device uchar4* out [[buffer(5)]],constant float* table [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y>=p.h)return;
 float4 limits=pisBlendLimits(float(last[g.x]),float(first[g.x]),p);
 float loBegin=limits.x,loEnd=limits.y,hiBegin=limits.z,hiEnd=limits.w;
 float y=float(g.y),lo=rightWeight(y,loBegin,loEnd),hi=rightWeight(y,hiBegin,hiEnd);
 float center=float(p.h)*0.5f;
 float scale=1.0f+(y<center?precise::divide(y,center):precise::divide(float(p.h)-y,center))*0.5f;
 uint i=g.y*p.w+g.x;
 // Keep the original UNorm8 boundary even though no intermediate image is
 // stored. Omit a blur only when both low/high weights exclude that eye.
 float4 al=y>=max(limits.y,limits.w)?float4(0):pisNormalized(pisGaussianAt(p,a,table,g),table);
 float4 bl=y<=min(limits.x,limits.z)?float4(0):pisNormalized(pisGaussianAt(p,b,table,g),table);
 float4 ah=pisNormalized(a[i],table)-al;
 float4 bh=pisNormalized(b[i],table)-bl;
 float4 low=fma(al,1.0f-lo,bl*lo),high=fma(ah,1.0f-hi,bh*hi);
 float4 value=fma(high,scale,low);
 out[i]=uchar4(round(clamp(value,0.0f,1.0f)*255.0f));
}
