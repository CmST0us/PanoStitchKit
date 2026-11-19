#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=8) in;
uniform highp sampler2D sourceA;
uniform highp sampler2D sourceB;
layout(rgba8,binding=0) writeonly uniform highp image2D outputImage;
layout(std430,binding=3) readonly buffer Bounds { ivec2 bounds[]; };
uniform uvec2 size;
uniform int bandStep;
const float kernel[25]=float[25](
.002969,.013306,.021938,.013306,.002969,
.013306,.059634,.098320,.059634,.013306,
.021938,.098320,.162103,.098320,.021938,
.013306,.059634,.098320,.059634,.013306,
.002969,.013306,.021938,.013306,.002969);
vec4 decode(uint p) {
 vec4 n=vec4(uvec4(p,p>>8,p>>16,p>>24)&uvec4(255));
 precise vec4 estimate=n*(1.0/255.0);
 precise vec4 residual=fma(-estimate,vec4(255.0),n);
 return fma(residual,vec4(1.0/255.0),estimate);
}
vec4 quantize(vec4 v) {
 // floor(x+0.5) double-rounds values immediately below a half-integer.
 // Compare the fraction instead, matching host round/lround for positive x.
 precise vec4 scaled=clamp(v,0.0,1.0)*255.0;
 vec4 base=floor(scaled);
 return base+step(vec4(0.5),scaled-base);
}
vec4 renormalize(vec4 v) {
 uvec4 q=uvec4(quantize(v));
 return decode(q.x|(q.y<<8)|(q.z<<16)|(q.w<<24));
}
float divide(float n,float d) {
 precise float q=n/d;
 precise float r=fma(-q,d,n);
 return fma(r,1.0/d,q);
}
float weight(float y,float begin,float end) {
 if(y<begin)return 0.0;
 if(y>end)return 1.0;
 return divide(clamp(y,begin,end)-begin,end-begin);
}
uniform int swap_output;
void main() {
 uvec2 p=gl_GlobalInvocationID.xy;
 if(any(greaterThanEqual(p,size)))return;
 vec4 l=vec4(0),r=vec4(0);
 for(int ky=-2;ky<=2;++ky)for(int kx=-2;kx<=2;++kx) {
  ivec2 q=clamp(ivec2(p)+ivec2(kx,ky),ivec2(0),ivec2(size)-1);
  l=fma(texelFetch(sourceA,q,0),vec4(kernel[(ky+2)*5+kx+2]),l);
  r=fma(texelFetch(sourceB,q,0),vec4(kernel[(ky+2)*5+kx+2]),r);
 }
 l=renormalize(l);r=renormalize(r);
 precise float height=float(size.y),last=float(size.y-1u),y=float(p.y);
 precise float il=float(bounds[p.x].x),ir=float(bounds[p.x].y);
 precise float delta=il-ir,halfFloor=floor(delta*0.5);
 precise float lm=(delta-min(halfFloor,110.0))*0.5;
 precise float hm=(delta-min(halfFloor,float(bandStep)))*0.5;
 precise float lb=clamp(ir+lm,0.0,last),le=clamp(il-lm,0.0,last);
 precise float hb=clamp(ir+hm,0.0,last),he=clamp(il-hm,0.0,last);
 if(!(le>lb))le=lb+1.0;
 if(!(he>hb))he=hb+1.0;
 float lw=weight(y,lb,le),hw=weight(y,hb,he);
 precise float center=height*0.5;
 precise float pole=divide(y<center?y:height-y,center);
 precise float scale=1.0+pole*0.5;
 precise vec4 hl=texelFetch(sourceA,ivec2(p),0)-l,hr=texelFetch(sourceB,ivec2(p),0)-r;
 precise vec4 low=fma(l,vec4(1.0-lw),r*lw);
 precise vec4 high=fma(hl,vec4(1.0-hw),hr*hw);
 uvec4 q=uvec4(quantize(fma(high,vec4(scale),low)));
 imageStore(outputImage,ivec2(p),vec4(swap_output!=0?q.bgra:q)/255.0);
}
