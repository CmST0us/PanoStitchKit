#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=32,local_size_y=4) in;
layout(std430,binding=0) readonly buffer Source {uint pixels[];};
layout(std430,binding=1) readonly buffer Grid {vec2 flowGrid[];};
layout(std430,binding=2) readonly buffer Axes {float axes[];};
layout(std430,binding=3) writeonly buffer Target {uint warped[];};
uniform ivec2 size, gridSize;
uniform float scale;
uniform int eye;

vec4 pixel(ivec2 p) {
    uint rgba = pixels[p.y*size.x+p.x];
    return vec4((uvec4(rgba)>>uvec4(0,8,16,24))&255u);
}
uint sampleImage(vec2 center) {
    precise vec2 pos=clamp(center-0.5,vec2(0),vec2(size-1));
    ivec2 a=ivec2(pos), b=min(a+1,size-1);
    vec2 f=pos-vec2(a);
    vec4 tl=pixel(a),tr=pixel(ivec2(b.x,a.y)),bl=pixel(ivec2(a.x,b.y)),br=pixel(b);
    precise vec4 top=fma(tr-tl,vec4(f.x),tl), bottom=fma(br-bl,vec4(f.x),bl);
    precise vec4 value=clamp(fma(bottom-top,vec4(f.y),top),0.0,255.0);
    vec4 base=floor(value);
    uvec4 q=uvec4(base+step(vec4(0.5),value-base));
    return q.x|(q.y<<8)|(q.z<<16)|(q.w<<24);
}
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(p,size)))return;
    float u=axes[p.x],t=axes[size.x+p.y];
    precise vec2 pos=clamp(fma(vec2(u,t),vec2(gridSize),vec2(-0.5)),vec2(0),vec2(gridSize-1));
    ivec2 a=ivec2(pos), b=min(a+1,gridSize-1);
    vec2 f=pos-vec2(a);
    vec2 tl=flowGrid[a.y*gridSize.x+a.x],tr=flowGrid[a.y*gridSize.x+b.x];
    vec2 bl=flowGrid[b.y*gridSize.x+a.x],br=flowGrid[b.y*gridSize.x+b.x];
    precise vec2 top=fma(tr-tl,vec2(f.x),tl),bottom=fma(br-bl,vec2(f.x),bl);
    precise vec2 flow=fma(bottom-top,vec2(f.y),top);
    precise float w=float(size.x),h=float(size.y);
    precise float phase=eye==0?-t:1.0-t;
    precise float x=fma(w,u,(scale*flow.x)*phase);
    precise float y=eye==0?fma(-scale,flow.y,h)*t:fma(h,t,(scale*flow.y)*phase);
    if(x<0.0)x+=w;
    if(x>=w)x-=w;
    warped[p.y*size.x+p.x]=y>=0.0 && y<h?sampleImage(vec2(x,y)):0u;
}
