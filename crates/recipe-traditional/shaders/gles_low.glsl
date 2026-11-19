#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=8) in;
layout(std430,binding=0) readonly buffer Source {uint pixels[];};
layout(std430,binding=1) writeonly buffer Target {uint result[];};
layout(std430,binding=2) readonly buffer Axes {float axes[];};
layout(std430,binding=3) readonly buffer Normalization {vec2 normalized[];};
uniform ivec2 srcSize, dstSize;
uniform int gaussian;
const float weights[25]=float[25](
.0144195556640625,.0280914306640625,.035064697265625,.0280914306640625,.0144195556640625,
.0280914306640625,.0546875,.06829833984375,.0546875,.0280914306640625,
.035064697265625,.06829833984375,.0853271484375,.06829833984375,.035064697265625,
.0280914306640625,.0546875,.06829833984375,.0546875,.0280914306640625,
.0144195556640625,.0280914306640625,.035064697265625,.0280914306640625,.0144195556640625);
vec4 pixel(ivec2 at) {
    uint v=pixels[at.y*srcSize.x+at.x];
    return vec4((uvec4(v)>>uvec4(0,8,16,24))&255u);
}
vec4 sampleFixed(vec2 pos) {
    vec2 base=floor(pos);
    ivec2 a=clamp(ivec2(base),ivec2(0),srcSize-1), b=clamp(ivec2(base)+1,ivec2(0),srcSize-1);
    precise vec2 f=floor((pos-base)*256.0+0.5)/256.0;
    vec4 tl=pixel(a),tr=pixel(ivec2(b.x,a.y)),bl=pixel(ivec2(a.x,b.y)),br=pixel(b);
    precise vec4 top=tl+(tr-tl)*f.x,bottom=bl+(br-bl)*f.x;
    precise vec4 value=top+(bottom-top)*f.y;
    ivec4 i=ivec4(floor(value*16.0+0.5));
    int lane=gaussian==0?1:0; return vec4(normalized[i.r][lane],normalized[i.g][lane],normalized[i.b][lane],normalized[i.a][lane]);
}
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(p,dstSize)))return;
    int row=dstSize.x+p.y;
    vec4 outPixel;
    if(gaussian==0) {
        vec4 v=sampleFixed(vec2(axes[p.x],axes[row]));
        uvec4 q=uvec4(v);
        result[p.y*dstSize.x+p.x]=q.r|(q.g<<8)|(q.b<<16)|(q.a<<24); return;
    } else {
        precise vec3 sum=vec3(0);
        for(int y=0;y<5;++y)for(int x=0;x<5;++x) {
            vec3 v=sampleFixed(vec2(axes[p.x*6+x],axes[row*6+y])).rgb;
            sum=fma(v,vec3(weights[5*y+x]),sum);
        }
        outPixel=vec4(sum,sampleFixed(vec2(axes[p.x*6+5],axes[row*6+5])).a);
    }
    uvec4 q=uvec4(roundEven(clamp(outPixel,0.0,1.0)*255.0));
    result[p.y*dstSize.x+p.x]=q.r|(q.g<<8)|(q.b<<16)|(q.a<<24);
}
