// SPDX-License-Identifier: LicenseRef-Proprietary
#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=32,local_size_y=4) in;
uniform highp sampler2D first_image,second_image;
layout(rgba8,binding=0) writeonly uniform highp image2D destination;
layout(std430,binding=0) readonly buffer Fields {float field[];};
layout(std430,binding=1) readonly buffer Coordinates {float axis[];};
uniform int stage,field_start;
vec3 lerp3(vec3 a,vec3 b,float f){precise vec3 v=fma(b-a,vec3(f),a);return v;}
vec3 pack_rgb(vec3 bytes){precise vec3 v=fma(bytes,vec3(2.0/255.0),vec3(-1.));return v;}
vec3 unpack_rgb(vec3 v){precise vec3 product=v*127.5;precise vec3 result=product+127.5;return trunc(clamp(result,0.,255.));}
vec3 read_field(ivec2 p){
    int at=field_start+p.y*768+p.x;
    return vec3(field[at],field[at+73728],stage==0?0.:field[at+147456]);
}
vec3 model_color(ivec2 p,ivec2 size){
    ivec2 period=2*(size-1);
    p=abs(p)%period;p=min(p,period-p);
    return pack_rgb(roundEven(texelFetch(first_image,p,0).rgb*255.));
}
void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy),size=textureSize(first_image,0);
    if(any(greaterThanEqual(p,size)))return;
    vec2 pos=vec2(axis[p.x],axis[size.x+p.y]);
    ivec2 lo=ivec2(pos),hi=min(lo+1,ivec2(767,95));vec2 f=pos-vec2(lo);
    vec3 v=lerp3(lerp3(read_field(lo),read_field(ivec2(hi.x,lo.y)),f.x),
                 lerp3(read_field(ivec2(lo.x,hi.y)),read_field(hi),f.x),f.y);
    if(stage==0){
        precise vec2 src=((v.xy+1.)*vec2(size-1))*0.5;
        ivec2 q=ivec2(floor(src));vec2 t=src-vec2(q);
        vec3 color=lerp3(lerp3(model_color(q,size),model_color(q+ivec2(1,0),size),t.x),
                         lerp3(model_color(q+ivec2(0,1),size),model_color(q+1,size),t.x),t.y);
        imageStore(destination,ivec2(p.x,size.y-1-p.y),vec4(unpack_rgb(color)/255.,1.));
    }else{
        ivec2 at=ivec2(p.x,size.y-1-p.y);
        precise vec3 u=pack_rgb(roundEven(texelFetch(first_image,at,0).rgb*255.))*v;
        precise vec3 l=pack_rgb(roundEven(texelFetch(second_image,at,0).rgb*255.))*(1.-v);
        precise vec3 mixv=u+l;
        imageStore(destination,p,vec4(unpack_rgb(mixv)/255.,1.));
    }
}
