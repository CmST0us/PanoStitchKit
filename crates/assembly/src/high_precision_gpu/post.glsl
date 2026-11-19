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
layout(std430,binding=2) readonly buffer Gains {float gains[];};
layout(std430,binding=3) readonly buffer Normalized {float normalized[];};
uniform int stage,effective,field_start;
uniform float inverse_height;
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
vec3 correct(vec3 bytes,ivec2 p,ivec2 size,int eye,float weight){
    ivec3 i=ivec3(bytes);
    vec3 rgb=vec3(normalized[i.x],normalized[i.y],normalized[i.z]);
    precise float luma=fma(rgb.b,0.114,fma(rgb.g,0.587,rgb.r*0.299));
    precise vec3 v=vec3(luma,fma(rgb.r-luma,0.713,0.5),fma(rgb.b-luma,0.564,0.5));
    int base=eye*(size.y+7*size.x);
    float a=gains[base+p.y];
    for(int c=0;c<3;++c){
        precise float adjusted=clamp((gains[base+size.y+4*p.x+c]*100.)*v[c],0.,100.)*0.01;
        precise float mixed=fma(adjusted,a,fma(-v[c],a,v[c]));
        v[c]=clamp(fma(weight,gains[base+size.y+4*size.x+3*p.x+c],mixed),0.,1.);
    }
    precise float b=fma(v.z-0.5,1.7730495929718018,v.x);
    precise float r=fma(v.y-0.5,1.4025245904922485,v.x);
    precise float g=fma(r,-0.299,fma(b,-0.114,v.x))*1.7035775184631348;
    precise vec3 outv=clamp(vec3(r,g,b),0.,1.);
    precise vec3 scaled=outv*255.,residual=fma(outv,vec3(255.),-scaled);
    vec3 basev=floor(scaled),frac=scaled-basev;
    for(int c=0;c<3;++c)if(frac[c]>.5||(frac[c]==.5&&(residual[c]>0.||(residual[c]==0.&&(int(basev[c])&1)!=0))))basev[c]+=1.;
    return pack_rgb(basev);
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
        precise float a=clamp(float(p.y)*inverse_height,0.,1.);
        precise float b=clamp(fma(-float(uint(effective-size.y+p.y)),inverse_height,1.),0.,1.);
        precise vec3 u=correct(roundEven(texelFetch(first_image,at,0).rgb*255.),p,size,0,a)*v;
        precise vec3 l=correct(roundEven(texelFetch(second_image,at,0).rgb*255.),p,size,1,b)*(1.-v);
        precise vec3 mixv=u+l;
        imageStore(destination,p,vec4(unpack_rgb(mixv)/255.,1.));
    }
}
