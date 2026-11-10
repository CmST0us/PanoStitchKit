#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=16) in;
uniform highp sampler2D source_image;
uniform int gaussian;
uniform int source_flipped;
uniform int flip_output;
uniform vec2 crop_y;
layout(rgba8,binding=0) writeonly uniform highp image2D target_image;
const float weights[25]=float[25](
0.0144195556640625,0.0280914306640625,0.035064697265625,0.0280914306640625,0.0144195556640625,
0.0280914306640625,0.0546875,0.06829833984375,0.0546875,0.0280914306640625,
0.035064697265625,0.06829833984375,0.0853271484375,0.06829833984375,0.035064697265625,
0.0280914306640625,0.0546875,0.06829833984375,0.0546875,0.0280914306640625,
0.0144195556640625,0.0280914306640625,0.035064697265625,0.0280914306640625,0.0144195556640625);
vec4 sampleFixed(vec2 uv){
    if(crop_y.x!=0.0 || crop_y.y!=1.0){
        float radius=0.5/float(textureSize(source_image,0).y);
        uv.y=clamp(crop_y.x+uv.y*crop_y.y,crop_y.x+radius,crop_y.x+crop_y.y-radius);
    }
    if(source_flipped!=0)uv.y=1.0-uv.y;
#ifdef NATIVE_SAMPLING
    return texture(source_image,uv);
#else
    ivec2 size=textureSize(source_image,0);
    precise vec2 position=uv*vec2(size)-0.5;
    ivec2 low=ivec2(floor(position));
    uvec2 f=uvec2(floor((position-vec2(low))*256.0+0.5));
    ivec2 hi=low+1;
    ivec2 a=clamp(low,ivec2(0),size-1),b=clamp(hi,ivec2(0),size-1);
    uvec4 tl=uvec4(round(texelFetch(source_image,a,0)*255.0));
    uvec4 tr=uvec4(round(texelFetch(source_image,ivec2(b.x,a.y),0)*255.0));
    uvec4 bl=uvec4(round(texelFetch(source_image,ivec2(a.x,b.y),0)*255.0));
    uvec4 br=uvec4(round(texelFetch(source_image,b,0)*255.0));
    uvec4 sum=(tl*(256u-f.x)+tr*f.x)*(256u-f.y)+(bl*(256u-f.x)+br*f.x)*f.y;
    // Sample result has four fractional bits in byte units, ties upward.
    vec4 numerator=vec4((sum+2048u)>>12u);
    precise vec4 estimate=numerator*(1.0/4080.0);
    precise vec4 remainder=fma(-estimate,vec4(4080.0),numerator);
    precise vec4 normalized=fma(remainder,vec4(1.0/4080.0),estimate);
    return normalized;
#endif
}
void main(){
    ivec2 at=ivec2(gl_GlobalInvocationID.xy),size=imageSize(target_image);
    if(any(greaterThanEqual(at,size)))return;
    vec2 uv=(vec2(at)+0.5)/vec2(size);
    vec4 value=sampleFixed(uv);
    if(gaussian==0){value=vec4(unpackHalf2x16(packHalf2x16(value.xy)),unpackHalf2x16(packHalf2x16(value.zw)));}
    else {
        vec3 sum=vec3(0.0);vec2 input_size=vec2(textureSize(source_image,0));
        for(int y=-2;y<=2;++y)for(int x=-2;x<=2;++x){
            vec2 p=vec2(x,y)/input_size+uv;
            sum=fma(sampleFixed(p).rgb,vec3(weights[(y+2)*5+x+2]),sum);
        }
        value.rgb=sum;
    }
    // Resolve UNORM8 midpoint decisions before imageStore: multiplying in
    // float32 alone loses which side of a byte midpoint the source float lies.
    precise vec4 scaled=value*255.0;
    precise vec4 residual=fma(value,vec4(255.0),-scaled);
    vec4 base=floor(scaled),fraction=scaled-base;
    for(int c=0;c<4;++c){
        if(fraction[c]>0.5 || (fraction[c]==0.5 && (residual[c]>0.0 || (residual[c]==0.0 && mod(base[c],2.0)!=0.0))))base[c]+=1.0;
    }
    imageStore(target_image,ivec2(at.x,flip_output!=0?size.y-1-at.y:at.y),base/255.0);
}
