#version 310 es
precision highp float;
precision highp int;
precision highp sampler2D;
layout(local_size_x=16, local_size_y=16) in;
uniform sampler2D source_image;
uniform uvec2 size;
layout(rgba8, binding=0) writeonly uniform highp image2D target_image;
void main() {
    uvec2 p=gl_GlobalInvocationID.xy;
    if(any(greaterThanEqual(p,size))) return;
    vec4 v=texelFetch(source_image,ivec2(p),0);
    for(int c=0;c<4;++c) if(isnan(v[c])) v[c]=0.0;
    v=roundEven(clamp(v,0.0,1.0)*255.0)/255.0;
    imageStore(target_image,ivec2(p),v);
}
