#version 310 es
#extension GL_EXT_gpu_shader5 : require
#extension GL_NV_image_formats : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=8) in;
uniform highp sampler2D first_image, second_image;
layout(rgba32f,binding=0) uniform highp image2D tensor;
layout(rg32f,binding=1) writeonly uniform highp image2D flow;
uniform int publish_flow;
uniform float scale, zero;
vec3 normalized(vec4 texel) {
    vec4 bytes=roundEven(texel*255.0);
    return bytes.a<129.0 ? vec3(0) : fma(bytes.rgb,vec3(scale),vec3(zero))-1.0;
}
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if (publish_flow!=0) {
        if (all(lessThan(p,imageSize(flow)))) imageStore(flow,p,imageLoad(tensor,p));
    } else {
        ivec2 size=textureSize(first_image,0);
        if (any(greaterThanEqual(p,size))) return;
        vec3 a=normalized(texelFetch(first_image,p,0)), b=normalized(texelFetch(second_image,p,0));
        imageStore(tensor,p,vec4(a,b.r));
        imageStore(tensor,p+ivec2(size.x,0),vec4(b.gb,0,0));
    }
}
