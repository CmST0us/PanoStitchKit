#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
precision highp float;
precision highp int;
layout(local_size_x=32,local_size_y=4) in;
uniform highp sampler2D upper_image, lower_image;
uniform int bgra;
layout(std430,binding=0) writeonly buffer Upper {uint upper[];};
layout(std430,binding=1) writeonly buffer Lower {uint lower[];};
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy), size=textureSize(upper_image,0);
    if (any(greaterThanEqual(p,size))) return;
    int i=p.y*size.x+p.x;
    vec4 a=texelFetch(upper_image,p,0), b=texelFetch(lower_image,p,0);
    upper[i]=packUnorm4x8(bgra!=0?a.bgra:a);
    lower[i]=packUnorm4x8(bgra!=0?b.bgra:b);
}
