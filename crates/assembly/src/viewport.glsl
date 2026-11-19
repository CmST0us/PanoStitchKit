#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=16, local_size_y=8) in;
layout(binding=0) uniform highp sampler2D panorama;
layout(std430,binding=0) writeonly buffer Viewport { uint pixels[]; };
uniform ivec2 size;
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(p,size))) return;
    vec3 rgb=textureLod(panorama,(vec2(p)+0.5)/vec2(size),0.0).rgb;
    pixels[p.y*size.x+p.x]=packUnorm4x8(vec4(rgb,1.0));
}
