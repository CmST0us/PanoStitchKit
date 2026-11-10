#version 310 es
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=16) in;
uniform highp sampler2D master_texture;
uniform highp sampler2D slave_texture;
uniform uvec2 size;
layout(rgba16f,binding=0) writeonly uniform highp image2D master_output;
layout(rgba16f,binding=1) writeonly uniform highp image2D slave_output;
void main() {
 uvec2 p=gl_GlobalInvocationID.xy;
 if(any(greaterThanEqual(p,size)))return;
 vec2 uv=(vec2(p)+0.5)/vec2(size);
 imageStore(master_output,ivec2(p),texture(master_texture, uv));
 imageStore(slave_output,ivec2(p),texture(slave_texture, uv));
}
