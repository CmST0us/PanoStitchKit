#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=16,local_size_y=16) in;
uniform highp usampler2D y_texture;
uniform highp usampler2D uv_texture;
layout(rgba16f,binding=0) writeonly uniform highp image2D destination;
layout(std430,binding=3) readonly buffer Parameters {
 vec4 ycbcr_to_r;vec4 ycbcr_to_g;vec4 ycbcr_to_b;
 vec4 rgb_to_y;vec4 rgb_to_cb;vec4 rgb_to_cr;
 vec4 decode_code;vec4 encode_code;vec4 code_limits;uvec4 storage;
};
float dot3(vec3 a,vec3 b){return fma(a.z,b.z,fma(a.y,b.y,a.x*b.x));}
void main(){
 ivec2 p=ivec2(gl_GlobalInvocationID.xy);
 if(any(greaterThanEqual(p,imageSize(destination))))return;
 uint y=(texelFetch(y_texture,p,0).r>>storage.x)&storage.y;
 uvec2 uv=(texelFetch(uv_texture,p/2,0).rg>>storage.x)&uvec2(storage.y);
 vec3 v=vec3((clamp(float(y),code_limits.x,code_limits.y)-decode_code.x)*decode_code.y,
 (clamp(float(uv.x),code_limits.z,code_limits.w)-decode_code.z)*decode_code.w,
 (clamp(float(uv.y),code_limits.z,code_limits.w)-decode_code.z)*decode_code.w);
 vec3 rgb=clamp(vec3(dot3(ycbcr_to_r.xyz,v),dot3(ycbcr_to_g.xyz,v),dot3(ycbcr_to_b.xyz,v)),0.0,1.0);
 imageStore(destination,p,vec4(rgb,1.0));
}
