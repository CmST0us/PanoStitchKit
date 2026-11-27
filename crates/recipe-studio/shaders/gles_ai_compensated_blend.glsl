#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=32,local_size_y=4) in;
uniform highp sampler2D upper_image, lower_image;
uniform int bgra, effective;
uniform float inverse_height;
layout(std430,binding=0) readonly buffer Ramps { ivec2 ramp[]; };
layout(std430,binding=1) readonly buffer Gains { float gain[]; };
// 256 normalized byte values followed by the product's approximate inverse of each ramp width.
layout(std430,binding=2) readonly buffer Tables { float table[]; };
uniform int native_output;
layout(rgba8,binding=0) writeonly uniform highp image2D destination;
layout(std430,binding=3) writeonly buffer Output { uint pixels[]; };

vec3 correct(vec4 sample_value, ivec2 p, ivec2 size, int eye, float edge_weight) {
    ivec3 bytes = ivec3(roundEven((bgra != 0 ? sample_value.rgb : sample_value.bgr)*255.0));
    vec3 rgb = vec3(table[bytes.x], table[bytes.y], table[bytes.z]);
    precise float luma = fma(rgb.b,0.114,fma(rgb.g,0.587,rgb.r*0.299));
    precise vec3 color = vec3(luma,fma(rgb.r-luma,0.713,0.5),fma(rgb.b-luma,0.564,0.5));
    int base = eye*(size.y+7*size.x);
    float alpha = gain[base+p.y];
    int horizontal = base+size.y+4*p.x, edge = base+size.y+4*size.x+3*p.x;
    for (int k=0; k<3; ++k) {
        float g = gain[horizontal+k];
        precise float product = eye == 0 ? g*(100.0*color[k]) : (g*100.0)*color[k];
        precise float adjusted = clamp(product,0.0,100.0)*0.01;
        precise float mixed = fma(adjusted,alpha,fma(-color[k],alpha,color[k]));
        color[k] = clamp(fma(edge_weight,gain[edge+k],mixed),0.0,1.0);
    }
    precise float b = fma(color.z-0.5,1.7730495929718018,color.x);
    precise float r = fma(color.y-0.5,1.4025245904922485,color.x);
    precise float g = fma(r,-0.299,fma(b,-0.114,color.x))*1.7035775184631348;
    return vec3(r,g,b);
}
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy), size = textureSize(upper_image,0);
    if (any(greaterThanEqual(p,size))) return;
    ivec2 at = ivec2(p.x,size.y-1-p.y);
    int offset = effective-size.y+p.y;
    precise float e0 = clamp(float(p.y)*inverse_height,0.0,1.0);
    precise float e1 = offset < 0 ? 0.0 : 1.0-clamp(float(offset)*inverse_height,0.0,1.0);
    vec3 a = correct(texelFetch(upper_image,at,0),p,size,0,e0);
    vec3 b = correct(texelFetch(lower_image,at,0),p,size,1,e1);
    ivec2 r = ramp[p.x];
    precise float weight = p.y < r.x ? 1.0 : p.y > r.y ? 0.0 : fma(float(r.x-p.y),table[256+r.y-r.x],1.0);
    precise vec3 v = clamp(fma(a,vec3(weight),fma(-b,vec3(weight),b)),0.0,1.0);
    precise vec3 scaled = v*255.0, residual = fma(v,vec3(255.0),-scaled);
    vec3 base = floor(scaled), fraction = scaled-base;
    uvec3 q = uvec3(base);
    for (int k=0;k<3;++k) {
        if (fraction[k]>0.5 || (fraction[k]==0.5 && (residual[k]>0.0 || (residual[k]==0.0 && (q[k]&1u)!=0u)))) ++q[k];
    }
    if (native_output!=0) { imageStore(destination,p,vec4(vec3(q)/255.,1)); return; }
    if (bgra != 0) q = q.bgr;
    pixels[p.y*size.x+p.x] = q.r|(q.g<<8)|(q.b<<16)|0xff000000u;
}
