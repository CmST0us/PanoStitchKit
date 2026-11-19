#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=32,local_size_y=4) in;
uniform highp sampler2D source_image;
layout(rgba8,binding=0) writeonly uniform highp image2D corrected;
layout(std430,binding=0) readonly buffer Parameters { float parameters[]; };
uniform int eye, bgra, suppress;
uniform float zero;
// The reference rounds each product before the following add.
float mul(float a,float b) { return fma(a,b,zero); }
float byte_after_half(float x) {
    // Below binary16 normal range, all possible results quantize to byte zero.
    uint bits = floatBitsToUint(clamp(x,0.0,1.0));
    bits = (bits+0xfffu+((bits>>13)&1u))&0xffffe000u;
    precise float scaled = uintBitsToFloat(bits)*255.0;
    float base = floor(scaled);
    return (base+step(0.5,scaled-base))/255.0;
}
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy), size=imageSize(corrected);
    if (any(greaterThanEqual(p,size))) return;
    vec4 src = texelFetch(source_image,p,0);
    ivec4 bytes = ivec4(roundEven(src*255.0));
    if (suppress != 0 && parameters[bytes.a] < unpackHalf2x16(0x3b33u).x) {
        imageStore(corrected,p,vec4(0));
        return;
    }
    if (bgra != 0) bytes = bytes.bgra;
    vec3 rgb = vec3(parameters[bytes.r],parameters[bytes.g],parameters[bytes.b]);
    precise float l = mul(rgb.r,.299)+mul(rgb.g,.587)+mul(rgb.b,.114);
    precise vec3 ycc = vec3(l*100.0, mul(rgb.r-l,(.713*100.0))+50.0, mul(rgb.b-l,(.564*100.0))+50.0);
    int base = 256+eye*(3*size.x+size.y);
    int gain = base+p.x*3;
    vec3 g = vec3(parameters[gain],parameters[gain+1],parameters[gain+2]);
    precise vec3 adjusted = min(ycc*g,vec3(100.0));
    precise float y = mul(adjusted.x,.01);
    precise float r = (y-.7012623)+mul(adjusted.y,.014025246);
    precise float b = (y-.8865248)+mul(adjusted.z,.017730495);
    precise float green = (y-mul(r,.299)-mul(b,.114))*1.7035775;
    float alpha = parameters[base+3*size.x+p.y];
    precise vec3 mixed = rgb+fma(vec3(alpha),vec3(r,green,b)-rgb,vec3(zero));
    vec4 result = vec4(byte_after_half(mixed.r),byte_after_half(mixed.g),byte_after_half(mixed.b),src.a);
    imageStore(corrected,p,bgra != 0 ? result.bgra : result);
}
