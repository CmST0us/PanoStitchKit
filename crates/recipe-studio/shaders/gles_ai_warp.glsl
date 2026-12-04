#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=32, local_size_y=4) in;
layout(std430,binding=0) readonly buffer Source { uint pixels[]; };
layout(std430,binding=1) readonly buffer Flow { vec2 grid[]; };
// CPU divisions preserve the normalized pixel centers of the reference.
layout(std430,binding=2) readonly buffer Geometry { float axis[]; };
layout(std430,binding=3) readonly buffer Limits { float threshold[]; };
layout(rgba8,binding=0) writeonly uniform highp image2D warped;
uniform ivec2 size, grid_size;
uniform vec2 scale;
uniform int eye, filter_edges, native_input, bgra;
uniform highp sampler2D source_image;

// NVIDIA may contract a precise a+b*t into one instruction. An explicit
// FMA with a uniform zero rounds the product before the separate addition.
uniform float zero;
vec4 pixel(ivec2 p) {
    if (native_input!=0) {
        vec4 v=roundEven(texelFetch(source_image,p,0)*255.0);
        if (filter_edges!=0 && (eye==1 ? p.y<20 : size.y>=20 && p.y>size.y-20)) v.a=0.;
        return bgra!=0 ? v.bgra : v;
    }
    uint word = pixels[p.y * size.x + p.x];
    if (filter_edges != 0 && (eye == 1 ? p.y < 20 : size.y >= 20 && p.y > size.y-20))
        word &= 0xffffffu;
    return vec4((uvec4(word) >> uvec4(0,8,16,24)) & 255u);
}
vec4 image_sample(vec2 center) {
    precise vec2 pos = clamp(center-0.5, vec2(0), vec2(size-1));
    ivec2 lo = ivec2(pos), hi = min(lo+1,size-1);
    precise vec2 f = pos-vec2(lo);
    vec4 a = pixel(lo), b = pixel(ivec2(hi.x,lo.y));
    vec4 c = pixel(ivec2(lo.x,hi.y)), d = pixel(hi);
    precise vec4 top = a+fma(b-a,vec4(f.x),vec4(zero)), bottom = c+fma(d-c,vec4(f.x),vec4(zero));
    precise vec4 v = clamp(top+fma(bottom-top,vec4(f.y),vec4(zero)),0.0,255.0);
    vec4 base = floor(v);
    return (base+step(vec4(0.5),v-base))/255.0;
}
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p,size))) return;
    float u = axis[p.x], t = axis[size.x+p.y], limit = threshold[p.x];
    precise vec2 pos = clamp(fma(vec2(u,t),vec2(grid_size),vec2(zero))-0.5,vec2(0),vec2(grid_size-1));
    ivec2 lo = ivec2(pos), hi = min(lo+1,grid_size-1);
    precise vec2 f = pos-vec2(lo);
    vec2 a = grid[lo.y*grid_size.x+lo.x], b = grid[lo.y*grid_size.x+hi.x];
    vec2 c = grid[hi.y*grid_size.x+lo.x], d = grid[hi.y*grid_size.x+hi.x];
    precise vec2 top = a+fma(b-a,vec2(f.x),vec2(zero)), bottom = c+fma(d-c,vec2(f.x),vec2(zero));
    precise vec2 flow = (top+fma(bottom-top,vec2(f.y),vec2(zero)))*scale;
    precise float y = eye == 0 ? (float(size.y)+min(-flow.y,limit))*t
                                : fma(float(size.y),t,zero)+fma(max(flow.y,-limit),1.0-t,zero);
    precise float x = fma(float(size.x),u,zero)+(eye == 0 ? fma(-flow.x,t,zero) : fma(flow.x,1.0-t,zero));
    if (x > float(size.x)) x += 1.0-float(size.x);
    vec4 value = y >= 0.0 && y <= float(size.y) ? image_sample(vec2(x,y)) : vec4(0);
    // The statistics resampler consumes a vertically inverted, R/B-swapped image.
    imageStore(warped, ivec2(p.x,size.y-1-p.y),value.bgra);
}
