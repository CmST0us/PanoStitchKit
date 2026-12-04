#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=32, local_size_y=4) in;
shared ivec2 bounds[128];
uniform highp sampler2D upper_image, lower_image;
layout(std430,binding=0) readonly buffer Seam { int seam[]; };
layout(std430,binding=1) writeonly buffer Ramps { ivec2 ramp[]; };
uniform float margin_fraction, ramp_rows, coverage_threshold;
uniform int seam_offset;
void main() {
    int x = int(gl_GlobalInvocationID.x);
    ivec2 size = textureSize(upper_image,0);
    int lane = int(gl_LocalInvocationID.y);
    int slot = int(gl_LocalInvocationIndex);
    int first = size.y-1, second = 0;
    if (x < size.x) {
        for (int y=lane; y<size.y; y+=4) {
            if (texelFetch(upper_image,ivec2(x,size.y-1-y),0).a < coverage_threshold) {
                first = max(y-1,0);
                break;
            }
        }
        for (int y=size.y-1-lane; y>=0; y-=4) {
            if (texelFetch(lower_image,ivec2(x,size.y-1-y),0).a < coverage_threshold) {
                second = y+1;
                break;
            }
        }
    }
    bounds[slot] = ivec2(first,second);
    barrier();
    if (lane != 0 || x >= size.x) return;
    for (int v=1;v<4;++v) {
        first = min(first,bounds[slot+v*32].x);
        second = max(second,bounds[slot+v*32].y);
    }
    precise float margin = float(first-second)*margin_fraction;
    precise float high = float(first)-margin, low = float(second)+margin;
    precise float start = max(min(float(seam[x]+seam_offset),high)-ramp_rows,low);
    int top = clamp(int(start),0,size.y-1);
    int bottom = clamp(int(min(start+ramp_rows,high)),0,size.y-1);
    ramp[x] = ivec2(top,max(top+1,bottom));
}
