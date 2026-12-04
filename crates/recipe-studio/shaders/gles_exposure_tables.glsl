#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
#extension GL_NV_image_formats : require
precision highp float;
precision highp int;
layout(local_size_x=128) in;
layout(std430,binding=0) readonly buffer Exposure { float solved[]; };
layout(std430,binding=1) readonly buffer RowAlpha { float alpha[]; };
layout(std430,binding=2) writeonly buffer Blend { float gain[]; };
layout(rgba32f,binding=0) writeonly uniform highp image2D factor_left;
layout(rgba32f,binding=1) writeonly uniform highp image2D factor_right;
layout(rg32f,binding=2) writeonly uniform highp image2D gray;
uniform ivec2 size;
void main() {
    int x=int(gl_GlobalInvocationID.x), w=size.x, h=size.y;
    for(int eye=0;eye<2;++eye) {
        int base=eye*(h+7*w);
        if(x<h)gain[base+x]=alpha[eye*h+x];
        if(x>=w)continue;
        int f=eye*4*w+x*4, e=8*w+eye*3*w+x*3;
        for(int c=0;c<4;++c)gain[base+h+4*x+c]=solved[f+c];
        for(int c=0;c<3;++c)gain[base+h+4*w+3*x+c]=solved[e+c];
        vec4 factor=vec4(solved[f],solved[f+1],solved[f+2],0.0);
        if(eye==0)imageStore(factor_left,ivec2(x,0),factor);
        else imageStore(factor_right,ivec2(x,0),factor);
    }
    if(x<w)imageStore(gray,ivec2(x,0),vec4(solved[4*x+3],solved[4*w+4*x+3],0,0));
}
