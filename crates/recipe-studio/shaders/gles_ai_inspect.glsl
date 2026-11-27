#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=64) in;
uniform highp sampler2D upper_image, lower_image, motion0, motion1, flow0, flow1;
uniform ivec2 grid, model_size;
uniform int temporal;
uniform vec2 mask_scale;
layout(std430,binding=0) writeonly buffer Inspection { uint words[]; };

int alphaByte(highp sampler2D image,ivec2 p) {
    return int(roundEven(texelFetch(image,p,0).a*255.0));
}
// Studio's Carotene mask resize rounds each 7-bit interpolation independently.
uint maskValue(highp sampler2D image,ivec2 p,ivec2 size) {
    vec2 scale=mask_scale;
    precise float px=fma(float(p.x),scale.x,fma(scale.x,.5,-.5));
    precise float py=fma(float(p.y)+.5,scale.y,-.5);
    int right=int(ceil(px)), top=int(floor(py));
    int wx=int((float(right)-px)*128.), wy=int((float(top+1)-py)*128.);
    ivec2 a=clamp(ivec2(right-1,top),ivec2(0),size-1);
    ivec2 b=clamp(ivec2(right,top+1),ivec2(0),size-1);
    int leftValue=(alphaByte(image,a)*wy+alphaByte(image,ivec2(a.x,b.y))*(128-wy)+64)>>7;
    int rightValue=(alphaByte(image,ivec2(b.x,a.y))*wy+alphaByte(image,b)*(128-wy)+64)>>7;
    return uint((leftValue*wx+rightValue*(128-wx)+64)>>7);
}
void main() {
    int i=int(gl_GlobalInvocationID.x);
    ivec2 size=textureSize(upper_image,0);
    if (i<size.x) {
        int top=0,bottom=size.y-1;
        for (int y=size.y-1;y>=0;--y) {
            if (texelFetch(lower_image,ivec2(i,y),0).a<.5) { top=y+1; break; }
        }
        for (int y=0;y<size.y;++y) {
            if (texelFetch(upper_image,ivec2(i,y),0).a<.5) { bottom=max(0,y-1); break; }
        }
        words[i]=uint(bottom)|(uint(top)<<16);
    }
    int n=grid.x*grid.y;
    if (i<n) {
        ivec2 p=ivec2(i%grid.x,i/grid.x);
        words[size.x+i]=maskValue(upper_image,p,size)|(maskValue(lower_image,p,size)<<8);
        if (temporal!=0) {
            words[size.x+n+i]=packUnorm4x8(texelFetch(motion0,p,0));
            words[size.x+2*n+i]=packUnorm4x8(texelFetch(motion1,p,0));
        }
    }
    if (i<model_size.x*model_size.y) {
        ivec2 p=ivec2(i%model_size.x,i/model_size.x);
        uvec4 v=floatBitsToUint(vec4(texelFetch(flow0,p,0).rg,texelFetch(flow1,p,0).rg));
        int base=size.x+(temporal!=0 ? 3 : 1)*n+4*i;
        for (int k=0;k<4;++k) words[base+k]=v[k];
    }
}
