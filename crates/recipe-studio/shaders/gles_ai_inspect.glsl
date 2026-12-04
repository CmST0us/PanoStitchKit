#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=32, local_size_y=4) in;
shared ivec2 bounds[128];
uniform highp sampler2D upper_image, lower_image;
uniform ivec2 grid;
uniform vec2 mask_scale;
layout(std430,binding=1) readonly buffer ThresholdTable { uint limits[]; };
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
    ivec2 size=textureSize(upper_image,0);
    int column=int(gl_GlobalInvocationID.x);
    int lane=int(gl_LocalInvocationID.y);
    int slot=int(gl_LocalInvocationIndex);
    int top=0,bottom=size.y-1;
    if (column<size.x) {
        for (int y=size.y-1-lane;y>=0;y-=4) {
            if (texelFetch(lower_image,ivec2(column,y),0).a<.5) { top=y+1; break; }
        }
        for (int y=lane;y<size.y;y+=4) {
            if (texelFetch(upper_image,ivec2(column,y),0).a<.5) { bottom=max(0,y-1); break; }
        }
    }
    bounds[slot]=ivec2(bottom,top);
    barrier();
    if (lane==0 && column<size.x) {
        for (int v=1;v<4;++v) {
            bottom=min(bottom,bounds[slot+v*32].x);
            top=max(top,bounds[slot+v*32].y);
        }
        words[column]=limits[bottom*(size.y+1)+top];
    }
    int i=int(gl_WorkGroupID.x)*128+slot;
    if (i<grid.x*grid.y) {
        ivec2 p=ivec2(i%grid.x,i/grid.x);
        words[size.x+i]=maskValue(upper_image,p,size)|(maskValue(lower_image,p,size)<<8);
    }
}
