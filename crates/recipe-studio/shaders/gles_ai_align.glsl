#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=32, local_size_y=4) in;
layout(std430,binding=0) readonly buffer Previous { uvec4 previous[]; };
layout(std430,binding=1) writeonly buffer Next { uvec4 next_frame[]; };
layout(std430,binding=2) readonly buffer Source { vec2 src[]; };
layout(std430,binding=3) writeonly buffer Destination { vec2 dst[]; };
uniform highp sampler2D motion0, motion1, flow0, flow1;
uniform ivec2 grid;
uniform int operation, temporal, has_history;
uniform float zero, clip_limit;

// A stored word carries the original RGBA8 motion sample. Round both the
// normalized channels and each RGB difference/sum to binary16, as in Studio.
// All nonzero motion magnitudes are normal binary16 values in [2^-14,3].
// Explicit round-to-even keeps intermediate RGB sums in binary16 on NVIDIA.
float halfRound(float v) {
    uint bits=floatBitsToUint(v);
    return uintBitsToFloat((bits+0xfffu+((bits>>13)&1u)) & 0xffffe000u);
}
vec3 halfRgb(uint word) {
    vec3 rgb=vec3((uvec3(word)>>uvec3(0,8,16)) & 255u)*(1.0/255.0);
    return vec3(halfRound(rgb.r),halfRound(rgb.g),halfRound(rgb.b));
}
float distanceRgb(uint current, uint old) {
    precise vec3 d=abs(halfRgb(current)-halfRgb(old));
    return halfRound(halfRound(halfRound(d.r)+halfRound(d.g))+halfRound(d.b));
}
void fuse(ivec2 p, int i) {
    vec2 a=texelFetch(flow0,p,0).rg, b=texelFetch(flow1,p,0).rg;
    vec2 left=min(-a,vec2(clip_limit)), right=max(-b,vec2(-clip_limit));
    left=mix(b,left,greaterThan(abs(left),abs(b)));
    right=mix(a,right,greaterThan(abs(right),abs(a)));
    precise vec2 fused=0.5*(right-left);
    if (temporal!=0) {
        uvec2 motion=uvec2(packUnorm4x8(texelFetch(motion0,p,0)),packUnorm4x8(texelFetch(motion1,p,0)));
        if (has_history!=0) {
            uvec4 old=previous[i];
            float delta=max(distanceRgb(motion.x,old.x),distanceRgb(motion.y,old.y));
            float weight=min(1.0,delta*0.6375);
            float cap=p.y<grid.y/4 || p.y>grid.y-(grid.y+3)/4 ? 0.5 : 0.8;
            precise float alpha=clamp(fma(-4.0*weight,abs(fused.y),1.0),0.1,cap);
            precise vec2 current=fma(vec2(1.0-alpha),fused,vec2(zero));
            fused=fma(vec2(alpha),uintBitsToFloat(old.zw),current);
        }
        next_frame[i]=uvec4(motion,floatBitsToUint(fused));
    }
    dst[i]=fused;
}
// Correct a rounded reciprocal multiplication to match the host's f32 division.
vec2 divideRounded(vec2 value,float divisor) {
    precise vec2 q=value*(1.0/divisor);
    return fma(fma(-q,vec2(divisor),value),vec2(1.0/divisor),q);
}
int reflect101(int x,int size) {
    return x<0 ? -x : (x>=size ? 2*size-2-x : x);
}
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if (p.y>=grid.y) return;
    if (operation<3) {
        if (p.x>=grid.x) return;
        int i=p.y*grid.x+p.x;
        if (operation==0) { fuse(p,i); return; }
        bool horizontal=operation==1;
        float weight=uintBitsToFloat(horizontal ? 0x3e4ccccdu : 0x3e4cccccu);
        precise vec2 sum=vec2(0);
        for (int k=-2;k<=2;++k) {
            ivec2 at=clamp(p+(horizontal ? ivec2(k,0) : ivec2(0,k)),ivec2(0),grid-1);
            sum=fma(vec2(weight),src[at.y*grid.x+at.x],sum);
        }
        dst[i]=sum;
        return;
    }

    // The 20-column strip contains the right ten columns followed by the left ten.
    if (p.x>=20) return;
    if (operation==3) {
        int row=p.y*grid.x;
        if (p.x>=5 && p.x<15) {
            precise vec2 sum=vec2(0);
            for (int k=5;k<15;++k) sum+=src[row+(k<10 ? grid.x-10+k : k-10)];
            dst[p.y*20+p.x]=divideRounded(sum,10.0);
        } else {
            dst[p.y*20+p.x]=src[row+(p.x<10 ? grid.x-10+p.x : p.x-10)];
        }
        return;
    }
    int column=p.x<10 ? grid.x-10+p.x : p.x-10;
    // On a grid narrower than 20 the reference's later left-edge write wins.
    if (p.x<10 && column<10) return;
    precise vec2 sum=vec2(0);
    for (int dy=-2;dy<=2;++dy) {
        int row=reflect101(p.y+dy,grid.y)*20;
        for (int dx=-2;dx<=2;++dx) sum+=src[row+reflect101(p.x+dx,20)];
    }
    dst[p.y*grid.x+column]=divideRounded(sum,25.0);
}
