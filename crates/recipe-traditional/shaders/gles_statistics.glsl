#version 310 es
// SPDX-License-Identifier: LicenseRef-Proprietary
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Upper { uint upper[]; };
layout(std430,binding=1) readonly buffer Lower { uint lower[]; };
layout(std430,binding=2) buffer Comparison { uint mask[]; };
layout(std430,binding=3) buffer Summary { uint summary[]; };
layout(std430,binding=4) readonly buffer ColumnConfig { ivec4 config[]; };
uniform ivec2 size;
uniform int mode, bgra, coverage_byte;
uniform float valid_difference, masked_difference, zero;

float halfRound(float v) { // Some GLES compilers cancel adjacent pack/unpack instructions.
    uint bits=floatBitsToUint(abs(v));
    if (bits < 0x38800000u) return sign(v)*roundEven(abs(v)*16777216.0)/16777216.0;
    bits=(bits+0xfffu+((bits>>13)&1u))&0xffffe000u;
    return sign(v)*uintBitsToFloat(bits>=0x47800000u ? 0x7f800000u : bits); }
vec3 halfRound(vec3 v) {
    return vec3(halfRound(v.x),halfRound(v.y),halfRound(v.z));
}
vec3 rgb(uint word) {
    uvec3 bytes = (uvec3(word) >> uvec3(0,8,16)) & 255u;
    return halfRound(vec3(bgra != 0 ? bytes.bgr : bytes)/255.0);
}
float mul(float a,float b) { return fma(a,b,zero); }
float luma(vec3 v) { return fma(v.r,.2126,fma(v.g,.7152,v.b*.0722)); }
vec3 color(vec3 v) {
    precise float y=mul(v.r,.299)+mul(v.g,.587)+mul(v.b,.114);
    precise vec3 c=vec3(mul(y,100.0),mul(v.r-y,.713*100.0)+50.0,mul(v.b-y,.564*100.0)+50.0);
    return fma(c,vec3(.01),vec3(zero));
}
void histogram(int x) {
    int uh=0,lh=0,first=size.y-1,second=0;
    bool found=false;
    for (int y=0;y<size.y;++y) {
        int i=y*size.x+x;
        int a=int(upper[i]>>24), b=int(lower[i]>>24);
        uh+=int(a>=253); lh+=int(b>=253);
        if (!found && a<coverage_byte) { first=max(y-1,0); found=true; }
        if (b<coverage_byte) second=y+1;
    }
    int begin=size.y-lh, end=uh;
    if (begin>=uh-size.y/10) { begin=0; end=size.y; }
    float gap=halfRound(clamp(1.0-float(max(uh+lh-size.y,0))/float(size.y),0.0,.2)*5.0);
    float m=halfRound(masked_difference);
    float t=halfRound(halfRound(halfRound(halfRound(valid_difference)-m)*gap)+m);
    uint binsA[24], binsB[24];
    for (int k=0;k<24;++k) { binsA[k]=0u; binsB[k]=0u; }
    int pairs=0;
    precise vec4 gray=vec4(0);
    uint bits=0u;
    for (int y=0;y<size.y;++y) {
        int i=y*size.x+x;
        if (y>=begin && y<end) {
            uint a=upper[i], b=lower[i];
            bool av=(a>>24)>=253u, bv=(b>>24)>=253u;
            vec3 ac=rgb(a),bc=rgb(b);
            float ay=luma(ac), by=luma(bc);
            if (av) { gray.xy+=vec2(ay,1); ++binsA[clamp(int(mul(ay,23.)+.5),0,23)]; }
            if (bv) { gray.zw+=vec2(by,1); ++binsB[clamp(int(mul(by,23.)+.5),0,23)]; }
            vec3 diff=abs(halfRound(ac-bc));
            float d=max(diff.x,max(diff.y,diff.z));
            if (av && bv && d<=t) {
                float hi=halfRound(max(ay,by)+.0010004044), lo=halfRound(min(ay,by)+.0010004044);
                if (halfRound(hi/lo)<=2.2 && halfRound(d/lo)<=1.2998047 && halfRound(d/hi)<=.30004883) {
                    bits|=1u<<uint(y%32); ++pairs;
                }
            }
        }
        if (y%32==31 || y+1==size.y) { mask[(y/32)*size.x+x]=bits; bits=0u; }
    }
    int base=x*57;
    summary[base]=uint(uh); summary[base+1]=uint(lh); summary[base+2]=uint(pairs);
    for (int i=0;i<4;++i) summary[base+3+i]=floatBitsToUint(gray[i]);
    for (int i=0;i<24;++i) { summary[base+7+i]=binsA[i]; summary[base+31+i]=binsB[i]; }
    summary[base+55]=uint(first); summary[base+56]=uint(second);
}
void colors(int x) {
    ivec4 cfg=config[x];
    uint n[4]; vec3 sum[4];
    for (int i=0;i<4;++i) { n[i]=0u; sum[i]=vec3(0); }
    for (int y=cfg.x;y<cfg.y;++y) {
        if (cfg.z==0 && (mask[(y/32)*size.x+x] & (1u<<uint(y%32)))==0u) continue;
        int i=y*size.x+x;
        uint a=upper[i], b=lower[i];
        bool av=(a>>24)>=253u, bv=(b>>24)>=253u;
        vec3 ca=color(rgb(a)), cb=color(rgb(b));
        if (av) { sum[0]=halfRound(sum[0]+ca); ++n[0]; }
        if (bv) { sum[3]=halfRound(sum[3]+cb); ++n[3]; }
        if (av && bv && y>=cfg.x+4 && y<cfg.y-4) {
            sum[1]=halfRound(sum[1]+ca); ++n[1];
            sum[2]=halfRound(sum[2]+cb); ++n[2];
        }
    }
    for (int i=0;i<4;++i) {
        summary[x*16+i]=n[i];
        for (int k=0;k<3;++k) summary[x*16+(k+1)*4+i]=floatBitsToUint(sum[i][k]);
    }
}
void main() {
    int x=int(gl_GlobalInvocationID.x);
    if (x>=size.x) return;
    if (mode==0) histogram(x); else colors(x);
}
