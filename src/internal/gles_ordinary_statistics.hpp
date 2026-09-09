#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "temporal_half.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
namespace panostitchkit::internal {
// Histogram inputs use half UNORM; color inputs use float UNORM. Verify every
// byte/255 value on this renderer before using its float texture conversion.
// The height table preserves CPU threshold rounding and overlap acceptance.
inline constexpr const char* glesOrdinaryStatisticsShader=R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=64) in;
uniform highp sampler2D first_image;
uniform highp sampler2D second_image;
uniform uint width;
uniform int height,phase,source_flipped,red_channel;
uniform vec3 ratio_midpoints;
uniform ivec3 ratio_ties_up;
layout(std430,binding=0) readonly buffer Tables {vec2 geometry[];};
layout(std430,binding=1) buffer Output {uint words[];};
layout(std430,binding=2) writeonly buffer Compact {uint packed_words[];};
float half1(float v){return unpackHalf2x16(packHalf2x16(vec2(v,0.0))).x;}
vec3 half3(vec3 v){return vec3(unpackHalf2x16(packHalf2x16(v.xy)),half1(v.z));}
uvec4 readBytes(highp sampler2D tex,ivec2 at){
    if(source_flipped!=0)at.y=height-1-at.y;
    return uvec4(round(texelFetch(tex,at,0)*255.0));
}
vec4 readFloat(highp sampler2D tex,ivec2 at){
    if(source_flipped!=0)at.y=height-1-at.y;
    return texelFetch(tex,at,0);
}
vec4 readHalf(highp sampler2D tex,ivec2 at){
    vec4 p=readFloat(tex,at);
    return vec4(unpackHalf2x16(packHalf2x16(p.xy)),unpackHalf2x16(packHalf2x16(p.zw)));
}
float grayOf(vec3 c){return fma(c.b,0.0722,fma(c.g,0.7152,c.r*0.2126));}
// Numerator and denominator are binary16. Multiplication by each exact midpoint
// is representable in binary32, avoiding implementation-dependent GLES divide.
bool rejectedRatio(float numerator,float denominator,int index){
    precise float boundary=denominator*ratio_midpoints[index];
    return ratio_ties_up[index]!=0?numerator>=boundary:numerator>boundary;
}
void main(){
    uint x=gl_GlobalInvocationID.x;
    if(phase==3){
        uint lane=gl_GlobalInvocationID.y;
        if(lane==0u && x<width){
            for(uint row=0u;row<7u;++row)packed_words[row*width+x]=words[row*width+x];
            for(uint row=0u;row<32u;++row)packed_words[(7u+row)*width+x]=words[(55u+row)*width+x];
        }else if(lane>0u && x<64u){
            uint bin=lane-1u,bw=max(width/64u,1u),first=min(x*bw,width),last=x==63u?width:min((x+1u)*bw,width);
            uint sum=0u;for(uint column=first;column<last;++column)sum+=words[(7u+bin)*width+column];
            packed_words[39u*width+bin*64u+x]=sum;
        }
        return;
    }
    if(x>=width)return;
    if(phase==4){
        vec4 a=readFloat(first_image,ivec2(x,0)),b=readFloat(second_image,ivec2(x,0));
        for(uint c=0u;c<4u;++c){words[c*width+x]=floatBitsToUint(a[c]);words[(4u+c)*width+x]=floatBitsToUint(b[c]);}
        return;
    }
    if(phase==0){
        int left=0,right=0;
        for(int y=0;y<height;++y){left+=int(readBytes(first_image,ivec2(x,y)).a>=253u);right+=int(readBytes(second_image,ivec2(x,y)).a>=253u);}
        words[x]=uint(left);words[width+x]=uint(right);return;
    }
    int left=int(words[x]),right=int(words[width+x]),overlap=max(left+right-height,0);
    uint mask_base=87u*width;
    if(phase==1){
        bool restricted=height-right<left-height/10;
        int start=clamp(restricted?height-right:0,0,height),end=clamp(restricted?left:height,start,height);
        float threshold=geometry[overlap].x;
        for(uint b=0u;b<48u;++b)words[(7u+b)*width+x]=0u;
        precise float sumA=0.0,sumB=0.0;int countA=0,countB=0,matches=0;
        for(int y=0;y<height;++y){
            vec4 a=readHalf(first_image,ivec2(x,y)),b=readHalf(second_image,ivec2(x,y));
            bool inside=y>=start && y<end,va=inside && a.a>=0.99,vb=inside && b.a>=0.99;
            vec3 ca=vec3(a[red_channel],a.g,a[2-red_channel]),cb=vec3(b[red_channel],b.g,b[2-red_channel]);float ya=0.0,yb=0.0;
            if(va){ya=grayOf(ca);int bin=clamp(int(fma(ya,23.0,0.5)),0,23);words[(7u+uint(bin))*width+x]+=1u;sumA+=ya;++countA;}
            if(vb){yb=grayOf(cb);int bin=clamp(int(fma(yb,23.0,0.5)),0,23);words[(31u+uint(bin))*width+x]+=1u;sumB+=yb;++countB;}
            uint mask=0u;
            if(va && vb){
                vec3 difference=abs(half3(ca-cb));float d=max(difference.r,max(difference.g,difference.b));
                bool rejected=d>threshold;
                if(!rejected){
                    float high=half1(max(ya,yb)+0.00100040435791015625),low=half1(min(ya,yb)+0.00100040435791015625);
                    rejected=rejectedRatio(high,low,0) || rejectedRatio(d,low,1) || rejectedRatio(d,high,2);
                }
                mask=rejected?0xff000000u:0xffffffffu;matches+=int(!rejected);
            }
            words[mask_base+uint(y)*width+x]=mask;
        }
        words[2u*width+x]=uint(matches);
        words[3u*width+x]=floatBitsToUint(sumA);words[4u*width+x]=floatBitsToUint(float(countA));
        words[5u*width+x]=floatBitsToUint(sumB);words[6u*width+x]=floatBitsToUint(float(countB));return;
    }
    // Precompute both acceptance branches. CPU gray/block analysis later picks
    // the correct candidate per column without a second GPU upload/dispatch.
    uint mode=gl_GlobalInvocationID.y/4u,plane=gl_GlobalInvocationID.y%4u;
    int start=height-right,end=left;
    bool accept=mode!=0u && geometry[overlap].y!=0.0;
    if(plane==1u || plane==2u){start+=4;end-=4;}
    precise vec3 sum=vec3(0.0);int count=0;
    for(int y=start;y<end;++y){
        if(!accept && (words[mask_base+uint(y)*width+x]&255u)==0u)continue;
        vec4 chosen=plane<2u?readFloat(first_image,ivec2(x,y)):readFloat(second_image,ivec2(x,y));
        if(chosen.a<0.99)continue;
        if(plane==1u || plane==2u){
            float other=plane==1u?readFloat(second_image,ivec2(x,y)).a:readFloat(first_image,ivec2(x,y)).a;
            if(other<0.99)continue;
        }
        vec3 c=vec3(chosen[red_channel],chosen.g,chosen[2-red_channel]);
        precise float Y=fma(c.b,0.114,fma(c.g,0.587,c.r*0.299));
        precise vec3 color=vec3(Y,fma(c.r-Y,0.713,0.5),fma(c.b-Y,0.564,0.5));
        precise vec3 added=sum+color;sum=half3(added);++count;
    }
    uint base=(55u+mode*16u+plane*4u)*width+x;
    words[base]=uint(count);words[base+width]=floatBitsToUint(sum.x);
    words[base+2u*width]=floatBitsToUint(sum.y);words[base+3u*width]=floatBitsToUint(sum.z);
}
)GLSL";
struct OrdinaryRatioBoundary {float midpoint;int ties_up;};
inline OrdinaryRatioBoundary ordinaryRatioBoundary(float threshold){
    auto bits=floatToHalfBits(threshold);
    if(halfBitsToFloat(bits)>threshold)--bits;
    return {(halfBitsToFloat(bits)+halfBitsToFloat(bits+1))*.5f,int(bits&1)};
}

inline std::vector<float> makeGlesOrdinaryStatisticsTable(unsigned height,std::array<float,2> thresholds) {
        const auto masked=thresholds[0],valid=thresholds[1];
        std::vector<float> table((height+1)*2);
        const auto mt=halfRound(masked),vt=halfRound(valid);
        for(unsigned overlap=0;overlap<=height;++overlap){
            const float fraction=float(overlap)/float(height);
            const auto factor=halfRound(std::clamp(1.f-fraction,0.f,.2f)*5.f);
            table[overlap*2]=halfRound(std::fma(halfRound(mt-vt),factor,vt));
            table[1+overlap*2]=fraction>.95f?1.f:0.f;
        }
        return table;
}
// 39 planar rows followed by 48 * 64 reduced bin words. A single bulk copy
// avoids scalar reads from potentially uncached GL mappings.
inline DjiPreparedOrdinaryStatistics unpackGlesOrdinaryStatistics(const std::uint32_t* data,
    unsigned width,unsigned height,std::array<float,2> thresholds,std::vector<std::uint32_t>& words) {
    words.resize(width*39+3072);std::memcpy(words.data(),data,words.size()*4);
    DjiPreparedOrdinaryStatistics out;out.width=width;out.height=height;out.thresholds=thresholds;
    for(unsigned column=0;column<3;++column){out.columns[column].resize(width);
        std::memcpy(out.columns[column].data(),words.data()+column*width,width*4);}
    out.gray.resize(width*4);
    for(unsigned x=0;x<width;++x)for(unsigned c=0;c<4;++c)
        std::memcpy(&out.gray[x*4+c],words.data()+(3+c)*width+x,4);
    for(unsigned eye=0;eye<2;++eye){out.histogram[eye].resize(64*24);
        for(unsigned block=0;block<64;++block)for(unsigned bin=0;bin<24;++bin)
            out.histogram[eye][block*24+bin]=words[39*width+(eye*24+bin)*64+block];}
    for(unsigned mode=0;mode<2;++mode){auto& color=out.colors[mode];
        color.counts.resize(width*4);color.y.resize(width*4);color.cr.resize(width*4);color.cb.resize(width*4);
        for(unsigned plane=0;plane<4;++plane){const auto* row=words.data()+(7+mode*16+plane*4)*width;
            std::memcpy(color.counts.data()+plane*width,row,width*4);std::memcpy(color.y.data()+plane*width,row+width,width*4);
            std::memcpy(color.cr.data()+plane*width,row+width*2,width*4);std::memcpy(color.cb.data()+plane*width,row+width*3,width*4);
        }
    }
    return out;
}
} // namespace panostitchkit::internal
