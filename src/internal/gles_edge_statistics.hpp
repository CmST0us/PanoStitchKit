#pragma once
// Shared GLES edge-statistics contract used by the resident backend and its
// independent CPU-oracle probe. Rows retain the original half accumulation order.
#include "panostitchkit/edge_compensation.hpp"
#include "edge_mask_byte_tables.hpp"
#include "metal_reciprocal.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
namespace panostitchkit::internal {
inline constexpr const char* glesEdgeStatisticsShader=R"GLSL(#version 310 es
#extension GL_EXT_gpu_shader5 : require
precision highp float;
precision highp int;
layout(local_size_x=64) in;
uniform highp sampler2D first_image;
uniform highp sampler2D second_image;
uniform int source_flipped;
uniform uint width;
uniform int height;
uniform int phase;
uniform int red_channel;
uniform float alpha_threshold;
struct Geometry { vec4 values; ivec4 ranges[5]; };
layout(std430,binding=0) readonly buffer Tables {
    float normalized[256];
    uvec2 difference_bounds[256];
    Geometry geometry[]; // exact reciprocal values and integer row ranges
};
layout(std430,binding=1) buffer Output { uint words[]; };
vec3 half3(vec3 value){
    return vec3(unpackHalf2x16(packHalf2x16(value.xy)),
                unpackHalf2x16(packHalf2x16(vec2(value.z,0.0))).x);
}
bool matchByte(uint a,uint b){return a>=difference_bounds[b].x && a<=difference_bounds[b].y;}
uvec4 readPixel(highp sampler2D input_image,ivec2 at){
    if(source_flipped!=0)at.y=height-1-at.y;
    return uvec4(round(texelFetch(input_image,at,0)*255.0));
}
vec4 readNormalized(highp sampler2D input_image,ivec2 at){
    if(source_flipped!=0)at.y=height-1-at.y;
    vec4 value=texelFetch(input_image,at,0);
    return vec4(unpackHalf2x16(packHalf2x16(value.xy)),unpackHalf2x16(packHalf2x16(value.zw)));
}
void main(){
    uint x=gl_GlobalInvocationID.x;if(x>=width)return;
    if(phase==0){
        int left=0,right=0,matches=0;
        for(int y=0;y<height;++y){
            uvec4 p=readPixel(first_image,ivec2(x,y)),q=readPixel(second_image,ivec2(x,y));
            bool a=p.a>=253u,b=q.a>=253u;
            left+=int(a);right+=int(b);
            matches+=int(a && b && matchByte(p.r,q.r) && matchByte(p.g,q.g) && matchByte(p.b,q.b));
        }
        words[x]=uint(left);words[width+x]=uint(right);words[2u*width+x]=uint(matches);return;
    }
    uint lane=gl_GlobalInvocationID.y,eye=lane/9u,region=lane%9u;
    int left=int(words[x]),right=int(words[width+x]);
    int overlap=max(left-height+right,0),start=height-right;
    vec4 params=geometry[overlap].values;
    int lo=start,hi=left;
    if(eye==0u && params.x>0.3)lo=clamp(start-int(ceil(float(height)*0.05)),0,height);
    else if(eye!=0u && params.x>0.3)hi=clamp(left+int(ceil(float(height)*0.05)),0,height);
    if(params.x>1e-4){lo=clamp(start+4,0,height);hi=clamp(left-4,0,height);}
    precise vec3 sum=vec3(0.0);int count=0;precise float luminance=0.0;
    uint bin_base=(7u+eye*16u)*width+x;
    if(region==8u)for(uint b=0u;b<16u;++b)words[bin_base+b*width]=0u;
    // The table evaluates the same clamped float product for every integer
    // y-start and uses lower_bound, so no approximate division changes borders.
    ivec4 ranges=geometry[overlap].ranges[region/2u];
    ivec2 range=region%2u==0u?ranges.xy:ranges.zw;
    lo=max(lo,start+range.x);hi=min(hi,start+range.y);
    // Regions/eyes are independent; each invocation keeps the original y order
    // for its own three half accumulators. No parallel half reduction occurs.
    for(int y=lo;y<hi;++y){
        precise float t=overlap>1?clamp((float(y)-float(start))*params.y,0.0,1.0):0.0;
        vec4 first=readNormalized(first_image,ivec2(x,y));
        vec4 pixel=eye==0u?first:readNormalized(second_image,ivec2(x,y));
        if(pixel.a<0.99)continue;
        bool valid=first.a>alpha_threshold;
        if((params.x<0.3 || (t>0.1 && t<0.9)) && !valid)continue;
        float r=pixel[red_channel],g=pixel.g,b=pixel[2-red_channel];
        precise float Y=fma(b,0.114,fma(g,0.587,r*0.299));
        if(region==8u){
            luminance+=unpackHalf2x16(packHalf2x16(vec2(Y,0.0))).x;
            int bin=clamp(int(fma(Y,15.0,0.5)),0,15);words[bin_base+uint(bin)*width]+=1u;
        }else{
            precise vec3 color=half3(vec3(Y,fma(r-Y,0.713,0.5),fma(b-Y,0.564,0.5)));
            precise vec3 added=sum+color;sum=half3(added);++count;
        }
    }
    if(region==8u){
        precise float curve=luminance*255.0*params.w;
        words[(3u+eye*2u)*width+x]=floatBitsToUint(curve);
        words[(4u+eye*2u)*width+(width-1u-x)]=floatBitsToUint(curve);
    }else{
        uint info_base=(39u+eye*32u+region)*width+x;
        words[info_base]=floatBitsToUint(sum.x);words[info_base+8u*width]=floatBitsToUint(sum.y);
        words[info_base+16u*width]=floatBitsToUint(sum.z);words[info_base+24u*width]=floatBitsToUint(float(count));
    }
}
)GLSL";

inline std::vector<std::uint32_t> makeGlesEdgeStatisticsTables(unsigned height,float threshold) {
        EdgeMaskByteTables table(threshold);
        std::vector<std::uint32_t> packed(768+(height+1)*24);
        std::memcpy(packed.data(),table.normalized,sizeof(table.normalized));
        for(unsigned i=0;i<256;++i){packed[256+i*2]=table.lower[i];packed[257+i*2]=table.upper[i];}
        for(unsigned overlap=0;overlap<=height;++overlap){
            float values[]={std::fma(-float(overlap),metalFastReciprocal(float(height)),1.f),
                overlap>1?metalFastReciprocal(float(overlap)-1.f):0.f,
                overlap?std::max(.1f,4.f*metalFastReciprocal(float(overlap))):.1f,
                metalFastReciprocal(std::fma(float(overlap),.4f,1e-5f))};
            const auto base=768+overlap*24;
            std::memcpy(packed.data()+base,values,sizeof(values));
            const float low[]={-1.f,-1.f,.05f,.2f,.4f,.65f,.7f,1.f-values[2],.3f};
            const float high[]={values[2],.3f,.35f,.6f,.8f,.95f,2.f,2.f,.7f};
            const auto lowerBound=[&](float threshold){
                int lo=-int(height),hi=int(height)+1;
                while(lo<hi){const int mid=lo+(hi-lo)/2;
                    const float t=overlap>1?std::clamp(float(mid)*values[1],0.f,1.f):0.f;
                    if(t>=threshold)hi=mid;else lo=mid+1;
                }
                return lo;
            };
            for(unsigned region=0;region<9;++region){
                packed[base+4+region*2]=std::uint32_t(lowerBound(low[region]));
                packed[base+5+region*2]=std::uint32_t(lowerBound(high[region]));
            }
        }
        return packed;
}
// Caller validates 32 <= width <= 1920, and maps at least 103*width words.
inline DjiEdgeCompensationFrameInput unpackGlesEdgeStatistics(const std::uint32_t* data,
    unsigned width,std::vector<std::uint32_t>& bins) {
        // Buffer mappings may be uncached on this device. Bulk-copy bins before
        // the CPU reduction, rather than issuing scalar mapped-memory loads.
        bins.resize(width*32);
        std::memcpy(bins.data(),data+7*width,bins.size()*4);
        DjiEdgeCompensationFrameInput out;
        for(unsigned i=0;i<3;++i){out.columns[i].resize(width);std::memcpy(out.columns[i].data(),data+i*width,width*4);}
        for(unsigned i=0;i<4;++i){out.curves[i].resize(width);std::memcpy(out.curves[i].data(),data+(3+i)*width,width*4);}
        for(unsigned eye=0;eye<2;++eye){
            out.histogram[eye].resize(1024);out.light_infos[eye].resize(32*1920);
            const auto blockWidth=std::max(width/64,1u);
            for(unsigned block=0;block<64;++block){
                const auto first=std::min(block*blockWidth,width),last=block==63?width:std::min((block+1)*blockWidth,width);
                for(unsigned bin=0;bin<16;++bin){
                    std::uint32_t sum=0;const auto* row=bins.data()+(eye*16+bin)*width;
                    for(unsigned x=first;x<last;++x)sum+=row[x];
                    out.histogram[eye][block*16+bin]=std::int32_t(sum);
                }
            }
            for(unsigned row=0;row<32;++row)std::memcpy(out.light_infos[eye].data()+row*1920,data+(39+eye*32+row)*width,width*4);
        }
        return out;
}
} // namespace panostitchkit::internal
