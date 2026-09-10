#include "internal/ai_portable.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
namespace panostitchkit {
namespace internal {
namespace {
float metalIntegerReciprocal(std::size_t denominator) {
    static constexpr std::uint32_t bits[] = {
// 表已迁到 host provider；这里引用同一份资产而不是复制一份。
// 旧实现在 P5 退出时，这行连同本文件一起删除。
#include "../platforms/providers/host/src/metal_integer_reciprocals.inc"
    };
    static_assert(sizeof(bits)/sizeof(bits[0])==16384);
    float value;std::memcpy(&value,&bits[denominator-1],sizeof(value));return value;
}
}

Result<FlowField> resizeDjiAiFlowPortable(const FlowField& flow, std::size_t w,
                                        std::size_t h, float sx, float sy) {
    auto status=flow.validate(); if(!status) return status;
    if(!w || !h || w>16384 || h>16384 || flow.width>16384 || flow.height>16384 ||
       !std::isfinite(sx) || !std::isfinite(sy))
        return Status::error(ErrorCode::invalid_argument,"Invalid flow resize dimensions or scale");
    for(std::size_t y=0;y<flow.height;++y) for(std::size_t x=0;x<flow.width*2;++x)
        if(!std::isfinite(flow.values[y*flow.row_stride+x]))
            return Status::error(ErrorCode::invalid_argument,"Nonfinite resize input");
    FlowField out;out.width=w;out.height=h;out.row_stride=w*2;out.values.resize(w*h*2);
    for(std::size_t j=0;j<h;++j) for(std::size_t i=0;i<w;++i) {
        // Metal fast arithmetic hoists dimension reciprocals and contracts the
        // half-pixel subtraction. Preserve each rounding boundary explicitly.
        float px=std::fma(float(i)+0.5f,float(flow.width)*(metalIntegerReciprocal(w)),-0.5f);
        float py=std::fma(float(j)+0.5f,float(flow.height)*(metalIntegerReciprocal(h)),-0.5f);
        int x=int(std::floor(px)),y=int(std::floor(py));
        auto at=[&](int xx,int yy,unsigned c){return flow.values[std::size_t(yy)*flow.row_stride+std::size_t(xx)*2+c];};
        for(unsigned ch=0;ch<2;++ch) {
            float value;
            if(x<0 || y<0 || x>=int(flow.width) || y>=int(flow.height))
                value=at(std::clamp(x,0,int(flow.width)-1),std::clamp(y,0,int(flow.height)-1),ch);
            else {
                float dx=px-float(x),dy=py-float(y);
                float a=(1.f-dx)*(1.f-dy),b=(1.f-dy)*dx,c=(1.f-dx)*dy,d=dx*dy;
                int x1=std::min(x+1,int(flow.width)-1),y1=std::min(y+1,int(flow.height)-1);
                value=std::fma(b,at(x1,y,ch),a*at(x,y,ch));
                value=std::fma(c,at(x,y1,ch),value);
                value=std::fma(d,at(x1,y1,ch),value);
            }
            out.values[j*out.row_stride+i*2+ch]=value*(ch?sy:sx);
        }
    }
    return out;
}
Result<std::vector<float>> packDjiAiInputPortable(ConstImageView input) {
    if(!input.validate() || input.width!=960 || input.height!=96 ||
       (input.format!=PixelFormat::rgba8 && input.format!=PixelFormat::bgra8))
        return Status::error(ErrorCode::invalid_argument,"Model packing requires a 960x96 RGBA8/BGRA8 image");
    constexpr std::size_t plane=960*96;
    std::vector<float> out(plane*3,0.f);
    unsigned red=input.format==PixelFormat::bgra8?2:0;
    for(std::size_t y=0;y<96;++y) for(std::size_t x=0;x<960;++x) {
        const auto* p=input.data+y*input.row_stride+x*4;
        if(p[3]>127) for(unsigned c=0;c<3;++c) {
            const unsigned channel=c==1?1:(c==0?red:2-red);
            // UNORM8 texture reads divide with float rounding before scaling.
            // Multiplication by a pre-rounded reciprocal changes the model bits.
            out[c*plane+y*960+x]=(float(p[channel])/255.f)*255.f;
        }
    }
    return out;
}
}
#ifndef __APPLE__
Result<FlowField> resizeDjiAiFlow(const FlowField& f,std::size_t w,std::size_t h,float x,float y) {
    return internal::resizeDjiAiFlowPortable(f,w,h,x,y);
}
Result<std::vector<float>> packDjiAiCoreMlInput(ConstImageView input) {
    return internal::packDjiAiInputPortable(input);
}
#endif
}
