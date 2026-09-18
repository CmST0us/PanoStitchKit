#include "pano/recipes/traditional/metal_blend.hpp"

#include "pano/platforms/metal/compute_pass.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/render_pass.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include "pano/platforms/metal/resource_pool.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>

namespace pano::recipes::traditional {
namespace {
namespace m = platforms::metal;
namespace h = platforms::host;

// Keep the CPU reference's accumulation order, explicit FMA and half-rounding.
// In particular the Gaussian is not replaced by a separable approximation:
// each 25-tap result is quantized to UNorm8 before the high/low decomposition.
constexpr const char* source = R"MSL(
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct Params { uint w, h; int step; uint red, eye; int deviceType;
 float threshold, validDifference, maskedDifference;
 uint gridW,gridH;float scaleW,scaleH; };
uint4 pisLowSample(device const uchar4* image,uint w,uint h,float x,float y) {
 float2 pos=float2(x,y),base=floor(pos);
 int2 a=clamp(int2(base),int2(0),int2(w-1,h-1));
 int2 b=clamp(int2(base)+1,int2(0),int2(w-1,h-1));
 float2 f=floor((pos-base)*256.0f+0.5f)*(1.0f/256.0f);
 float4 tl=float4(image[a.y*w+a.x]),tr=float4(image[a.y*w+b.x]);
 float4 bl=float4(image[b.y*w+a.x]),br=float4(image[b.y*w+b.x]);
 float4 top=fma(tr-tl,f.x,tl),bottom=fma(br-bl,f.x,bl);
 return uint4(floor(fma(fma(bottom-top,f.y,top),16.0f,0.5f)));
}
float4 pisLowNormalized(uint4 i,constant float* table) {
 return float4(table[i.r],table[i.g],table[i.b],table[i.a]);
}
constant float lowWeights[25]={
 .0144195556640625f,.0280914306640625f,.035064697265625f,.0280914306640625f,.0144195556640625f,
 .0280914306640625f,.0546875f,.06829833984375f,.0546875f,.0280914306640625f,
 .035064697265625f,.06829833984375f,.0853271484375f,.06829833984375f,.035064697265625f,
 .0280914306640625f,.0546875f,.06829833984375f,.0546875f,.0280914306640625f,
 .0144195556640625f,.0280914306640625f,.035064697265625f,.0280914306640625f,.0144195556640625f};
kernel void pisLowResize(constant Params& p [[buffer(0)]],
 device const uchar4* input [[buffer(1)]],device uchar4* output [[buffer(2)]],
 device const float* axes [[buffer(3)]],constant float* table [[buffer(4)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y>=p.h)return;
 float4 value=pisLowNormalized(pisLowSample(input,p.gridW,p.gridH,axes[g.x],axes[p.w+g.y]),table);
 output[g.y*p.w+g.x]=uchar4(rint(clamp(float4(half4(value)),0.0f,1.0f)*255.0f));
}
kernel void pisLowGaussian(constant Params& p [[buffer(0)]],
 device const uchar4* input [[buffer(1)]],device uchar4* output [[buffer(2)]],
 device const float* axes [[buffer(3)]],constant float* table [[buffer(4)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y>=p.h)return;
 float3 sum=0;
 for(uint y=0;y<5;++y)for(uint x=0;x<5;++x){
  float4 value=pisLowNormalized(pisLowSample(input,p.gridW,p.gridH,
    axes[g.x*6+x],axes[p.w*6+g.y*6+y]),table);
  sum=fma(value.rgb,lowWeights[y*5+x],sum);
 }
 float4 center=pisLowNormalized(pisLowSample(input,p.gridW,p.gridH,
   axes[g.x*6+5],axes[p.w*6+g.y*6+5]),table);
 output[g.y*p.w+g.x]=uchar4(rint(clamp(float4(sum,center.a),0.0f,1.0f)*255.0f));
}
float4 pisWarpSample(device const uchar4* image, uint w,uint h,float x,float y) {
 float2 p=clamp(float2(x,y)-0.5f,float2(0),float2(w-1,h-1));
 uint2 a=uint2(floor(p)),b=min(a+1,uint2(w-1,h-1));float2 f=p-float2(a);
 float4 tl=float4(image[a.y*w+a.x]),tr=float4(image[a.y*w+b.x]);
 float4 bl=float4(image[b.y*w+a.x]),br=float4(image[b.y*w+b.x]);
 float4 top=fma(tr-tl,f.x,tl),bottom=fma(br-bl,f.x,bl);
 return fma(bottom-top,f.y,top);
}
kernel void pisWarp(constant Params& p [[buffer(0)]],
 device const uchar4* upper [[buffer(1)]],device const uchar4* lower [[buffer(2)]],
 device const float2* grid [[buffer(3)]],device const float* axes [[buffer(4)]],
 device uchar4* outUpper [[buffer(5)]],device uchar4* outLower [[buffer(6)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y>=p.h)return;
 float u=axes[g.x],t=axes[p.w+g.y],w=float(p.w),h=float(p.h);
 float2 pos=clamp(fma(float2(u,t),float2(p.gridW,p.gridH),-0.5f),
                   float2(0),float2(p.gridW-1,p.gridH-1));
 uint2 a=uint2(floor(pos)),b=min(a+1,uint2(p.gridW-1,p.gridH-1));
 float2 f=pos-float2(a);
 float2 tl=grid[a.y*p.gridW+a.x],tr=grid[a.y*p.gridW+b.x];
 float2 bl=grid[b.y*p.gridW+a.x],br=grid[b.y*p.gridW+b.x];
 float2 top=fma(tr-tl,f.x,tl),bottom=fma(br-bl,f.x,bl);
 float2 flow=fma(bottom-top,f.y,top);
 float uy=fma(-p.scaleH,flow.y,h)*t;
 // Match the host compiler's contraction: fuse w*u with the already-rounded
 // displacement, not displacement*t with an already-rounded w*u.
 float ux=fma(w,u,(p.scaleH*flow.x)*(-t));
 float ly=fma(h,t,(p.scaleW*flow.y)*(1.0f-t));
 float lx=fma(w,u,(p.scaleW*flow.x)*(1.0f-t));
 if(ux<0)ux+=w;if(ux>=w)ux-=w;
 if(lx<0)lx+=w;if(lx>=w)lx-=w;
 uint i=g.y*p.w+g.x;
 outUpper[i]=uy>=0 && uy<h?uchar4(round(clamp(pisWarpSample(upper,p.w,p.h,ux,uy),0.0f,255.0f))):uchar4(0);
 outLower[i]=ly>=0 && ly<h?uchar4(round(clamp(pisWarpSample(lower,p.w,p.h,lx,ly),0.0f,255.0f))):uchar4(0);
}
float4 pisNormalized(uchar4 value, constant float* table) {
 return float4(table[value.r],table[value.g],table[value.b],table[value.a]);
}
float4 pisHistogramPixel(uchar4 value, uint red, constant float* table) {
 if(red==2)value=value.bgra;
 return float4(half4(pisNormalized(value,table)));
}
float pisHistogramLuma(float3 value) {
 return fma(value.r,0.2125999927520752f,
            fma(value.g,0.7152000069618225f,value.b*0.0722000002861023f));
}
kernel void pisHistogram(constant Params& p [[buffer(0)]],
 device const uchar4* upper [[buffer(1)]],device const uchar4* lower [[buffer(2)]],
 device uchar* mask [[buffer(3)]],device uint* columns [[buffer(4)]],
 constant float* table [[buffer(5)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y)return;
 int uh=0,lh=0,count=0;
 for(uint y=0;y<p.h;++y) {
  uh+=as_type<ushort>(half(table[upper[y*p.w+g.x].a]))>0x3bec;
  lh+=as_type<ushort>(half(table[lower[y*p.w+g.x].a]))>0x3bec;
 }
 int height=int(p.h),overlapBegin=height-lh;
 bool strong=overlapBegin<uh+height/-10;
 int begin=clamp(strong?overlapBegin:0,0,height);
 int end=clamp(strong?uh:height,begin,height);
 float ratio=precise::divide(float(max(uh+lh-height,0)),float(height));
 float gap=float(half(clamp(1.0f-ratio,0.0f,0.2f)*5.0f));
 float masked=float(half(p.maskedDifference)),valid=float(half(p.validDifference));
 float delta=float(half(float(half(valid-masked))*gap));
 float threshold=float(half(delta+masked));
 float4 gray=0;
 uint upperBins[24]={0},lowerBins[24]={0};
 for(int row=0;row<height;++row) {
  uint i=uint(row)*p.w+g.x;
  mask[i]=0;
  if(row<begin || row>=end)continue;
  float4 a=pisHistogramPixel(upper[i],p.red,table);
  float4 b=pisHistogramPixel(lower[i],p.red,table);
  bool av=as_type<ushort>(half(a.a))>=0x3bec;
  bool bv=as_type<ushort>(half(b.a))>=0x3bec;
  float ay=av?pisHistogramLuma(a.rgb):0;
  float by=bv?pisHistogramLuma(b.rgb):0;
  if(av) {gray.x+=ay;gray.y+=1;upperBins[clamp(int(fma(ay,23.0f,0.5f)),0,23)]++;}
  if(bv) {gray.z+=by;gray.w+=1;lowerBins[clamp(int(fma(by,23.0f,0.5f)),0,23)]++;}
  if(!av || !bv)continue;
  float3 differences=abs(float3(half3(a.rgb-b.rgb)));
  float maximum=max(differences.r,max(differences.g,differences.b));
  bool rejected=maximum>threshold;
  if(!rejected) {
   float bright=float(half(max(ay,by)+0.0010004043579101562f));
   float dark=float(half(min(ay,by)+0.0010004043579101562f));
   float contrast=float(half(precise::divide(bright,dark)));
   float darkRelative=float(half(precise::divide(maximum,dark)));
   float brightRelative=float(half(precise::divide(maximum,bright)));
   rejected=contrast>2.2000000476837158f || darkRelative>1.2998046875f ||
            brightRelative>0.300048828125f;
  }
  if(!rejected){mask[i]=255;count++;}
 }
 // Packed scalar layout, deliberately not float4-aligned: three ints, four
 // floats and two 24-bin histograms match ExposureHistogramColumnStatistics.
 uint base=g.x*55;
 columns[base]=uint(uh);columns[base+1]=uint(lh);columns[base+2]=uint(count);
 for(uint c=0;c<4;++c)columns[base+3+c]=as_type<uint>(gray[c]);
 for(uint bin=0;bin<24;++bin) {
  columns[base+7+bin]=upperBins[bin];columns[base+31+bin]=lowerBins[bin];
 }
}
struct ColumnConfig { int upperHeight, lowerHeight; uint histogramOverride; };
struct ColorStatistics { int4 count; float4 y, cr, cb; };
float3 pisStatisticsColor(float3 rgb) {
 float y=fma(rgb.b,0.11400000005960464f,
             fma(rgb.r,0.29899999499320984f,rgb.g*0.5870000123977661f));
 return float3(y*100.0f,fma(rgb.r-y,71.30000305175781f,50.0f),
               fma(rgb.b-y,56.400001525878906f,50.0f))*0.01f;
}
kernel void pisColorStatistics(constant Params& p [[buffer(0)]],
 device const uchar4* upper [[buffer(1)]],device const uchar4* lower [[buffer(2)]],
 device const uchar* mask [[buffer(3)]],device const ColumnConfig* config [[buffer(4)]],
 device ColorStatistics* output [[buffer(5)]],constant float* table [[buffer(6)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y)return;
 ColumnConfig c=config[g.x];
 ColorStatistics out;out.count=0;out.y=0;out.cr=0;out.cb=0;
 int begin=int(p.h)-c.lowerHeight,end=c.upperHeight;
 for(int row=begin;row<end;++row) {
  uint i=uint(row)*p.w+g.x;
  if(mask[i]<=127 && !c.histogramOverride)continue;
  float4 a=pisHistogramPixel(upper[i],p.red,table);
  float4 b=pisHistogramPixel(lower[i],p.red,table);
  bool av=as_type<ushort>(half(a.a))>=0x3bec;
  bool bv=as_type<ushort>(half(b.a))>=0x3bec;
  float3 ac=pisStatisticsColor(av?a.rgb:float3(0));
  float3 bc=pisStatisticsColor(bv?b.rgb:float3(0));
  if(av) {
   out.count[0]++;
   out.y[0]=float(half(out.y[0]+ac.x));
   out.cr[0]=float(half(out.cr[0]+ac.y));
   out.cb[0]=float(half(out.cb[0]+ac.z));
  }
  if(bv) {
   out.count[3]++;
   out.y[3]=float(half(out.y[3]+bc.x));
   out.cr[3]=float(half(out.cr[3]+bc.y));
   out.cb[3]=float(half(out.cb[3]+bc.z));
  }
  if(av && bv && row>=begin+4 && row<end-4) {
   out.count[1]++;out.count[2]++;
   out.y[1]=float(half(out.y[1]+ac.x));out.y[2]=float(half(out.y[2]+bc.x));
   out.cr[1]=float(half(out.cr[1]+ac.y));out.cr[2]=float(half(out.cr[2]+bc.y));
   out.cb[1]=float(half(out.cb[1]+ac.z));out.cb[2]=float(half(out.cb[2]+bc.z));
  }
 }
 output[g.x]=out;
}
kernel void pisCompensate(constant Params& p [[buffer(0)]],
 device uchar4* image [[buffer(1)]],device const float4* gains [[buffer(2)]],
 device const float* alphas [[buffer(3)]],constant float* table [[buffer(4)]],uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y>=p.h)return;
 uint i=g.y*p.w+g.x;
 uchar4 bytes=image[i]; if(p.red==2)bytes=bytes.bgra;
 float4 rgba=float4(half4(pisNormalized(bytes,table)));
 if(p.deviceType==1 && as_type<ushort>(half(rgba.a))<0x3b33) {image[i]=uchar4(0);return;}
 float3 gain=gains[p.eye*p.w+g.x].xyz;
 float alpha=alphas[p.eye*p.h+g.y]; if(p.eye==1)alpha=float(half(alpha));
 float y=fma(rgba.b,0.11400000005960464f,
             fma(rgba.r,0.29899999499320984f,rgba.g*0.5870000123977661f));
 float3 color=float3(y*100.0f,fma(rgba.r-y,71.30000305175781f,50.0f),
                    fma(rgba.b-y,56.400001525878906f,50.0f));
 color=min(color*gain,100.0f);
 float cy=color.x*0.009999999776482582f;
 float r=fma(color.y,0.014025245793163776f,cy-0.70126229524612427f);
 float b=fma(color.z,0.017730494961142540f,cy-0.88652479648590088f);
 float green=fma(-b,0.11400000005960464f,
                 fma(-r,0.29899999499320984f,cy))*1.7035775184631348f;
 float3 mixed=float3(half3(fma(float3(r,green,b)-rgba.rgb,alpha,rgba.rgb)));
 uchar4 out=uchar4(round(clamp(float4(mixed,rgba.a),0.0f,1.0f)*255.0f));
 image[i]=p.red==2?out.bgra:out;
}
kernel void pisBounds(constant Params& p [[buffer(0)]],
 device const uchar4* a [[buffer(1)]],device const uchar4* b [[buffer(2)]],
 device int* last [[buffer(3)]],device int* first [[buffer(4)]],
 constant float* table [[buffer(5)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y)return;
 int l=int(p.h)-1,r=0;
 for(int y=int(p.h)-1;y>=0;--y)
  if(table[b[uint(y)*p.w+g.x].a]<p.threshold){r=y+1;break;}
 for(uint y=0;y<p.h;++y)
  if(table[a[y*p.w+g.x].a]<p.threshold){l=y?int(y)-1:0;break;}
 last[g.x]=l;first[g.x]=r;
}
constant float weights[25] = {
 .002969f,.013306f,.021938f,.013306f,.002969f,
 .013306f,.059634f,.098320f,.059634f,.013306f,
 .021938f,.098320f,.162103f,.098320f,.021938f,
 .013306f,.059634f,.098320f,.059634f,.013306f,
 .002969f,.013306f,.021938f,.013306f,.002969f
};
kernel void pisGaussian(constant Params& p [[buffer(0)]],
 device const uchar4* image [[buffer(1)]], device uchar4* out [[buffer(2)]],
 constant float* table [[buffer(3)]],
 uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y>=p.h)return;
 float4 sum=0; uint k=0;
 for(int y=-2;y<=2;++y)for(int x=-2;x<=2;++x) {
  uint sx=uint(clamp(int(g.x)+x,0,int(p.w)-1));
  uint sy=uint(clamp(int(g.y)+y,0,int(p.h)-1));
  float4 value=pisNormalized(image[sy*p.w+sx],table);
  sum=fma(value,weights[k++],sum);
 }
 out[g.y*p.w+g.x]=uchar4(round(clamp(sum,0.0f,1.0f)*255.0f));
}
float rightWeight(float y,float begin,float end) {
 if(y<begin)return 0; if(y>end)return 1;
 return precise::divide(clamp(y,begin,end)-begin,end-begin);
}
kernel void pisBlend(constant Params& p [[buffer(0)]],
 device const uchar4* a [[buffer(1)]],device const uchar4* b [[buffer(2)]],
 device const uchar4* ga [[buffer(3)]],device const uchar4* gb [[buffer(4)]],
 device const int* last [[buffer(5)]],device const int* first [[buffer(6)]],
 device uchar4* out [[buffer(7)]],constant float* table [[buffer(8)]], uint2 g [[thread_position_in_grid]]) {
 if(g.x>=p.w || g.y>=p.h)return;
 float l=float(last[g.x]),r=float(first[g.x]),delta=l-r,halfFloor=floor(delta*0.5f);
 float loMargin=(delta-min(halfFloor,110.0f))*0.5f;
 float hiMargin=(delta-min(halfFloor,float(p.step)))*0.5f;
 float loBegin=clamp(r+loMargin,0.0f,float(p.h-1)),loEnd=clamp(l-loMargin,0.0f,float(p.h-1));
 float hiBegin=clamp(r+hiMargin,0.0f,float(p.h-1)),hiEnd=clamp(l-hiMargin,0.0f,float(p.h-1));
 if(!(loEnd>loBegin))loEnd=loBegin+1.0f;
 if(!(hiEnd>hiBegin))hiEnd=hiBegin+1.0f;
 float y=float(g.y),lo=rightWeight(y,loBegin,loEnd),hi=rightWeight(y,hiBegin,hiEnd);
 float center=float(p.h)*0.5f;
 float scale=1.0f+(y<center?precise::divide(y,center):precise::divide(float(p.h)-y,center))*0.5f;
 uint i=g.y*p.w+g.x;
 float4 al=pisNormalized(ga[i],table),bl=pisNormalized(gb[i],table);
 float4 ah=pisNormalized(a[i],table)-al;
 float4 bh=pisNormalized(b[i],table)-bl;
 float4 low=fma(al,1.0f-lo,bl*lo),high=fma(ah,1.0f-hi,bh*hi);
 float4 value=fma(high,scale,low);
 out[i]=uchar4(round(clamp(value,0.0f,1.0f)*255.0f));
}
)MSL";

struct Params {
    std::uint32_t w, h;
    std::int32_t step;
    std::uint32_t red = 0, eye = 0;
    std::int32_t deviceType = 0;
    float threshold = 0.5F;
    float validDifference = 0.22F, maskedDifference = 0.18F;
    std::uint32_t gridW = 0, gridH = 0;
    float scaleW = 1, scaleH = 1;
};

class MetalBlend final : public studio1211::FlowSeamBlending,
                         public studio1211::ExposureStatisticsComputing,
                         public studio1211::AbLowImagePreparing {
    m::MetalContext context_;
    std::unique_ptr<m::MetalResourceCache> cache_;
    // A composition transaction calls the ordinary statistics/compose methods
    // synchronously while holding this lock across their shared staging buffers.
    std::recursive_mutex mutex_;
    using Buffer = m::MetalResourceCache::MappedBuffer;
    struct PreparedPair {
        h::ImageSpan upper, lower;
        Buffer upperBuffer, lowerBuffer;
    };
    const PreparedPair* prepared_ = nullptr;
    const PreparedPair* readOnlyInputs_ = nullptr;
    // Only the combined warp transaction may defer its first submission to
    // histogram. No CPU pixel reads occur before that histogram completes.
    void* pendingWarp_ = nullptr;

    static bool supported(h::ImageSpan image) {
        return image.validate() && image.descriptor.sample == SampleType::unorm8 &&
               image.descriptor.bitsPerSample == 8 && image.descriptor.hasAlpha &&
               (image.descriptor.channels == ChannelOrder::rgba ||
                image.descriptor.channels == ChannelOrder::bgra) &&
               image.descriptor.width <= 16384 && image.descriptor.height <= 16384;
    }

    Result<Buffer> upload(const char* slot, h::ImageSpan image) {
        if (prepared_) {
            const bool upper = std::strcmp(slot, "upper") == 0;
            const bool lower = std::strcmp(slot, "lower") == 0;
            const auto& source = upper ? prepared_->upper : prepared_->lower;
            if ((upper || lower) && image.data == source.data &&
                image.rowStride == source.rowStride &&
                image.descriptor.width == source.descriptor.width &&
                image.descriptor.height == source.descriptor.height &&
                image.descriptor.channels == source.descriptor.channels)
                return upper ? prepared_->upperBuffer : prepared_->lowerBuffer;
        }
        const auto rowBytes = static_cast<std::size_t>(image.descriptor.width) * 4;
        auto buffer = cache_->buffer(slot, rowBytes * image.descriptor.height);
        if (!buffer)
            return std::move(buffer).error();
        for (std::size_t y = 0; y < image.descriptor.height; ++y)
            std::memcpy(static_cast<std::uint8_t*>(buffer.value().contents) +
                            y * rowBytes,
                        image.row(y), rowBytes);
        return buffer;
    }

    Result<Buffer> readOnlyInput(const char* slot, h::ImageSpan image) {
        if (readOnlyInputs_ &&
            image.rowStride == std::size_t(image.descriptor.width) * 4) {
            for (bool upper : {true, false}) {
                const auto& source =
                    upper ? readOnlyInputs_->upper : readOnlyInputs_->lower;
                const auto buffer =
                    upper ? readOnlyInputs_->upperBuffer : readOnlyInputs_->lowerBuffer;
                if (image.data == source.data && image.rowStride == source.rowStride &&
                    image.descriptor == source.descriptor &&
                    context_.runtime().send<void*>(buffer.buffer, "device") ==
                        context_.device())
                    return buffer;
            }
        }
        return upload(slot, image);
    }

    Status dispatch(void* command, const char* name, const Params& params,
                    std::span<void* const> buffers, std::size_t dispatchHeight = 0) {
        auto pipeline = context_.computePipeline(name);
        if (!pipeline)
            return std::move(pipeline).error();
        m::ComputeDispatch d;
        d.pipeline = pipeline.value();
        d.constants = &params;
        d.constantsSize = sizeof(params);
        d.width = params.w;
        d.height = dispatchHeight ? dispatchHeight : params.h;
        d.buffers = buffers;
        return m::encodeCompute(context_.runtime(), command, d);
    }

  public:
    Result<studio1211::FlowSeamStitchResult>
    stitchNative(h::ImageSpan upper, h::ImageSpan lower, Buffer a, Buffer b,
                 const studio1211::FlowStitchOptions& options) {
        std::lock_guard lock(mutex_);
        const PreparedPair inputs{upper, lower, a, b};
        struct Scope {
            const PreparedPair*& slot;
            const PreparedPair* previous;
            ~Scope() { slot = previous; }
        } scope{readOnlyInputs_, readOnlyInputs_};
        readOnlyInputs_ = &inputs;
        return studio1211::stitchFlowSeams(upper, lower, options);
    }

    Status initialize() {
        if (auto status = context_.initialize(source, false); !status)
            return status;
        cache_ = std::make_unique<m::MetalResourceCache>(context_.runtime(),
                                                         context_.device());
        // Exact binary32 byte/255 values, without precise division at every tap.
        // Multiplication by a rounded reciprocal would change reference bytes.
        auto normalization = cache_->buffer("normalization", 256 * sizeof(float));
        if (!normalization)
            return std::move(normalization).error();
        for (unsigned i = 0; i < 256; ++i)
            static_cast<float*>(normalization.value().contents)[i] = float(i) / 255.0F;
        for (auto name :
             {"pisGaussian", "pisBlend", "pisCompensate", "pisBounds", "pisHistogram",
              "pisColorStatistics", "pisWarp", "pisLowResize", "pisLowGaussian"}) {
            auto p = context_.computePipeline(name);
            if (!p)
                return std::move(p).error();
        }
        return success();
    }

    studio1211::AbLowImagePreparing* lowImagePreparer() noexcept override {
        return this;
    }

    Result<studio1211::AbLowImagePair> prepareLow(h::ImageSpan upper,
                                                  h::ImageSpan lower, std::size_t width,
                                                  std::size_t height) override {
        if (!supported(upper) || !supported(lower) || width == 0 || height == 0 ||
            width > 16384 || height > 16384 ||
            upper.descriptor.width != lower.descriptor.width ||
            upper.descriptor.height != lower.descriptor.height ||
            upper.descriptor.channels != lower.descriptor.channels)
            return studio1211::prepareAbLowImages(upper, lower, width, height);
        std::lock_guard lock(mutex_);
        m::AutoreleasePool pool(context_.runtime());
        auto a = readOnlyInput("low-source-upper", upper),
             b = readOnlyInput("low-source-lower", lower);
        if (!a)
            return std::move(a).error();
        if (!b)
            return std::move(b).error();
        auto table = cache_->buffer("low-normalization", 4081 * sizeof(float));
        if (!table)
            return std::move(table).error();
        for (unsigned i = 0; i <= 4080; ++i)
            static_cast<float*>(table.value().contents)[i] = float(i) / 4080.0F;
        std::vector<std::pair<std::size_t, std::size_t>> levels;
        std::size_t sw = upper.descriptor.width, sh = upper.descriptor.height;
        if (sh / 2 >= height * 4) {
            auto w = sw, h = sh;
            do {
                w /= 2;
                h /= 2;
                levels.emplace_back(w, h);
            } while (h > height * 4);
        }
        levels.emplace_back(width, height);
        void* command =
            context_.runtime().send<void*>(context_.commandQueue(), "commandBuffer");
        if (!command)
            return makeError(domain::platform, ErrorCode::internalError,
                             "Missing low-image command buffer");
        Buffer first = a.value(), second = b.value();
        for (std::size_t level = 0; level < levels.size(); ++level) {
            const auto [w, h] = levels[level];
            if (!w || !h)
                return studio1211::prepareAbLowImages(upper, lower, width, height);
            const bool gaussian = level + 1 == levels.size();
            const std::string suffix = std::to_string(level);
            auto oa = cache_->buffer("low-upper-" + suffix, w * h * 4);
            auto ob = cache_->buffer("low-lower-" + suffix, w * h * 4);
            auto axes = cache_->buffer("low-axes-" + suffix,
                                       (w + h) * (gaussian ? 6 : 1) * sizeof(float));
            if (!oa)
                return std::move(oa).error();
            if (!ob)
                return std::move(ob).error();
            if (!axes)
                return std::move(axes).error();
            auto* values = static_cast<float*>(axes.value().contents);
            const auto fillAxis = [&](std::size_t count, std::size_t source,
                                      float* out) {
                for (std::size_t i = 0; i < count; ++i) {
                    const float texture = (float(i) + 0.5F) / float(count);
                    if (gaussian) {
                        for (int k = -2; k <= 2; ++k)
                            out[i * 6 + std::size_t(k + 2)] =
                                (float(k) / float(source) + texture) * float(source) -
                                0.5F;
                        out[i * 6 + 5] = texture * float(source) - 0.5F;
                    } else
                        out[i] = texture * float(source) - 0.5F;
                }
            };
            fillAxis(w, sw, values);
            fillAxis(h, sh, values + w * (gaussian ? 6 : 1));
            Params p{std::uint32_t(w), std::uint32_t(h), 2};
            p.gridW = sw;
            p.gridH = sh;
            void* firstBuffers[] = {first.buffer, oa.value().buffer,
                                    axes.value().buffer, table.value().buffer};
            void* secondBuffers[] = {second.buffer, ob.value().buffer,
                                     axes.value().buffer, table.value().buffer};
            const char* kernel = gaussian ? "pisLowGaussian" : "pisLowResize";
            if (auto st = dispatch(command, kernel, p, firstBuffers); !st)
                return std::move(st).error();
            if (auto st = dispatch(command, kernel, p, secondBuffers); !st)
                return std::move(st).error();
            first = oa.value();
            second = ob.value();
            sw = w;
            sh = h;
        }
        if (auto st =
                m::commitAndWait(context_.runtime(), command, "PISFlowAB low images");
            !st)
            return std::move(st).error();
        ImageDescriptor d;
        d.width = width;
        d.height = height;
        d.channels = upper.descriptor.channels;
        d.sample = SampleType::unorm8;
        d.hasAlpha = true;
        auto outA = h::ImageBuffer::allocate(d), outB = h::ImageBuffer::allocate(d);
        if (!outA)
            return std::move(outA).error();
        if (!outB)
            return std::move(outB).error();
        std::memcpy(outA.value().pixels.data(), first.contents, width * height * 4);
        std::memcpy(outB.value().pixels.data(), second.contents, width * height * 4);
        return studio1211::AbLowImagePair{std::move(outA).value(),
                                          std::move(outB).value()};
    }

    Result<studio1211::FlowWarpedPair>
    warp(h::ImageSpan upper, h::ImageSpan lower,
         const studio1211::BidirectionalFlow& flow) override {
        return warpThen<studio1211::FlowWarpedPair>(
            upper, lower, flow,
            [](const ImageDescriptor& descriptor, Buffer a,
               Buffer b) -> Result<studio1211::FlowWarpedPair> {
                auto first = h::ImageBuffer::allocate(descriptor),
                     second = h::ImageBuffer::allocate(descriptor);
                if (!first)
                    return std::move(first).error();
                if (!second)
                    return std::move(second).error();
                const auto bytes =
                    std::size_t(descriptor.width) * descriptor.height * 4;
                std::memcpy(first.value().pixels.data(), a.contents, bytes);
                std::memcpy(second.value().pixels.data(), b.contents, bytes);
                return studio1211::FlowWarpedPair{std::move(first).value(),
                                                  std::move(second).value()};
            },
            [&] { return studio1211::warpFlowAlignedPair(upper, lower, flow); });
    }

    Result<studio1211::FlowSeamComposition>
    warpAndComposeWithExposure(h::ImageSpan upper, h::ImageSpan lower,
                               const studio1211::BidirectionalFlow& flow,
                               const studio1211::ExposurePipelineOptions& exposure,
                               float threshold, std::int32_t bandStep) override {
        const auto fallback = [&] {
            return FlowSeamBlending::warpAndComposeWithExposure(
                upper, lower, flow, exposure, threshold, bandStep);
        };
        // External callbacks retain independent owning intermediates and cannot
        // re-enter and overwrite this transaction's private warp buffers.
        if (exposure.statisticsComputer != this ||
            !std::isfinite(exposure.histogram_prepass.valid_difference_threshold) ||
            !std::isfinite(exposure.histogram_prepass.masked_difference_threshold))
            return fallback();
        return warpThen<studio1211::FlowSeamComposition>(
            upper, lower, flow,
            [&](const ImageDescriptor& descriptor, Buffer a, Buffer b) {
                const auto stride = std::size_t(descriptor.width) * 4;
                h::ImageSpan first{static_cast<const std::uint8_t*>(a.contents), stride,
                                   descriptor};
                h::ImageSpan second{static_cast<const std::uint8_t*>(b.contents),
                                    stride, descriptor};
                const PreparedPair prepared{first, second, a, b};
                struct Scope {
                    const PreparedPair*& slot;
                    const PreparedPair* previous;
                    ~Scope() { slot = previous; }
                } scope{prepared_, prepared_};
                prepared_ = &prepared;
                return FlowSeamBlending::composeWithExposure(first, second, exposure,
                                                             threshold, bandStep);
            },
            fallback, true);
    }

  private:
    // Callback runs under the cache lock; no borrowed mapped view escapes it.
    template <typename Output, typename Finish, typename Fallback>
    Result<Output> warpThen(h::ImageSpan upper, h::ImageSpan lower,
                            const studio1211::BidirectionalFlow& flow, Finish finish,
                            Fallback fallback, bool deferSubmission = false) {
        const auto grid = flow.alignmentGrid.span();
        if (!supported(upper) || !supported(lower) || !grid.validate() ||
            upper.descriptor.width != lower.descriptor.width ||
            upper.descriptor.height != lower.descriptor.height ||
            upper.descriptor.channels != lower.descriptor.channels ||
            grid.width != flow.computationWidth ||
            grid.height != flow.computationHeight || grid.width > 16384 ||
            grid.height > 16384 || !std::isfinite(flow.flowScaleW) ||
            !std::isfinite(flow.flowScaleH) || flow.flowScaleW <= 0 ||
            flow.flowScaleH <= 0)
            return fallback();
        // Preserve the host's sampled-nonfinite validation even for extreme
        // finite values that could overflow interpolation or scaled displacement.
        const float safeMagnitude = std::numeric_limits<float>::max() / 16.0F /
                                    std::max({1.0F, flow.flowScaleW, flow.flowScaleH});
        for (std::size_t y = 0; y < grid.height; ++y)
            for (std::size_t x = 0; x < grid.width * 2; ++x)
                if (!std::isfinite(grid.row(y)[x]) ||
                    std::fabs(grid.row(y)[x]) > safeMagnitude)
                    return fallback();
        std::lock_guard lock(mutex_);
        m::AutoreleasePool pool(context_.runtime());
        const auto w = upper.descriptor.width, height = upper.descriptor.height;
        const auto bytes = std::size_t(w) * height * 4;
        auto a = readOnlyInput("upper", upper), b = readOnlyInput("lower", lower);
        if (!a)
            return std::move(a).error();
        if (!b)
            return std::move(b).error();
        auto gb =
            cache_->buffer("warp-grid", grid.width * grid.height * 2 * sizeof(float));
        auto axes =
            cache_->buffer("warp-axes", (std::size_t(w) + height) * sizeof(float));
        auto oa = cache_->buffer("warp-upper", bytes),
             ob = cache_->buffer("warp-lower", bytes);
        if (!gb)
            return std::move(gb).error();
        if (!axes)
            return std::move(axes).error();
        if (!oa)
            return std::move(oa).error();
        if (!ob)
            return std::move(ob).error();
        for (std::size_t y = 0; y < grid.height; ++y)
            std::memcpy(static_cast<float*>(gb.value().contents) + y * grid.width * 2,
                        grid.row(y), grid.width * 2 * sizeof(float));
        auto* axis = static_cast<float*>(axes.value().contents);
        for (std::size_t x = 0; x < w; ++x)
            axis[x] = (float(x) + 0.5F) / float(w);
        for (std::size_t y = 0; y < height; ++y)
            axis[w + y] = (float(y) + 0.5F) / float(height);
        Params p{w, height, 2};
        p.gridW = grid.width;
        p.gridH = grid.height;
        p.scaleW = flow.flowScaleW;
        p.scaleH = flow.flowScaleH;
        void* command =
            context_.runtime().send<void*>(context_.commandQueue(), "commandBuffer");
        if (!command)
            return makeError(domain::platform, ErrorCode::internalError,
                             "Missing warp command buffer");
        void* buffers[] = {a.value().buffer,    b.value().buffer,  gb.value().buffer,
                           axes.value().buffer, oa.value().buffer, ob.value().buffer};
        if (auto st = dispatch(command, "pisWarp", p, buffers); !st)
            return std::move(st).error();
        if (!deferSubmission) {
            if (auto st =
                    m::commitAndWait(context_.runtime(), command, "PISFlowAB warp");
                !st)
                return std::move(st).error();
        }
        struct PendingScope {
            void*& slot;
            void* previous;
            ~PendingScope() { slot = previous; }
        } pendingScope{pendingWarp_, pendingWarp_};
        if (deferSubmission)
            pendingWarp_ = command;
        // Match the host warp's fresh image descriptor, not input color/ROI metadata.
        ImageDescriptor descriptor;
        descriptor.width = w;
        descriptor.height = height;
        descriptor.sample = SampleType::unorm8;
        descriptor.channels = upper.descriptor.channels;
        descriptor.hasAlpha = true;
        return finish(descriptor, oa.value(), ob.value());
    }

  public:
    studio1211::ExposureStatisticsComputing*
    exposureStatisticsComputer() noexcept override {
        return this;
    }

    Result<studio1211::ExposureHistogramPrepass>
    histogram(h::ImageSpan upper, h::ImageSpan lower,
              const studio1211::ExposureHistogramPrepassOptions& options) override {
        // Other public formats and invalid arguments retain the host reference's
        // validation contract. The product path provides matching RGBA8 seams.
        if (!supported(upper) || !supported(lower) ||
            upper.descriptor.width != lower.descriptor.width ||
            upper.descriptor.height != lower.descriptor.height ||
            upper.descriptor.channels != lower.descriptor.channels ||
            !std::isfinite(options.valid_difference_threshold) ||
            !std::isfinite(options.masked_difference_threshold))
            return studio1211::computeExposureHistogramPrepass(upper, lower, options);
        std::lock_guard lock(mutex_);
        m::AutoreleasePool pool(context_.runtime());
        const auto w = upper.descriptor.width, height = upper.descriptor.height;
        auto a = upload("upper", upper), b = upload("lower", lower);
        if (!a)
            return std::move(a).error();
        if (!b)
            return std::move(b).error();
        using Column = studio1211::ExposureHistogramColumnStatistics;
        static_assert(sizeof(Column) == 55 * sizeof(std::uint32_t));
        static_assert(offsetof(Column, gray_info) == 3 * sizeof(std::uint32_t));
        static_assert(offsetof(Column, upper_histogram) == 7 * sizeof(std::uint32_t));
        static_assert(offsetof(Column, lower_histogram) == 31 * sizeof(std::uint32_t));
        const auto pixels = std::size_t(w) * height;
        auto mask = cache_->buffer("histogram-mask", pixels);
        auto columns = cache_->buffer("histogram-columns", w * sizeof(Column));
        auto normalization = cache_->buffer("normalization", 256 * sizeof(float));
        if (!mask)
            return std::move(mask).error();
        if (!columns)
            return std::move(columns).error();
        if (!normalization)
            return std::move(normalization).error();
        const bool includesWarp = pendingWarp_ != nullptr;
        void* command = includesWarp ? pendingWarp_
                                     : context_.runtime().send<void*>(
                                           context_.commandQueue(), "commandBuffer");
        if (!command)
            return makeError(domain::platform, ErrorCode::internalError,
                             "Missing histogram command buffer");
        Params p{w, height, 2};
        p.red = upper.descriptor.channels == ChannelOrder::bgra ? 2 : 0;
        p.validDifference = options.valid_difference_threshold;
        p.maskedDifference = options.masked_difference_threshold;
        void* buffers[] = {a.value().buffer, b.value().buffer, mask.value().buffer,
                           columns.value().buffer, normalization.value().buffer};
        if (auto st = dispatch(command, "pisHistogram", p, buffers, 1); !st)
            return std::move(st).error();
        pendingWarp_ = nullptr;
        if (auto st = m::commitAndWait(context_.runtime(), command,
                                       includesWarp ? "PISFlowAB warp + histogram"
                                                    : "PISFlowAB histogram");
            !st)
            return std::move(st).error();
        studio1211::ExposureHistogramPrepass out;
        out.width = w;
        out.height = height;
        out.mask_row_stride = w;
        out.comparison_mask.resize(pixels);
        out.columns.resize(w);
        std::memcpy(out.comparison_mask.data(), mask.value().contents, pixels);
        std::memcpy(out.columns.data(), columns.value().contents, w * sizeof(Column));
        return out;
    }

    Result<std::vector<studio1211::ExposureColumnStatistics>>
    columns(h::ImageSpan upper, h::ImageSpan lower, const studio1211::MaskView& mask,
            const studio1211::ExposureStatisticsOptions& options) override {
        const auto fallback = [&] {
            return studio1211::computeExposureColumnStatistics(upper, lower, mask,
                                                               options);
        };
        const auto w = upper.descriptor.width, height = upper.descriptor.height;
        const bool disabled =
            options.column_to_block.empty() && options.histogram_blocks.empty();
        if (!supported(upper) || !supported(lower) || w != lower.descriptor.width ||
            height != lower.descriptor.height ||
            upper.descriptor.channels != lower.descriptor.channels ||
            !mask.validate() || mask.width != w || mask.height != height ||
            options.upper_valid_height.size() != w ||
            options.lower_valid_height.size() != w ||
            (!disabled && options.column_to_block.size() != w))
            return fallback();
        struct ColumnConfig {
            std::int32_t upperHeight, lowerHeight;
            std::uint32_t histogramOverride;
        };
        static_assert(sizeof(ColumnConfig) == 12);
        std::vector<ColumnConfig> config(w);
        for (std::size_t x = 0; x < w; ++x) {
            const auto uh = options.upper_valid_height[x],
                       lh = options.lower_valid_height[x];
            if (uh < 0 || uh > int(height) || lh < 0 || lh > int(height))
                return fallback();
            bool override = false;
            if (!disabled) {
                const auto block = options.column_to_block[x];
                if (block < 0 || std::size_t(block) >= options.histogram_blocks.size())
                    return fallback();
                const auto& info = options.histogram_blocks[std::size_t(block)];
                const auto ratio = std::clamp(
                    float(uh - (int(height) - lh)) / float(height), 0.0F, 1.0F);
                override = info.peak >= 0.99000000953674316F &&
                           info.cosine_similarity >= 0.75F &&
                           std::fabs(info.mean_upper - info.mean_lower) <
                               0.30000001192092896F &&
                           ratio > 0.94999998807907104F && info.valid != 4;
            }
            config[x] = {uh, lh, std::uint32_t(override)};
        }
        std::lock_guard lock(mutex_);
        m::AutoreleasePool pool(context_.runtime());
        auto a = upload("upper", upper), b = upload("lower", lower);
        if (!a)
            return std::move(a).error();
        if (!b)
            return std::move(b).error();
        using Column = studio1211::ExposureColumnStatistics;
        static_assert(sizeof(Column) == 64 && offsetof(Column, sum_y) == 16 &&
                      offsetof(Column, sum_cr) == 32 && offsetof(Column, sum_cb) == 48);
        auto maskBuffer = cache_->buffer("histogram-mask", std::size_t(w) * height);
        auto configBuffer =
            cache_->buffer("statistics-config", w * sizeof(ColumnConfig));
        auto result = cache_->buffer("statistics-columns", w * sizeof(Column));
        auto normalization = cache_->buffer("normalization", 256 * sizeof(float));
        if (!maskBuffer)
            return std::move(maskBuffer).error();
        if (!configBuffer)
            return std::move(configBuffer).error();
        if (!result)
            return std::move(result).error();
        if (!normalization)
            return std::move(normalization).error();
        for (std::size_t y = 0; y < height; ++y)
            std::memcpy(static_cast<std::uint8_t*>(maskBuffer.value().contents) + y * w,
                        mask.data + y * mask.rowStride, w);
        std::memcpy(configBuffer.value().contents, config.data(),
                    w * sizeof(ColumnConfig));
        void* command =
            context_.runtime().send<void*>(context_.commandQueue(), "commandBuffer");
        if (!command)
            return makeError(domain::platform, ErrorCode::internalError,
                             "Missing statistics command buffer");
        Params p{w, height, 2};
        p.red = upper.descriptor.channels == ChannelOrder::bgra ? 2 : 0;
        void* buffers[] = {a.value().buffer,          b.value().buffer,
                           maskBuffer.value().buffer, configBuffer.value().buffer,
                           result.value().buffer,     normalization.value().buffer};
        if (auto st = dispatch(command, "pisColorStatistics", p, buffers, 1); !st)
            return std::move(st).error();
        if (auto st = m::commitAndWait(context_.runtime(), command,
                                       "PISFlowAB color statistics");
            !st)
            return std::move(st).error();
        std::vector<Column> out(w);
        std::memcpy(out.data(), result.value().contents, w * sizeof(Column));
        return out;
    }

    Result<h::ImageBuffer> multiband(h::ImageSpan upper, h::ImageSpan lower,
                                     const h::WarpedMaskBoundaries& bounds,
                                     std::int32_t bandStep) override {
        auto result = run(upper, lower, &bounds, nullptr, 0.5F, bandStep);
        if (!result)
            return std::move(result).error();
        return std::move(result.value().seam);
    }

    Result<studio1211::FlowSeamComposition>
    composeWithExposure(h::ImageSpan upper, h::ImageSpan lower,
                        const studio1211::ExposurePipelineOptions& exposure,
                        float threshold, std::int32_t bandStep) override {
        // External statistics implementations may call arbitrary code, including
        // this helper. Never hold a staging transaction across such a callback.
        if (exposure.statisticsComputer != this || !supported(upper) ||
            !supported(lower) || upper.descriptor.width != lower.descriptor.width ||
            upper.descriptor.height != lower.descriptor.height ||
            upper.descriptor.channels != lower.descriptor.channels)
            return FlowSeamBlending::composeWithExposure(upper, lower, exposure,
                                                         threshold, bandStep);
        std::lock_guard lock(mutex_);
        m::AutoreleasePool pool(context_.runtime());
        auto a = upload("upper", upper), b = upload("lower", lower);
        if (!a)
            return std::move(a).error();
        if (!b)
            return std::move(b).error();
        const PreparedPair prepared{upper, lower, a.value(), b.value()};
        struct Scope {
            const PreparedPair*& slot;
            ~Scope() { slot = nullptr; }
        } scope{prepared_};
        prepared_ = &prepared;
        // Histogram and columns only read the pair. compose mutates the staging
        // images last; the scope is invalidated on success and every error path.
        return FlowSeamBlending::composeWithExposure(upper, lower, exposure, threshold,
                                                     bandStep);
    }

    Result<studio1211::FlowSeamComposition>
    compose(h::ImageSpan upper, h::ImageSpan lower,
            const studio1211::ExposureGainField* gains, float threshold,
            std::int32_t bandStep) override {
        return run(upper, lower, nullptr, gains, threshold, bandStep);
    }

  private:
    Result<studio1211::FlowSeamComposition>
    run(h::ImageSpan upper, h::ImageSpan lower, const h::WarpedMaskBoundaries* bounds,
        const studio1211::ExposureGainField* gains, float threshold,
        std::int32_t bandStep) {
        for (auto image : {upper, lower}) {
            if (auto st = image.validate(); !st)
                return std::move(st).error();
            if (image.descriptor.sample != SampleType::unorm8 ||
                image.descriptor.bitsPerSample != 8 || !image.descriptor.hasAlpha ||
                (image.descriptor.channels != ChannelOrder::rgba &&
                 image.descriptor.channels != ChannelOrder::bgra))
                return makeError(domain::platform, ErrorCode::unsupported,
                                 "Metal traditional multiband requires RGBA8/BGRA8");
        }
        const auto w = upper.descriptor.width, height = upper.descriptor.height;
        if (w != lower.descriptor.width || height != lower.descriptor.height ||
            upper.descriptor.channels != lower.descriptor.channels || bandStep <= 0 ||
            w > 16384 || height > 16384 || !std::isfinite(threshold) || threshold < 0 ||
            threshold > 1 ||
            (bounds && (bounds->firstImageLastValidRow.size() != w ||
                        bounds->secondImageFirstValidRow.size() != w)))
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "Invalid Metal traditional multiband geometry");
        if (gains) {
            if (gains->upper.size() != w || gains->lower.size() != w ||
                (!gains->upper_vertical_alpha.empty() &&
                 gains->upper_vertical_alpha.size() != height) ||
                (!gains->lower_vertical_alpha.empty() &&
                 gains->lower_vertical_alpha.size() != height))
                return makeError(domain::platform, ErrorCode::invalidArgument,
                                 "Invalid exposure field dimensions");
            for (const auto* values : {&gains->upper, &gains->lower})
                for (const auto& gain : *values)
                    if (!std::isfinite(gain.y_gain) || !std::isfinite(gain.cr_gain) ||
                        !std::isfinite(gain.cb_gain) || !std::isfinite(gain.mean_gray))
                        return makeError(domain::platform, ErrorCode::invalidArgument,
                                         "Non-finite exposure gain");
            for (const auto* values :
                 {&gains->upper_vertical_alpha, &gains->lower_vertical_alpha})
                for (float alpha : *values)
                    if (!std::isfinite(alpha))
                        return makeError(domain::platform, ErrorCode::invalidArgument,
                                         "Non-finite exposure alpha");
        }
        // Cache is shared by session-local host solvers. Serialize device use;
        // copy results into independently owned images before releasing the lock.
        std::lock_guard lock(mutex_);
        m::AutoreleasePool pool(context_.runtime());
        auto a = upload("upper", upper), b = upload("lower", lower);
        if (!a)
            return std::move(a).error();
        if (!b)
            return std::move(b).error();
        const std::size_t pixels = static_cast<std::size_t>(w) * height;
        // The reference already quantizes Gaussian outputs to UNorm8; storing
        // float4 here would quadruple intermediate memory without more precision.
        auto ga = cache_->buffer("ga", pixels * 4),
             gb = cache_->buffer("gb", pixels * 4);
        auto last = cache_->buffer("last", w * sizeof(std::int32_t));
        auto first = cache_->buffer("first", w * sizeof(std::int32_t));
        auto result = cache_->buffer("out", pixels * 4);
        auto normalization = cache_->buffer("normalization", 256 * sizeof(float));
        if (!ga)
            return std::move(ga).error();
        if (!gb)
            return std::move(gb).error();
        if (!last)
            return std::move(last).error();
        if (!first)
            return std::move(first).error();
        if (!result)
            return std::move(result).error();
        if (!normalization)
            return std::move(normalization).error();
        void* table = normalization.value().buffer;
        if (bounds) {
            std::memcpy(last.value().contents, bounds->firstImageLastValidRow.data(),
                        w * sizeof(std::int32_t));
            std::memcpy(first.value().contents, bounds->secondImageFirstValidRow.data(),
                        w * sizeof(std::int32_t));
        }
        void* command =
            context_.runtime().send<void*>(context_.commandQueue(), "commandBuffer");
        if (!command)
            return makeError(domain::platform, ErrorCode::internalError,
                             "Missing Metal command buffer");
        Params p{w, height, bandStep};
        p.red = upper.descriptor.channels == ChannelOrder::bgra ? 2 : 0;
        p.threshold = threshold;
        if (gains) {
            static_assert(sizeof(studio1211::ExposureGain) == sizeof(float) * 4);
            auto gainBuffer =
                cache_->buffer("gains", w * sizeof(studio1211::ExposureGain) * 2);
            auto alphaBuffer = cache_->buffer("alphas", height * sizeof(float) * 2);
            if (!gainBuffer)
                return std::move(gainBuffer).error();
            if (!alphaBuffer)
                return std::move(alphaBuffer).error();
            auto* gainBytes = static_cast<std::uint8_t*>(gainBuffer.value().contents);
            std::memcpy(gainBytes, gains->upper.data(),
                        w * sizeof(studio1211::ExposureGain));
            std::memcpy(gainBytes + w * sizeof(studio1211::ExposureGain),
                        gains->lower.data(), w * sizeof(studio1211::ExposureGain));
            auto* alphaValues = static_cast<float*>(alphaBuffer.value().contents);
            for (std::size_t y = 0; y < height; ++y) {
                alphaValues[y] = gains->upper_vertical_alpha.empty()
                                     ? 1.0F
                                     : gains->upper_vertical_alpha[y];
                alphaValues[height + y] = gains->lower_vertical_alpha.empty()
                                              ? 1.0F
                                              : gains->lower_vertical_alpha[y];
            }
            p.deviceType = gains->device_type;
            void* ca[] = {a.value().buffer, gainBuffer.value().buffer,
                          alphaBuffer.value().buffer, table};
            void* cb[] = {b.value().buffer, gainBuffer.value().buffer,
                          alphaBuffer.value().buffer, table};
            if (auto st = dispatch(command, "pisCompensate", p, ca); !st)
                return std::move(st).error();
            p.eye = 1;
            if (auto st = dispatch(command, "pisCompensate", p, cb); !st)
                return std::move(st).error();
        }
        if (!bounds) {
            void* scan[] = {a.value().buffer, b.value().buffer, last.value().buffer,
                            first.value().buffer, table};
            if (auto st = dispatch(command, "pisBounds", p, scan, 1); !st)
                return std::move(st).error();
        }
        void* upperBuffers[] = {a.value().buffer, ga.value().buffer, table};
        void* lowerBuffers[] = {b.value().buffer, gb.value().buffer, table};
        void* blendBuffers[] = {a.value().buffer,      b.value().buffer,
                                ga.value().buffer,     gb.value().buffer,
                                last.value().buffer,   first.value().buffer,
                                result.value().buffer, table};
        if (auto st = dispatch(command, "pisGaussian", p, upperBuffers); !st)
            return std::move(st).error();
        if (auto st = dispatch(command, "pisGaussian", p, lowerBuffers); !st)
            return std::move(st).error();
        if (auto st = dispatch(command, "pisBlend", p, blendBuffers); !st)
            return std::move(st).error();
        if (auto st =
                m::commitAndWait(context_.runtime(), command, "PISFlowAB multiband");
            !st)
            return std::move(st).error();
        auto output = h::ImageBuffer::allocate(upper.descriptor);
        if (!output)
            return std::move(output).error();
        std::memcpy(output.value().pixels.data(), result.value().contents, pixels * 4);
        studio1211::FlowSeamComposition composed;
        composed.seam = std::move(output).value();
        auto* l = static_cast<const std::int32_t*>(last.value().contents);
        auto* r = static_cast<const std::int32_t*>(first.value().contents);
        composed.boundaries.firstImageLastValidRow.assign(l, l + w);
        composed.boundaries.secondImageFirstValidRow.assign(r, r + w);
        return composed;
    }
};
} // namespace

Result<studio1211::FlowSeamStitchResult>
stitchMetalFlowSeams(const ImageSurface& upper, const ImageSurface& lower,
                     m::MetalResourcePool& pool,
                     const studio1211::FlowStitchOptions& options) {
    for (const auto* image : {&upper, &lower}) {
        if (!image->valid() || image->domain() != m::kMetalDomain)
            return makeError(domain::platform, ErrorCode::incompatibleSurface,
                             "Native flow requires valid Metal surfaces");
        if (auto status = image->ready().wait(); !status)
            return std::move(status).error();
    }
    auto a = pool.linearImage(upper.lease().descriptor(), upper.descriptor());
    auto b = pool.linearImage(lower.lease().descriptor(), lower.descriptor());
    if (!a)
        return std::move(a).error();
    if (!b)
        return std::move(b).error();
    h::ImageSpan first{a.value().data, a.value().rowStride, upper.descriptor()};
    h::ImageSpan second{b.value().data, b.value().rowStride, lower.descriptor()};
    if (auto* helper = dynamic_cast<MetalBlend*>(options.acceleratedBlend)) {
        // Never hold a cache transaction across arbitrary external callbacks.
        if (!options.exposure.statisticsComputer ||
            options.exposure.statisticsComputer == helper->exposureStatisticsComputer())
            return helper->stitchNative(first, second, {a.value().buffer, a.value().data},
                                        {b.value().buffer, b.value().data}, options);
    }
    return studio1211::stitchFlowSeams(first, second, options);
}

Result<std::shared_ptr<studio1211::FlowSeamBlending>> makeMetalFlowSeamBlending() {
    auto result = std::make_shared<MetalBlend>();
    if (auto st = result->initialize(); !st)
        return std::move(st).error();
    return std::static_pointer_cast<studio1211::FlowSeamBlending>(result);
}
} // namespace pano::recipes::traditional
