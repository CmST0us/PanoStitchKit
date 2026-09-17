#include "pano/recipes/traditional/metal_blend.hpp"

#include "pano/platforms/metal/compute_pass.hpp"
#include "pano/platforms/metal/context.hpp"
#include "pano/platforms/metal/render_pass.hpp"
#include "pano/platforms/metal/resource_cache.hpp"
#include <cmath>
#include <cstring>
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
struct Params { uint w, h; int step; uint red, eye; int deviceType; float threshold; };
float4 pisNormalized(uchar4 value, constant float* table) {
 return float4(table[value.r],table[value.g],table[value.b],table[value.a]);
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
};

class MetalBlend final : public studio1211::FlowSeamBlending {
    m::MetalContext context_;
    std::unique_ptr<m::MetalResourceCache> cache_;
    std::mutex mutex_;
    using Buffer = m::MetalResourceCache::MappedBuffer;

    Result<Buffer> upload(const char* slot, h::ImageSpan image) {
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
        for (auto name : {"pisGaussian", "pisBlend", "pisCompensate", "pisBounds"}) {
            auto p = context_.computePipeline(name);
            if (!p)
                return std::move(p).error();
        }
        return success();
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

Result<std::shared_ptr<studio1211::FlowSeamBlending>> makeMetalFlowSeamBlending() {
    auto result = std::make_shared<MetalBlend>();
    if (auto st = result->initialize(); !st)
        return std::move(st).error();
    return std::static_pointer_cast<studio1211::FlowSeamBlending>(result);
}
} // namespace pano::recipes::traditional
