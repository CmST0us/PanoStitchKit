#include "panostitchkit/pis_flow_ai_temporal.hpp"
#include "internal/temporal_half.hpp"
#include "internal/gpu_image_processing.hpp"
#include "parallel_for_rows.hpp"
#include "gpu_compute_backend.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
namespace panostitchkit {
namespace {
#if defined(__aarch64__)
bool temporalNativeHalfEnvironment() noexcept {
    std::uint64_t fpcr;asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    return (fpcr&((3ULL<<22)|(1ULL<<24)|(1ULL<<19)|(1ULL<<26)))==0;
}
float temporalNativeHalfRound(float value) noexcept {
    return static_cast<float>(static_cast<__fp16>(value));
}
#endif
}
Result<FlowField> finishDjiAiFusedFlow(const FlowField& flow) {
    const auto status=flow.validate();
    if(!status)return status;
    if(flow.width<10 || flow.height<3 || flow.width>16384 || flow.height>16384)
        return Status::error(ErrorCode::invalid_argument,"AI postprocessing requires width >=10, height >=3, dimensions <=16384");
    const auto w=flow.width,h=flow.height;
    for(std::size_t y=0;y<h;++y)for(std::size_t x=0;x<w*2;++x)
        if(!std::isfinite(flow.values[y*flow.row_stride+x]))
            return Status::error(ErrorCode::invalid_argument,"Nonfinite postprocessing input");
#if defined(PANOSTITCHKIT_HAS_GLES_GPU)
    // The small temporal flow need not wait behind full-resolution rendering
    // on GLES. Fast processing uses the existing separable CPU filter below;
    // keep the reference route and an explicit A/B override on GLES.
    const char* forceGles=std::getenv("PSK_AI_FINISH_GLES");
    if(!internal::useFastGpuImageProcessing || (forceGles && std::strcmp(forceGles,"1")==0)) {
        thread_local std::unique_ptr<internal::GpuComputeBackendImpl> backend;
        if(!backend){auto created=internal::createGlesComputeBackend();if(!created)return created.status();backend=std::move(created.value());}
        auto box=backend->aiFinishFlow(flow);
        if(!box){backend.reset();return box.status();}
        return box;
    }
#endif
    FlowField horizontal;horizontal.width=w;horizontal.height=h;horizontal.row_stride=w*2;horizontal.values.resize(w*h*2);
    FlowField filtered=horizontal;
    // Captured MPS k5x1RGBA1X1Yf / k1x5RGBA1X12Yf weights for the
    // locked 5x5 0.04 filter. The vertical coefficient is one ULP lower.
    // Preserve the float32 intermediate and sequential fused accumulation.
    internal::parallelForRows(h,[&](std::size_t begin,std::size_t end){
        for(auto y=begin;y<end;++y)for(std::size_t x=0;x<w;++x)for(unsigned c=0;c<2;++c){
            float sum=0;
            for(int dx=-2;dx<=2;++dx){const auto ix=std::clamp(int(x)+dx,0,int(w)-1);
                sum=std::fma(flow.values[y*flow.row_stride+ix*2+c],0x1.99999ap-3f,sum);}
            horizontal.values[y*horizontal.row_stride+x*2+c]=sum;
        }
    });
    internal::parallelForRows(h,[&](std::size_t begin,std::size_t end){
        for(auto y=begin;y<end;++y)for(std::size_t x=0;x<w;++x)for(unsigned c=0;c<2;++c){
            float sum=0;
            for(int dy=-2;dy<=2;++dy){const auto iy=std::clamp(int(y)+dy,0,int(h)-1);
                sum=std::fma(horizontal.values[iy*horizontal.row_stride+x*2+c],0x1.999998p-3f,sum);}
            filtered.values[y*filtered.row_stride+x*2+c]=sum;
        }
    });
    for(float value:filtered.values)if(!std::isfinite(value))
        return Status::error(ErrorCode::invalid_format,"Postprocessing output is nonfinite");
    return processDjiPisFlowAiWrapEdges(filtered.view());
}
struct DjiAiFusedTemporalFilter::Impl {Image first,second;FlowField previous;std::size_t frames=0;};
DjiAiFusedTemporalFilter::DjiAiFusedTemporalFilter() = default;
DjiAiFusedTemporalFilter::~DjiAiFusedTemporalFilter() = default;
void DjiAiFusedTemporalFilter::reset() noexcept { impl_.reset(); }
std::size_t DjiAiFusedTemporalFilter::frameCount() const noexcept { return impl_?impl_->frames:0; }
Result<FlowField> DjiAiFusedTemporalFilter::process(ConstImageView first, ConstImageView second, const FlowField& fused) {
    if(!first.validate() || !second.validate() || !fused.validate() ||
       (first.format!=PixelFormat::rgba8 && first.format!=PixelFormat::bgra8) || second.format!=first.format ||
       first.width!=second.width || first.height!=second.height || first.width!=fused.width || first.height!=fused.height || first.width>16384 || first.height>16384)
        return Status::error(ErrorCode::invalid_argument,"Temporal images/flow must share dimensions and supported format");
    for(std::size_t y=0;y<fused.height;++y)for(std::size_t x=0;x<fused.width*2;++x)
        if(!std::isfinite(fused.values[y*fused.row_stride+x]))return Status::error(ErrorCode::invalid_argument,"Nonfinite temporal input");
    if(impl_ && impl_->frames && (impl_->first.width!=first.width || impl_->first.height!=first.height || impl_->first.format!=first.format))
        return Status::error(ErrorCode::invalid_argument,"Temporal clip changed; reset required");
    auto next=std::make_unique<Impl>();
    auto copy=[](ConstImageView source){Image out;out.width=source.width;out.height=source.height;out.format=source.format;
        out.row_stride=source.width*4;out.pixels.resize(out.row_stride*out.height);
        for(std::size_t y=0;y<source.height;++y)std::copy_n(source.data+y*source.row_stride,out.row_stride,out.pixels.data()+y*out.row_stride);
        return out;};
    next->first=copy(first);next->second=copy(second);
    const auto w=first.width,h=first.height;
    FlowField output;output.width=w;output.height=h;output.row_stride=w*2;output.values.resize(w*h*2);
    if(!impl_ || !impl_->frames){
        for(std::size_t y=0;y<h;++y)
            std::copy_n(fused.values.data()+y*fused.row_stride,w*2,output.values.data()+y*output.row_stride);
    }else{
    // Each motion pixel reads twelve UNORM values. Their exact half values
    // depend only on the byte, so compute them once for this invocation.
    float normalized[256];
    for(unsigned value=0;value<256;++value)normalized[value]=internal::halfRound(float(value)/255.f);
    const auto previousFirst=impl_->first.view(),previousSecond=impl_->second.view();
    const unsigned red=first.format==PixelFormat::bgra8?2:0,blue=2-red;
    auto processRows=[&](std::size_t begin,std::size_t end,auto roundHalf){
        for(auto y=begin;y<end;++y)for(std::size_t x=0;x<w;++x){
            const auto index=y*output.row_stride+x*2,source=y*fused.row_stride+x*2;
            auto difference=[&](ConstImageView current,ConstImageView previous){
                const auto* currentPixel=current.data+y*current.row_stride+x*4;
                const auto* previousPixel=previous.data+y*previous.row_stride+x*4;
                const float r=std::abs(roundHalf(normalized[currentPixel[red]]-normalized[previousPixel[red]]));
                const float g=std::abs(roundHalf(normalized[currentPixel[1]]-normalized[previousPixel[1]]));
                const float b=std::abs(roundHalf(normalized[currentPixel[blue]]-normalized[previousPixel[blue]]));
                return roundHalf(roundHalf(g+r)+b);};
            const float motion=std::min(1.0f,std::max(difference(first,previousFirst)*0.637499988079071f,difference(second,previousSecond)*0.637499988079071f));
            const float cap=(y<h/4 || y>(h*3)/4)?0.5f:0.8f;
            const float alpha=std::clamp(std::fma(-(motion*4.0f),std::abs(fused.values[source+1]),1.0f),0.1f,cap);
            for(unsigned c=0;c<2;++c){const float current=(1.0f-alpha)*fused.values[source+c];
                output.values[index+c]=std::fma(impl_->previous.values[index+c],alpha,current);}
        }
    };
#if defined(__aarch64__)
    const bool nativeHalf=internal::useFastGpuImageProcessing;
#endif
    internal::parallelForRows(h,[&](std::size_t begin,std::size_t end){
#if defined(__aarch64__)
        // Persistent workers do not inherit the rendering thread-local scope;
        // capture that opt-in, but inspect each worker's FPCR before conversion.
        if(nativeHalf&&temporalNativeHalfEnvironment()){
            processRows(begin,end,[](float value){return temporalNativeHalfRound(value);});return;
        }
#endif
        processRows(begin,end,[](float value){return internal::halfRound(value);});
    });
    }
    next->previous=output;next->frames=frameCount()+1;impl_=std::move(next);return output;
}
} // namespace panostitchkit
