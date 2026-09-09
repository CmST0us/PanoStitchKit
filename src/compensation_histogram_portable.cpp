#include "internal/compensation_histogram_portable.hpp"
#include "internal/temporal_half.hpp"
#include "internal/gpu_image_processing.hpp"
#include "parallel_for_rows.hpp"
#include <algorithm>
#include <cmath>
namespace panostitchkit::internal {
namespace {
#if defined(__aarch64__)
bool histogramNativeHalfEnvironment() noexcept {
 std::uint64_t fpcr;asm volatile("mrs %0, fpcr" : "=r"(fpcr));
 return (fpcr&((3ULL<<22)|(1ULL<<24)|(1ULL<<19)|(1ULL<<26)))==0;
}
float histogramNativeHalfRound(float value) noexcept {return static_cast<float>(static_cast<__fp16>(value));}
#endif
}
Result<DjiCompensationHistogram> collectCompensationHistogramPortable(
    ConstImageView a,ConstImageView b,float masked,float valid){
 if(!a.validate() || !b.validate() || a.width!=b.width || a.height!=b.height ||
    a.format!=b.format || !hasAlpha(a.format) || a.width>16384 || a.height>16384 ||
    !std::isfinite(masked) || !std::isfinite(valid) || masked<0 || masked>1 || valid<0 || valid>1)
  return Status::error(ErrorCode::invalid_argument,"Invalid compensation histogram inputs");
 const auto w=a.width;const int h=int(a.height);
 DjiCompensationHistogram out;
 out.valid_left.resize(w);out.valid_right.resize(w);out.matches.resize(w);
 out.histogram.resize(w*48);out.gray.resize(w*4);
 auto& image=out.comparison;image.width=w;image.height=h;image.format=a.format;
 image.row_stride=w*4;image.pixels.resize(w*h*4);
 const float alpha=halfRound(0.99f),vt=halfRound(valid),mt=halfRound(masked);
 // Read UNORM8 through binary16, matching texture2d<half>::read.
 float normalized[256];for(unsigned i=0;i<256;++i)normalized[i]=halfRound(float(i)/255.f);
 auto read=[&](ConstImageView input,std::size_t x,int y,float* color){
  const auto* p=input.data+std::size_t(y)*input.row_stride+x*4;
  for(unsigned c=0;c<4;++c)color[c]=normalized[p[input.format==PixelFormat::bgra8 && c<3?2-c:c]];
 };
 // Complete column tiles keep bins independent and preserve each column's
 // original accumulation order while neighboring pixels share cache lines.
 constexpr std::size_t tile_width=8;
 struct Column {
  int na=0,nb=0,start=0,end=0,matches=0;
  float threshold=0,sumA=0,sumB=0,countA=0,countB=0;
 };
 auto processTiles=[&](std::size_t begin,std::size_t finish,auto roundHalf){
  for(auto tile=begin;tile<finish;++tile){
   const auto first=tile*tile_width,last=std::min(first+tile_width,w);
   Column columns[tile_width];
   for(int y=0;y<h;++y)for(auto x=first;x<last;++x){auto& column=columns[x-first];
    column.na+=normalized[a.data[std::size_t(y)*a.row_stride+x*4+3]]>alpha;
    column.nb+=normalized[b.data[std::size_t(y)*b.row_stride+x*4+3]]>alpha;
   }
   for(auto x=first;x<last;++x){auto& column=columns[x-first];const int na=column.na,nb=column.nb;
    out.valid_left[x]=na;out.valid_right[x]=nb;
    const bool restricted=h-nb<na-h/10;
    column.start=std::clamp(restricted?h-nb:0,0,h);column.end=std::clamp(restricted?na:h,column.start,h);
    const float factor=roundHalf(std::clamp(1.f-float(std::max(na+nb-h,0))/float(h),0.f,0.2f)*5.f);
    column.threshold=roundHalf(std::fma(roundHalf(mt-vt),factor,vt));
   }
   for(int y=0;y<h;++y)for(auto x=first;x<last;++x){
    auto& column=columns[x-first];float ca[4],cb[4];read(a,x,y,ca);read(b,x,y,cb);
    const bool inside=y>=column.start && y<column.end,va=inside && !(ca[3]<alpha),vb=inside && !(cb[3]<alpha);
    auto gray=[](const float* c){return std::fma(c[2],0.0722f,std::fma(c[1],0.7152f,c[0]*0.2126f));};
    float ya=0,yb=0;
    if(va){ya=gray(ca);++out.histogram[x*48+std::clamp(int(std::fma(ya,23.f,0.5f)),0,23)];column.sumA+=ya;column.countA+=1;}
    if(vb){yb=gray(cb);++out.histogram[x*48+24+std::clamp(int(std::fma(yb,23.f,0.5f)),0,23)];column.sumB+=yb;column.countB+=1;}
    if(va && vb){
     float d=0;for(unsigned c=0;c<3;++c)d=std::max(d,std::abs(roundHalf(ca[c]-cb[c])));
     bool rejected=d>column.threshold;
     if(!rejected){
      const float high=roundHalf(std::max(ya,yb)+0.00100040435791015625f);
      const float low=roundHalf(std::min(ya,yb)+0.00100040435791015625f);
      rejected=roundHalf(high/low)>2.2f || roundHalf(d/low)>halfRound(1.3f) || roundHalf(d/high)>halfRound(0.3f);
     }
     auto* p=image.pixels.data()+std::size_t(y)*image.row_stride+x*4;
     p[0]=p[1]=p[2]=rejected?0:255;p[3]=255;column.matches+=!rejected;
    }
   }
   for(auto x=first;x<last;++x){const auto& column=columns[x-first];
    out.matches[x]=column.matches;out.gray[x*4]=column.sumA;out.gray[x*4+1]=column.countA;out.gray[x*4+2]=column.sumB;out.gray[x*4+3]=column.countB;
   }
  }
 };
#if defined(__aarch64__)
 const bool nativeHalf=useFastGpuImageProcessing;
#endif
 parallelForRows((w+tile_width-1)/tile_width,[&](std::size_t begin,std::size_t finish){
#if defined(__aarch64__)
  // Capture the rendering scope above, then check each persistent worker's
  // actual IEEE/nearest-even/subnormal mode before using hardware conversion.
  if(nativeHalf&&histogramNativeHalfEnvironment()){
   processTiles(begin,finish,[](float value){return histogramNativeHalfRound(value);});return;
  }
#endif
  processTiles(begin,finish,[](float value){return halfRound(value);});
 });
 return out;
}
}
