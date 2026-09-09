#include "internal/compensation_prepare_portable.hpp"
#include "internal/mps_gaussian_portable.hpp"
#include "internal/temporal_half.hpp"
#include "internal/metal_reciprocal.hpp"
#include "parallel_for_rows.hpp"
#include <cmath>
#include <algorithm>
namespace panostitchkit::internal {
Result<DjiCompensationPreparedImages> prepareCompensationPortable(
 ConstImageView a,ConstImageView b,std::uint32_t top,std::uint32_t roi,std::size_t w,std::size_t h){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||
    a.width>16384||a.height>16384||!w||!h||w>16384||h>16384||!roi||top>=a.height||roi>a.height-top)
  return Status::error(ErrorCode::invalid_argument,"Invalid compensation crop inputs");
 const float invW=metalFastReciprocal(float(w)),invH=metalFastReciprocal(float(h)),invSourceH=metalFastReciprocal(float(a.height));
 DjiCompensationPreparedImages result;
 const ConstImageView inputs[]={a,b};
 for(unsigned eye=0;eye<2;++eye){
  auto& out=result.cropped[eye];out.width=w;out.height=h;out.format=a.format;out.row_stride=w*4;out.pixels.resize(w*h*4);
  const auto input=inputs[eye];
  parallelForRows(h,[&](std::size_t begin,std::size_t end){
   for(auto y=begin;y<end;++y){
    const float v=std::fma(float(roi)*(float(y)+0.5f),invH,float(top))*invSourceH;
    const float py=v*float(input.height)-0.5f;
    const int y0=int(std::floor(py));const unsigned fy=unsigned(std::floor((py-float(y0))*256.f+0.5f));
    const auto row0=std::size_t(std::clamp(y0,0,int(input.height)-1))*input.row_stride;
    const auto row1=std::size_t(std::clamp(y0+1,0,int(input.height)-1))*input.row_stride;
    for(std::size_t x=0;x<w;++x){
     const float u=(float(x)+0.5f)*invW;const float px=u*float(input.width)-0.5f;
     const int x0=int(std::floor(px));const unsigned fx=unsigned(std::floor((px-float(x0))*256.f+0.5f));
     const auto col0=std::size_t(std::clamp(x0,0,int(input.width)-1))*4,col1=std::size_t(std::clamp(x0+1,0,int(input.width)-1))*4;
     for(unsigned c=0;c<4;++c){
      const unsigned sum=(input.data[row0+col0+c]*(256-fx)+input.data[row0+col1+c]*fx)*(256-fy)+
       (input.data[row1+col0+c]*(256-fx)+input.data[row1+col1+c]*fx)*fy;
      const float sampled=halfRound(float((sum+2048)>>12)/4080.f);
      const double scaled=double(sampled)*255.;double base=std::floor(scaled),fraction=scaled-base;
      if(fraction>0.5 || (fraction==0.5 && std::fmod(base,2.)!=0))++base;
      out.pixels[y*out.row_stride+x*4+c]=static_cast<unsigned char>(std::clamp(base,0.,255.));
     }
    }
   }
  });
  auto blurred=blurMpsGaussian15Portable(out.view());if(!blurred)return blurred.status();result.statistics[eye]=std::move(blurred.value());
 }
 return result;
}
}
