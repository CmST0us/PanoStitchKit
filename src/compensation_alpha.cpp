#include "panostitchkit/compensation_alpha.hpp"
#include <algorithm>
#include <cmath>
namespace panostitchkit {
Result<std::vector<float>> createDjiCompensationAlpha(const DjiCompensationAlphaOptions& o) {
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 if(!o.height||o.height>16384||!std::isfinite(o.extent_scale)||o.extent_scale<=0||
    !std::isfinite(o.shape)||o.shape<0||o.shape>1||!std::isfinite(o.exponent_start)||
    !std::isfinite(o.exponent_end)||o.exponent_start<0||o.exponent_end<0)
  return Status::error(ErrorCode::invalid_argument,"Invalid compensation alpha parameters");
 const float scaled=o.extent_scale*float(o.height);
 if(!std::isfinite(scaled)||scaled<1||scaled>65536)
  return Status::error(ErrorCode::invalid_argument,"Invalid compensation alpha extent");
 const auto count=static_cast<std::size_t>(std::ceil(scaled));
 const int transition=static_cast<int>(count)-static_cast<int>((1.0f-o.shape)*float(o.height));
 if(transition<=0)return Status::error(ErrorCode::invalid_argument,"Empty compensation alpha transition");
 std::vector<float> out(count);
 const float slope=-(o.exponent_start-o.exponent_end);
 for(std::size_t i=0;i<count;++i){
  const float t=float(i)/float(transition);
  const float base=i<static_cast<std::size_t>(transition)?t:1.0f;
  const float exponent=std::max(0.0f,std::fma(slope,t,o.exponent_start));
  out[i]=std::pow(base,exponent);
 }
 auto reversed=out;std::reverse(reversed.begin(),reversed.end());
 const float smoothing_size=static_cast<float>(std::max(5.0,double((scaled*20.0f)/276.0f)));
 const float alpha=std::exp(-1.8971199989318848f/smoothing_size);
 for(std::size_t i=1;i<count;++i){
  reversed[i]=std::fma(alpha,reversed[i-1]-reversed[i],reversed[i]);
  out[i]=std::fma(alpha,out[i-1]-out[i],out[i]);
 }
 std::reverse(reversed.begin(),reversed.end());
 for(std::size_t i=0;i<count;++i){
  const float difference=out[i]-reversed[i];
  out[i]=static_cast<float>(std::fma(double(difference),0.5,double(reversed[i])));
 }
 const auto extremes=std::minmax_element(out.begin(),out.end());
 const float minimum=*extremes.first,maximum=*extremes.second;
 if(maximum==minimum)std::fill(out.begin(),out.end(),0.0f);
 else {const float range=maximum-minimum;for(auto& value:out)value=(value-minimum)/range;}
 return out;
}
Result<DjiCompensationAlphaLayout> createDjiCompensationAlphaLayout(const DjiCompensationAlphaOptions& o){
 if(!std::isfinite(o.extent_scale)||o.extent_scale<1.0f)
  return Status::error(ErrorCode::invalid_argument,"Compensation layout requires extent >= 1");
 auto curve=createDjiCompensationAlpha(o);if(!curve)return curve.status();
 const auto extra=static_cast<std::size_t>(std::max(0.0f,std::ceil(std::fma(float(o.height),o.extent_scale,-float(o.height)))));
 // Native initMask reads height+extra entries. Some floating-point extents make
 // that exceed init_alpha_vector's separately rounded allocation; reject them.
 if(extra+o.height!=curve.value().size())
  return Status::error(ErrorCode::unsupported,"Native compensation extent has inconsistent rounding");
 DjiCompensationAlphaOptions secondary_options;secondary_options.height=o.height;
 secondary_options.shape=0.8f;secondary_options.exponent_end=0.02857142873108387f;
 auto secondary=createDjiCompensationAlpha(secondary_options);if(!secondary)return secondary.status();
 DjiCompensationAlphaLayout out;
 out.caps[0].assign(curve.value().begin(),curve.value().begin()+extra);
 out.main[0].assign(curve.value().begin()+extra,curve.value().end());
 out.caps[1].assign(out.caps[0].rbegin(),out.caps[0].rend());
 out.main[1].assign(out.main[0].rbegin(),out.main[0].rend());
 out.secondary[0]=std::move(secondary).value();
 out.secondary[1].assign(out.secondary[0].rbegin(),out.secondary[0].rend());
 return out;
}

}
