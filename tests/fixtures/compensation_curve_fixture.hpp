#pragma once
#include "compensation_histogram_fixture.hpp"
namespace compensation_curve_fixture {
inline constexpr unsigned widths[]={1,2,3,64,65,257,960,8192};
inline constexpr float alphas[]={0.0f,1.0f,0.1f,0.8f,0.5f,0.9999f};
inline panostitchkit::DjiCompensationHistogramSummary input(unsigned shape,unsigned trial){
 panostitchkit::DjiCompensationHistogramSummary out;auto w=widths[shape];
 for(unsigned eye=0;eye<2;++eye){out.gray[eye].resize(w);out.histogram[eye].assign(64*24,77);
  for(unsigned x=0;x<w;++x)out.gray[eye][x]=trial==0?37.0f:trial==1?(x%2?255.0f:0.0f):float((x*137+eye*251+trial*73)%4096)*(255.0f/4095.0f);
  out.reversed_gray[eye].assign(out.gray[eye].rbegin(),out.gray[eye].rend());
 }
 return out;
}
}
