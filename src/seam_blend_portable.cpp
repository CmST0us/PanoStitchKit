#include "internal/seam_blend_portable.hpp"
#include "internal/metal_reciprocal.hpp"
#include "parallel_for_rows.hpp"
#include <algorithm>
#include <cmath>
namespace panostitchkit::internal {
Result<Image> blendSeamPortable(ConstImageView a,ConstImageView b,
 const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||bounds.imageL_last_valid_row.size()!=a.width||bounds.imageR_first_valid_row.size()!=a.width||seam.size()!=a.width)
  return Status::error(ErrorCode::invalid_argument,"Invalid seam blend images or column buffers");
 const std::vector<std::int32_t>* columns[]={&bounds.imageL_last_valid_row,&bounds.imageR_first_valid_row,&seam};
 for(unsigned i=0;i<3;++i)for(auto y:*columns[i])if(y<0||y>int(a.height)-(i==1?0:1))return Status::error(ErrorCode::out_of_bounds,"Seam blend row outside image");
 Image out;out.width=a.width;out.height=a.height;out.format=a.format;out.row_stride=a.width*4;out.pixels.resize(out.row_stride*a.height);
 float normalized[256];for(unsigned i=0;i<256;++i)normalized[i]=float(i)/255.f;
 parallelForRows(a.width,[&](std::size_t begin,std::size_t end){for(auto x=begin;x<end;++x){
  int first=bounds.imageR_first_valid_row[x],last=bounds.imageL_last_valid_row[x];
  float margin=float(last-first)*.05f,lo=float(first)+margin,hi=float(last)-margin;
  float start=std::max(std::min(float(seam[x]+55),hi)-110.f,lo);
  int top=std::clamp(int(start),0,int(a.height)-1),bottom=std::clamp(int(std::min(start+110.f,hi)),0,int(a.height)-1);bottom=bottom>top?bottom:top+1;
  float inv=metalFastReciprocal(float(bottom-top));
  for(std::size_t y=0;y<a.height;++y){float weight=int(y)<top?1.f:int(y)>bottom?0.f:std::fma(-float(int(y)-top),inv,1.f);
   auto* p=a.data+y*a.row_stride+x*4;auto* q=b.data+y*b.row_stride+x*4;auto* dst=out.pixels.data()+y*out.row_stride+x*4;
   for(unsigned c=0;c<3;++c){float v=std::fma(normalized[p[c]],weight,std::fma(-normalized[q[c]],weight,normalized[q[c]]));
    double scaled=double(std::clamp(v,0.f,1.f))*255.;unsigned n=unsigned(scaled);double f=scaled-n;dst[c]=static_cast<unsigned char>(n+(f>.5||(f==.5&&(n&1))));}
   dst[3]=255;
  }
 }});return out;
}
}
