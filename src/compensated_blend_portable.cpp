#include "internal/compensated_blend_portable.hpp"
#include "internal/metal_reciprocal.hpp"
#include "parallel_for_rows.hpp"
#include <algorithm>
#include <cmath>
namespace panostitchkit::internal {
Result<Image> blendCompensatedPortable(ConstImageView a,ConstImageView b,
 const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam,const DjiAiCompensation& cp,int device){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||bounds.imageL_last_valid_row.size()!=a.width||bounds.imageR_first_valid_row.size()!=a.width||seam.size()!=a.width)
  return Status::error(ErrorCode::invalid_argument,"Invalid seam blend images or column buffers");
 const std::vector<std::int32_t>* columns[]={&bounds.imageL_last_valid_row,&bounds.imageR_first_valid_row,&seam};
 for(unsigned i=0;i<3;++i)for(auto y:*columns[i])if(y<0||y>int(a.height)-(i==1?0:1))return Status::error(ErrorCode::out_of_bounds,"Seam blend row outside image");
 if(device!=1&&device!=2)return Status::error(ErrorCode::invalid_argument,"Invalid compensation device type");
 if(unsigned(float(a.height)*.5f+float(a.width)*.019f)==0)return Status::error(ErrorCode::invalid_argument,"Zero compensation height");
 for(unsigned eye=0;eye<2;++eye){if(cp.vertical_alpha[eye].size()!=a.height||cp.horizontal_factors[eye].size()!=a.width*4||cp.edge_gains[eye].size()!=a.width*3)return Status::error(ErrorCode::invalid_argument,"Invalid compensation buffer size");
  for(float v:cp.vertical_alpha[eye])if(!std::isfinite(v)||v<0||v>1)return Status::error(ErrorCode::invalid_argument,"Invalid compensation alpha");
  for(auto* values:{&cp.horizontal_factors[eye],&cp.edge_gains[eye]})for(float v:*values)if(!std::isfinite(v))return Status::error(ErrorCode::invalid_argument,"Invalid compensation gain");}
 unsigned effective=a.height;if(float(a.width)*.038f<float(a.height))effective=unsigned(std::fma(float(a.width),.019f,float(a.height)*.5f));
 float inverse=metalFastReciprocal(float(effective));
 auto clamp=[](float v){return std::clamp(v,0.f,1.f);};
 Image out;out.width=a.width;out.height=a.height;out.format=a.format;out.row_stride=a.width*4;out.pixels.resize(out.row_stride*a.height);
 float normalized[256];for(unsigned i=0;i<256;++i)normalized[i]=float(i)/255.f;
 struct ColumnBlend {int top,bottom;float inverse;};
 std::vector<ColumnBlend> column_blends(a.width);
 for(std::size_t x=0;x<a.width;++x){
  int first=bounds.imageR_first_valid_row[x],last=bounds.imageL_last_valid_row[x];
  float margin=float(last-first)*0.050000011920928955f,lo=float(first)+margin,hi=float(last)-margin;
  float start=std::max(std::min(float(seam[x]+55),hi)-110.f,lo);
  int top=std::clamp(int(start),0,int(a.height)-1),bottom=std::clamp(int(std::min(start+110.f,hi)),0,int(a.height)-1);bottom=bottom>top?bottom:top+1;
  column_blends[x]={top,bottom,metalFastReciprocal(float(bottom-top))};
 }
 const unsigned red_channel=a.format==PixelFormat::bgra8?2:0,blue_channel=2-red_channel;
 parallelForRows(a.height,[&](std::size_t begin,std::size_t end){for(auto y=begin;y<end;++y){
  const float alpha[]={cp.vertical_alpha[0][y],cp.vertical_alpha[1][y]};
  const int offset=int(effective)-int(a.height)+int(y);
  const float edgeWeights[]={clamp(float(y)*inverse),offset<0?0.f:1.f-clamp(float(offset)*inverse)};
  for(std::size_t x=0;x<a.width;++x){
   const auto blend=column_blends[x];const int top=blend.top,bottom=blend.bottom;const float inv=blend.inverse;
   float weight=int(y)<top?1.f:int(y)>bottom?0.f:std::fma(-float(int(y)-top),inv,1.f);
   auto* p=a.data+y*a.row_stride+x*4;auto* q=b.data+y*b.row_stride+x*4;auto* dst=out.pixels.data()+y*out.row_stride+x*4;
   float rgb[2][3]={};const unsigned char* pixels[]={p,q};
   for(unsigned eye=0;eye<2;++eye){auto* src=pixels[eye];if(device==1&&normalized[src[3]]<.99f)continue;
    float r=normalized[src[red_channel]],g=normalized[src[1]],b=normalized[src[blue_channel]];
    float Y=std::fma(b,.114f,std::fma(g,.587f,r*.299f));float color[]={Y,std::fma(r-Y,.713f,.5f),std::fma(b-Y,.564f,.5f)};
    float edgeWeight=edgeWeights[eye];
    for(unsigned k=0;k<3;++k){float gain=cp.horizontal_factors[eye][x*4+k];float product=eye?(gain*100.f)*color[k]:gain*(100.f*color[k]);float adjusted=std::clamp(product,0.f,100.f)*.01f;
     float mixed=std::fma(adjusted,alpha[eye],std::fma(-color[k],alpha[eye],color[k]));color[k]=clamp(std::fma(edgeWeight,cp.edge_gains[eye][x*3+k],mixed));}
    float blue=std::fma(color[2]-.5f,1.7730495929718018f,color[0]),red=std::fma(color[1]-.5f,1.4025245904922485f,color[0]);
    rgb[eye][red_channel]=red;rgb[eye][1]=std::fma(red,-.299f,std::fma(blue,-.114f,color[0]))*1.7035775184631348f;rgb[eye][blue_channel]=blue;
   }
   for(unsigned c=0;c<3;++c){float v=std::fma(rgb[0][c],weight,std::fma(-rgb[1][c],weight,rgb[1][c]));
    double scaled=double(std::clamp(v,0.f,1.f))*255.;unsigned n=unsigned(scaled);double f=scaled-n;dst[c]=static_cast<unsigned char>(n+(f>.5||(f==.5&&(n&1))));}
   dst[3]=255;
  }
 }});return out;
}
}
