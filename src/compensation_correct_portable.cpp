#include "internal/compensation_correct_portable.hpp"
#include "internal/metal_reciprocal.hpp"
#include "parallel_for_rows.hpp"
#include <algorithm>
#include <cmath>
namespace panostitchkit::internal {
Result<std::array<Image,2>> correctCompensationPortable(ConstImageView a,ConstImageView b,
 const DjiAiCompensation& c,std::int32_t device,std::array<std::vector<float>,2>* diagnostic,int stage){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||(device!=1&&device!=2))return Status::error(ErrorCode::invalid_argument,"Invalid compensation image inputs");
 const auto w=a.width,h=a.height;unsigned effective=h;
 if(float(w)*.038f<float(h))effective=unsigned(float(h)*.5f+float(unsigned(float(w)*.019f)));
 if(!effective)return Status::error(ErrorCode::invalid_argument,"Zero effective compensation height");
 for(unsigned eye=0;eye<2;++eye){
  if(c.vertical_alpha[eye].size()!=h||c.horizontal_factors[eye].size()!=w*4||c.edge_gains[eye].size()!=w*3)return Status::error(ErrorCode::invalid_argument,"Invalid compensation buffer size");
  for(float v:c.vertical_alpha[eye])if(!std::isfinite(v)||v<0||v>1)return Status::error(ErrorCode::invalid_argument,"Invalid compensation alpha");
  for(auto* values:{&c.horizontal_factors[eye],&c.edge_gains[eye]})for(float v:*values)if(!std::isfinite(v))return Status::error(ErrorCode::invalid_argument,"Invalid compensation gain");
 }
 std::array<Image,2> out;ConstImageView inputs[]={a,b};const float inv=metalFastReciprocal(float(effective));
 auto clamp=[](float v){return std::clamp(v,0.f,1.f);};
 auto byte=[&](float v){double scaled=double(clamp(v))*255.;unsigned n=unsigned(scaled);double f=scaled-n;return static_cast<unsigned char>(n+(f>.5||(f==.5&&(n&1))));};
 float normalized[256];for(unsigned i=0;i<256;++i)normalized[i]=float(i)/255.f;
 const unsigned red_channel=a.format==PixelFormat::bgra8?2:0,blue_channel=2-red_channel;
 for(unsigned eye=0;eye<2;++eye){auto& image=out[eye];image.width=w;image.height=h;image.row_stride=w*4;image.format=a.format;image.pixels.resize(w*h*4);
  if(diagnostic)(*diagnostic)[eye].assign(w*h*4,0);
  parallelForRows(h,[&](std::size_t first,std::size_t last){for(auto y=first;y<last;++y){
   // Match the shader's uint subtraction before conversion for the second eye.
   const float weight=eye?clamp(std::fma(-float(std::uint32_t(effective-std::uint32_t(h)+std::uint32_t(y))),inv,1.f)):clamp(float(y)*inv);
   const float vertical_alpha=c.vertical_alpha[eye][y];
   for(std::size_t x=0;x<w;++x){
   auto* p=inputs[eye].data+y*inputs[eye].row_stride+x*4;auto* dest=image.pixels.data()+y*image.row_stride+x*4;
   float alpha=normalized[p[3]];if(alpha<.990234375f)continue;
   float r=normalized[p[red_channel]],g=normalized[p[1]],b=normalized[p[blue_channel]];
   float Y=std::fma(b,.114f,std::fma(g,.587f,r*.299f));
   float color[]={Y,std::fma(r-Y,.713f,.5f),std::fma(b-Y,.564f,.5f)};
   float mixes[3];
   for(unsigned k=0;k<3;++k){float adjusted=std::clamp((c.horizontal_factors[eye][x*4+k]*100.f)*color[k],0.f,100.f)*.01f;
    // Metal mix lowers to two FMAs; subtracting endpoints first changes rounding.
    float mixed=std::fma(adjusted,vertical_alpha,std::fma(-color[k],vertical_alpha,color[k]));
    mixes[k]=mixed;
    color[k]=clamp(std::fma(weight,c.edge_gains[eye][x*3+k],mixed));}
   float blue=std::fma(color[2]-.5f,1.7730495929718018f,color[0]),red=std::fma(color[1]-.5f,1.4025245904922485f,color[0]);
   float green=std::fma(red,-.299f,std::fma(blue,-.114f,color[0]))*1.7035775184631348f;
   if(diagnostic){auto* f=(*diagnostic)[eye].data()+(y*w+x)*4;f[0]=red;f[1]=green;f[2]=blue;f[3]=alpha;if(stage==2){for(unsigned k=0;k<3;++k)f[k]=mixes[k];f[3]=weight;}}
   dest[red_channel]=byte(red);dest[1]=byte(green);dest[blue_channel]=byte(blue);dest[3]=byte(alpha);
  }}});
 }
 return out;
}
}
