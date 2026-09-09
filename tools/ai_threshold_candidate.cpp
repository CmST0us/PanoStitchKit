// Arithmetic exploration only; never linked into the SDK.
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <cstdint>
#include <stdexcept>
namespace panostitchkit {
Result<std::vector<float>> calculateDjiAiWarpThresholds(ConstImageView a,ConstImageView b){
 if(!a.validate() || !b.validate() || a.width!=b.width || a.height!=b.height || a.format!=b.format ||
    (a.format!=PixelFormat::rgba8 && a.format!=PixelFormat::bgra8) || a.width>16384 || a.height>16384)
  return Status::error(ErrorCode::invalid_argument,"Invalid AI threshold images");
 const int requested=std::getenv("PSK_THRESHOLD_POLICY")?std::atoi(std::getenv("PSK_THRESHOLD_POLICY")):0;
 const int policy=requested&255;
 std::vector<std::uint32_t> measured;
 if(requested&256){
  std::ifstream file("build/metal-reciprocal-mantissa.bin",std::ios::binary);
  measured.resize((1u<<23)*2);
  if(!file.read(reinterpret_cast<char*>(measured.data()),measured.size()*4))throw std::runtime_error("Missing local reciprocal measurement");
  for(unsigned i=0;i<(1u<<23);++i)if(measured[2*i]!=(0x3f800000u+i))throw std::runtime_error("Invalid reciprocal measurement layout");
 }
 const auto reciprocal=[&](float value){
  if(measured.empty())return 1.0f/value;
  std::uint32_t bits;std::memcpy(&bits,&value,4);const int exponent=int((bits>>23)&255);
  if(value==0.0f)return 1.0f/value;
  if(exponent<2 || exponent>252)throw std::runtime_error("Reciprocal outside measured scaling domain");
  const std::uint32_t result=(measured[(bits&0x7fffff)*2+1]+(127-exponent)*0x800000u)|(bits&0x80000000u);
  float output;std::memcpy(&output,&result,4);return output;
 };
 std::vector<float> out(a.width);
 for(std::size_t x=0;x<a.width;++x){
  int bottom=0,top=int(a.height)-1;
  for(int y=int(a.height)-1;y>=0;--y)if(b.data[y*b.row_stride+x*4+3]<128){bottom=y+1;break;}
  for(int y=0;y<int(a.height);++y)if(a.data[y*a.row_stride+x*4+3]<128){top=std::max(y-1,0);break;}
  if(top-bottom<45){out[x]=0;continue;}
  const float margin=(float(top-bottom)-45.0f)*0.5f,size=float(a.height)+1.0e-6f;
  const float inverse=reciprocal(size);
  const float denominator=policy>=192?(size-float(top)+margin)*inverse:policy>=128?std::fma(margin,inverse,std::fma(-float(top),inverse,1.0f)):policy>=64?std::fma(-float(top),inverse,std::fma(margin,inverse,1.0f)):policy&1?std::fma(-(float(top)-margin),inverse,1.0f):1.0f-(float(top)-margin)*(policy&2?inverse:reciprocal(size));
  const float first=policy&16?std::fma(margin,reciprocal(denominator),1.0e-6f):(policy&4?margin*(reciprocal(denominator)):margin/denominator)+1.0e-6f;
  const float second=policy&32?std::fma(size*margin,reciprocal(float(bottom)+margin),1.0e-6f):(policy&8?(size*margin)*(reciprocal(float(bottom)+margin)):(size*margin)/(float(bottom)+margin))+1.0e-6f;
  out[x]=std::min(std::min(first,second),float(a.height));
 }
 return out;
}
}
