#include "internal/mps_gaussian_portable.hpp"
#include "internal/metal_float_sampler.hpp"
#include "internal/temporal_half.hpp"
#include "parallel_for_rows.hpp"
#include <cmath>
namespace panostitchkit::internal {
Result<Image> blurMpsGaussian15Portable(ConstImageView input){
 if(!input.validate() || !hasAlpha(input.format) || input.width>16384 || input.height>16384)
  return Status::error(ErrorCode::invalid_argument,"Invalid sigma 1.5 Gaussian input");
 const int w=int(input.width),h=int(input.height);
 constexpr float weights[]={0x1.0b683p-2f,0x1.afbc4ep-3f,0x1.c631c4p-4f,0x1.37462ap-5f,0x1.1620dep-7f,0x1.47849ep-10f};
 const float offsets[]={0,1+weights[2]/(weights[1]+weights[2]),3+weights[4]/(weights[3]+weights[4]),5};
 const float factors[]={weights[0],weights[1]+weights[2],weights[3]+weights[4],weights[5]};
 // F11V precedes F11H. The intermediate has a one-row halo at each end.
 std::vector<float> intermediate(std::size_t(w)*(h+2)*4);
 auto accumulate=[&](auto sample){
  float sum=sample(0)*factors[0];
  for(unsigned i=1;i<4;++i){const float pair=sample(offsets[i])+sample(-offsets[i]);
   // Preserve fused accumulation independently of implicit contraction.
   sum=std::fma(pair,factors[i],sum);
  }
  return sum;
 };
 parallelForRows(h+2,[&](std::size_t begin,std::size_t end){
  for(auto y=begin;y<end;++y)for(int x=0;x<w;++x)for(int c=0;c<4;++c){
   auto sample=[&](float offset){
    const float at=float(int(y)-1)+offset;const int low=int(std::floor(at));
    const unsigned f=unsigned(std::floor((at-float(low))*256.f+0.5f));
    const unsigned a=input.data[std::size_t(std::clamp(low,0,h-1))*input.row_stride+x*4+c];
    const unsigned b=input.data[std::size_t(std::clamp(low+1,0,h-1))*input.row_stride+x*4+c];
    // UNORM8 filtering rounds to four fractional bits in byte units.
    return float((a*(256-f)+b*f+8)>>4)/4080.f;
   };
   const float value=accumulate(sample);auto bits=floatToHalfBits(value);
   // Texture float writes to RGBA16Float truncate toward zero.
   if(halfBitsToFloat(bits)>value)--bits;
   intermediate[(y*w+x)*4+c]=halfBitsToFloat(bits);
  }
 });
 Image output;output.width=w;output.height=h;output.format=input.format;output.row_stride=w*4;output.pixels.resize(std::size_t(w)*h*4);
 parallelForRows(h,[&](std::size_t begin,std::size_t end){
  for(auto y=begin;y<end;++y)for(int x=0;x<w;++x)for(int c=0;c<4;++c){
   auto sample=[&](float offset){
    const float at=float(x)+offset;const int low=int(std::floor(at));
    const unsigned f=unsigned(std::floor((at-float(low))*256.f+0.5f));
    const float a=intermediate[((y+1)*w+std::clamp(low,0,w-1))*4+c],b=intermediate[((y+1)*w+std::clamp(low+1,0,w-1))*4+c];
    float value=0;sampleMetalFloatInteger({a,b,a,b},f,0,value);
    // Normalized positive half inputs here produce finite normal float32;
    // sampling returns half precision with midpoint ties away from zero.
    auto bits=floatToHalfBits(value);const float rounded=halfBitsToFloat(bits);
    if(rounded<value && value==(rounded+halfBitsToFloat(bits+1))*0.5f)++bits;
    return halfBitsToFloat(bits);
   };
   // Use exact double scaling to retain which side of a byte midpoint the
   // float32 result lies; resolve midpoint ties to even explicitly.
   const double scaled=double(accumulate(sample))*255.0;
   double base=std::floor(scaled),fraction=scaled-base;
   if(fraction>0.5 || (fraction==0.5 && std::fmod(base,2.0)!=0))base+=1;
   output.pixels[y*output.row_stride+x*4+c]=static_cast<unsigned char>(std::clamp(base,0.0,255.0));
  }
 });
 return output;
}
}
