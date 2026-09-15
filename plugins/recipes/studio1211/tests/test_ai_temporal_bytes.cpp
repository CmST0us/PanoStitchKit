#include "../src/ai_motion_rounding.hpp"
#include <bit>
#include "pano/recipes/studio1211/ai_flow.hpp"
#include "pano/core/half.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
using namespace pano;
using namespace pano::recipes::studio1211;
namespace h=pano::platforms::host;
float half(float f){return decodeBinary16(encodeBinary16(f));}
int main(){
 // Every half exponent/mantissa bin in the supported interval, around ties,
 // including mantissa carry; compare with the independent general converter.
 for(uint32_t h=0x0400;h<=0x4200;++h){
  uint32_t base=std::bit_cast<uint32_t>(decodeBinary16(uint16_t(h)));
  for(uint32_t low:{0u,1u,4095u,4096u,4097u,8191u}){
   float f=std::bit_cast<float>(base+low);if(f>3.f)continue;
   float expected=half(f),actual=detail::roundMotionSum(f);
   if(std::bit_cast<uint32_t>(expected)!=std::bit_cast<uint32_t>(actual))return 2;
  }
 }
 if(detail::roundMotionSum(0.f)!=0.f)return 2;
 // Prove the fast converter's domain for every possible byte pair.
 for(unsigned a=0;a<256;++a)for(unsigned b=0;b<256;++b){
  float d=std::fabs(half(half(float(a)*(1.f/255.f))-half(float(b)*(1.f/255.f))));
  if(d!=0.f && (d<0x1p-14f || d>1.f))return 2;
 }

 for(auto format:{ChannelOrder::rgba,ChannelOrder::bgra,ChannelOrder::rgb,ChannelOrder::r}){
  ImageDescriptor d;d.width=256;d.height=256;d.sample=SampleType::unorm8;d.bitsPerSample=8;d.channels=format;d.hasAlpha=format==ChannelOrder::rgba||format==ChannelOrder::bgra;
  auto previous=h::ImageBuffer::allocate(d).value(),current=h::ImageBuffer::allocate(d).value();
  const auto bytes=bytesPerPixel(d.sample,d.channels);
  for(unsigned y=0;y<256;++y)for(unsigned x=0;x<256;++x)for(unsigned c=0;c<bytes;++c){
   previous.row(y)[x*bytes+c]=uint8_t(y+c*17);current.row(y)[x*bytes+c]=uint8_t(x+c*17);
  }
  h::FlowBuffer first;first.width=256;first.height=256;first.rowStride=512;first.values.assign(256*256*2,0.37f);
  h::FlowBuffer next=first;for(size_t i=0;i<next.values.size();i+=2){next.values[i]=-0.25f;next.values[i+1]=float((i/2)%31+1)/31.0f;}
  AiTemporalState state;
  if(!applyAiTemporalFilter(previous.span(),previous.span(),first.span(),&state))return 1;
  auto result=applyAiTemporalFilter(current.span(),current.span(),next.span(),&state);if(!result)return 1;
  for(unsigned y=0;y<256;++y)for(unsigned x=0;x<256;++x){
   float delta[3];for(unsigned c=0;c<3;++c){unsigned component=format==ChannelOrder::r?0:format==ChannelOrder::bgra?2-c:c;
    delta[c]=std::fabs(half(half(float(current.row(y)[x*bytes+component])*(1.0f/255.0f))-half(float(previous.row(y)[x*bytes+component])*(1.0f/255.0f))));}
   float difference=half(half(delta[0]+delta[1])+delta[2]);float motion=std::min(1.0f,difference*0.637499988079071f);
   auto at=y*512+x*2;float cap=y<64||y>192?0.5f:0.800000011920929f;
   float alpha=std::clamp(1.0f-(motion*4.0f)*std::fabs(next.values[at+1]),0.10000000149011612f,cap);
   for(unsigned c=0;c<2;++c){float expected=(1.0f-alpha)*next.values[at+c]+alpha*first.values[at+c];
    if(std::memcmp(&expected,&result.value().values[at+c],sizeof(float))){std::printf("temporal differs format %u at %u,%u\n",unsigned(format),x,y);return 1;}}
  }
 }
 return 0;
}
