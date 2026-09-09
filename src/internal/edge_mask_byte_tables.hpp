#pragma once
#include "temporal_half.hpp"
#include <cmath>

namespace panostitchkit::internal {
// Exact UNORM8/half mask comparisons, shared by the public mask collector and
// the internal collector that consumes validity without materializing an image.
struct EdgeMaskByteTables {
 float normalized[256];
 unsigned char lower[256],upper[256];
 const float alpha=halfRound(.99f);
 explicit EdgeMaskByteTables(float threshold) {
  for(unsigned i=0;i<256;++i)normalized[i]=halfRound(float(i)/255.f);
  for(unsigned value=0;value<256;++value){
   unsigned lo=0,hi=value;
   while(lo<hi){unsigned mid=(lo+hi)/2;if(std::abs(halfRound(normalized[value]-normalized[mid]))<=threshold)hi=mid;else lo=mid+1;}
   lower[value]=static_cast<unsigned char>(lo);lo=value;hi=255;
   while(lo<hi){unsigned mid=(lo+hi+1)/2;if(std::abs(halfRound(normalized[value]-normalized[mid]))<=threshold)lo=mid;else hi=mid-1;}
   upper[value]=static_cast<unsigned char>(lo);
  }
 }
};
}
