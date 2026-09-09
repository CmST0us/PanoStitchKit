#include "../src/internal/seam_blend_portable.hpp"
#include "../tests/ai_warp_fixture.hpp"
#include "../tests/ai_warp_golden.hpp"
#include <iostream>
#include <stdexcept>
int main()try{using namespace panostitchkit;unsigned passed=0,failed=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto w=ai_warp_fixture::thresholdWidths[shape],h=ai_warp_fixture::thresholdHeights[shape];auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=ai_warp_fixture::thresholdImage(w,h,0,trial,pf),b=ai_warp_fixture::thresholdImage(w,h,1,trial,pf);auto oldA=a.pixels,oldB=b.pixels;
  auto r=internal::blendSeamPortable(a.view(),b.view(),ai_warp_fixture::blendBounds(w,h,trial),ai_warp_fixture::blendSeam(w,h,trial));
  if(!r)throw std::runtime_error(r.status().message);
  if(a.pixels!=oldA||b.pixels!=oldB)throw std::runtime_error("Input changed");
  bool match=ai_warp_fixture::hash(r.value())==ai_warp_fixture::blendHashes[shape][fmt][trial];passed+=match;failed+=!match;
  if(!match)std::cout<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<std::endl;
 }
 std::cout<<"passed="<<passed<<" failed="<<failed<<std::endl;return failed?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
