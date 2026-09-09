#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "../tests/ai_warp_fixture.hpp"
#include "../tests/ai_warp_golden.hpp"
#include <iostream>
#include <stdexcept>
int main(int argc,char**)try{
 using namespace panostitchkit;unsigned failures=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto w=ai_warp_fixture::thresholdWidths[shape],h=ai_warp_fixture::thresholdHeights[shape];auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=ai_warp_fixture::thresholdImage(w,h,0,trial,pf),b=ai_warp_fixture::thresholdImage(w,h,1,trial,pf);
  auto before=a.pixels,other=b.pixels;
  auto result=calculateDjiAiWarpThresholds(a.view(),b.view());if(!result)throw std::runtime_error(result.status().message);
  if(argc>1){std::cout<<"values "<<shape<<" "<<fmt<<" "<<trial;for(float v:result.value())std::cout<<" "<<std::hexfloat<<v;std::cout<<std::defaultfloat<<"\n";}
  if(ai_temporal_fixture::hash(result.value())!=ai_warp_fixture::thresholdHashes[shape][fmt][trial]){++failures;std::cout<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" mismatch\n";}
  if(before!=a.pixels || other!=b.pixels)throw std::runtime_error("Threshold changed inputs");
 }
 if(calculateDjiAiWarpThresholds({},{}))throw std::runtime_error("Empty threshold input accepted");
 std::cout<<"threshold_checks=24 failures="<<failures<<'\n';return failures?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
