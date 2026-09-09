#include "../src/internal/ai_gpu_overlap.hpp"
#include "../src/internal/gpu_image_processing.hpp"
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace panostitchkit;
template<class T>T take(Result<T> r){if(!r)throw std::runtime_error(r.status().message);return std::move(r).value();}
void check(bool v,const char* message){if(!v)throw std::runtime_error(message);}
int main()try{
 internal::ScopedGpuImageProcessing fast;
 for(auto height:{96u,98u,128u}){
  const unsigned width=960;
  Image a=take(Image::allocate(width,height,PixelFormat::bgra8)),b=a;
  for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x)for(unsigned c=0;c<4;++c){
   a.pixels[y*a.row_stride+x*4+c]=c==3?(y<height*3/4?255:0):(x*3+y*7+c*53)%256;
   b.pixels[y*b.row_stride+x*4+c]=c==3?(y>height/4?255:0):(x*5+y*3+c*41)%256;
  }
  FlowField flow;flow.width=480;flow.height=48;flow.row_stride=960;flow.values.resize(480*48*2);
  for(unsigned y=0;y<48;++y)for(unsigned x=0;x<480;++x){flow.values[(y*480+x)*2]=std::sin(float(x)*.03f)*2.f;flow.values[(y*480+x)*2+1]=std::cos(float(y)*.17f)*1.5f;}
  std::vector<std::int32_t> seam(width);for(unsigned x=0;x<width;++x)seam[x]=height/2+int(x%19)-9;
  DjiAiCompensationAnalyzer analyzer;auto init=analyzer.initialize(width,height);if(!init)throw std::runtime_error(init.message);
  DjiAiCompensationAnalyzer legacy;auto legacyInit=legacy.initialize(width,height);if(!legacyInit)throw std::runtime_error(legacyInit.message);
  Image first;
  for(unsigned frame=0;frame<3;++frame){
   auto result=take(internal::renderAiOverlapGpu(a.view(),b.view(),flow,seam,2.f,float(height)/48.f,analyzer,2,false));
   check(analyzer.frameCount()==frame+1,"analyzer advance");
   auto warped=take(warpDjiAiImages(a.view(),b.view(),flow,2.f,float(height)/48.f));
   auto bounds=take(updateDjiWarpedMaskBoundaries(warped[0].view(),warped[1].view(),.99f));
   check(bounds.imageL_last_valid_row==result.boundaries.imageL_last_valid_row && bounds.imageR_first_valid_row==result.boundaries.imageR_first_valid_row,"resident alpha boundaries differ");
   auto reference=take(blendDjiAiCompensatedImages(warped[0].view(),warped[1].view(),bounds,seam,result.blended.compensation.parameters,2));
   int maximum=0;std::size_t different=0;
   for(std::size_t i=0;i<reference.pixels.size();++i){const int difference=std::abs(int(reference.pixels[i])-int(result.blended.image.pixels[i]));maximum=std::max(maximum,difference);different+=difference!=0;}
   std::cout<<"height="<<height<<" frame="<<frame<<" max_code_difference="<<maximum<<" different="<<different<<'\n';
   check(maximum<=1,"resident compensation blend differs by more than rounding");
   auto previous=take(legacy.processAndBlend(warped[0].view(),warped[1].view(),bounds,seam,2,false));
   int fullDifference=0;std::size_t fullDifferent=0;
   for(std::size_t i=0;i<previous.image.pixels.size();++i){const int d=std::abs(int(previous.image.pixels[i])-int(result.blended.image.pixels[i]));fullDifference=std::max(fullDifference,d);fullDifferent+=d!=0;}
   std::cout<<"full_pipeline_max="<<fullDifference<<" different="<<fullDifferent<<'\n';
   check(fullDifference<=2,"Resident statistics changed full blend beyond interpolation rounding");
   if(frame==0)first=result.blended.image;
  }
  seam[0]=height;check(!internal::renderAiOverlapGpu(a.view(),b.view(),flow,seam,2.f,float(height)/48.f,analyzer,2,false),"invalid seam accepted");
  check(analyzer.frameCount()==3,"failure advanced history");seam[0]=height/2-9;
  analyzer.resetTemporalState();
  auto replay=take(internal::renderAiOverlapGpu(a.view(),b.view(),flow,seam,2.f,float(height)/48.f,analyzer,2,false));
  check(replay.blended.image.pixels==first.pixels,"reset did not replay first frame");
 }
 std::cout<<"resident overlap boundaries/blend/lifetime/reset passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
