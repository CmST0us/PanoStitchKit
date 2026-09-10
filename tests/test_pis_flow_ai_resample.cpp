#include "panostitchkit/pis_flow_ai_resample.hpp"
#include "fixtures/pis_flow_ai_temporal_fixture.hpp"
#include "fixtures/ai_resample_golden.hpp"
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#else
#include <fstream>
#endif
#include <iostream>
#include <stdexcept>
#include <string>
namespace {
void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}
std::uint64_t hash(const panostitchkit::Image&image){std::uint64_t h=UINT64_C(14695981039346656037);for(auto v:image.pixels)h=(h^v)*UINT64_C(1099511628211);return h;}
void noPrivate(){
 auto check=[](const std::string& name){for(const char*forbidden:{"DJI Studio.app","DualStitcher.framework","libdInfer","libMNN","ml_fis.framework","openmcv2.framework","PanoPreview"})require(name.find(forbidden)==std::string::npos,"Private library loaded");};
#if defined(__APPLE__)
 for(std::uint32_t i=0;i<_dyld_image_count();++i)check(_dyld_get_image_name(i));
#else
 std::ifstream maps("/proc/self/maps");require(bool(maps),"Cannot audit loaded libraries");
 std::string line;while(std::getline(maps,line))check(line);
#endif
}
}
int main()try{
 using namespace panostitchkit;using namespace ai_resample_fixture;noPrivate();
 for(unsigned op=0;op<2;++op)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned shape=0;shape<4;++shape){
  auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;auto a=ai_temporal_fixture::image(sw[shape],sh[shape],0,1,pf),b=ai_temporal_fixture::image(sw[shape],sh[shape],1,2,pf);
  auto result=resampleDjiAiImages(a.view(),b.view(),dw[shape],dh[shape],op?DjiAiImageResampling::gaussian_sigma_1_5:DjiAiImageResampling::linear_half);if(!result)throw std::runtime_error(result.status().message);
  for(unsigned eye=0;eye<2;++eye)require(hash(result.value()[eye])==hashes[op][fmt][shape][eye],"Native render bytes changed");
  require(a.pixels==ai_temporal_fixture::image(sw[shape],sh[shape],0,1,pf).pixels&&b.pixels==ai_temporal_fixture::image(sw[shape],sh[shape],1,2,pf).pixels,"Input/padding modified");
 }
 for(unsigned trial=0;trial<3;++trial)for(unsigned fmt=0;fmt<2;++fmt){auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;auto a=ai_temporal_fixture::image(prepWidths[trial],prepHeights[trial],0,1,pf),b=ai_temporal_fixture::image(prepWidths[trial],prepHeights[trial],1,2,pf);
  auto result=prepareDjiAiImages(a.view(),b.view(),480,48);if(!result)throw std::runtime_error(result.status().message);
  for(unsigned i=0;i<6;++i)require(hash(i<2?result.value().model[i]:i<4?result.value().motion[i-2]:result.value().seam[i-4])==prepared[trial][fmt][i],"Native preparation cascade changed");
 }
 for(unsigned fmt=0;fmt<2;++fmt)for(unsigned shape=0;shape<6;++shape){
  auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto first=ai_temporal_fixture::image(480,48,0,1,pf),second=ai_temporal_fixture::image(480,48,1,2,pf);
  const auto oldFirst=first.pixels,oldSecond=second.pixels;
  auto masks=prepareDjiAiSeamMasks(first.view(),second.view(),maskWidths[shape],maskHeights[shape]);
  require(masks.ok(),"Mask preparation failed");
  for(unsigned eye=0;eye<2;++eye){auto&mask=masks.value()[eye];require(mask.format==PixelFormat::gray8&&mask.width==maskWidths[shape]&&mask.height==maskHeights[shape]&&mask.row_stride==mask.width,"Invalid mask shape");require(hash(mask)==maskHashes[fmt][shape][eye],"Native mask bytes changed");}
  require(first.pixels==oldFirst&&second.pixels==oldSecond,"Mask preparation changed source");
 }
 auto a=ai_temporal_fixture::image(37,49,0,1,PixelFormat::rgba8),b=a;b.format=PixelFormat::bgra8;
 require(!resampleDjiAiImages(a.view(),b.view(),960,96,DjiAiImageResampling::linear_half),"Mixed formats accepted");
 require(!prepareDjiAiSeamMasks(a.view(),b.view(),480,48),"Mixed mask formats accepted");
 require(!prepareDjiAiSeamMasks(a.view(),a.view(),0,48),"Invalid mask grid accepted");
 require(!prepareDjiAiImages(a.view(),a.view(),0,48),"Invalid motion grid accepted");
 require(!resampleDjiAiImages(a.view(),a.view(),0,96,DjiAiImageResampling::linear_half),"Invalid output size accepted");
 require(!resampleDjiAiImages(a.view(),a.view(),960,96,static_cast<DjiAiImageResampling>(99)),"Unknown resampling accepted");
 noPrivate();std::cout<<"AI resampling: 32 native render + 36 prepared image + 24 alpha mask goldens, cascade boundaries, no private libraries\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
