#include "fixtures/edge_compensation_render_fixture.hpp"
#include "fixtures/edge_compensation_render_golden.hpp"
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "../src/internal/ai_gpu_overlap.hpp"
#include "fixtures/ai_warp_fixture.hpp"
#include "fixtures/ai_warp_golden.hpp"
#include "fixtures/compensation_histogram_fixture.hpp"
#include "fixtures/compensation_histogram_golden.hpp"
#include "fixtures/compensation_statistics_golden.hpp"
#include "fixtures/compensation_color_fixture.hpp"
#include "fixtures/compensation_color_golden.hpp"
#include <iostream>
#include <stdexcept>
#include <limits>
#include <mach-o/dyld.h>
#include <string>
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
int main()try{
 for(unsigned shape=0;shape<6;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial)for(int device=1;device<=2;++device){using namespace edge_compensation_render_fixture;auto a=input(shape,0,trial,fmt),b=input(shape,1,trial,fmt);auto c=ai_warp_fixture::compensation(a.width,a.height,trial);auto before=a.pixels;auto r=panostitchkit::correctDjiAiSeamImages(a.view(),b.view(),c,device);if(!r)throw std::runtime_error(r.status().message);require(hash(r.value())==hashes[shape][fmt][trial][device-1],"Native separate correction changed");require(a.pixels==before,"Correction changed input pixels");for(const auto& image:r.value())require(image.width==a.width&&image.height==a.height&&image.format==a.format&&image.row_stride==a.width*4,"Correction output layout changed");}
 {
  using namespace panostitchkit;auto a=ai_temporal_fixture::image(1,1,0,0,PixelFormat::rgba8);auto c=ai_warp_fixture::compensation(1,1,0);auto r=correctDjiAiSeamImages(a.view(),a.view(),c,1);require(!r&&r.status().code==ErrorCode::invalid_argument,"Zero correction height accepted");
  a=ai_temporal_fixture::image(64,32,0,0,PixelFormat::rgba8);c=ai_warp_fixture::compensation(64,32,0);c.edge_gains[0].clear();r=correctDjiAiSeamImages(a.view(),a.view(),c,1);require(!r,"Missing correction gains accepted");
 }

 using namespace panostitchkit;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto w=ai_warp_fixture::widths[shape],h=ai_warp_fixture::heights[shape];auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=ai_temporal_fixture::image(w,h,0,trial,pf),b=ai_temporal_fixture::image(w,h,1,trial,pf);auto flow=ai_warp_fixture::flow(trial);auto t=ai_warp_fixture::threshold(w,trial);
  auto old_a=a.pixels,old_b=b.pixels;auto old_flow=flow.values;
  auto result=warpDjiAiImages(a.view(),b.view(),flow,t,w,h,trial==3?-7.0f:float(w)/480.0f,trial==3?9.0f:float(h)/48.0f);
  if(!result)throw std::runtime_error(result.status().message);
  for(unsigned eye=0;eye<2;++eye){auto&out=result.value()[eye];require(out.width==w&&out.height==h&&out.row_stride==w*4&&out.format==pf,"Warp shape changed");require(ai_warp_fixture::hash(out)==ai_warp_fixture::hashes[shape][fmt][trial][eye],"Native warp bytes changed");}
  require(a.pixels==old_a&&b.pixels==old_b&&flow.values==old_flow,"Warp changed input/padding");
 }

 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto w=ai_warp_fixture::thresholdWidths[shape],h=ai_warp_fixture::thresholdHeights[shape];auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=ai_warp_fixture::thresholdImage(w,h,0,trial,pf),b=ai_warp_fixture::thresholdImage(w,h,1,trial,pf);
  const auto old_a=a.pixels,old_b=b.pixels;
  auto result=calculateDjiAiWarpThresholds(a.view(),b.view());require(result.ok(),"Threshold failed");
  require(ai_temporal_fixture::hash(result.value())==ai_warp_fixture::thresholdHashes[shape][fmt][trial],"Native threshold bits changed");
  require(a.pixels==old_a&&b.pixels==old_b,"Threshold scan mutated inputs");
 }

 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto w=ai_warp_fixture::thresholdWidths[shape],h=ai_warp_fixture::thresholdHeights[shape];auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=ai_warp_fixture::thresholdImage(w,h,0,trial,pf),b=ai_warp_fixture::thresholdImage(w,h,1,trial,pf);
  auto bounds=ai_warp_fixture::blendBounds(w,h,trial);auto seam=ai_warp_fixture::blendSeam(w,h,trial);
  auto result=blendDjiAiSeamImages(a.view(),b.view(),bounds,seam);require(result.ok(),"Seam blend failed");
  require(ai_warp_fixture::hash(result.value())==ai_warp_fixture::blendHashes[shape][fmt][trial],"Native blend bytes changed");
  for(std::size_t i=3;i<result.value().pixels.size();i+=4)require(result.value().pixels[i]==255,"Seam blend alpha changed");
 }

 for(unsigned shape=0;shape<4;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial)for(int device=1;device<=2;++device){
  auto w=shape<3?ai_warp_fixture::thresholdWidths[shape]:2048u,h=shape<3?ai_warp_fixture::thresholdHeights[shape]:16u;
  auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto a=ai_warp_fixture::compensationImage(w,h,0,trial,pf),b=ai_warp_fixture::compensationImage(w,h,1,trial,pf);auto bounds=ai_warp_fixture::blendBounds(w,h,trial);auto seam=ai_warp_fixture::blendSeam(w,h,trial);auto c=ai_warp_fixture::compensation(w,h,trial);
  const auto old_a=a.pixels,old_b=b.pixels;
  auto actual=panostitchkit::blendDjiAiCompensatedImages(a.view(),b.view(),bounds,seam,c,device);if(!actual)throw std::runtime_error(actual.status().message);
  require(ai_warp_fixture::hash(actual.value())==ai_warp_fixture::compensationHashes[shape][fmt][trial][device-1],"Native compensation bytes changed");
  require(a.pixels==old_a&&b.pixels==old_b,"Compensation mutated input/padding");
  require(actual.value().width==w&&actual.value().height==h&&actual.value().row_stride==w*4&&actual.value().format==pf,"Compensation output shape changed");
 }
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<6;++trial){
  auto w=ai_warp_fixture::thresholdWidths[shape],h=ai_warp_fixture::thresholdHeights[shape];auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=compensation_histogram_fixture::input(w,h,0,trial,pf),b=compensation_histogram_fixture::input(w,h,1,trial,pf);auto old_a=a.pixels,old_b=b.pixels;
  auto r=collectDjiCompensationHistogram(a.view(),b.view(),trial==0?0.0f:0.6f,trial==3?1.0f:0.15f);require(r.ok(),"Histogram failed");
  require(compensation_histogram_fixture::hash(r.value())==compensation_histogram_fixture::hashes[shape][fmt][trial],"Native histogram outputs changed");
  require(a.pixels==old_a&&b.pixels==old_b,"Histogram mutated input/padding");
 }
 for(unsigned shape=0;shape<9;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<3;++trial){
  auto w=compensation_histogram_fixture::summaryWidths[shape],h=compensation_histogram_fixture::summaryHeights[shape];auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=compensation_histogram_fixture::input(w,h,0,trial*2,pf),b=compensation_histogram_fixture::input(w,h,1,trial*2,pf);
  auto p=collectDjiCompensationHistogram(a.view(),b.view(),0.6f,0.15f);require(p.ok(),"Summary input collection failed");auto old_gray=p.value().gray;auto old_hist=p.value().histogram;
  auto r=reduceDjiCompensationHistogram(p.value());require(r.ok(),"Histogram reduction failed");require(compensation_histogram_fixture::summaryHash(r.value())==compensation_histogram_fixture::summaryHashes[shape][fmt][trial],"Native statHistInfo summary changed");
  require(old_gray==p.value().gray&&old_hist==p.value().histogram,"Histogram reduction changed partials");
 }
 for(unsigned shape=0;shape<8;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<12;++trial){
  auto in=compensation_color_fixture::input(shape,fmt,trial);auto first=in.first.pixels,second=in.second.pixels,mask=in.histogram.comparison.pixels;auto metadata=in.gray.metadata;
  auto result=collectDjiCompensationColorStatistics(in.first.view(),in.second.view(),in.histogram,in.gray,in.blocks);
  require(result.ok(),"Color statistics failed");require(compensation_color_fixture::hash(result.value())==compensation_color_fixture::hashes[shape][fmt][trial],"Native color statistics changed");
  require(first==in.first.pixels&&second==in.second.pixels&&mask==in.histogram.comparison.pixels&&metadata==in.gray.metadata,"Color statistics changed inputs");
 }
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto in=compensation_color_fixture::integratedInput(shape,fmt,trial);
  auto result=collectDjiCompensationColorStatistics(in.first.view(),in.second.view(),in.histogram,in.gray,in.blocks);
  require(result.ok(),"Connected color statistics failed");require(compensation_color_fixture::hash(result.value())==compensation_color_fixture::integratedHashes[shape][fmt][trial],"Native image-derived color statistics changed");
 }
 {
  auto in=compensation_color_fixture::input(4,0,4);auto run=[&](){return collectDjiCompensationColorStatistics(in.first.view(),in.second.view(),in.histogram,in.gray,in.blocks);};
  in.blocks.column_blocks[0]=64;require(!run(),"Invalid color block accepted");in.blocks.column_blocks[0]=0;
  in.histogram.valid_left[0]=int(in.first.height)+1;require(!run(),"Excessive color valid height accepted");in.histogram.valid_left[0]=int(in.first.height);
  in.gray.metadata[384]=5;require(!run(),"Invalid color class accepted");in.gray.metadata[384]=0;
  float nan=std::numeric_limits<float>::quiet_NaN();std::memcpy(&in.gray.metadata[128],&nan,4);require(!run(),"NaN color metadata accepted");
 }
 require(!reduceDjiCompensationHistogram({}),"Empty partial histogram accepted");
 auto a=ai_temporal_fixture::image(37,49,0,0,PixelFormat::rgba8);auto flow=ai_warp_fixture::flow(0);std::vector<float> t(37,0);
 require(!collectDjiCompensationHistogram(a.view(),a.view(),std::numeric_limits<float>::quiet_NaN(),0.1f),"NaN histogram threshold accepted");
 auto partial=collectDjiCompensationHistogram(a.view(),a.view(),0.6f,0.15f);require(partial.ok(),"Validation fixture failed");
 partial.value().histogram[0]=-1;require(!reduceDjiCompensationHistogram(partial.value()),"Negative histogram count accepted");partial.value().histogram[0]=0;
 partial.value().gray[0]=std::numeric_limits<float>::infinity();require(!reduceDjiCompensationHistogram(partial.value()),"Infinite gray statistic accepted");
 auto automatic=warpDjiAiImages(a.view(),a.view(),flow,1,1);
 require(automatic.ok()&&automatic.value()[0].width==37&&automatic.value()[0].height==49,"Threshold-to-warp connection failed");
 require(!warpDjiAiImages(a.view(),a.view(),flow,{},37,49,1,1),"Missing thresholds accepted");
 t[0]=std::numeric_limits<float>::quiet_NaN();require(!warpDjiAiImages(a.view(),a.view(),flow,t,37,49,1,1),"NaN threshold accepted");t[0]=0;
 require(!warpDjiAiImages(a.view(),a.view(),flow,t,37,49,std::numeric_limits<float>::infinity(),1),"Infinite scale accepted");
 auto bounds=ai_warp_fixture::blendBounds(37,49,2);auto seam=ai_warp_fixture::blendSeam(37,49,2);auto c=ai_warp_fixture::compensation(37,49,2);
 require(!blendDjiAiCompensatedImages(a.view(),a.view(),bounds,seam,c,0),"Unknown compensation device accepted");
 auto bad=c;bad.horizontal_factors[1].pop_back();require(!blendDjiAiCompensatedImages(a.view(),a.view(),bounds,seam,bad,1),"Short gain buffer accepted");
 bad=c;bad.vertical_alpha[0][0]=1.1f;require(!blendDjiAiCompensatedImages(a.view(),a.view(),bounds,seam,bad,1),"Out of range weight accepted");
 bad=c;bad.edge_gains[1][0]=std::numeric_limits<float>::quiet_NaN();require(!blendDjiAiCompensatedImages(a.view(),a.view(),bounds,seam,bad,2),"NaN gain accepted");
 auto empty_right=bounds;for(auto& y:empty_right.imageR_first_valid_row)y=49;
 require(blendDjiAiCompensatedImages(a.view(),a.view(),empty_right,seam,c,1).ok()&&blendDjiAiSeamImages(a.view(),a.view(),empty_right,seam).ok(),"Native empty-right boundary rejected");
 empty_right.imageR_first_valid_row[0]=50;
 require(!blendDjiAiCompensatedImages(a.view(),a.view(),empty_right,seam,c,1)&&!blendDjiAiSeamImages(a.view(),a.view(),empty_right,seam),"Beyond-height boundary accepted");
 auto invalid_seam=seam;invalid_seam[0]=49;require(!blendDjiAiCompensatedImages(a.view(),a.view(),bounds,invalid_seam,c,1),"Invalid compensation seam accepted");
 auto tiny=ai_temporal_fixture::image(1,1,0,0,PixelFormat::rgba8);auto tiny_bounds=ai_warp_fixture::blendBounds(1,1,0);auto tiny_c=ai_warp_fixture::compensation(1,1,0);
 require(!blendDjiAiCompensatedImages(tiny.view(),tiny.view(),tiny_bounds,{0},tiny_c,1),"Zero effective height accepted");

 // Compare the GPU-resident path with the existing full-image path, including
 // multiple temporal frames, both channel orders and both device contracts.
 for(unsigned fmt=0;fmt<2;++fmt)for(int device=1;device<=2;++device){
  DjiAiCompensationAnalyzer reference,integrated;
  require(reference.initialize(1920,192).ok()&&integrated.initialize(1920,192).ok(),"Overlap analyzer init failed");
  for(unsigned trial=0;trial<3;++trial){
   auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
   auto left=ai_temporal_fixture::image(1920,192,0,trial,pf),right=ai_temporal_fixture::image(1920,192,1,trial,pf);
   auto field=ai_warp_fixture::flow(trial);auto path=ai_warp_fixture::blendSeam(1920,192,trial);
   auto warped=warpDjiAiImages(left.view(),right.view(),field,4.f,4.f);require(warped.ok(),"Reference warp failed");
   auto boundary=updateDjiWarpedMaskBoundaries(warped.value()[0].view(),warped.value()[1].view(),.99f);require(boundary.ok(),"Reference boundary failed");
   auto expected=reference.processAndBlend(warped.value()[0].view(),warped.value()[1].view(),boundary.value(),path,device,trial==2);require(expected.ok(),"Reference compensation failed");
   auto actual=internal::renderAiOverlapGpu(left.view(),right.view(),field,path,4.f,4.f,integrated,device,trial==2);if(!actual)throw std::runtime_error(actual.status().message);
   require(actual.value().boundaries.imageL_last_valid_row==boundary.value().imageL_last_valid_row&&actual.value().boundaries.imageR_first_valid_row==boundary.value().imageR_first_valid_row,"GPU boundaries changed");
   require(actual.value().blended.image.pixels==expected.value().image.pixels,"GPU overlap pixels changed");
   const auto& ac=actual.value().blended.compensation;const auto& ec=expected.value().compensation;
   require(ac.parameters.vertical_alpha==ec.parameters.vertical_alpha&&ac.parameters.horizontal_factors==ec.parameters.horizontal_factors&&ac.parameters.edge_gains==ec.parameters.edge_gains,"GPU compensation changed");
   require(integrated.frameCount()==reference.frameCount(),"GPU overlap history diverged");
  }
 }
 for(std::uint32_t i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(const char* name:{"DJI Studio.app","DualStitcher.framework","openmcv2.framework","libdInfer"})require(path.find(name)==std::string::npos,"Private runtime loaded");}
 std::cout<<"96 separate correction pairs, 48 native AI warp image and 24 threshold and 24 seam blend and 64 compensation goldens, 36 histogram and 54 statistics sequences, 192 color and 24 image-derived color fixtures, input validation and no private runtime passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
