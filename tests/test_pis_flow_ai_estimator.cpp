#include "panostitchkit/pis_flow_ai_pipeline.hpp"
#include "panostitchkit/metal_gpu.hpp"
#include "fixtures/pis_flow_ai_temporal_fixture.hpp"
#include "fixtures/ai_compensation_analyzer_fixture.hpp"
#include "fixtures/ai_panorama_fixture.hpp"
#include "fixtures/ai_panorama_golden.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <mach-o/dyld.h>
namespace {
void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}
void noPrivate(){for(std::uint32_t i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(const char*name:{"DJI Studio.app","DualStitcher.framework","libdInfer","libMNN","ml_fis.framework","openmcv2.framework","PanoPreview"})require(path.find(name)==std::string::npos,"Private runtime loaded");}}
}
int main()try{
 using namespace panostitchkit;
 noPrivate();
 const auto directory=(std::filesystem::path(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT)/"Stitcher-Mac.bundle/case_00/ai_stitcher_model/abc023476389def0.mlmodelc").string();
 for(unsigned shape=0;shape<4;++shape)for(unsigned format=0;format<2;++format){
  auto a=ai_panorama_fixture::image(shape,0,format),b=ai_panorama_fixture::image(shape,1,format),blend=ai_panorama_fixture::image(shape,2,format);
  auto result=assembleDjiAiProjectedPanorama(a.view(),b.view(),blend.view());require(result.ok()&&ai_panorama_fixture::hash(result.value())==ai_panorama_fixture::hashes[shape][format],"Original three-copy panorama differs");
  auto bad=blend.view();bad.height=a.height+1;require(!assembleDjiAiProjectedPanorama(a.view(),b.view(),bad),"Excess overlap accepted");
 }
 DjiAiFlowEstimator estimator;
 require(!estimator.ready()&&!estimator.process({},{}),"Uninitialized estimator succeeded");
 for(unsigned shape=0;shape<2;++shape){
  const unsigned w=shape?601:480,h=shape?60:48;
  auto status=estimator.initialize(directory,DjiCoreMlComputeUnits::all,w,h,1920,192);
  if(!status)throw std::runtime_error(status.message);
  for(unsigned fmt=0;fmt<2;++fmt){
   estimator.resetTemporalState();require(estimator.ready()&&estimator.frameCount()==0,"Temporal reset unloaded model");
   auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
   auto a=ai_temporal_fixture::image(1921,385,0,1,pf),b=ai_temporal_fixture::image(1921,385,1,1,pf);
   const auto before_a=a.pixels,before_b=b.pixels;
   auto first=estimator.process(a.view(),b.view());if(!first)throw std::runtime_error(first.status().message);
   require(first.value().flow.width==w&&first.value().flow.height==h&&first.value().render_seam.size()==1920&&first.value().seam.cost.size()==4320,"Estimator output geometry changed");
   require(estimator.frameCount()==1&&a.pixels==before_a&&b.pixels==before_b,"Estimator mutated input or history incorrect");
   auto changed=ai_temporal_fixture::image(960,96,0,2,pf);
   require(!estimator.process(changed.view(),changed.view())&&estimator.frameCount()==1,"Changed geometry advanced history");
   auto second=estimator.process(a.view(),b.view());require(second.ok()&&estimator.frameCount()==2,"Second frame failed");
   estimator.resetTemporalState();
   auto replay=estimator.process(a.view(),b.view());require(replay.ok(),"Replay failed");
   require(replay.value().flow.values==first.value().flow.values&&replay.value().seam.cost==first.value().seam.cost&&replay.value().render_seam==first.value().render_seam,"Clip reset did not reproduce complete estimate");
  }
 }

 require(estimator.initialize(directory,DjiCoreMlComputeUnits::all,480,48,960,96).ok(),"Aligned estimator initialization failed");
 auto a=ai_temporal_fixture::image(960,96,0,1,PixelFormat::bgra8),b=ai_temporal_fixture::image(960,96,1,1,PixelFormat::bgra8);
 auto aligned=estimator.processAndWarp(a.view(),b.view());require(aligned.ok(),"Image-to-warp pipeline failed");
 for(const auto& image:aligned.value().images)require(image.width==960&&image.height==96&&image.format==PixelFormat::bgra8,"Aligned image layout changed");
 const auto firstCount=estimator.frameCount();
 auto wrong=a.view();wrong.width=959;
 require(!estimator.processAndWarp(wrong,wrong)&&estimator.frameCount()==firstCount,"Invalid warp advanced clip");
 estimator.resetTemporalState();auto replay=estimator.processAndWarp(a.view(),b.view());require(replay.ok(),"Aligned replay failed");
 require(replay.value().images[0].pixels==aligned.value().images[0].pixels&&replay.value().images[1].pixels==aligned.value().images[1].pixels,"Aligned clip reset changed pixels");
 require(!estimator.initialize(directory,DjiCoreMlComputeUnits::all,600,48,1920,192)&&!estimator.ready()&&estimator.frameCount()==0,"Invalid reinitialize retained state");
 require(!estimator.initialize(directory+"/missing",DjiCoreMlComputeUnits::all,480,48,1920,192)&&!estimator.ready(),"Missing resources accepted");

 // Execute real bundled-model inference through the complete ordinary overlap route.
 for(unsigned fmt=0;fmt<2;++fmt){DjiAiOverlapStitcher stitcher;
  require(!stitcher.ready()&&!stitcher.process({},{}),"Uninitialized overlap accepted input");
  require(stitcher.initialize(directory,DjiCoreMlComputeUnits::all,480,48,960,128,fmt+1,fmt).ok(),"Overlap initialization failed");
  std::vector<std::uint8_t> initial;
  for(unsigned frame=0;frame<3;++frame){auto left=ai_compensation_analyzer_fixture::image(1+fmt*6,frame,0),right=ai_compensation_analyzer_fixture::image(1+fmt*6,frame,1);
   auto invalid=left.view();--invalid.width;require(!stitcher.process(invalid,right.view())&&stitcher.frameCount()==frame,"Rejected overlap advanced history");
   auto r=stitcher.process(left.view(),right.view(),frame%2);if(!r)throw std::runtime_error(r.status().message);
   require(stitcher.frameCount()==frame+1&&r.value().estimate.render_seam.size()==960,"Overlap history/geometry differs");
   const auto& im=r.value().blended.image;require(im.width==960&&im.height==128&&im.format==left.format,"Overlap output layout differs");
   if(!frame)initial=im.pixels;
  }
  stitcher.resetTemporalState();require(stitcher.ready()&&stitcher.frameCount()==0,"Overlap reset lost model");
  auto left=ai_compensation_analyzer_fixture::image(1+fmt*6,0,0),right=ai_compensation_analyzer_fixture::image(1+fmt*6,0,1);
  auto replay=stitcher.process(left.view(),right.view());require(replay.ok()&&replay.value().blended.image.pixels==initial,"Overlap reset changed complete rendered image");
  require(!stitcher.initialize(directory,DjiCoreMlComputeUnits::all,480,48,960,128,0)&&!stitcher.ready(),"Invalid overlap device retained state");
 }

 {
  DjiAiOverlapStitcher stitcher;
  require(stitcher.initialize(directory,DjiCoreMlComputeUnits::all,480,48,125,12,1).ok(),"Failure-path overlap initialization failed");
  auto left=ai_temporal_fixture::image(125,12,0,0,PixelFormat::rgba8),right=ai_temporal_fixture::image(125,12,1,0,PixelFormat::rgba8);
  // Known native alpha allocation/cap rounding mismatch, reached after NN/warp.
  for(unsigned retry=0;retry<2;++retry){auto failed=stitcher.process(left.view(),right.view());require(!failed&&failed.status().code==ErrorCode::unsupported&&stitcher.ready()&&stitcher.frameCount()==0,"Late overlap failure retained partial histories");}
  require(stitcher.initialize(directory,DjiCoreMlComputeUnits::all,480,48,960,128,1).ok(),"Failed overlap could not reinitialize");
  left=ai_compensation_analyzer_fixture::image(1,0,0);right=ai_compensation_analyzer_fixture::image(1,0,1);
  require(stitcher.process(left.view(),right.view()).ok()&&stitcher.frameCount()==1,"Overlap did not recover from downstream failure");
 }

 for(unsigned fmt=0;fmt<2;++fmt){DjiAiOverlapStitcher projected,manual;
  require(projected.initialize(directory,DjiCoreMlComputeUnits::all,480,48,960,128,fmt+1).ok()&&manual.initialize(directory,DjiCoreMlComputeUnits::all,480,48,960,128,fmt+1).ok(),"Projected panorama initialization failed");
  std::vector<std::uint8_t> firstPixels;
  for(unsigned frame=0;frame<2;++frame){
   auto overlapA=ai_compensation_analyzer_fixture::image(1+fmt*6,frame,0),overlapB=ai_compensation_analyzer_fixture::image(1+fmt*6,frame,1);
   auto a=ai_temporal_fixture::image(960,256,0,frame,overlapA.format),b=ai_temporal_fixture::image(960,256,1,frame,overlapA.format);
   std::copy(overlapA.pixels.begin(),overlapA.pixels.end(),a.pixels.begin()+128*a.row_stride);std::copy(overlapB.pixels.begin(),overlapB.pixels.end(),b.pixels.begin());
   if(frame){auto wrong=a.view();--wrong.height;require(!projected.processProjected(wrong,wrong)&&projected.frameCount()==frame,"Changed projected geometry advanced history");}
   auto result=projected.processProjected(a.view(),b.view(),frame%2);if(!result)throw std::runtime_error(result.status().message);
   auto reference=manual.process(overlapA.view(),overlapB.view(),frame%2);require(reference.ok()&&result.value().overlap.blended.image.pixels==reference.value().blended.image.pixels,"Projected crop changed overlap pipeline");
   const auto& image=result.value().image;require(image.width==960&&image.height==384&&image.format==a.format&&projected.frameCount()==frame+1,"Projected panorama geometry/history differs");
   for(unsigned y=0;y<128;++y)require(std::equal(a.pixels.begin()+y*a.row_stride,a.pixels.begin()+y*a.row_stride+960*4,image.pixels.begin()+y*image.row_stride),"Upper nonoverlap altered");
   for(unsigned y=0;y<128;++y)require(std::equal(b.pixels.begin()+(y+128)*b.row_stride,b.pixels.begin()+(y+128)*b.row_stride+960*4,image.pixels.begin()+(y+256)*image.row_stride),"Lower nonoverlap altered");
   if(!frame)firstPixels=image.pixels;
   if(frame==1){projected.resetTemporalState();auto oa=ai_compensation_analyzer_fixture::image(1+fmt*6,0,0),ob=ai_compensation_analyzer_fixture::image(1+fmt*6,0,1);a=ai_temporal_fixture::image(960,256,0,0,oa.format);b=ai_temporal_fixture::image(960,256,1,0,oa.format);std::copy(oa.pixels.begin(),oa.pixels.end(),a.pixels.begin()+128*a.row_stride);std::copy(ob.pixels.begin(),ob.pixels.end(),b.pixels.begin());auto replay=projected.processProjected(a.view(),b.view());require(replay.ok()&&replay.value().image.pixels==firstPixels,"Projected panorama reset changed full image");}
  }
 }
 {
  MetalGpuSession session;require(session.initialize().ok(),"Native overlap Metal session failed");
  DjiAiOverlapStitcher reference,native;
  require(reference.initialize(directory,DjiCoreMlComputeUnits::all,480,48,960,128,2).ok()&&native.initialize(directory,DjiCoreMlComputeUnits::all,480,48,960,128,2).ok(),"Native overlap initialization failed");
  MetalBgra8UnormFrame empty;
  require(!native.processForRenderer(empty,empty)&&native.frameCount()==0,"Invalid native textures accepted");
  for(unsigned frame=0;frame<3;++frame){
   auto a=ai_compensation_analyzer_fixture::image(7,frame,0),b=ai_compensation_analyzer_fixture::image(7,frame,1);
   auto left=session.uploadMetalBgra8UnormFrame(a.view()),right=session.uploadMetalBgra8UnormFrame(b.view());require(left.ok()&&right.ok(),"Native fixture upload failed");
   auto expected=reference.process(a.view(),b.view(),frame%2);
   // Mixing CPU and GPU entry points preserves the same per-clip histories.
   auto actual=frame==1?native.processForRenderer(a.view(),b.view(),true):native.processForRenderer(left.value(),right.value(),frame%2);
   if(!actual)throw std::runtime_error(actual.status().message);
   require(expected.ok()&&expected.value().blended.image.pixels==actual.value().blended.image.pixels&&expected.value().estimate.flow.values==actual.value().estimate.flow.values,"Native overlap differs from CPU bridge");
   require(native.frameCount()==frame+1,"Native overlap history differs");
  }
  std::vector<MetalBgra8UnormFrame> held;std::vector<std::vector<std::uint8_t>> held_pixels;
  // Retain more frames than the four-slot output cache, exercising overflow.
  for(unsigned frame=3;frame<10;++frame){
   auto a=ai_compensation_analyzer_fixture::image(7,frame,0),b=ai_compensation_analyzer_fixture::image(7,frame,1);
   auto left=session.uploadMetalBgra8UnormFrame(a.view()),right=session.uploadMetalBgra8UnormFrame(b.view());require(left.ok()&&right.ok(),"GPU output fixture upload failed");
   auto expected=reference.process(a.view(),b.view(),frame%2);auto actual=native.processGpu(left.value(),right.value(),frame%2);require(expected.ok()&&actual.ok(),"GPU output pipeline failed");
   auto pixels=session.readbackMetalBgra8UnormFrame(actual.value().image);require(pixels.ok()&&pixels.value().pixels==expected.value().blended.image.pixels,"GPU output pixels differ");
   held.push_back(std::move(actual.value().image));held_pixels.push_back(pixels.value().pixels);
  }
  native.reset();
  for(std::size_t i=0;i<held.size();++i){auto retained=session.readbackMetalBgra8UnormFrame(held[i]);require(retained.ok()&&retained.value().pixels==held_pixels[i],"GPU output was overwritten by later frame/reset");}
  std::thread release_elsewhere([frames=std::move(held)]{});release_elsewhere.join();

 }
 estimator.reset();noPrivate();std::cout<<"Image-to-flow estimator: real Core ML, two grids/formats, clip reset, resource errors, no private runtime passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
